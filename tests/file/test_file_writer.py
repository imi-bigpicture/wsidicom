#    Copyright 2021, 2022, 2023 SECTRA AB
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.

"""Tests for PyramidFileWriter."""

import os
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any, Never

import pytest
from decoy import Decoy, matchers
from PIL import ImageChops, ImageFilter, ImageStat
from pydicom.uid import UID, JPEG2000Lossless, JPEGBaseline8Bit, RLELossless
from upath import UPath

from tests.conftest import WsiTestDefinitions
from wsidicom import WsiDicom
from wsidicom.codec import Channels, Encoder, Jpeg2kSettings, JpegSettings, RleSettings
from wsidicom.file import OffsetTableType, WsiFile
from wsidicom.file.file_writer import (
    BaseFileWriter,
    PyramidFileWriter,
)
from wsidicom.geometry import Point
from wsidicom.group import Instances
from wsidicom.instance import ImageData, WsiInstance
from wsidicom.metadata.uid_generator import UidGenerator
from wsidicom.options import InstanceSplit, TranscodingMode
from wsidicom.series import Pyramid
from wsidicom.writing.output_encoding import EncodingResolver


@pytest.fixture
def decoy() -> Decoy:
    """Create a Decoy instance for mocking."""
    return Decoy()


class SplitOnlyWriter(BaseFileWriter):
    """Minimal concrete writer to exercise `_split_planes_paths` in isolation."""

    def __init__(self, instance_split: InstanceSplit) -> None:
        super().__init__(
            output_path=UPath("."),
            uid_generator=None,  # type: ignore[arg-type]
            encoding_resolver=EncodingResolver(None, TranscodingMode.MATCH),
            offset_table=None,
            instance_number_start=0,
            instance_split=instance_split,
        )

    def write(self) -> dict[UPath, WsiFile]:  # pragma: no cover - not exercised
        raise NotImplementedError()


@pytest.mark.unittest
class TestPyramidFileWriterHelpers:
    """Tests for PyramidFileWriter static helper methods."""

    def test_source_level_of_regenerating_is_always_the_base(self) -> None:
        """Regenerating derives every level from the base, ignoring stored levels."""
        # Act
        source_level = PyramidFileWriter._source_level_of(
            4, base_level_index=0, read_levels={0}, regenerate_pyramid=True
        )

        # Assert
        assert source_level == 0

    def test_source_level_of_is_the_closest_read_level_below(self) -> None:
        """A level is derived from the closest level below that is read."""
        # Arrange - the source stores 0, 2 and 4, and all of them are read
        read_levels = {0, 2, 4}

        # Act & Assert
        for level_index, expected in [(5, 4), (3, 2), (1, 0)]:
            assert (
                PyramidFileWriter._source_level_of(
                    level_index, 0, read_levels, regenerate_pyramid=False
                )
                == expected
            )

    def test_source_level_of_skips_a_stored_level_that_is_not_read(self) -> None:
        """A stored level that is not read is not derived from.

        Regression: level 5 was derived from the stored level 4 even when level 4
        was not among the written levels, so nothing ever fed its accumulator.
        """
        # Act - the source stores 0, 2 and 4, but only level 0 is read
        source_level = PyramidFileWriter._source_level_of(
            5, 0, read_levels={0}, regenerate_pyramid=False
        )

        # Assert - derived from 0, not from the unread stored level 4
        assert source_level == 0

    def test_source_level_of_without_a_level_below_raises(self) -> None:
        """A generated level with nothing read below it cannot be derived."""
        # Act & Assert
        with pytest.raises(ValueError, match="no level below it is read"):
            PyramidFileWriter._source_level_of(
                3, 0, read_levels={4}, regenerate_pyramid=False
            )

    @pytest.mark.parametrize(
        ["included_levels", "source_levels", "expected"],
        [
            ([], {0, 2}, set()),
            ([0, 1, 2, 3], {0, 2}, {0, 2}),
            # Level 5 is derived from the written level 0, so 4 is not read.
            ([0, 5], {0, 2, 4}, {0}),
            ([3], {0}, {0}),
            ([3], {0, 2, 4}, {2}),
            ([1, 5], {0, 2, 4}, {0, 4}),
        ],
    )
    def test_levels_to_read(
        self,
        included_levels: list[int],
        source_levels: set[int],
        expected: set[int],
    ) -> None:
        """A source level is read if written, or if a written level needs it."""
        # Act
        read_levels = PyramidFileWriter._levels_to_read(included_levels, source_levels)

        # Assert
        assert read_levels == expected


@pytest.mark.unittest
class TestBaseFileWriterPartition:
    """Tests for `BaseFileWriter._partition_by_shared_instance_properties`."""

    @staticmethod
    def create_instances(
        decoy: Decoy,
        transfer_syntaxes: dict[tuple[str, float], UID],
    ) -> Instances:
        """Return mocked instances holding the planes and paths given.

        Each (optical path, focal plane) is held by an instance with the transfer
        syntax given, and otherwise the same file properties.
        """
        instances = decoy.mock(cls=Instances)
        focal_planes_by_optical_path: dict[str, list[float]] = {}
        for (optical_path, focal_plane), transfer_syntax in sorted(
            transfer_syntaxes.items()
        ):
            focal_planes_by_optical_path.setdefault(optical_path, []).append(
                focal_plane
            )
            image_data = decoy.mock(cls=ImageData)
            decoy.when(image_data.photometric_interpretation).then_return("RGB")
            decoy.when(image_data.bits).then_return(8)
            decoy.when(image_data.transfer_syntax).then_return(transfer_syntax)
            instance = decoy.mock(cls=WsiInstance)
            decoy.when(instance.image_data).then_return(image_data)
            decoy.when(instance.ext_depth_of_field).then_return(False)
            decoy.when(instance.ext_depth_of_field_planes).then_return(None)
            decoy.when(instance.ext_depth_of_field_plane_distance).then_return(None)
            decoy.when(instance.focus_method).then_return("AUTO")
            decoy.when(instances.instance_at(optical_path, focal_plane)).then_return(
                instance
            )
        decoy.when(instances.focal_planes_by_optical_path).then_return(
            focal_planes_by_optical_path
        )
        return instances

    def test_same_transfer_syntax_gives_one_partition(self, decoy: Decoy) -> None:
        # Arrange
        instances = self.create_instances(
            decoy,
            {
                ("0", 0.0): JPEGBaseline8Bit,
                ("0", 1.0): JPEGBaseline8Bit,
                ("1", 0.0): JPEGBaseline8Bit,
                ("1", 1.0): JPEGBaseline8Bit,
            },
        )
        writer = SplitOnlyWriter(InstanceSplit.NONE)

        # Act
        partitions = writer._partition_by_shared_instance_properties(instances)

        # Assert
        assert partitions == [{"0": [0.0, 1.0], "1": [0.0, 1.0]}]

    def test_optical_paths_in_different_transfer_syntaxes_are_partitioned(
        self, decoy: Decoy
    ) -> None:
        # Arrange
        instances = self.create_instances(
            decoy,
            {("0", 0.0): JPEGBaseline8Bit, ("1", 0.0): JPEG2000Lossless},
        )
        writer = SplitOnlyWriter(InstanceSplit.NONE)

        # Act
        partitions = writer._partition_by_shared_instance_properties(instances)

        # Assert
        assert partitions == [{"0": [0.0]}, {"1": [0.0]}]

    def test_focal_planes_in_different_transfer_syntaxes_are_partitioned(
        self, decoy: Decoy
    ) -> None:
        # Arrange
        instances = self.create_instances(
            decoy,
            {
                ("0", 0.0): JPEGBaseline8Bit,
                ("0", 1.0): JPEG2000Lossless,
                ("0", 2.0): JPEGBaseline8Bit,
            },
        )
        writer = SplitOnlyWriter(InstanceSplit.NONE)

        # Act
        partitions = writer._partition_by_shared_instance_properties(instances)

        # Assert
        assert partitions == [{"0": [0.0, 2.0]}, {"0": [1.0]}]

    def test_each_bucket_of_a_mixed_level_has_one_transfer_syntax(
        self, decoy: Decoy
    ) -> None:
        # Arrange
        transfer_syntaxes = {
            ("0", 0.0): JPEGBaseline8Bit,
            ("0", 1.0): JPEGBaseline8Bit,
            ("1", 0.0): JPEG2000Lossless,
            ("1", 1.0): JPEG2000Lossless,
        }
        instances = self.create_instances(decoy, transfer_syntaxes)
        writer = SplitOnlyWriter(InstanceSplit.NONE)

        # Act
        buckets = [
            bucket
            for partition in writer._partition_by_shared_instance_properties(instances)
            for bucket in writer._split_planes_paths(partition)
        ]

        # Assert
        assert buckets == [([0.0, 1.0], ["0"]), ([0.0, 1.0], ["1"])]
        for focal_planes, optical_paths in buckets:
            assert (
                len(
                    {
                        transfer_syntaxes[(optical_path, focal_plane)]
                        for optical_path in optical_paths
                        for focal_plane in focal_planes
                    }
                )
                == 1
            )


@pytest.mark.unittest
class TestBaseFileWriterSplit:
    """Tests for `BaseFileWriter._split_planes_paths`."""

    @pytest.mark.parametrize(
        ["split", "expected"],
        [
            (
                InstanceSplit.NONE,
                [([0.0, 1.0], ["0", "1"])],
            ),
            (
                InstanceSplit.FOCAL_PLANE,
                [([0.0], ["0", "1"]), ([1.0], ["0", "1"])],
            ),
            (
                InstanceSplit.OPTICAL_PATH,
                [([0.0, 1.0], ["0"]), ([0.0, 1.0], ["1"])],
            ),
            (
                InstanceSplit.FOCAL_PLANE | InstanceSplit.OPTICAL_PATH,
                [([0.0], ["0"]), ([1.0], ["0"]), ([0.0], ["1"]), ([1.0], ["1"])],
            ),
        ],
    )
    def test_split_planes_paths_buckets(
        self,
        split: InstanceSplit,
        expected: list[tuple[list[float], list[str]]],
    ) -> None:
        # Arrange — a complete grid: both optical paths have both focal planes.
        writer = SplitOnlyWriter(split)

        # Act
        buckets = writer._split_planes_paths({"0": [0.0, 1.0], "1": [0.0, 1.0]})

        # Assert
        assert buckets == expected

    def test_unequally_spaced_focal_planes_split_even_without_flag(self) -> None:
        # Arrange — unequally spaced focal planes cannot share one TILED_FULL
        # instance, so they are split per plane even with InstanceSplit.NONE.
        writer = SplitOnlyWriter(InstanceSplit.NONE)

        # Act
        buckets = writer._split_planes_paths({"0": [0.0, 0.5, 2.0]})

        # Assert
        assert buckets == [([0.0], ["0"]), ([0.5], ["0"]), ([2.0], ["0"])]

    def test_equally_spaced_focal_planes_stay_combined(self) -> None:
        # Arrange
        writer = SplitOnlyWriter(InstanceSplit.NONE)

        # Act
        buckets = writer._split_planes_paths({"0": [0.0, 1.0, 2.0]})

        # Assert
        assert buckets == [([0.0, 1.0, 2.0], ["0"])]

    def test_sparse_grid_splits_optical_paths_even_without_flag(self) -> None:
        # Arrange — optical path "1" is missing focal plane 1.0, so the grid is
        # sparse and the optical paths must be split into separate instances.
        writer = SplitOnlyWriter(InstanceSplit.NONE)

        # Act
        buckets = writer._split_planes_paths({"0": [0.0, 1.0], "1": [0.0]})

        # Assert — each bucket is a complete grid.
        assert buckets == [([0.0, 1.0], ["0"]), ([0.0], ["1"])]

    def test_split_covers_every_present_cell_exactly_once(self) -> None:
        # Arrange — a sparse grid.
        focal_planes_by_optical_path = {"a": [0.0, 1.0, 2.0], "b": [0.0]}
        writer = SplitOnlyWriter(InstanceSplit.NONE)

        # Act
        buckets = writer._split_planes_paths(focal_planes_by_optical_path)

        # Assert — every present (plane, path) cell is covered exactly once and
        # no absent cell is introduced.
        pairs = [
            (focal_plane, path)
            for planes, paths in buckets
            for focal_plane in planes
            for path in paths
        ]
        expected_pairs = [
            (focal_plane, path)
            for path, planes in focal_planes_by_optical_path.items()
            for focal_plane in planes
        ]
        assert sorted(pairs) == sorted(expected_pairs)
        assert len(pairs) == len(set(pairs))


@pytest.mark.integration
class TestPyramidFileWriterIntegration:
    """Integration tests for PyramidFileWriter using real test DICOM files."""

    @pytest.mark.parametrize("wsi_name", WsiTestDefinitions.wsi_names("full"))
    def test_generate_all_levels(
        self,
        wsi_name: str,
        wsi_factory: Callable[[str], WsiDicom],
        tmp_path: Path,
        uid_generator: UidGenerator,
    ) -> None:
        """Test generating a full pyramid preserves all existing levels."""
        # Arrange
        wsi = wsi_factory(wsi_name)
        pyramid = wsi.pyramids[0]
        expected_sizes = {level.size.to_tuple() for level in pyramid}

        # Act
        generator = PyramidFileWriter(
            pyramid=pyramid,
            pyramid_index=0,
            output_path=UPath(tmp_path),
            uid_generator=uid_generator,
            encoding_resolver=EncodingResolver(None, TranscodingMode.MATCH),
            max_threads=4,
            offset_table=OffsetTableType.BASIC,
        )
        generator.write()

        # Assert
        with WsiDicom.open(tmp_path) as saved_wsi:
            # The writer fills dyadic gaps, so assert existing levels are preserved.
            saved_sizes = {level.size.to_tuple() for level in saved_wsi.pyramids[0]}
            assert expected_sizes <= saved_sizes

    @pytest.mark.parametrize("wsi_name", WsiTestDefinitions.wsi_names("full"))
    def test_generate_from_base_level_only(
        self,
        wsi_name: str,
        wsi_factory: Callable[[str], WsiDicom],
        tmp_path: Path,
        uid_generator: UidGenerator,
    ) -> None:
        """Test generating a full pyramid from only the base level."""
        # Arrange
        wsi = wsi_factory(wsi_name)
        base_level = wsi.pyramids[0].get(0)
        pyramid_base_only = Pyramid([base_level], [])
        expected_lowest_single_tile = pyramid_base_only.lowest_single_tile_level

        # Act
        generator = PyramidFileWriter(
            pyramid=pyramid_base_only,
            pyramid_index=0,
            output_path=UPath(tmp_path),
            uid_generator=uid_generator,
            encoding_resolver=EncodingResolver(None, TranscodingMode.MATCH),
            max_threads=4,
            offset_table=OffsetTableType.BASIC,
        )
        generator.write()

        # Assert
        with WsiDicom.open(tmp_path) as saved_wsi:
            saved_pyramid = saved_wsi.pyramids[0]
            assert len(saved_pyramid) == expected_lowest_single_tile + 1
            assert saved_pyramid[-1].size.all_less_than_or_equal(
                saved_pyramid.tile_size
            )

    @pytest.mark.parametrize("wsi_name", WsiTestDefinitions.wsi_names("full"))
    @pytest.mark.parametrize(
        ["stored_levels", "written_level", "regenerate_pyramid"],
        [
            ([0], 1, False),
            ([0], 2, False),
            ([0], 2, True),
            ([0, 2], 1, False),
            ([0, 2], 3, False),
            ([0, 2], 2, True),
        ],
    )
    def test_write_only_a_level_derived_from_an_unwritten_level(
        self,
        stored_levels: list[int],
        written_level: int,
        regenerate_pyramid: bool,
        wsi_name: str,
        wsi_factory: Callable[[str], WsiDicom],
        tmp_path: Path,
        uid_generator: UidGenerator,
    ) -> None:
        """A level is the same when the level it is derived from is not written."""
        # Arrange - all levels written, to compare the single written level with
        wsi = wsi_factory(wsi_name)
        levels = wsi.pyramids[0]
        if not set(stored_levels) <= {level.level for level in levels}:
            pytest.skip("does not have the levels to store")
        pyramid = Pyramid([levels.get(level) for level in stored_levels], [])
        if pyramid.lowest_single_tile_level < written_level:
            pytest.skip("too small to have the level to write")
        all_path = tmp_path / "all"
        PyramidFileWriter(
            pyramid=pyramid,
            pyramid_index=0,
            output_path=UPath(all_path),
            uid_generator=uid_generator,
            encoding_resolver=EncodingResolver(None, TranscodingMode.MATCH),
            max_threads=4,
            offset_table=OffsetTableType.BASIC,
            regenerate_pyramid=regenerate_pyramid,
        ).write()
        selected_path = tmp_path / "selected"

        # Act - with missing levels added, the index of a level is its level
        created_files = PyramidFileWriter(
            pyramid=pyramid,
            pyramid_index=0,
            output_path=UPath(selected_path),
            uid_generator=uid_generator,
            encoding_resolver=EncodingResolver(None, TranscodingMode.MATCH),
            max_threads=4,
            offset_table=OffsetTableType.BASIC,
            include_levels=[written_level],
            regenerate_pyramid=regenerate_pyramid,
        ).write()

        # Assert
        assert len(created_files) == 1
        with (
            WsiDicom.open(all_path) as all_levels,
            WsiDicom.open(selected_path) as selected,
        ):
            expected = all_levels.pyramids[0].get(written_level)
            actual = selected.pyramids[0][0]
            assert actual.size == expected.size
            expected_data = expected.default_instance.image_data
            actual_data = actual.default_instance.image_data
            positions = [
                Point(x, y)
                for y in range(expected_data.tiled_size.height)
                for x in range(expected_data.tiled_size.width)
            ]
            z = expected_data.focal_planes[0]
            path = expected_data.optical_paths[0]
            assert list(actual_data.get_encoded_tiles(positions, z, path)) == list(
                expected_data.get_encoded_tiles(positions, z, path)
            )

    @pytest.mark.parametrize("wsi_name", WsiTestDefinitions.wsi_names("full"))
    def test_regenerate_from_sparse_pyramid(
        self,
        wsi_name: str,
        wsi_factory: Callable[[str], WsiDicom],
        tmp_path: Path,
        uid_generator: UidGenerator,
    ) -> None:
        """Regenerating a pyramid whose levels are not consecutive.

        A sparse pyramid (an SVS typically stores levels 0, 2, 4) leaves gaps, and
        regenerating derives every level from the base. Level 2 is then two
        downsample steps above its source, so the level 1 in between has to be
        built to bridge the cascade — without being written.
        """
        # Arrange - a pyramid holding levels 0 and 2, but not 1
        wsi = wsi_factory(wsi_name)
        levels = wsi.pyramids[0]
        if len(levels) < 3:
            pytest.skip("needs at least three levels to build a sparse pyramid")
        sparse = Pyramid([levels.get(0), levels.get(2)], [])

        # Act
        generator = PyramidFileWriter(
            pyramid=sparse,
            pyramid_index=0,
            output_path=UPath(tmp_path),
            uid_generator=uid_generator,
            encoding_resolver=EncodingResolver(None, TranscodingMode.MATCH),
            max_threads=4,
            offset_table=OffsetTableType.BASIC,
            add_missing_levels=False,
            regenerate_pyramid=True,
        )
        generator.write()

        # Assert - only levels 0 and 2 are written, and level 2 is readable
        with WsiDicom.open(tmp_path) as saved_wsi:
            saved_pyramid = saved_wsi.pyramids[0]
            assert [level.level for level in saved_pyramid] == [0, 2]
            size = saved_pyramid.get(2).size.to_tuple()
            region_size = (min(64, size[0]), min(64, size[1]))
            image = saved_wsi.read_region((0, 0), 2, region_size)
            assert image.size == region_size

    @pytest.mark.parametrize("wsi_name", WsiTestDefinitions.wsi_names("full"))
    def test_generate_output_is_readable(
        self,
        wsi_name: str,
        wsi_factory: Callable[[str], WsiDicom],
        tmp_path: Path,
        uid_generator: UidGenerator,
    ) -> None:
        """Test that generated files produce readable image data."""
        # Arrange
        wsi = wsi_factory(wsi_name)
        pyramid = wsi.pyramids[0]

        # Act
        generator = PyramidFileWriter(
            pyramid=pyramid,
            pyramid_index=0,
            output_path=UPath(tmp_path),
            uid_generator=uid_generator,
            encoding_resolver=EncodingResolver(None, TranscodingMode.MATCH),
            max_threads=4,
            offset_table=OffsetTableType.BASIC,
        )
        generator.write()

        # Assert
        with WsiDicom.open(tmp_path) as saved_wsi:
            for level in saved_wsi.pyramids[0]:
                size = level.size.to_tuple()
                region_size = (min(64, size[0]), min(64, size[1]))
                image = saved_wsi.read_region((0, 0), level.level, region_size)
                assert image.size == region_size

    @pytest.mark.parametrize("wsi_name", WsiTestDefinitions.wsi_names("full"))
    def test_generate_downsampled_level_quality(
        self,
        wsi_name: str,
        wsi_factory: Callable[[str], WsiDicom],
        tmp_path: Path,
        uid_generator: UidGenerator,
    ) -> None:
        """Test that a downsampled level is visually close to the original."""
        # Arrange
        wsi = wsi_factory(wsi_name)
        pyramid = wsi.pyramids[0]
        if len(pyramid) < 2:
            pytest.skip("Need at least 2 levels for quality comparison")

        target_level = pyramid[1]
        base_level = pyramid.get(0)
        pyramid_base_only = Pyramid([base_level], [])

        # Act
        generator = PyramidFileWriter(
            pyramid=pyramid_base_only,
            pyramid_index=0,
            output_path=UPath(tmp_path),
            uid_generator=uid_generator,
            encoding_resolver=EncodingResolver(None, TranscodingMode.MATCH),
            max_threads=4,
            offset_table=OffsetTableType.BASIC,
        )
        generator.write()

        # Assert
        with WsiDicom.open(tmp_path) as saved_wsi:
            target_size = target_level.size.to_tuple()
            # Match by size, not index: a non-dyadic source shifts level positions.
            created_level = next(
                level
                for level in saved_wsi.pyramids[0]
                if level.size.to_tuple() == target_size
            )
            created_size = created_level.size.to_tuple()
            assert created_size == target_size

            # Compare a bounded centre crop, not the whole (gigapixel) level —
            # reading an entire level stitches every tile into one in-memory
            # image (hundreds of MB to GBs). The centre is more likely than the
            # corner to contain tissue, keeping the comparison meaningful.
            width, height = created_size
            crop_width = min(1024, width)
            crop_height = min(1024, height)
            location = (width // 2 - crop_width // 2, height // 2 - crop_height // 2)
            crop_size = (crop_width, crop_height)

            created = saved_wsi.read_region(location, created_level.level, crop_size)
            original = wsi.read_region(location, target_level.level, crop_size)

            blur = ImageFilter.GaussianBlur(2)
            diff = ImageChops.difference(created.filter(blur), original.filter(blur))
            for band_rms in ImageStat.Stat(diff).rms:
                assert band_rms < 2

    @pytest.mark.parametrize("wsi_name", WsiTestDefinitions.wsi_names("full"))
    def test_level_keeps_own_transfer_syntax(
        self,
        wsi_name: str,
        wsi_factory: Callable[[str], WsiDicom],
        tmp_path: Path,
        uid_generator: UidGenerator,
    ) -> None:
        """Test a level read from the source keeps its own transfer syntax.

        Also when it differs from the base level's.
        """
        # Arrange - the second stored level re-encoded (RLE), the base as stored
        wsi = wsi_factory(wsi_name)
        if len(wsi.pyramids[0]) < 2:
            pytest.skip("needs at least two levels")
        base = wsi.pyramids[0].get(0).default_instance.image_data
        if base.transfer_syntax == RLELossless:
            pytest.skip("base level is already RLE")
        channels = Channels.RGB if base.samples_per_pixel == 3 else Channels.GRAYSCALE
        level_1_path = tmp_path / "level_1"
        bits = base.bits
        assert bits == 8 or bits == 16
        wsi.save(
            level_1_path,
            uid_generator,
            include_levels=[1],
            include_labels=False,
            include_overviews=False,
            include_thumbnails=False,
            transcoding=RleSettings(bits, channels),
        )
        others_path = tmp_path / "others"
        wsi.save(
            others_path,
            uid_generator,
            include_levels=[0],
            include_labels=False,
            include_overviews=False,
            include_thumbnails=False,
        )
        output_path = tmp_path / "output"
        with WsiDicom.open(
            list(level_1_path.iterdir()) + list(others_path.iterdir())
        ) as mixed:
            pyramid = mixed.pyramids[0]
            expected = {
                level.level: level.default_instance.image_data.transfer_syntax
                for level in pyramid
            }
            assert len(set(expected.values())) == 2

            # Act
            PyramidFileWriter(
                pyramid=pyramid,
                pyramid_index=0,
                output_path=UPath(output_path),
                uid_generator=uid_generator,
                encoding_resolver=EncodingResolver(None, TranscodingMode.MATCH),
                max_threads=4,
                offset_table=OffsetTableType.BASIC,
            ).write()

        # Assert
        with WsiDicom.open(output_path) as saved_wsi:
            for level in saved_wsi.pyramids[0]:
                if level.level not in expected:
                    continue
                transfer_syntax = level.default_instance.image_data.transfer_syntax
                assert transfer_syntax == expected[level.level]
                size = level.size.to_tuple()
                region_size = (min(64, size[0]), min(64, size[1]))
                image = saved_wsi.read_region((0, 0), level.level, region_size)
                assert image.size == region_size

    @pytest.mark.parametrize("wsi_name", WsiTestDefinitions.wsi_names("full"))
    def test_each_level_is_transcoded_only_if_its_encoding_differs(
        self,
        wsi_name: str,
        wsi_factory: Callable[[str], WsiDicom],
        tmp_path: Path,
        uid_generator: UidGenerator,
    ) -> None:
        """Test that the encoding of each level is resolved from that level.

        A JPEG Baseline base level is copied, and a second level stored as JPEG
        2000 is transcoded to JPEG Baseline, rather than both following the base
        level.
        """
        # Arrange - the second stored level re-encoded (lossless JPEG 2000), the
        # base as stored
        wsi = wsi_factory(wsi_name)
        if len(wsi.pyramids[0]) < 2:
            pytest.skip("needs at least two levels")
        base = wsi.pyramids[0].get(0).default_instance.image_data
        if base.transfer_syntax != JPEGBaseline8Bit:
            pytest.skip("base level is not JPEG Baseline")
        channels = Channels.RGB if base.samples_per_pixel == 3 else Channels.GRAYSCALE
        level_1_path = tmp_path / "level_1"
        wsi.save(
            level_1_path,
            uid_generator,
            include_levels=[1],
            include_labels=False,
            include_overviews=False,
            include_thumbnails=False,
            transcoding=Jpeg2kSettings(levels=0, bits=base.bits, channels=channels),
        )
        others_path = tmp_path / "others"
        wsi.save(
            others_path,
            uid_generator,
            include_levels=[0],
            include_labels=False,
            include_overviews=False,
            include_thumbnails=False,
        )
        output_path = tmp_path / "output"
        bits = base.bits
        assert bits == 8 or bits == 12
        transcoder = Encoder.create_for_settings(JpegSettings(bits=bits))
        with WsiDicom.open(
            list(level_1_path.iterdir()) + list(others_path.iterdir())
        ) as mixed:
            pyramid = mixed.pyramids[0]
            mixed_base = pyramid.get(0).default_instance.image_data
            original_base_tile = mixed_base.get_encoded_tile(
                Point(0, 0), mixed_base.focal_planes[0], mixed_base.optical_paths[0]
            )

            # Act
            PyramidFileWriter(
                pyramid=pyramid,
                pyramid_index=0,
                output_path=UPath(output_path),
                uid_generator=uid_generator,
                encoding_resolver=EncodingResolver(transcoder, TranscodingMode.MATCH),
                max_threads=4,
                offset_table=OffsetTableType.BASIC,
                add_missing_levels=False,
            ).write()

        # Assert
        with WsiDicom.open(output_path) as saved_wsi:
            saved_pyramid = saved_wsi.pyramids[0]
            assert [
                level.default_instance.image_data.transfer_syntax
                for level in saved_pyramid
            ] == [JPEGBaseline8Bit, JPEGBaseline8Bit]
            saved_base = saved_pyramid.get(0).default_instance.image_data
            assert (
                saved_base.get_encoded_tile(
                    Point(0, 0),
                    saved_base.focal_planes[0],
                    saved_base.optical_paths[0],
                )
                == original_base_tile
            )


@pytest.mark.integration
class TestPyramidFileWriterBottomUpIntegration:
    """Integration tests for PyramidFileWriter."""

    @pytest.mark.parametrize("wsi_name", WsiTestDefinitions.wsi_names("full"))
    def test_generate_all_levels_bottom_up(
        self,
        wsi_name: str,
        wsi_factory: Callable[[str], WsiDicom],
        tmp_path: Path,
        uid_generator: UidGenerator,
    ) -> None:
        """Test generating a full pyramid with bottom-up threading model."""
        # Arrange
        wsi = wsi_factory(wsi_name)
        pyramid = wsi.pyramids[0]
        expected_sizes = {level.size.to_tuple() for level in pyramid}

        # Act
        generator = PyramidFileWriter(
            pyramid=pyramid,
            pyramid_index=0,
            output_path=UPath(tmp_path),
            uid_generator=uid_generator,
            encoding_resolver=EncodingResolver(None, TranscodingMode.MATCH),
            max_threads=4,
            offset_table=OffsetTableType.BASIC,
        )
        generator.write()

        # Assert
        with WsiDicom.open(tmp_path) as saved_wsi:
            # The writer fills dyadic gaps, so assert existing levels are preserved.
            saved_sizes = {level.size.to_tuple() for level in saved_wsi.pyramids[0]}
            assert expected_sizes <= saved_sizes

    @pytest.mark.parametrize("wsi_name", WsiTestDefinitions.wsi_names("full"))
    def test_generate_from_base_level_only_bottom_up(
        self,
        wsi_name: str,
        wsi_factory: Callable[[str], WsiDicom],
        tmp_path: Path,
        uid_generator: UidGenerator,
    ) -> None:
        """Test generating from base only with bottom-up threading model."""
        # Arrange
        wsi = wsi_factory(wsi_name)
        base_level = wsi.pyramids[0].get(0)
        pyramid_base_only = Pyramid([base_level], [])
        expected_lowest_single_tile = pyramid_base_only.lowest_single_tile_level

        # Act
        generator = PyramidFileWriter(
            pyramid=pyramid_base_only,
            pyramid_index=0,
            output_path=UPath(tmp_path),
            uid_generator=uid_generator,
            encoding_resolver=EncodingResolver(None, TranscodingMode.MATCH),
            max_threads=4,
            offset_table=OffsetTableType.BASIC,
        )
        generator.write()

        # Assert
        with WsiDicom.open(tmp_path) as saved_wsi:
            saved_pyramid = saved_wsi.pyramids[0]
            assert len(saved_pyramid) == expected_lowest_single_tile + 1
            assert saved_pyramid[-1].size.all_less_than_or_equal(
                saved_pyramid.tile_size
            )


@pytest.mark.integration
class TestPyramidFileWriterBottomUpSequentialIntegration:
    """Integration tests for PyramidFileWriter with BOTTOM_UP + source_workers=1."""

    @pytest.mark.parametrize("wsi_name", WsiTestDefinitions.wsi_names("full"))
    def test_generate_all_levels_bottom_up_sequential(
        self,
        wsi_name: str,
        wsi_factory: Callable[[str], WsiDicom],
        tmp_path: Path,
        uid_generator: UidGenerator,
    ) -> None:
        """Test generating a full pyramid with sequential bottom-up model."""
        # Arrange
        wsi = wsi_factory(wsi_name)
        pyramid = wsi.pyramids[0]
        expected_sizes = {level.size.to_tuple() for level in pyramid}

        # Act
        generator = PyramidFileWriter(
            pyramid=pyramid,
            pyramid_index=0,
            output_path=UPath(tmp_path),
            uid_generator=uid_generator,
            encoding_resolver=EncodingResolver(None, TranscodingMode.MATCH),
            max_threads=4,
            offset_table=OffsetTableType.BASIC,
            source_workers=1,
        )
        generator.write()

        # Assert
        with WsiDicom.open(tmp_path) as saved_wsi:
            # The writer fills dyadic gaps, so assert existing levels are preserved.
            saved_sizes = {level.size.to_tuple() for level in saved_wsi.pyramids[0]}
            assert expected_sizes <= saved_sizes

    @pytest.mark.parametrize("wsi_name", WsiTestDefinitions.wsi_names("full"))
    def test_generate_from_base_level_only_bottom_up_sequential(
        self,
        wsi_name: str,
        wsi_factory: Callable[[str], WsiDicom],
        tmp_path: Path,
        uid_generator: UidGenerator,
    ) -> None:
        """Test generating from base only with sequential bottom-up model."""
        # Arrange
        wsi = wsi_factory(wsi_name)
        base_level = wsi.pyramids[0].get(0)
        pyramid_base_only = Pyramid([base_level], [])
        expected_lowest_single_tile = pyramid_base_only.lowest_single_tile_level

        # Act
        generator = PyramidFileWriter(
            pyramid=pyramid_base_only,
            pyramid_index=0,
            output_path=UPath(tmp_path),
            uid_generator=uid_generator,
            encoding_resolver=EncodingResolver(None, TranscodingMode.MATCH),
            max_threads=4,
            offset_table=OffsetTableType.BASIC,
            source_workers=1,
        )
        generator.write()

        # Assert
        with WsiDicom.open(tmp_path) as saved_wsi:
            saved_pyramid = saved_wsi.pyramids[0]
            assert len(saved_pyramid) == expected_lowest_single_tile + 1
            assert saved_pyramid[-1].size.all_less_than_or_equal(
                saved_pyramid.tile_size
            )


@pytest.mark.integration
class TestPyramidFileWriterFailFast:
    """The pull-based pipeline must fail fast when a stage raises mid-stream.

    It surfaces the cause and cleans up, rather than deadlocking.
    """

    @pytest.mark.parametrize("source_workers", [None, 1])
    @pytest.mark.parametrize("wsi_name", WsiTestDefinitions.wsi_names("full"))
    def test_encoding_failure_fails_fast(
        self,
        wsi_name: str,
        source_workers: int | None,
        uid_generator: UidGenerator,
        wsi_factory: Callable[[str], WsiDicom],
        tmp_path: Path,
        decoy: Decoy,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A transcoder that always fails to encode makes write() fail fast.

        write() must raise the injected error promptly (not hang) and remove its temp
        directory.
        """

        # Arrange — a transcoder that mimics the source encoder but fails to encode
        class InjectedEncodeError(Exception):
            pass

        wsi = wsi_factory(wsi_name)
        pyramid = wsi.pyramids[0]
        source_image_data = next(iter(pyramid.base_level.instances.values())).image_data

        failing_encoder = decoy.mock(cls=Encoder)
        decoy.when(failing_encoder.transfer_syntax).then_return(
            source_image_data.transfer_syntax
        )
        decoy.when(failing_encoder.bits).then_return(source_image_data.bits)
        decoy.when(failing_encoder.samples_per_pixel).then_return(
            source_image_data.samples_per_pixel
        )
        decoy.when(failing_encoder.photometric_interpretation).then_return(
            source_image_data.photometric_interpretation
        )
        decoy.when(failing_encoder.lossy_method).then_return(None)
        decoy.when(failing_encoder.encode(matchers.Anything())).then_raise(
            InjectedEncodeError("injected encode failure")
        )

        # Capture the pipeline temp dir(s) so we can assert they are cleaned up.
        created_temp_dirs: list = []
        real_mkdtemp = tempfile.mkdtemp

        def capturing_mkdtemp(*args: Any, **kwargs: Any) -> str:
            path = real_mkdtemp(*args, **kwargs)
            created_temp_dirs.append(path)
            return path

        monkeypatch.setattr(tempfile, "mkdtemp", capturing_mkdtemp)

        writer = PyramidFileWriter(
            pyramid=pyramid,
            pyramid_index=0,
            output_path=UPath(tmp_path),
            uid_generator=uid_generator,
            max_threads=4,
            encoding_resolver=EncodingResolver(failing_encoder, TranscodingMode.ALWAYS),
            offset_table=OffsetTableType.BASIC,
            source_workers=source_workers,
        )

        # Act — run write() on a daemon thread so a hang shows up as a join
        # timeout rather than wedging the whole test session.
        outcome: dict[str, Exception] = {}

        def run_write() -> None:
            try:
                writer.write()
            except Exception as error:
                outcome["error"] = error

        worker = threading.Thread(target=run_write, daemon=True)
        worker.start()
        worker.join(timeout=60.0)

        # Assert — returned (no deadlock), surfaced the injected cause, cleaned up
        assert not worker.is_alive(), "write() deadlocked instead of failing fast"
        assert isinstance(outcome.get("error"), InjectedEncodeError)
        assert created_temp_dirs, "pipeline did not create a temp dir"
        for path in created_temp_dirs:
            assert not os.path.exists(path), f"temp dir not cleaned up: {path}"

    @pytest.mark.parametrize("source_workers", [None, 1])
    @pytest.mark.parametrize("wsi_name", WsiTestDefinitions.wsi_names("full"))
    def test_source_read_failure_fails_fast(
        self,
        wsi_name: str,
        source_workers: int | None,
        uid_generator: UidGenerator,
        wsi_factory: Callable[[str], WsiDicom],
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A source whose tile read raises makes write() fail fast.

        write() must raise that error promptly (not hang) and remove its temp
        directory.
        """

        # Arrange — make every read on the base-level source raise
        class InjectedReadError(Exception):
            pass

        wsi = wsi_factory(wsi_name)
        pyramid = wsi.pyramids[0]

        def raising_read(*args: Any, **kwargs: Any) -> Never:
            raise InjectedReadError("injected source read failure")

        for instance in pyramid.base_level.instances.values():
            for read_method in (
                "get_decoded_tiles",
                "get_encoded_tiles",
                "get_encoded_and_decoded_tiles",
            ):
                monkeypatch.setattr(instance.image_data, read_method, raising_read)

        created_temp_dirs: list = []
        real_mkdtemp = tempfile.mkdtemp

        def capturing_mkdtemp(*args: Any, **kwargs: Any) -> str:
            path = real_mkdtemp(*args, **kwargs)
            created_temp_dirs.append(path)
            return path

        monkeypatch.setattr(tempfile, "mkdtemp", capturing_mkdtemp)

        writer = PyramidFileWriter(
            pyramid=pyramid,
            pyramid_index=0,
            output_path=UPath(tmp_path),
            uid_generator=uid_generator,
            encoding_resolver=EncodingResolver(None, TranscodingMode.MATCH),
            max_threads=4,
            offset_table=OffsetTableType.BASIC,
            source_workers=source_workers,
        )

        # Act
        outcome: dict[str, Exception] = {}

        def run_write() -> None:
            try:
                writer.write()
            except Exception as error:
                outcome["error"] = error

        worker = threading.Thread(target=run_write, daemon=True)
        worker.start()
        worker.join(timeout=60.0)

        # Assert
        assert not worker.is_alive(), "write() deadlocked instead of failing fast"
        assert isinstance(outcome.get("error"), InjectedReadError)
        assert created_temp_dirs, "pipeline did not create a temp dir"
        for path in created_temp_dirs:
            assert not os.path.exists(path), f"temp dir not cleaned up: {path}"
