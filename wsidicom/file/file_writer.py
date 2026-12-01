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

"""Writers for WSI DICOM pyramid and group files."""

import contextlib
import itertools
import logging
import os
import shutil
import tempfile
from abc import ABCMeta, abstractmethod
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from threading import Thread
from typing import BinaryIO

from pydicom.uid import UID
from upath import UPath

from wsidicom.codec import Encoder
from wsidicom.downsampler import Downsampler
from wsidicom.file.io import OffsetTableType, WsiDicomWriter
from wsidicom.file.io.constants import TAG_AND_LENGTH_SIZE
from wsidicom.file.wsi_file import (
    WsiAssociatedFile,
    WsiFile,
    WsiLevelFile,
    WsiThumbnailFile,
)
from wsidicom.geometry import Size
from wsidicom.group import Instances, Label, Level, Overview, Thumbnail
from wsidicom.instance import (
    ConcatenationPart,
    WsiDataset,
    WsiInstance,
)
from wsidicom.metadata import WsiMetadata
from wsidicom.metadata.schema.dicom.wsi import WsiMetadataDicomSchema
from wsidicom.metadata.uid_generator import UidGenerator
from wsidicom.options import (
    ConcatenationByBytes,
    ConcatenationByFrames,
    InstanceSplit,
)
from wsidicom.series import Pyramid
from wsidicom.stitcher import NumpyStitcher
from wsidicom.thread import CancellationToken, Cancelled, ReadExecutor
from wsidicom.writing.block_downsampler import BlockDownsampler
from wsidicom.writing.encoder_pool import EncoderPool
from wsidicom.writing.group_tile_sources import (
    CopyingGroupTileSource,
    GroupTileSource,
    RecodingGroupTileSource,
    TranscodingGroupTileSource,
)
from wsidicom.writing.instance_writers import (
    GeneratedPyramidLevelWriter,
    GroupInstanceWriter,
    PyramidLevelWriter,
    SourcePyramidLevelWriter,
)
from wsidicom.writing.output_encoding import (
    CopiedEncoding,
    EncodingResolver,
    RecodedEncoding,
    TranscodedEncoding,
)
from wsidicom.writing.pyramid_tile_accumulator import (
    PyramidTileAccumulator,
    WritingPyramidTileAccumulator,
)
from wsidicom.writing.source_level_readers import (
    FeedingSourceLevelReader,
    SourceLevelReader,
    SubmittingSourceLevelReader,
)
from wsidicom.writing.tile_cache import ByteBudgetTileCache, DictTileCache, TileCache
from wsidicom.writing.tile_readers import (
    EncodedTileReader,
    PassthroughEncodedTileSubmitter,
    RecodeEncodedTileSubmitter,
    TileReader,
    TranscodeTileReader,
)

logger = logging.getLogger(__name__)


class PartFactory:
    """Builds and opens the instance-file parts of one level.

    Each part gets a copy of the level dataset with its own per-part
    `NumberOfFrames`, `SOPInstanceUID`, and `InstanceNumber`; concatenated parts
    also get the concatenation attributes. Owns the shared `ConcatenationUID` and
    notional source SOP Instance UID, minted on the first concatenated part, so a
    caller decides only *when* to split, not how a part is built.
    """

    def __init__(
        self,
        base_dataset: WsiDataset,
        uid_generator: UidGenerator,
        output_path: UPath,
        transfer_syntax: UID,
        offset_table: OffsetTableType,
        instance_counter: Iterator[int],
        part_total: int | None,
    ) -> None:
        """Set up the part factory for one level.

        Parameters
        ----------
        base_dataset: WsiDataset
            The level's dataset that every part is derived from.
        uid_generator: UidGenerator
            Generates each part's SOP Instance UID and the shared
            ConcatenationUID / source UID.
        output_path: UPath
            Directory the part files are written to.
        transfer_syntax: UID
            Transfer syntax of the written instances.
        offset_table: OffsetTableType
            Offset table type to use for the pixel data.
        instance_counter: Iterator[int]
            Supplies each part's InstanceNumber.
        part_total: int | None
            Total number of parts (`InConcatenationTotalNumber`), or None when
            it is not known in advance (byte-size splitting).
        """
        self._base_dataset = base_dataset
        self._uid_generator = uid_generator
        self._output_path = output_path
        self._transfer_syntax = transfer_syntax
        self._offset_table = offset_table
        self._instance_counter = instance_counter
        self._part_total = part_total
        self._part_number = 0

    @cached_property
    def _concatenation_uid(self) -> UID:
        """The ConcatenationUID shared by all parts, minted on first use."""
        return self._uid_generator.concatenation_uid(self._base_dataset.as_dataset())

    @cached_property
    def _source_uid(self) -> UID:
        """Return the notional source SOP Instance UID shared by all parts.

        The UID is minted on first use.
        """
        return self._uid_generator.concatenation_source_uid(
            self._base_dataset.as_dataset()
        )

    def open(
        self, frame_offset: int, frame_count: int, *, concatenated: bool
    ) -> tuple[WsiDicomWriter, WsiDataset]:
        """Build and open one part of `frame_count` frames starting at `frame_offset`.

        When `concatenated`, stamps the concatenation attributes and shares the
        level's ConcatenationUID / source UID (`InConcatenationTotalNumber` is
        omitted when the level's `part_total` is None, e.g. streaming byte splits).

        Every part is given its own dataset, which holds the elements of
        `base_dataset` rather than copies of them: the shared dataset stays
        pristine for the remaining parts without the cost of copying what its
        attributes hold.
        """
        dataset = self._base_dataset
        if concatenated:
            self._part_number += 1
            concatenation = ConcatenationPart(
                uid=self._concatenation_uid,
                source_instance_uid=self._source_uid,
                number=self._part_number,
                frame_offset=frame_offset,
                total=self._part_total,
            )
        else:
            concatenation = None
        instance_uid = self._uid_generator.sop_uid(dataset.as_dataset())
        dataset = dataset.as_instance(
            instance_uid=instance_uid,
            instance_number=next(self._instance_counter),
            frame_count=frame_count,
            concatenation=concatenation,
        )
        writer = WsiDicomWriter.open_instance(
            self._output_path.joinpath(str(dataset.instance_uid) + ".dcm"),
            self._transfer_syntax,
            self._offset_table,
            dataset,
        )
        return writer, dataset


class PartSplitter(metaclass=ABCMeta):
    """Decides where a level's raster-ordered tiles are split into parts.

    The parts are concatenation parts. When it can, the splitter also decides how
    many frames the next part will hold.
    """

    @abstractmethod
    def should_start_new_part(self, next_tile: bytes) -> bool:
        """Whether `next_tile` begins a new part (the current one is full).

        Only called when the current part already holds at least one tile.
        """

    @abstractmethod
    def account(self, tile: bytes) -> None:
        """Account for `tile` now in the current part.

        Updates the running measure `should_start_new_part` reads.
        """

    @abstractmethod
    def reset(self) -> None:
        """Reset accounting for a new part."""

    @abstractmethod
    def next_part_frame_count(self, remaining_frames: int) -> int | None:
        """Return the next part's frame count if fixed in advance, else None.

        A fixed count lets the part be streamed straight to its file; with None the
        part must be buffered until full.
        """


class NoSplitter(PartSplitter):
    """Never splits: the level is written as a single, non-concatenated instance."""

    def should_start_new_part(self, next_tile: bytes) -> bool:
        return False

    def account(self, tile: bytes) -> None:
        pass

    def reset(self) -> None:
        pass

    def next_part_frame_count(self, remaining_frames: int) -> int | None:
        return remaining_frames


class FrameCountSplitter(PartSplitter):
    """Splits off a new part every `max_frames` frames."""

    def __init__(self, max_frames: int) -> None:
        """Split by frame count.

        Parameters
        ----------
        max_frames: int
            Maximum number of frames per part.
        """
        self._max_frames = max_frames
        self._frames = 0

    def should_start_new_part(self, next_tile: bytes) -> bool:
        return self._frames >= self._max_frames

    def account(self, tile: bytes) -> None:
        self._frames += 1

    def reset(self) -> None:
        self._frames = 0

    def next_part_frame_count(self, remaining_frames: int) -> int | None:
        return min(self._max_frames, remaining_frames)


class ByteSizeSplitter(PartSplitter):
    """Splits off a new part when the next tile would push it past `max_bytes`.

    The measure is the current part's encapsulated pixel data, each frame counted
    with its 8-byte item header.
    """

    def __init__(self, max_bytes: int) -> None:
        """Split by encapsulated pixel-data size.

        Parameters
        ----------
        max_bytes: int
            Maximum size in bytes of a part's encapsulated pixel data (each frame
            counted with its item header).
        """
        self._max_bytes = max_bytes
        self._bytes = 0

    def should_start_new_part(self, next_tile: bytes) -> bool:
        return self._bytes + len(next_tile) + TAG_AND_LENGTH_SIZE > self._max_bytes

    def account(self, tile: bytes) -> None:
        self._bytes += len(tile) + TAG_AND_LENGTH_SIZE

    def reset(self) -> None:
        self._bytes = 0

    def next_part_frame_count(self, remaining_frames: int) -> int | None:
        return None


@dataclass(frozen=True)
class WrittenPart:
    """A finalized instance file and the dataset as written to it."""

    filepath: UPath
    dataset: WsiDataset


@dataclass(frozen=True)
class SharedInstanceProperties:
    """Properties that the source instances written to one instance must share.

    They are set once for a DICOM instance, also when it is split into
    concatenated files, so sources that differ in them are written to separate
    instances.
    """

    photometric_interpretation: str
    """Photometric interpretation of the image data."""
    bits: int
    """Bits stored of the image data."""
    transfer_syntax: UID
    """Transfer syntax of the image data."""
    ext_depth_of_field: bool
    """If the instance has extended depth of field."""
    ext_depth_of_field_planes: int | None
    """Number of focal planes combined for the extended depth of field."""
    ext_depth_of_field_plane_distance: float | None
    """Distance between the focal planes combined for the extended depth of
    field."""
    focus_method: str
    """Focus method of the instance."""

    @classmethod
    def from_instance(cls, instance: WsiInstance) -> "SharedInstanceProperties":
        """Return the shared instance properties of an instance.

        Parameters
        ----------
        instance: WsiInstance
            Instance to get the properties of.

        Returns
        -------
        SharedInstanceProperties
            The shared instance properties of the instance.
        """
        return cls(
            photometric_interpretation=instance.image_data.photometric_interpretation,
            bits=instance.image_data.bits,
            transfer_syntax=instance.image_data.transfer_syntax,
            ext_depth_of_field=instance.ext_depth_of_field,
            ext_depth_of_field_planes=instance.ext_depth_of_field_planes,
            ext_depth_of_field_plane_distance=(
                instance.ext_depth_of_field_plane_distance
            ),
            focus_method=instance.focus_method,
        )


@dataclass(frozen=True)
class EncodedLevelWriter:
    """A writer for a pyramid level, and how the tiles it writes are encoded."""

    level_writer: PyramidLevelWriter
    """Writer of the level."""
    transfer_syntax: UID
    """Transfer syntax of the tiles of the level."""
    transcoder: Encoder | None
    """Encoder the tiles of the level are encoded with when written.

    None if the tiles keep the encoding of the source.
    """


@dataclass(frozen=True)
class LevelChain:
    """A source level reader and the writers of the levels produced from it."""

    source_reader: SourceLevelReader
    """Reader of the source level, written or not."""
    level_writers: Sequence[EncodedLevelWriter]
    """Writers of the written levels, lowest level first."""


class PartSink(metaclass=ABCMeta):
    """Writes the frames of one concatenation part to its instance file."""

    @abstractmethod
    def write(self, tiles: Iterable[bytes]) -> None:
        """Add a batch of raster-order tiles to the part."""

    @abstractmethod
    def finalize(self, concatenated: bool) -> WrittenPart:
        """Complete the part's instance and return its file path and dataset."""

    @abstractmethod
    def close(self) -> None:
        """Best-effort cleanup on error."""


class DirectPartSink(PartSink):
    """Streams a part's tiles straight to an already-open instance file.

    Used when the frame count is fixed in advance (frame-count splitting).
    """

    def __init__(
        self, writer: WsiDicomWriter, dataset: WsiDataset, transcoder: Encoder | None
    ) -> None:
        """Stream tiles to an already-open instance.

        Parameters
        ----------
        writer: WsiDicomWriter
            The already-opened instance file to stream the part's tiles to.
        dataset: WsiDataset
            The part's dataset, used to finalize the instance.
        transcoder: Encoder | None
            Encoder to transcode tiles with, or None to write them through.
        """
        self._writer = writer
        self._dataset = dataset
        self._transcoder = transcoder

    def write(self, tiles: Iterable[bytes]) -> None:
        self._writer.write_tiles(tiles)

    def finalize(self, concatenated: bool) -> WrittenPart:
        filepath = self._writer.filepath
        written = self._writer.finalize(self._dataset, self._transcoder)
        return WrittenPart(filepath, written)

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self._writer.close()


class BufferedPartSink(PartSink):
    """Buffers a part's raster-order tiles to one sequential scratch file.

    On finalize, opens the instance with the now-known frame count and writes the
    tiles into it — used when the count is discovered only as tiles arrive
    (byte-size splitting).
    """

    def __init__(
        self,
        temp_dir: UPath,
        part_factory: PartFactory,
        frame_offset: int,
        transcoder: Encoder | None,
    ) -> None:
        """Buffer tiles until the part's frame count is known.

        Parameters
        ----------
        temp_dir: UPath
            Directory for the part's scratch file.
        part_factory: PartFactory
            Opens the instance once the buffered frame count is known.
        frame_offset: int
            Index of the part's first frame within the level.
        transcoder: Encoder | None
            Encoder to transcode tiles with, or None to write them through.
        """
        self._temp_dir = temp_dir
        self._part_factory = part_factory
        self._frame_offset = frame_offset
        self._transcoder = transcoder
        self._file: BinaryIO | None = None
        self._path: Path | None = None
        self._lengths: list[int] = []

    def write(self, tiles: Iterable[bytes]) -> None:
        if self._file is None:
            fd, path = tempfile.mkstemp(
                prefix="concat_", suffix=".bin", dir=str(self._temp_dir)
            )
            self._path = Path(path)
            self._file = os.fdopen(fd, "w+b")
        for tile in tiles:
            self._file.write(tile)
            self._lengths.append(len(tile))

    def finalize(self, concatenated: bool) -> WrittenPart:
        writer, dataset = self._part_factory.open(
            self._frame_offset, len(self._lengths), concatenated=concatenated
        )
        filepath = writer.filepath
        try:
            writer.write_tiles(self._read())
            written = writer.finalize(dataset, self._transcoder)
        except BaseException:
            writer.close()
            raise
        finally:
            self.close()
        return WrittenPart(filepath, written)

    def _read(self) -> Iterator[bytes]:
        """Yield the buffered tiles back in write order from the scratch file."""
        if self._file is not None:
            self._file.seek(0)
            for length in self._lengths:
                yield self._file.read(length)

    def close(self) -> None:
        self._lengths = []
        if self._file is not None:
            with contextlib.suppress(Exception):
                self._file.close()
            self._file = None
        if self._path is not None:
            with contextlib.suppress(Exception):
                self._path.unlink()
            self._path = None


class InstanceFileWriter:
    """Writes a level to files provided by `part_factory`.

    The level is split into parts where `splitter` says.
    """

    def __init__(
        self,
        part_factory: PartFactory,
        splitter: PartSplitter,
        total_frames: int,
        transcoder: Encoder | None,
        temp_dir: UPath,
    ) -> None:
        """Write a level's instance file(s).

        Parameters
        ----------
        part_factory: PartFactory
            Builds and opens each part's instance file.
        splitter: PartSplitter
            Decides where the level's tiles are split into parts.
        total_frames: int
            Total number of frames in the level, used to recognize a part that
            covers the whole level (which is written non-concatenated).
        transcoder: Encoder | None
            Encoder to transcode tiles with, or None to write them through.
        temp_dir: UPath
            Scratch directory for buffered (byte-split) parts.
        """
        self._part_factory = part_factory
        self._splitter = splitter
        self._total_frames = total_frames
        self._transcoder = transcoder
        self._temp_dir = temp_dir
        self._frame_offset = 0
        self._part_frames = 0
        self._did_split = False
        self._written_parts: list[WrittenPart] = []
        self._sink: PartSink | None = None

    @property
    def written_parts(self) -> list[WrittenPart]:
        """The instance file(s) finalized so far, in part order."""
        return list(self._written_parts)

    def write_tiles(self, tiles: Iterable[bytes]) -> int:
        """Batch same-part tiles to the current sink.

        Splits where the splitter says (a batch that crosses a part boundary is
        split).
        """
        count = 0
        batch: list[bytes] = []
        for tile in tiles:
            if self._part_frames > 0 and self._splitter.should_start_new_part(tile):
                self._write_batch(batch)
                batch = []
                self._finalize_part(concatenated=True)
                self._splitter.reset()
            batch.append(tile)
            self._splitter.account(tile)
            self._part_frames += 1
            count += 1
        self._write_batch(batch)
        return count

    def finalize(self) -> None:
        """Finalize the last part (a plain instance if it is the only one)."""
        self._finalize_part(concatenated=self._did_split)

    def close(self) -> None:
        """Best-effort cleanup of the current unfinalized part on error."""
        if self._sink is not None:
            self._sink.close()
            self._sink = None

    def _write_batch(self, batch: list[bytes]) -> None:
        """Write a run of same-part tiles, opening the part's sink on first use."""
        if not batch:
            return
        if self._sink is None:
            self._sink = self._open_sink()
        self._sink.write(batch)

    def _open_sink(self) -> PartSink:
        """Open the next part's sink.

        A streaming `DirectPartSink` when the splitter fixes the frame count in
        advance, else a buffering `BufferedPartSink`.
        """
        remaining = self._total_frames - self._frame_offset
        expected = self._splitter.next_part_frame_count(remaining)
        if expected is not None:
            # Count fixed in advance: stream straight to the final file. A first
            # part that takes the whole level is the only part, so it is written
            # as a plain, non-concatenated instance.
            concatenated = not (self._frame_offset == 0 and expected == remaining)
            writer, dataset = self._part_factory.open(
                self._frame_offset, expected, concatenated=concatenated
            )
            return DirectPartSink(writer, dataset, self._transcoder)
        # Count unknown: buffer to a temp file, splice on finalize.
        return BufferedPartSink(
            temp_dir=self._temp_dir,
            part_factory=self._part_factory,
            frame_offset=self._frame_offset,
            transcoder=self._transcoder,
        )

    def _finalize_part(self, concatenated: bool) -> None:
        """Finalize the current part, if one is open.

        Advances the frame offset and per-part accounting for the next one.
        """
        if self._sink is None:
            return
        self._written_parts.append(self._sink.finalize(concatenated))
        self._frame_offset += self._part_frames
        self._part_frames = 0
        self._did_split = True
        self._sink = None


class BaseFileWriter(metaclass=ABCMeta):
    """Shared state and helpers for PyramidFileWriter and GroupFileWriter."""

    def __init__(
        self,
        output_path: UPath,
        uid_generator: UidGenerator,
        encoding_resolver: EncodingResolver,
        offset_table: OffsetTableType | None,
        instance_number_start: int,
        metadata: WsiMetadata | None = None,
        replace_metadata: bool = True,
        instance_split: InstanceSplit = InstanceSplit.NONE,
    ) -> None:
        """Initialize shared writer state.

        Parameters
        ----------
        output_path: Union[str, Path, UPath]
            Directory to write output files to.
        uid_generator: UidGenerator
            UID generator for new instances.
        encoding_resolver: EncodingResolver
            Resolves how the tiles of each source are encoded when written.
        offset_table: Optional[OffsetTableType]
            Offset table type to use. If None, determined automatically.
        instance_number_start: int
            Starting instance number for output files.
        metadata: WsiMetadata | None = None
            Optional metadata to use for the written files. See
            `replace_metadata` for how it is applied. When None, the source
            datasets are used as is.
        replace_metadata: bool = True
            Only used when `metadata` is set. If True (default), the output
            datasets are rebuilt from `metadata` combined with the technical
            attributes of the source image data, so that attributes not modeled
            by the metadata schema (including private tags and other unhandled
            attributes) are dropped. If False, `metadata` is instead overlaid on
            top of the source datasets, preserving any attributes it does not
            set.
        instance_split: InstanceSplit = InstanceSplit.NONE
            Controls how optical paths and focal planes are split across output
            instances. See `InstanceSplit`.
        """
        self._output_path = output_path
        self._uid_generator = uid_generator
        self._encoding_resolver = encoding_resolver
        self._offset_table = offset_table
        self._instance_number = instance_number_start
        self._metadata = metadata
        self._replace_metadata = replace_metadata
        self._instance_split = instance_split

    @abstractmethod
    def write(self) -> Mapping[UPath, WsiFile]:
        """Write DICOM files and return the created files, by path."""
        raise NotImplementedError()

    def _build_dataset(
        self,
        instances: Instances,
        focal_planes: Sequence[float],
        optical_paths: Sequence[str],
        scale: int = 1,
        pyramid_index: int | None = None,
    ) -> WsiDataset:
        """Return the dataset of an output instance.

        The output instance holds the focal planes and optical paths given, in a
        tiled full arrangement, and is built from the dataset of the instance
        holding the first of them.

        When no metadata is set, that dataset is used as it is.

        When metadata is set and `replace_metadata` is True, the dataset is
        rebuilt from that metadata combined with the technical attributes of the
        source image data. The rebuilt dataset only contains attributes emitted
        by the metadata schema and the technical attributes set from the image
        data; any other attributes present in the source dataset (e.g. private
        tags or unhandled attributes) are not carried over.

        When metadata is set and `replace_metadata` is False, the metadata is
        instead overlaid on top of a copy of the source dataset, preserving any
        attributes the metadata does not set.

        Parameters
        ----------
        instances: Instances
            Instances holding the focal planes and optical paths.
        focal_planes: Sequence[float]
            Focal planes of the output instance.
        optical_paths: Sequence[str]
            Optical paths of the output instance, in the order of the frames.
        scale: int = 1
            Scale of the output instance relative to the instances.
        pyramid_index: int | None = None
            Pyramid index of the image data, required for volume images.

        Returns
        -------
        WsiDataset
            Dataset of the output instance.
        """
        source_instance = instances.instance_at(optical_paths[0], focal_planes[0])
        dataset = source_instance.dataset
        if self._metadata is not None:
            image_type = instances.image_type
            image_data = source_instance.image_data
            # ICC Profile (0028,2000) is Type 1C in the Optical Path Module,
            # required when Photometric Interpretation is not MONOCHROME2 (DICOM
            # PS3.3 C.8.12.5). Insert a default profile where it is required but
            # missing; a profile already present in the metadata is kept.
            require_icc_profile = image_data.photometric_interpretation != "MONOCHROME2"
            dumped = WsiMetadataDicomSchema().dump(
                self._metadata, image_type, require_icc_profile
            )
            if self._replace_metadata:
                dataset = WsiDataset.create_instance_dataset(
                    dumped, image_type, image_data, pyramid_index
                )
            else:
                # Overlay the supplied metadata on a copy of the source dataset.
                # The copy holds the elements of the source rather than copies of
                # them, and the overlaid values are checked as they are set.
                dataset = dataset.overlay(dumped)
        return dataset.as_tiled_full(
            focal_planes,
            instances.get_optical_path_datasets(optical_paths),
            instances.tiled_size,
            scale,
        )

    def _resolve_offset_table(self, transfer_syntax: UID) -> OffsetTableType:
        """Resolve offset table type from settings or transfer syntax."""
        if self._offset_table is not None:
            return self._offset_table
        if transfer_syntax.is_encapsulated:
            return OffsetTableType.BASIC
        return OffsetTableType.NONE

    def _partition_by_shared_instance_properties(
        self, instances: Instances
    ) -> list[dict[str, list[float]]]:
        """Partition the focal planes of each optical path by shared properties.

        The focal planes and optical paths of instances with the same shared
        instance properties, such as the transfer syntax, are put in the same
        partition, so that each partition can be split into instances to write.

        Parameters
        ----------
        instances: Instances
            Instances holding the focal planes and optical paths.

        Returns
        -------
        list[dict[str, list[float]]]
            For each partition, the focal planes of each of its optical paths, in
            ascending order.
        """
        partitions: dict[SharedInstanceProperties, dict[str, list[float]]] = {}
        for (
            optical_path,
            focal_planes,
        ) in instances.focal_planes_by_optical_path.items():
            for focal_plane in focal_planes:
                properties = SharedInstanceProperties.from_instance(
                    instances.instance_at(optical_path, focal_plane)
                )
                partitions.setdefault(properties, {}).setdefault(
                    optical_path, []
                ).append(focal_plane)
        return list(partitions.values())

    def _split_planes_paths(
        self,
        focal_planes_by_optical_path: dict[str, list[float]],
    ) -> list[tuple[list[float], list[str]]]:
        """Split planes and paths into one (planes, paths) bucket per instance.

        The split is determined by the configured `InstanceSplit`, but each
        bucket is always a complete and encodable TILED_FULL grid: optical paths
        are split when they do not all share the same focal planes (a sparse
        grid), and focal planes are split when they are not equally spaced.

        Parameters
        ----------
        focal_planes_by_optical_path: dict[str, list[float]]
            The focal planes present for each optical path of the source group.

        Returns
        -------
        list[tuple[list[float], list[str]]]
            One (focal planes, optical paths) pair per instance to write.
        """
        optical_paths = list(focal_planes_by_optical_path)
        # A sparse grid (optical paths with differing focal planes) cannot share
        # one TILED_FULL instance, so split optical paths even if not requested.
        grid_is_sparse = any(
            focal_planes_by_optical_path[optical_path]
            != focal_planes_by_optical_path[optical_paths[0]]
            for optical_path in optical_paths
        )
        split_optical_paths = (
            bool(self._instance_split & InstanceSplit.OPTICAL_PATH) or grid_is_sparse
        )
        if split_optical_paths:
            path_groups = [
                ([optical_path], focal_planes_by_optical_path[optical_path])
                for optical_path in optical_paths
            ]
        else:
            path_groups = [
                (optical_paths, focal_planes_by_optical_path[optical_paths[0]])
            ]

        # Unequally spaced focal planes cannot share one TILED_FULL instance, so
        # split them per focal plane even if not requested.
        buckets: list[tuple[list[float], list[str]]] = []
        for paths, focal_planes in path_groups:
            if self._instance_split & InstanceSplit.FOCAL_PLANE or (
                not WsiDataset.focal_planes_equally_spaced(focal_planes)
            ):
                buckets.extend(([focal_plane], paths) for focal_plane in focal_planes)
            else:
                buckets.append((focal_planes, paths))
        return buckets


class PyramidFileWriter(BaseFileWriter):
    """Writes pyramid levels to DICOM files, generating missing levels on demand.

    Source levels are read from the input pyramid; missing dyadic levels are
    produced by cascading downsamples from the level below. Each level is
    written to its own DICOM file via a `WsiDicomWriter` sink.

    Level classification:
    - Isolated passthrough: not chained to another level, no transcoding.
      Sequential write, no TileSequencer.
    - Isolated transcoding: not chained to another level, but encoding needed.
      Submit to shared pool, with TileSequencer.
    - Pyramid chain: linked to the level above and/or below. TileSequencer on
      all levels, leaf driven via shared pool.
    """

    def __init__(
        self,
        pyramid: Pyramid,
        pyramid_index: int,
        output_path: UPath,
        uid_generator: UidGenerator,
        encoding_resolver: EncodingResolver,
        max_threads: int = 16,
        offset_table: OffsetTableType | None = None,
        include_levels: Sequence[int] | None = None,
        add_missing_levels: bool = True,
        regenerate_pyramid: bool = False,
        instance_number_start: int = 1,
        queue_maxsize: int = 100,
        memory_budget_bytes: int | None = None,
        source_workers: int | None = None,
        chunk_size: int | None = None,
        metadata: WsiMetadata | None = None,
        replace_metadata: bool = True,
        instance_split: InstanceSplit = InstanceSplit.NONE,
        concatenation: ConcatenationByFrames | ConcatenationByBytes | None = None,
    ) -> None:
        """Create a pull-based pyramid writer.

        Parameters
        ----------
        pyramid: Pyramid
            Source pyramid to generate from.
        pyramid_index: int
            Index of the pyramid among the pyramids of the WSI, reported for
            the written files.
        output_path: Union[str, Path, UPath]
            Directory to write output files to.
        uid_generator: UidGenerator
            UID generator for new instances.
        encoding_resolver: EncodingResolver
            Resolves how the tiles of each source are encoded when written.
        max_threads: int
            Maximum threads in the shared pool across all levels.
        offset_table: Optional[OffsetTableType]
            Offset table type to use. If None, determined automatically.
        include_levels: Optional[Sequence[int]]
            Optional indices of levels to include.
        add_missing_levels: bool
            If True, generate missing dyadic levels up to the single tile
            level. If False, only write levels present in the source pyramid.
        regenerate_pyramid: bool
            If True, only the base level is read from the source; every other
            written level is re-derived by downsampling from the base instead
            of being read from the source's stored pyramid. Orthogonal to
            `add_missing_levels`, which independently controls whether the
            output extends up to the single tile level.
        instance_number_start: int
            Starting instance number for output files.
        queue_maxsize: int
            Maximum size of the TileSequencer priority queue per level.
        memory_budget_bytes: Optional[int]
            Byte budget for the memory tier of the tile cache. When set,
            uses ByteBudgetTileCache instead of DictTileCache.
        source_workers: Optional[int]
            Number of worker threads for source tile reading. Defaults to
            None (= use max_threads). Set to 1 for thread-unsafe sources
            (e.g. iSyntax/Philips SDK) — this runs source reads inline on
            the calling thread while encoding and downsampling still run
            in parallel.
        chunk_size: Optional[int]
            Per-batch tile width hint for source tile reading. When None,
            each source's `ImageData.suggested_minimum_chunk_size` is used.
            Hard floor of 2.
        metadata: WsiMetadata | None = None
            Optional metadata to apply to the output datasets. See
            `BaseFileWriter`.
        replace_metadata: bool = True
            Whether to replace or overlay the source datasets with `metadata`.
            See `BaseFileWriter`.
        instance_split: InstanceSplit = InstanceSplit.NONE
            How optical paths and focal planes are split across output instances.
            See `BaseFileWriter`.
        concatenation: ConcatenationByFrames | ConcatenationByBytes | None = None
            If set, split each pyramid level into concatenated instances by frame
            count (`ConcatenationByFrames`) or byte size (`ConcatenationByBytes`).
            None (default) writes one instance per level.
        """
        super().__init__(
            output_path=output_path,
            uid_generator=uid_generator,
            encoding_resolver=encoding_resolver,
            offset_table=offset_table,
            instance_number_start=instance_number_start,
            metadata=metadata,
            replace_metadata=replace_metadata,
            instance_split=instance_split,
        )
        self._pyramid = pyramid
        self._pyramid_index = pyramid_index
        self._concatenation = concatenation
        self._max_threads = max_threads
        self._include_levels = include_levels
        self._add_missing_levels = add_missing_levels
        self._regenerate_pyramid = regenerate_pyramid
        self._queue_maxsize = queue_maxsize
        self._memory_budget_bytes = memory_budget_bytes
        self._source_workers = source_workers
        self._chunk_size = chunk_size

    def write(self) -> dict[UPath, WsiLevelFile]:
        """Write the pyramid files.

        Returns
        -------
        dict[UPath, WsiLevelFile]
            The created DICOM files, by path, described as written.
        """
        base_instance = next(iter(self._pyramid.base_level.instances.values()))
        source_image_data = base_instance.image_data
        block_downsampler = BlockDownsampler(
            downsampler=Downsampler.create_for_pyramid(),
            stitcher=NumpyStitcher(),
            tile_size=self._pyramid.base_level.tile_size,
            blank_tile=source_image_data.blank_tile,
        )
        temp_dir = UPath(tempfile.mkdtemp(prefix="wsidicom_pull_"))

        token = CancellationToken()
        encoder_pool = EncoderPool(
            num_workers=self._max_threads,
            token=token,
        )
        try:
            encoded_level_writers: list[EncodedLevelWriter] = []
            level_writers: list[PyramidLevelWriter] = []
            file_writers: list[InstanceFileWriter] = []
            try:
                level_chains = self._build_level_chains(
                    self._pyramid.pyramid_indices,
                    block_downsampler,
                    encoder_pool,
                    temp_dir,
                    token,
                )
                encoded_level_writers = [
                    encoded_level_writer
                    for level_chain in level_chains
                    for encoded_level_writer in level_chain.level_writers
                ]
                level_writers = [
                    encoded_level_writer.level_writer
                    for encoded_level_writer in encoded_level_writers
                ]
                instance_counter = itertools.count(self._instance_number)
                for encoded_level_writer in encoded_level_writers:
                    file_writer = self._open_writer(
                        encoded_level_writer.level_writer,
                        instance_counter,
                        encoded_level_writer.transfer_syntax,
                        self._resolve_offset_table(
                            encoded_level_writer.transfer_syntax
                        ),
                        encoded_level_writer.transcoder,
                        temp_dir,
                    )
                    file_writers.append(file_writer)
                    encoded_level_writer.level_writer.start(file_writer)
                encoder_pool.start()

                source_readers = [
                    level_chain.source_reader for level_chain in level_chains
                ]
                source_pool_workers = self._source_workers or self._max_threads
                if not all(
                    image_data.thread_safe
                    for source_reader in source_readers
                    for image_data in source_reader.source_image_data
                ):
                    source_pool_workers = 1
                with ThreadPoolExecutor(
                    max_workers=source_pool_workers,
                    thread_name_prefix="SourceReader",
                ) as source_pool:
                    pool = ReadExecutor(source_pool_workers, source_pool)
                    if source_pool_workers == 1:
                        for source_reader in source_readers:
                            source_reader.run(pool, self._max_threads * 2)
                    else:
                        self._run_source_level_readers_in_threads(
                            source_readers, pool, token
                        )

                self._finalize_writers(
                    level_writers,
                    file_writers,
                    encoder_pool,
                    token,
                )
            except BaseException as error:
                # Cancel the shared token so every stage's blocking queue waits
                # unblock, then re-raise the root cause (the first failure
                # recorded by a worker, if any) rather than a downstream symptom.
                token.cancel(error)
                self._cleanup_writers(level_writers, file_writers, encoder_pool)
                raise token.exception or error from None

            return {
                part.filepath: WsiLevelFile.from_dataset(
                    part.dataset,
                    encoded_level_writer.transfer_syntax,
                    encoded_level_writer.level_writer.focal_planes,
                    encoded_level_writer.level_writer.optical_paths,
                    self._pyramid_index,
                    encoded_level_writer.level_writer.level_index,
                )
                for encoded_level_writer, file_writer in zip(
                    encoded_level_writers, file_writers, strict=True
                )
                for part in file_writer.written_parts
            }

        finally:
            self._cleanup_temp(temp_dir)

    def _build_level_chains(
        self,
        present_levels: Sequence[int],
        block_downsampler: BlockDownsampler,
        encoder_pool: EncoderPool,
        temp_dir: UPath,
        token: CancellationToken,
    ) -> list[LevelChain]:
        """Build the chains that produce the included levels.

        The focal planes, optical paths and encoding of a level are those of the
        source level it is read or downsampled from, so may differ between levels.

        Parameters
        ----------
        present_levels: Sequence[int]
            Levels stored in the source, ascending.
        block_downsampler: BlockDownsampler
            Downsampler of the generated levels.
        encoder_pool: EncoderPool
            Shared pool for encode work.
        temp_dir: UPath
            Directory for cached tiles.
        token: CancellationToken
            Shared cancellation token.

        Returns
        -------
        list[LevelChain]
            Chains of all buckets.
        """
        # Determine which levels to build
        highest_in_file = present_levels[-1]
        if self._add_missing_levels:
            lowest_single_tile = self._pyramid.lowest_single_tile_level
            highest_level = max(highest_in_file, lowest_single_tile)
            candidate_levels = list(range(highest_level + 1))
        else:
            highest_level = highest_in_file
            candidate_levels = list(present_levels)
        selected_levels = self._select_included_levels(
            candidate_levels, self._include_levels
        )
        included_levels = [
            level_index
            for level_index in range(highest_level + 1)
            if level_index in selected_levels
        ]

        # Which levels can be read from the source. Normally every natively
        # present level; when regenerating, only the base, so all other written
        # levels are re-derived by downsampling from it.
        base_level_index = present_levels[0]
        if self._regenerate_pyramid:
            source_levels = {base_level_index}
        else:
            source_levels = set(present_levels)
        read_levels = self._levels_to_read(included_levels, source_levels)

        # Each generated level is downsampled from the level directly below it, so
        # the cascade needs an accumulator for every level between a written level
        # and the level it is derived from. A pyramid whose levels are not
        # consecutive leaves gaps, and regenerating widens them further by always
        # deriving from the base. The levels in the gaps are built to bridge the
        # cascade but are not written.
        cascade_levels: set[int] = set()
        for level_index in included_levels:
            if level_index in read_levels:
                continue
            source_level = self._source_level_of(
                level_index, base_level_index, read_levels, self._regenerate_pyramid
            )
            cascade_levels.update(range(source_level + 1, level_index + 1))
        build_levels = sorted(set(included_levels) | read_levels | cascade_levels)

        # A cascade segment is a read level together with the generated levels
        # derived from it, up to the next read level. Every level in a segment
        # downsamples from the same source level, so its focal planes / optical
        # paths come from that source level rather than the base — this is what
        # lets levels differ (e.g. fewer focal planes higher up). Each (segment,
        # instance-split bucket) is an independent cascade chain, producing one
        # instance per written level in the segment.
        tile_cache = self._create_tile_cache(temp_dir)
        level_chains: list[LevelChain] = []
        read_levels_sorted = sorted(read_levels)
        for segment_position, read_level in enumerate(read_levels_sorted):
            next_read_level = (
                read_levels_sorted[segment_position + 1]
                if segment_position + 1 < len(read_levels_sorted)
                else highest_level + 1
            )
            segment_levels = [
                level_index
                for level_index in build_levels
                if read_level <= level_index < next_read_level
            ]
            source_group = self._pyramid.get(read_level)
            for partition in self._partition_by_shared_instance_properties(
                source_group
            ):
                for planes, paths in self._split_planes_paths(partition):
                    level_chains.append(
                        self._build_bucket_chain(
                            segment_levels=segment_levels,
                            read_level=read_level,
                            source_group=source_group,
                            planes=planes,
                            paths=paths,
                            included_levels=included_levels,
                            read_levels=read_levels,
                            block_downsampler=block_downsampler,
                            encoder_pool=encoder_pool,
                            tile_cache=tile_cache,
                            token=token,
                        )
                    )

        return level_chains

    def _build_bucket_chain(
        self,
        *,
        segment_levels: Sequence[int],
        read_level: int,
        source_group: Level,
        planes: Sequence[float],
        paths: Sequence[str],
        included_levels: Sequence[int],
        read_levels: set[int],
        block_downsampler: BlockDownsampler,
        encoder_pool: EncoderPool,
        tile_cache: TileCache,
        token: CancellationToken,
    ) -> LevelChain:
        """Build the cascade chain for one instance-split bucket of one segment.

        The reader of the source level feeds a chain of accumulators, one for
        each level above it. Only the included levels get a writer.

        Parameters
        ----------
        segment_levels: Sequence[int]
            The read level and the levels derived from it, ascending.
        read_level: int
            The source level of the segment.
        source_group: Level
            The level of `read_level` in the source.
        planes: Sequence[float]
            Focal planes of this bucket.
        paths: Sequence[str]
            Optical paths of this bucket.
        included_levels: Sequence[int]
            Levels to write.
        read_levels: set[int]
            All levels read from the source.
        block_downsampler: BlockDownsampler
            Downsampler of the generated levels.
        encoder_pool: EncoderPool
            Shared pool for encode work.
        tile_cache: TileCache
            Shared tile cache of the written levels.
        token: CancellationToken
            Shared cancellation token.

        Returns
        -------
        LevelChain
            Chain of this bucket.
        """
        source_instance = source_group.instance_at(paths[0], planes[0])
        encoding = self._encoding_resolver.resolve(
            source_instance.image_data, source_instance.image_type
        )
        next_accumulator: PyramidTileAccumulator | None = None
        bucket_writers: dict[int, EncodedLevelWriter] = {}
        # Accumulators for the levels that are written, and for the levels that
        # only bridge a gap in the cascade to reach them.
        writing_accumulators: dict[int, WritingPyramidTileAccumulator] = {}
        intermediate_accumulators: dict[int, PyramidTileAccumulator] = {}
        # Written generated levels, as (level_index, dataset, tiled_size). The
        # writers are built after the loop, once every accumulator below them
        # exists.
        generated: list[tuple[int, WsiDataset, Size]] = []
        source_reader: SourceLevelReader | None = None
        for level_index in reversed(segment_levels):
            in_source = level_index == read_level
            is_written = level_index in included_levels
            scale = 1 if in_source else int(2 ** (level_index - read_level))

            if in_source and not is_written:
                # Read only to downsample from, so it needs neither a dataset nor
                # an instance. A level is only read for this if a written level is
                # derived from it, so there is an accumulator to feed.
                assert next_accumulator is not None
                source_reader = FeedingSourceLevelReader(
                    level_index,
                    source_group,
                    source_group.tiled_size,
                    next_accumulator,
                    self._chunk_size,
                    planes,
                    paths,
                    token,
                )
                continue

            if not is_written:
                # Bridges a gap in the cascade; no instance is written for it, so
                # it needs neither a dataset nor an output queue. It is wired up
                # below.
                intermediate = PyramidTileAccumulator(
                    level_index=level_index,
                    input_tiled_size=source_group.tiled_size.ceil_div(
                        max(scale // 2, 1)
                    ),
                    encoder_pool_queue=encoder_pool.queue,
                    next_accumulator=next_accumulator,
                    is_chain_start=level_index - 1 in read_levels,
                    queue_maxsize=self._queue_maxsize,
                    block_downsampler=block_downsampler,
                    encoder=encoding.generated_tiles_encoder,
                    token=token,
                )
                intermediate_accumulators[level_index] = intermediate
                next_accumulator = intermediate
                continue

            tiled_size = source_group.tiled_size.ceil_div(scale)
            dataset = self._build_dataset(
                source_group, planes, paths, scale, level_index
            )
            # The tiles of a generated level are always newly encoded, as they are
            # downsampled, while those of the source level only if transcoded.
            level_encoder = (
                encoding.transcoder if in_source else encoding.generated_tiles_encoder
            )
            if level_encoder is not None:
                dataset = dataset.update_for_transcoding(level_encoder, scale)

            if in_source:
                # Source level: create tile reader, referencing next accumulator
                # for cascading if present
                tile_reader: TileReader
                match encoding:
                    case TranscodedEncoding(transcoder=transcoder):
                        tile_reader = TranscodeTileReader(
                            level_index,
                            encoder_pool.queue,
                            transcoder,
                            next_accumulator,
                            token,
                        )
                    case RecodedEncoding(recoder=recoder):
                        tile_reader = EncodedTileReader(
                            level_index,
                            RecodeEncodedTileSubmitter(
                                encoder_pool.queue, recoder, token
                            ),
                            next_accumulator,
                            token,
                        )
                    case CopiedEncoding():
                        tile_reader = EncodedTileReader(
                            level_index,
                            PassthroughEncodedTileSubmitter(token),
                            next_accumulator,
                            token,
                        )
                    case _:
                        raise TypeError(f"Unknown output encoding {encoding}.")
                source_level_writer = SourcePyramidLevelWriter(
                    level_index=level_index,
                    dataset=dataset,
                    tile_cache=tile_cache,
                    tiled_size=tiled_size,
                    queue_maxsize=self._queue_maxsize,
                    focal_planes=planes,
                    optical_paths=paths,
                    token=token,
                )
                source_reader = SubmittingSourceLevelReader(
                    level_index,
                    source_group,
                    tiled_size,
                    tile_reader,
                    source_level_writer.tile_queue,
                    self._chunk_size,
                    planes,
                    paths,
                    token,
                )
                bucket_writers[level_index] = EncodedLevelWriter(
                    source_level_writer,
                    encoding.transfer_syntax,
                    encoding.transcoder,
                )
                next_accumulator = None
            else:
                # Generated level: create the accumulator, chaining it to the
                # previously-created one (the level above in the pyramid). The
                # input tiled size is that of the level below (scale / 2). The
                # writer is built after the loop, once the accumulators for any
                # intermediate levels below it exist.
                accumulator = WritingPyramidTileAccumulator(
                    level_index=level_index,
                    input_tiled_size=source_group.tiled_size.ceil_div(
                        max(scale // 2, 1)
                    ),
                    encoder_pool_queue=encoder_pool.queue,
                    next_accumulator=next_accumulator,
                    is_chain_start=level_index - 1 in read_levels,
                    queue_maxsize=self._queue_maxsize,
                    block_downsampler=block_downsampler,
                    encoder=encoding.generated_tiles_encoder,
                    token=token,
                )
                writing_accumulators[level_index] = accumulator
                generated.append((level_index, dataset, tiled_size))
                next_accumulator = accumulator

        for generated_level, generated_dataset, generated_tiled_size in generated:
            generated_level_writer = GeneratedPyramidLevelWriter(
                level_index=generated_level,
                dataset=generated_dataset,
                tile_cache=tile_cache,
                focal_planes=planes,
                optical_paths=paths,
                tiled_size=generated_tiled_size,
                accumulator=writing_accumulators[generated_level],
                token=token,
                intermediate_accumulators=[
                    intermediate_accumulators[level]
                    for level in self._intermediate_levels_of(
                        generated_level, intermediate_accumulators
                    )
                ],
            )
            bucket_writers[generated_level] = EncodedLevelWriter(
                generated_level_writer,
                encoding.generated_tiles_encoder.transfer_syntax,
                encoding.generated_tiles_encoder,
            )

        assert source_reader is not None
        return LevelChain(
            source_reader,
            [bucket_writers[level_index] for level_index in sorted(bucket_writers)],
        )

    @staticmethod
    def _levels_to_read(
        included_levels: Sequence[int], source_levels: set[int]
    ) -> set[int]:
        """Return the levels to read from the source.

        The written source levels, and for each written level with none of these
        below it, the closest source level below it.

        Parameters
        ----------
        included_levels: Sequence[int]
            Levels to write.
        source_levels: set[int]
            Levels that can be read from the source.

        Returns
        -------
        set[int]
            Levels to read.
        """
        written_source_levels = source_levels & set(included_levels)
        unwritten_source_levels: set[int] = set()
        for level_index in included_levels:
            if any(written <= level_index for written in written_source_levels):
                continue
            levels_below = [level for level in source_levels if level < level_index]
            if levels_below:
                unwritten_source_levels.add(max(levels_below))
        return written_source_levels | unwritten_source_levels

    @staticmethod
    def _source_level_of(
        level_index: int,
        base_level_index: int,
        read_levels: set[int],
        regenerate_pyramid: bool,
    ) -> int:
        """Return the level a generated level is downsampled from.

        The base when regenerating, otherwise the closest read level below it.

        Parameters
        ----------
        level_index: int
            The generated level.
        base_level_index: int
            The lowest level present in the source.
        read_levels: set[int]
            Levels read from the source.
        regenerate_pyramid: bool
            If every level is re-derived from the base.

        Returns
        -------
        int
            Level to downsample `level_index` from.
        """
        if regenerate_pyramid:
            return base_level_index
        levels_below = [level for level in read_levels if level < level_index]
        if not levels_below:
            raise ValueError(
                f"Level {level_index} is generated by downsampling, but no level "
                "below it is read from the source to downsample from. Levels read: "
                f"{sorted(read_levels)}."
            )
        return max(levels_below)

    @staticmethod
    def _intermediate_levels_of(
        level_index: int,
        intermediate_accumulators: dict[int, PyramidTileAccumulator],
    ) -> list[int]:
        """Return the unwritten cascade levels directly below `level_index`.

        These bridge a gap between this level and the level it is derived from.
        They have no writer of their own, so the writer for `level_index` owns
        them. Returned lowest level first, which is the order they must be shut
        down in: the chain start injects the shutdown sentinel, and every
        accumulator above it waits for that sentinel to reach it.

        Parameters
        ----------
        level_index: int
            The written level to find the intermediate levels below.
        intermediate_accumulators: dict[int, PyramidTileAccumulator]
            Accumulators for the unwritten levels, by level.

        Returns
        -------
        list[int]
            Levels directly below `level_index` that are not written, lowest
            first.
        """
        intermediates: list[int] = []
        candidate = level_index - 1
        while candidate in intermediate_accumulators:
            intermediates.append(candidate)
            candidate -= 1
        intermediates.reverse()
        return intermediates

    def _create_tile_cache(self, temp_dir: UPath) -> TileCache:
        """Create a shared tile cache for all levels."""
        if self._memory_budget_bytes is not None:
            return ByteBudgetTileCache(
                temp_dir / "tile_cache",
                memory_budget_bytes=self._memory_budget_bytes,
            )
        return DictTileCache()

    def _open_writer(
        self,
        level_writer: PyramidLevelWriter,
        instance_counter: Iterator[int],
        transfer_syntax: UID,
        offset_table: OffsetTableType,
        transcoder: Encoder | None,
        temp_dir: UPath,
    ) -> InstanceFileWriter:
        """Open the instance file(s) for a level.

        With no concatenation (or when a frame/byte budget already fits the whole
        level) the level is written as one plain, non-concatenated instance.
        `ConcatenationByFrames` splits deterministically into parts of at most N
        frames each (opened up front). `ConcatenationByBytes` accumulates frames
        in raster order and splits off each part when it reaches the byte budget.
        In the split cases `NumberOfFrames` is per part and `TotalPixelMatrix*` is
        the whole-level value; parts share a `ConcatenationUID` and a notional
        source SOP Instance UID. Whether the first part is marked concatenated is
        decided when it is opened (streamed) or finalized (buffered), so a level
        that never splits yields a plain instance regardless of the concatenation
        mode.
        """
        base_dataset = level_writer.dataset
        total_frames = base_dataset.frame_count
        concatenation = self._concatenation

        if isinstance(concatenation, ConcatenationByFrames):
            splitter: PartSplitter = FrameCountSplitter(concatenation.count)
            # Part count is deterministic for a frame budget, so emit it.
            part_total: int | None = (
                total_frames + concatenation.count - 1
            ) // concatenation.count
        elif isinstance(concatenation, ConcatenationByBytes):
            splitter = ByteSizeSplitter(concatenation.size)
            # Unknown while streaming; InConcatenationTotalNumber is omitted.
            part_total = None
        else:
            # No concatenation: one part, never split, not marked concatenated.
            splitter = NoSplitter()
            part_total = None

        part_factory = PartFactory(
            base_dataset,
            self._uid_generator,
            self._output_path,
            transfer_syntax,
            offset_table,
            instance_counter,
            part_total,
        )

        return InstanceFileWriter(
            part_factory=part_factory,
            splitter=splitter,
            total_frames=total_frames,
            transcoder=transcoder,
            temp_dir=temp_dir,
        )

    @staticmethod
    def _finalize_writers(
        level_writers: list[PyramidLevelWriter],
        file_writers: list[InstanceFileWriter],
        encoder_pool: EncoderPool,
        token: CancellationToken,
    ) -> None:
        """Shut down pipeline in correct order and finalize all levels."""
        for level_writer in level_writers:
            if isinstance(level_writer, GeneratedPyramidLevelWriter):
                level_writer.shutdown()

        encoder_pool.shutdown(wait=True)

        # Surface a failure that cancelled the token during shutdown before the
        # per-level finalize reports a (misleading) tile-count mismatch.
        token.raise_if_cancelled()

        for level_writer, concatenation_writer in zip(
            level_writers, file_writers, strict=True
        ):
            level_writer.finalize_writers()
            concatenation_writer.finalize()

    @staticmethod
    def _cleanup_writers(
        level_writers: list[PyramidLevelWriter],
        file_writers: list[InstanceFileWriter],
        encoder_pool: EncoderPool,
    ) -> None:
        """Clean up all resources on error."""
        with contextlib.suppress(Exception):
            encoder_pool.shutdown(wait=False)
        for level_writer in level_writers:
            level_writer.cleanup()
        for concatenation_writer in file_writers:
            concatenation_writer.close()

    def _run_source_level_readers_in_threads(
        self,
        source_readers: Sequence[SourceLevelReader],
        pool: ReadExecutor,
        token: CancellationToken,
    ) -> None:
        """Run each source level reader in its own thread.

        The first failure cancels the token, and is re-raised when all threads have
        joined.

        Parameters
        ----------
        source_readers: Sequence[SourceLevelReader]
            Readers to run.
        pool: ReadExecutor
            Pool the batches are read on.
        token: CancellationToken
            Shared cancellation token.
        """

        def make_wrapper(source_reader: SourceLevelReader) -> Callable[[], None]:
            def wrapper() -> None:
                try:
                    source_reader.run(pool, self._max_threads * 2)
                except Cancelled:
                    # Token already cancelled by another worker; exit quietly.
                    pass
                except Exception as error:
                    logger.error(
                        f"Producer thread Producer-L{source_reader.level_index} "
                        f"failed: {error}"
                    )
                    token.cancel(error)

            return wrapper

        threads = [
            Thread(
                target=make_wrapper(source_reader),
                name=f"Producer-L{source_reader.level_index}",
            )
            for source_reader in source_readers
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        token.raise_if_cancelled()

    @staticmethod
    def _cleanup_temp(temp_dir: UPath) -> None:
        """Remove temporary directory."""
        if temp_dir.exists():
            with contextlib.suppress(OSError):
                shutil.rmtree(str(temp_dir), ignore_errors=True)

    @staticmethod
    def _select_included_levels(
        candidate_levels: Sequence[int],
        include_indices: Sequence[int] | None = None,
    ) -> set[int]:
        """Return the set of pyramid levels to include from candidate_levels.

        Parameters
        ----------
        candidate_levels: Sequence[int]
            Pyramid levels eligible for inclusion. When missing levels may be
            generated, this is the extended level list (``range(0,
            highest_level + 1)``) so that ``include_indices`` selects from
            generated levels too; otherwise it is the natively present levels.
        include_indices: Optional[Sequence[int]] = None
            Optional list of indices (into ``candidate_levels``) to include,
            e.g. ``[0, 1]`` includes the two lowest. Negative indices can be
            used, e.g. ``[-1, -2]`` includes the two highest. Out-of-range
            indices are silently ignored. ``None`` selects all candidates; an
            empty sequence selects none.

        Returns
        -------
        set[int]
            Set of pyramid levels to include.
        """
        if include_indices is None:
            return set(candidate_levels)
        candidate_count = len(candidate_levels)
        valid_indices = [
            index
            for index in include_indices
            if -candidate_count <= index < candidate_count
        ]
        return {candidate_levels[index] for index in valid_indices}


class GroupFileWriter(BaseFileWriter):
    """Writes Label, Overview, and Thumbnail groups to DICOM files.

    Handles transcoder resolution, dataset preparation, and sequential
    tile writing for non-pyramid image groups.
    """

    def __init__(
        self,
        group: Label | Overview | Thumbnail,
        output_path: UPath,
        uid_generator: UidGenerator,
        encoding_resolver: EncodingResolver,
        offset_table: OffsetTableType | None = None,
        instance_number_start: int = 1,
        metadata: WsiMetadata | None = None,
        replace_metadata: bool = True,
        instance_split: InstanceSplit = InstanceSplit.NONE,
        pyramid_index: int | None = None,
    ) -> None:
        """Create a GroupFileWriter.

        Parameters
        ----------
        group: Label | Overview | Thumbnail
            Group to write.
        output_path: Union[str, Path, UPath]
            Folder path to save files to.
        uid_generator: UidGenerator
            UID generator to use.
        encoding_resolver: EncodingResolver
            Resolves how the tiles of each source are encoded when written.
        offset_table: Optional[OffsetTableType]
            Offset table type to use. If None, determined automatically.
        instance_number_start: int
            Starting instance number for output files.
        metadata: WsiMetadata | None = None
            Optional metadata to apply to the output datasets. See
            `BaseFileWriter`.
        replace_metadata: bool = True
            Whether to replace or overlay the source datasets with `metadata`.
            See `BaseFileWriter`.
        instance_split: InstanceSplit = InstanceSplit.NONE
            How optical paths and focal planes are split across output instances.
            See `BaseFileWriter`.
        pyramid_index: int | None = None
            Index of the pyramid a thumbnail belongs to, among the pyramids of
            the WSI, reported for the written files. Required for thumbnails.
        """
        if isinstance(group, Thumbnail) and pyramid_index is None:
            raise ValueError("Pyramid index is required for thumbnails.")
        super().__init__(
            output_path=output_path,
            uid_generator=uid_generator,
            encoding_resolver=encoding_resolver,
            offset_table=offset_table,
            instance_number_start=instance_number_start,
            metadata=metadata,
            replace_metadata=replace_metadata,
            instance_split=instance_split,
        )
        self._group = group
        self._pyramid_index = pyramid_index

    def write(self) -> dict[UPath, WsiThumbnailFile | WsiAssociatedFile]:
        """Write group to DICOM files.

        Returns
        -------
        dict[UPath, WsiThumbnailFile | WsiAssociatedFile]
            The created DICOM files, by path, described as written.
        """
        created_files: dict[UPath, WsiThumbnailFile | WsiAssociatedFile] = {}
        for sub_group in self._group_instances_to_file(self._group):
            source_image_data = sub_group[0].image_data
            sub_instances = Instances(sub_group)

            encoding = self._encoding_resolver.resolve(
                source_image_data, sub_group[0].image_type
            )
            tile_source: GroupTileSource
            match encoding:
                case TranscodedEncoding(transcoder=transcoder):
                    tile_source = TranscodingGroupTileSource(transcoder)
                case RecodedEncoding(recoder=recoder):
                    tile_source = RecodingGroupTileSource(recoder)
                case CopiedEncoding():
                    tile_source = CopyingGroupTileSource()
                case _:
                    raise TypeError(f"Unknown output encoding {encoding}.")
            offset_table = self._resolve_offset_table(encoding.transfer_syntax)

            for planes, paths in self._split_planes_paths(
                sub_instances.focal_planes_by_optical_path
            ):
                dataset = self._build_dataset(sub_instances, planes, paths)
                if encoding.transcoder is not None:
                    dataset = dataset.update_for_transcoding(encoding.transcoder, 1)
                # The identity is set before the writer is made, so that the
                # writer is given the dataset that is written.
                dataset = dataset.as_instance(
                    instance_uid=self._uid_generator.sop_uid(dataset.as_dataset()),
                    instance_number=self._instance_number,
                )

                instance_writer = GroupInstanceWriter(
                    dataset=dataset,
                    instances=sub_instances,
                    tile_source=tile_source,
                    focal_planes=planes,
                    optical_paths=paths,
                )
                filepath = self._output_path.joinpath(
                    str(dataset.instance_uid) + ".dcm"
                )
                with WsiDicomWriter.open_instance(
                    filepath,
                    encoding.transfer_syntax,
                    offset_table,
                    dataset,
                ) as file_writer:
                    instance_writer.write(file_writer)
                    written = file_writer.finalize(dataset, encoding.transcoder)
                self._instance_number += 1
                created_files[filepath] = self._describe(
                    written, encoding.transfer_syntax, planes, paths
                )
        return created_files

    def _describe(
        self,
        dataset: WsiDataset,
        transfer_syntax: UID,
        focal_planes: Sequence[float],
        optical_paths: Sequence[str],
    ) -> WsiThumbnailFile | WsiAssociatedFile:
        """Describe a written file of the group from its dataset as written."""
        if isinstance(self._group, Thumbnail):
            assert self._pyramid_index is not None
            return WsiThumbnailFile.from_dataset(
                dataset,
                transfer_syntax,
                focal_planes,
                optical_paths,
                self._pyramid_index,
            )
        return WsiAssociatedFile.from_dataset(
            dataset, transfer_syntax, focal_planes, optical_paths
        )

    @staticmethod
    def _group_instances_to_file(
        group: Label | Overview | Thumbnail,
    ) -> list[list[WsiInstance]]:
        """Group instances by properties they must share to be written to one instance.

        Parameters
        ----------
        group: Label | Overview | Thumbnail
            Group to partition.

        Returns
        -------
        List[List[WsiInstance]]
            Instances grouped by common properties.
        """
        groups: dict[SharedInstanceProperties, list[WsiInstance]] = defaultdict(list)
        for instance in group.instances.values():
            groups[SharedInstanceProperties.from_instance(instance)].append(instance)
        return list(groups.values())
