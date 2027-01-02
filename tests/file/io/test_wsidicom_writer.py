#    Copyright 2021, 2023 SECTRA AB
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

import math
import os
from collections.abc import Sequence
from pathlib import Path
from typing import BinaryIO

import numpy as np
import pytest
from pydicom import Sequence as DicomSequence
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.tag import ItemTag, SequenceDelimiterTag
from pydicom.uid import (
    UID,
    ExplicitVRBigEndian,
    ExplicitVRLittleEndian,
    ImplicitVRLittleEndian,
    JPEGBaseline8Bit,
    VLWholeSlideMicroscopyImageStorage,
    generate_uid,
)
from upath import UPath

from wsidicom.codec import Encoder
from wsidicom.errors import WsiDicomBotOverflow
from wsidicom.file.io import (
    OffsetTableType,
    WsiDicomReader,
    WsiDicomReadIO,
    WsiDicomWriter,
)
from wsidicom.file.io.deferred_dataset_reader import FileDeferredDatasetReader
from wsidicom.file.io.frame_index import BotWriter
from wsidicom.file.io.frame_index.frame_index import FrameIndex
from wsidicom.file.io.frame_index.parser import FrameIndexParser
from wsidicom.file.io.wsidicom_io import (
    WsiDicomIO,
    WsiDicomWriteIO,
)
from wsidicom.file.io.wsidicom_writer import EncapsulatedPixelDataWriter
from wsidicom.geometry import Point, Size, SizeMm
from wsidicom.instance import ImageData
from wsidicom.instance.dataset import WsiDataset
from wsidicom.metadata import ImageCoordinateSystem, LossyCompression

SLIDE_FOLDER = Path(os.environ.get("WSIDICOM_TESTDIR", "tests/testdata/slides"))


class WsiDicomTestReadIO(WsiDicomReadIO):
    """Read stream over a written stream holding pixel data alone.

    The written stream has no preamble or file meta information, so there is
    nothing at its start to read the transfer syntax from and it is given instead.
    """

    def __init__(self, stream: BinaryIO, filepath: UPath, transfer_syntax: UID) -> None:
        self._given_transfer_syntax = transfer_syntax
        super().__init__(stream, filepath)

    def _read_stream_start(
        self, stream: BinaryIO, filepath: UPath
    ) -> tuple[FileMetaDataset, int]:
        """Make up the file meta information, there being none to read."""
        file_meta_info = FileMetaDataset()
        file_meta_info.TransferSyntaxUID = self._given_transfer_syntax
        return file_meta_info, 0


class WsiDicomTestReader(WsiDicomReader):
    """Test version of WsiDicomFile that overrides __init__."""

    def __init__(
        self,
        stream: WsiDicomReadIO,
        transfer_syntax: UID,
        frame_count: int,
        bits: int,
        tile_size: Size,
        samples_per_pixel: int,
    ) -> None:
        self._stream = stream
        self._frame_count = frame_count
        self._transfer_syntax_uid = transfer_syntax
        dataset = Dataset()
        dataset.BitsAllocated = (bits // 8) * 8
        dataset.BitsStored = bits
        dataset.Columns = tile_size.width
        dataset.Rows = tile_size.height
        dataset.SamplesPerPixel = samples_per_pixel
        dataset.NumberOfFrames = frame_count
        dataset.ImageType = ["ORIGINAL", "PRIMARY", "VOLUME", "NONE"]
        self._dataset = WsiDataset(dataset)
        # No sequence to pass, and the pixel data at the start of the stream.
        self._deferred_reader = FileDeferredDatasetReader(
            stream, dataset, [], [], per_frame_position=None, pixel_data_position=0
        )
        self._frame_index_parser: FrameIndexParser | None = None
        self._frame_index: FrameIndex | None = None

    @property
    def frame_count(self) -> int:
        return self._frame_count

    @classmethod
    def open(
        cls,
        filepath: Path,
        transfer_syntax: UID,
        frame_count: int,
        bits: int,
        tile_size: Size,
        samples_per_pixel: int,
    ) -> "WsiDicomTestReader":
        stream = WsiDicomTestReadIO(
            open(filepath, "rb"), UPath(filepath), transfer_syntax
        )
        return cls(
            stream, transfer_syntax, frame_count, bits, tile_size, samples_per_pixel
        )


class WsiDicomTestImageData(ImageData):
    def __init__(self, data: Sequence[bytes], tiled_size: Size) -> None:
        if len(data) != tiled_size.area:
            raise ValueError("Number of frames and tiled size area differ")
        TILE_SIZE = Size(10, 10)
        self._data = data
        self._tile_size = TILE_SIZE
        self._image_size = tiled_size * TILE_SIZE

    @property
    def transfer_syntax(self) -> UID:
        return JPEGBaseline8Bit

    @property
    def image_size(self) -> Size:
        return self._image_size

    @property
    def tile_size(self) -> Size:
        return self._tile_size

    @property
    def pixel_spacing(self) -> SizeMm:
        return SizeMm(1.0, 1.0)

    @property
    def imaged_size(self) -> SizeMm:
        return self.pixel_spacing * self._image_size

    @property
    def samples_per_pixel(self) -> int:
        return 3

    @property
    def bits(self) -> int:
        return 8

    @property
    def photometric_interpretation(self) -> str:
        return "RGB"

    @property
    def image_coordinate_system(self) -> ImageCoordinateSystem | None:
        return None

    @property
    def lossy_compression(self) -> list[LossyCompression] | None:
        return None

    @property
    def transcoder(self) -> Encoder | None:
        return None

    @property
    def thread_safe(self) -> bool:
        return True

    def get_decoded_tile(
        self, tile_point: Point, z: float, path: str, cache: bool = True
    ) -> np.ndarray:
        raise NotImplementedError()

    def get_encoded_tile(self, tile: Point, z: float, path: str) -> bytes:
        return self._data[tile.x + tile.y * self.tiled_size.width]


@pytest.fixture
def dataset(image_data: ImageData, frame_count: int) -> Dataset:
    assert image_data.pixel_spacing is not None
    dataset = Dataset()
    dataset.SOPClassUID = VLWholeSlideMicroscopyImageStorage
    dataset.ImageType = ["ORIGINAL", "PRIMARY", "VOLUME", "NONE"]
    dataset.NumberOfFrames = frame_count
    dataset.SOPInstanceUID = generate_uid()
    dataset.StudyInstanceUID = generate_uid()
    dataset.SeriesInstanceUID = generate_uid()
    dataset.FrameOfReferenceUID = generate_uid()
    dataset.DimensionOrganizationType = "TILED_FULL"
    dataset.Rows = image_data.tile_size.width
    dataset.Columns = image_data.tile_size.height
    dataset.SamplesPerPixel = image_data.samples_per_pixel
    dataset.BitsStored = image_data.bits
    dataset.BitsAllocated = image_data.bits // 8 * 8
    dataset.PhotometricInterpretation = image_data.photometric_interpretation
    dataset.PixelRepresentation = 0
    dataset.PlanarConfiguration = 0
    dataset.TotalPixelMatrixColumns = image_data.image_size.width
    dataset.TotalPixelMatrixRows = image_data.image_size.height
    dataset.OpticalPathSequence = DicomSequence([])
    dataset.ImagedVolumeWidth = 1.0
    dataset.ImagedVolumeHeight = 1.0
    dataset.ImagedVolumeDepth = 1.0
    dataset.InstanceNumber = 0
    pixel_measure = Dataset()
    pixel_measure.PixelSpacing = [
        image_data.pixel_spacing.height,
        image_data.pixel_spacing.width,
    ]
    pixel_measure.SpacingBetweenSlices = 1.0
    pixel_measure.SliceThickness = 1.0
    shared_functional_group = Dataset()
    shared_functional_group.PixelMeasuresSequence = DicomSequence([pixel_measure])
    dataset.SharedFunctionalGroupsSequence = DicomSequence([shared_functional_group])
    dataset.TotalPixelMatrixFocalPlanes = 1
    dataset.NumberOfOpticalPaths = 1
    dataset.ExtendedDepthOfField = "NO"
    dataset.FocusMethod = "AUTO"
    return dataset


@pytest.mark.unittest
class TestWsiDicomWriter:
    @pytest.mark.parametrize(
        "written_table_type",
        [
            OffsetTableType.EMPTY,
            OffsetTableType.BASIC,
            OffsetTableType.EXTENDED,
        ],
    )
    @pytest.mark.parametrize(
        "transfer_syntax",
        [
            JPEGBaseline8Bit,
        ],
    )
    def test_write_encapsulated_pixel_data(
        self,
        dataset: Dataset,
        image_data: ImageData,
        frames: list[bytes],
        frame_count: int,
        written_table_type: OffsetTableType,
        transfer_syntax: UID,
        tmp_path: Path,
        bits: int,
        tile_size: Size,
        samples_per_pixel: int,
    ) -> None:
        # Arrange
        filepath = tmp_path.joinpath(str(written_table_type))
        wsi_dataset = WsiDataset(dataset)

        # Act
        with WsiDicomWriter.open(
            UPath(filepath), transfer_syntax, written_table_type
        ) as writer:
            pixels_start, offset_writer = (
                writer._pixel_data_writer.write_pixel_data_start(wsi_dataset)
            )
            for frame in frames:
                writer.write_tiles([frame])
            writer._pixel_data_writer.write_pixel_data_end(
                offset_writer,
                pixels_start,
                0,
                0,
                wsi_dataset,
                writer.frame_positions,
                writer.frame_lengths,
                None,
            )

        # Assert
        with WsiDicomTestReader.open(
            filepath, transfer_syntax, frame_count, bits, tile_size, samples_per_pixel
        ) as reader:
            read_table_type = reader.offset_table_type
            read_frame_positions = reader.frame_index
        TAG_BYTES = 4
        LENGTH_BYTES = 4
        frame_offsets = [
            position + TAG_BYTES + LENGTH_BYTES for position in writer.frame_positions
        ]
        # An extended table states the length of the frame itself, other tables give
        # the length of the item, which an odd frame is padded to make even.
        frame_lengths = [
            len(frame)
            if written_table_type == OffsetTableType.EXTENDED
            else 2 * math.ceil(len(frame) / 2)
            for frame in frames
        ]
        expected_frame_positions = [
            (offset, length)
            for offset, length in zip(frame_offsets, frame_lengths, strict=True)
        ]
        assert expected_frame_positions == list(read_frame_positions)
        assert written_table_type == read_table_type

    @pytest.mark.parametrize(
        "transfer_syntax",
        [
            ExplicitVRBigEndian,
            ExplicitVRLittleEndian,
            ImplicitVRLittleEndian,
        ],
    )
    def test_write_unencapsulated_pixel_data(
        self,
        dataset: Dataset,
        image_data: ImageData,
        frames: list[bytes],
        frame_count: int,
        transfer_syntax: UID,
        tmp_path: Path,
        bits: int,
        tile_size: Size,
        samples_per_pixel: int,
    ) -> None:
        # Arrange
        filepath = tmp_path.joinpath(str(transfer_syntax))
        wsi_dataset = WsiDataset(dataset)

        # Act
        with WsiDicomWriter.open(
            UPath(filepath), transfer_syntax, OffsetTableType.NONE
        ) as writer:
            writer.start_pixel_data(wsi_dataset)
            for frame in frames:
                writer.write_tiles([frame])

        # Assert
        with WsiDicomTestReader.open(
            filepath, transfer_syntax, frame_count, bits, tile_size, samples_per_pixel
        ) as read_file:
            read_table_type = read_file.offset_table_type
            read_frame_positions = read_file.frame_index
        assert read_table_type == OffsetTableType.NONE
        offset = 8 if transfer_syntax == ImplicitVRLittleEndian else 12
        for index, frame_position in enumerate(read_frame_positions):
            assert (
                frame_position[0]
                == offset + index * bits * tile_size.area * samples_per_pixel // 8
            )
            assert frame_position[1] == bits * tile_size.area * samples_per_pixel // 8

    def test_write_pixel_end(self, tmp_path: Path) -> None:
        # Arrange
        filepath = tmp_path.joinpath("1.dcm")

        # Act
        with WsiDicomWriter.open(
            UPath(filepath), JPEGBaseline8Bit, OffsetTableType.BASIC
        ) as writer:
            pixel_data_writer = writer._pixel_data_writer
            assert isinstance(pixel_data_writer, EncapsulatedPixelDataWriter)
            pixel_data_writer._file.write_tag(SequenceDelimiterTag)
            pixel_data_writer._file.write_UL(0)

        # Assert
        with WsiDicomWriteIO(
            open(filepath, "rb"),
            filepath=UPath(filepath),
            transfer_syntax=JPEGBaseline8Bit,
        ) as read_file:
            tag = read_file.read_tag()
            assert tag == SequenceDelimiterTag
            length = read_file.read_tag_length(True)
            assert length == 0

    @pytest.mark.parametrize("transfer_syntax", [JPEGBaseline8Bit])
    def test_write_tiles(
        self,
        image_data: ImageData,
        frames: list[bytes],
        tmp_path: Path,
        transfer_syntax: UID,
    ) -> None:
        # Arrange
        filepath = tmp_path.joinpath("1.dcm")

        # Act
        with WsiDicomWriter.open(
            UPath(filepath), transfer_syntax, OffsetTableType.EMPTY
        ) as writer:
            for frame in frames:
                writer.write_tiles([frame])

        with WsiDicomIO(
            open(filepath, "rb"), UPath(filepath), JPEGBaseline8Bit
        ) as read_file:
            for position in writer.frame_positions:
                read_file.seek(position)
                tag = read_file.read_tag()
                assert tag == ItemTag

    @pytest.mark.parametrize(
        ["transfer_syntax", "table_type"],
        [
            (JPEGBaseline8Bit, OffsetTableType.EMPTY),
            (JPEGBaseline8Bit, OffsetTableType.BASIC),
            (JPEGBaseline8Bit, OffsetTableType.EXTENDED),
            (ExplicitVRBigEndian, OffsetTableType.NONE),
            (ExplicitVRLittleEndian, OffsetTableType.NONE),
            (ImplicitVRLittleEndian, OffsetTableType.NONE),
        ],
    )
    def test_write_full_file(
        self,
        image_data: ImageData,
        dataset: Dataset,
        frames: list[bytes],
        tmp_path: Path,
        table_type: OffsetTableType,
        transfer_syntax: UID,
    ) -> None:
        # Arrange
        filepath = tmp_path.joinpath(str(table_type))
        uid = generate_uid()
        wsi_dataset = WsiDataset(dataset)

        # Act
        writer = WsiDicomWriter.open(UPath(filepath), transfer_syntax, table_type)
        try:
            wsi_dataset = wsi_dataset.replace(
                {"SOPInstanceUID": uid, "InstanceNumber": 0}
            )
            writer.write_header(wsi_dataset)
            writer.start_pixel_data(wsi_dataset)
            for frame in frames:
                writer.write_tiles([frame])
            writer.finalize(wsi_dataset)
        except BaseException:
            writer.close()
            raise

        # Assert
        with WsiDicomReader(
            WsiDicomReadIO(
                open(filepath, "rb"),
                filepath=UPath(filepath),
            )
        ) as read_file:
            for index, frame in enumerate(frames):
                read_frame = read_file.read_frame(index)
                # Stored frame can be up to one byte longer
                assert 0 <= len(read_frame) - len(frame) <= 1
                assert read_frame[: len(frame)] == frame

    @pytest.mark.parametrize("transfer_syntax", [JPEGBaseline8Bit])
    def test_write_extended_offset_table_with_odd_frames(
        self,
        image_data: ImageData,
        dataset: Dataset,
        frames: list[bytes],
        tmp_path: Path,
        transfer_syntax: UID,
    ) -> None:
        """An odd frame reads back without the byte its item is padded with.

        The extended offset table lengths state the frame itself, which may be odd
        (PS3.3 C.7.6.3, CP-2388).
        """
        # Arrange
        filepath = tmp_path.joinpath("odd.dcm")
        odd_frames = [frame if len(frame) % 2 else frame + b"" for frame in frames]
        wsi_dataset = WsiDataset(dataset)

        # Act
        self._write_file(
            filepath, transfer_syntax, OffsetTableType.EXTENDED, wsi_dataset, odd_frames
        )

        # Assert
        with WsiDicomReader(
            WsiDicomReadIO(open(filepath, "rb"), filepath=UPath(filepath))
        ) as read_file:
            assert read_file.offset_table_type == OffsetTableType.EXTENDED
            read_frames = [
                read_file.read_frame(index) for index in range(len(odd_frames))
            ]
        assert read_frames == odd_frames

    @pytest.mark.parametrize("transfer_syntax", [JPEGBaseline8Bit])
    def test_basic_offset_table_overflow_rewrites_with_odd_frames(
        self,
        image_data: ImageData,
        dataset: Dataset,
        frames: list[bytes],
        tmp_path: Path,
        transfer_syntax: UID,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A basic table too large for the offsets is rewritten as an extended table.

        The lengths of the extended table state odd frames without the byte they are
        padded with.
        """
        # Arrange
        filepath = tmp_path.joinpath("overflow.dcm")
        odd_frames = [frame if len(frame) % 2 else frame + b"" for frame in frames]
        wsi_dataset = WsiDataset(dataset)

        def overflow(*args: object, **kwargs: object) -> None:
            raise WsiDicomBotOverflow("Image data exceeds 2^32 - 1 bytes")

        monkeypatch.setattr(BotWriter, "write", overflow)

        # Act
        self._write_file(
            filepath, transfer_syntax, OffsetTableType.BASIC, wsi_dataset, odd_frames
        )

        # Assert
        with WsiDicomReader(
            WsiDicomReadIO(open(filepath, "rb"), filepath=UPath(filepath))
        ) as read_file:
            assert read_file.offset_table_type == OffsetTableType.EXTENDED
            read_frames = [
                read_file.read_frame(index) for index in range(len(odd_frames))
            ]
        assert read_frames == odd_frames

    @pytest.mark.parametrize("written_frame_count", [1, 3])
    def test_write_native_pixel_data_with_odd_length(
        self, dataset: Dataset, tmp_path: Path, written_frame_count: int
    ) -> None:
        """Native pixel data with an odd number of bytes reads back as written."""
        # Arrange
        filepath = tmp_path.joinpath("odd_native.dcm")
        dataset.Rows = 3
        dataset.Columns = 3
        dataset.SamplesPerPixel = 3
        dataset.BitsStored = 8
        dataset.BitsAllocated = 8
        dataset.NumberOfFrames = written_frame_count
        dataset.TotalPixelMatrixRows = 3
        dataset.TotalPixelMatrixColumns = 3 * written_frame_count
        frames = [bytes([index + 1]) * 27 for index in range(written_frame_count)]

        # Act
        self._write_file(
            filepath,
            ExplicitVRLittleEndian,
            OffsetTableType.NONE,
            WsiDataset(dataset),
            frames,
        )

        # Assert
        with WsiDicomReader(
            WsiDicomReadIO(open(filepath, "rb"), filepath=UPath(filepath))
        ) as read_file:
            read_frames = [read_file.read_frame(index) for index in range(len(frames))]
        assert read_frames == frames

    @staticmethod
    def _write_file(
        filepath: Path,
        transfer_syntax: UID,
        table_type: OffsetTableType,
        dataset: WsiDataset,
        frames: list[bytes],
    ) -> None:
        writer = WsiDicomWriter.open(UPath(filepath), transfer_syntax, table_type)
        try:
            dataset = dataset.replace(
                {"SOPInstanceUID": generate_uid(), "InstanceNumber": 0}
            )
            writer.write_header(dataset)
            writer.start_pixel_data(dataset)
            writer.write_tiles(frames)
            writer.finalize(dataset)
        except BaseException:
            writer.close()
            raise


class _FakePixelDataWriter:
    """Minimal PixelDataWriter for testing write_tiles/frame_positions."""

    def __init__(self, positions: list[int]) -> None:
        self._positions_iter = iter(positions)

    def write_tile(self, tile: bytes) -> int:
        return next(self._positions_iter)


class _FakeWriter(WsiDicomWriter):
    """Minimal concrete WsiDicomWriter for testing write_tiles/frame_positions."""

    def __init__(self, positions: list[int]) -> None:
        self._frame_positions: list[int] = []
        self._frame_lengths: list[int] = []
        self._pixel_data_writer = _FakePixelDataWriter(positions)

    def close(self, force: bool = False) -> None:
        pass


@pytest.mark.unittest
class TestWsiDicomWriterWriteTiles:
    """Tests for WsiDicomWriter.write_tiles()."""

    def test_write_tiles_calls_write_tile(self) -> None:
        """Test that write_tiles delegates to _write_tile for each tile."""
        # Arrange
        writer = _FakeWriter(positions=[100, 200, 300])

        # Act
        count = writer.write_tiles([b"tile_0", b"tile_1", b"tile_2"])

        # Assert
        assert count == 3
        assert writer.frame_positions == [100, 200, 300]

    def test_frame_positions_empty_initially(self) -> None:
        """Test that frame_positions is empty before any writing."""
        # Arrange
        writer = _FakeWriter(positions=[])

        # Act & Assert
        assert writer.frame_positions == []

    def test_frame_positions_accumulate(self) -> None:
        """Test that frame_positions accumulate across multiple write_tiles calls."""
        # Arrange
        writer = _FakeWriter(positions=[10, 20, 30, 40])

        # Act
        writer.write_tiles([b"a", b"b"])
        writer.write_tiles([b"c", b"d"])

        # Assert
        assert writer.frame_positions == [10, 20, 30, 40]
