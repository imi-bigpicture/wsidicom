#    Copyright 2023 SECTRA AB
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

from collections.abc import Iterator
from io import BytesIO
from struct import pack

import pytest
from pydicom.encaps import encapsulate, encapsulate_extended
from pydicom.tag import ItemTag, SequenceDelimiterTag
from pydicom.uid import (
    UID,
    ExplicitVRBigEndian,
    ExplicitVRLittleEndian,
    ImplicitVRLittleEndian,
    JPEGBaseline8Bit,
)
from upath import UPath

from wsidicom.errors import WsiDicomFileError
from wsidicom.file.io.frame_index.basic import BasicOffsetTableFrameIndexParser
from wsidicom.file.io.frame_index.extended import ExtendedOffsetFrameIndexParser
from wsidicom.file.io.frame_index.native_pixel_data import (
    NativePixelDataFrameIndexParser,
)
from wsidicom.file.io.frame_index.pixel_data import PixelDataFrameIndexParser
from wsidicom.file.io.wsidicom_io import WsiDicomWriteIO
from wsidicom.geometry import Size
from wsidicom.tags import (
    ExtendedOffsetTableLengthsTag,
    ExtendedOffsetTableTag,
    PixelDataTag,
)


@pytest.fixture
def transfer_syntax() -> UID:
    return JPEGBaseline8Bit


@pytest.fixture
def buffer(transfer_syntax: UID, placeholder_path: UPath) -> Iterator[WsiDicomWriteIO]:
    with WsiDicomWriteIO(
        BytesIO(), filepath=placeholder_path, transfer_syntax=transfer_syntax
    ) as buffer:
        yield buffer


@pytest.fixture
def tiles(bits: int) -> list[bytes]:
    return [
        bytes([1 for _ in range(bits // 8)]),
        bytes([2 for _ in range(bits // 8)]),
        bytes([3 for _ in range(bits // 8)]),
        bytes([4 for _ in range(bits // 8)]),
    ]


@pytest.mark.unittest
class TestFrameIndexParser:
    @pytest.mark.parametrize(
        "transfer_syntax",
        [ImplicitVRLittleEndian, ExplicitVRLittleEndian, ExplicitVRBigEndian],
    )
    @pytest.mark.parametrize("bits", [8, 16])
    def test_read_native_pixel_data_offset_table_frame_positions(
        self,
        buffer: WsiDicomWriteIO,
        tiles: list[bytes],
        bits: int,
    ) -> None:
        # Arrange
        buffer.write_tag_of_vr_and_length(PixelDataTag, "OB", len(tiles) * bits // 8)
        expected_frame_index: list[tuple[int, int]] = []
        for tile in tiles:
            position = buffer.tell()
            length = len(tile)
            expected_frame_index.append((position, length))
            buffer.write(tile)

        # Act
        parser = NativePixelDataFrameIndexParser(
            buffer, 0, len(tiles), Size(1, 1), 1, bits
        )
        frame_index = parser.parse_frame_index()

        # Assert
        assert list(frame_index) == expected_frame_index

    @pytest.mark.parametrize("transfer_syntax", [ExplicitVRLittleEndian])
    @pytest.mark.parametrize("padding", [b"", b"\x00"])
    def test_read_native_pixel_data_with_odd_length(
        self, buffer: WsiDicomWriteIO, padding: bytes
    ) -> None:
        # Arrange - the padding to even length is required, but not needed to read.
        tiles = [b"\x01", b"\x02", b"\x03"]
        pixel_data = b"".join(tiles) + padding
        buffer.write_tag_of_vr_and_length(PixelDataTag, "OW", len(pixel_data))
        pixels_start = buffer.tell()
        buffer.write(pixel_data)
        parser = NativePixelDataFrameIndexParser(
            buffer, 0, len(tiles), Size(1, 1), 1, 8
        )

        # Act
        frame_index = parser.parse_frame_index()

        # Assert
        assert list(frame_index) == [
            (pixels_start + index, 1) for index in range(len(tiles))
        ]

    @pytest.mark.parametrize("transfer_syntax", [ExplicitVRLittleEndian])
    @pytest.mark.parametrize("length", [1, 2, 5, 6])
    def test_read_native_pixel_data_with_wrong_length(
        self, buffer: WsiDicomWriteIO, length: int
    ) -> None:
        # Arrange - three frames of one byte, so only 3 and 4 are valid lengths.
        buffer.write_tag_of_vr_and_length(PixelDataTag, "OW", length)
        buffer.write(bytes(length))

        # Act & Assert
        with pytest.raises(WsiDicomFileError, match="Expected 4 length"):
            NativePixelDataFrameIndexParser(
                buffer, 0, 3, Size(1, 1), 1, 8
            ).parse_frame_index()

    @pytest.mark.parametrize("bits", [8, 16])
    def test_pixel_data_offset_table(
        self, buffer: WsiDicomWriteIO, tiles: list[bytes]
    ) -> None:
        # Arrange
        EMPTY_BOT = 16
        ITEM_TAG_AND_LENGTH = 8
        FRAME_LENGTH = 2
        ITEM_LENGTH = ITEM_TAG_AND_LENGTH + FRAME_LENGTH

        buffer.write_tag_of_vr_and_length(PixelDataTag, "OB")
        encapsulated = encapsulate(tiles, has_bot=False)
        bot_start = buffer.tell()
        buffer.write(encapsulated)
        buffer.write_tag(SequenceDelimiterTag)
        buffer.write_UL(0)
        expected_frame_index: list[tuple[int, int]] = [
            ((bot_start + EMPTY_BOT + index * ITEM_LENGTH), FRAME_LENGTH)
            for index in range(len(tiles))
        ]

        # Act
        parser = PixelDataFrameIndexParser(buffer, 0, len(tiles))
        frame_index = parser.parse_frame_index()

        # Assert
        assert list(frame_index) == expected_frame_index

    @pytest.mark.parametrize("bits", [8])
    def test_pixel_data_without_a_sequence_delimiter(
        self, buffer: WsiDicomWriteIO, tiles: list[bytes]
    ) -> None:
        # Arrange - the frames end where the pixel data does, with nothing after them.
        buffer.write_tag_of_vr_and_length(PixelDataTag, "OB")
        buffer.write(encapsulate(tiles, has_bot=False))
        parser = PixelDataFrameIndexParser(buffer, 0, len(tiles))

        # Act & Assert
        with pytest.raises(WsiDicomFileError):
            parser.parse_frame_index()

    @pytest.mark.parametrize("bits", [16])
    def test_pixel_data_with_an_odd_frame_length(
        self, buffer: WsiDicomWriteIO, tiles: list[bytes]
    ) -> None:
        # Arrange - a stated odd length that does not lead to the next item.
        ITEM_TAG_AND_LENGTH = 8
        FIRST_LENGTH = slice(ITEM_TAG_AND_LENGTH + 4, ITEM_TAG_AND_LENGTH + 8)
        buffer.write_tag_of_vr_and_length(PixelDataTag, "OB")
        encapsulated = bytearray(encapsulate(tiles, has_bot=False))
        encapsulated[FIRST_LENGTH] = pack("<L", 1)
        buffer.write(bytes(encapsulated))
        buffer.write_tag(SequenceDelimiterTag)
        buffer.write_UL(0)
        parser = PixelDataFrameIndexParser(buffer, 0, len(tiles))

        # Act & Assert - the length itself has to be rejected, not the misread that
        # following it would lead to.
        with pytest.raises(WsiDicomFileError, match="Invalid frame length"):
            parser.parse_frame_index()

    @pytest.mark.parametrize("lengths", [[3], [3, 2, 5], [2, 3, 4], [1, 1, 1]])
    @pytest.mark.parametrize("has_table", [True, False])
    def test_encapsulated_frames_without_padding(
        self, buffer: WsiDicomWriteIO, lengths: list[int], has_table: bool
    ) -> None:
        # Arrange - frames are required to be padded to even length, but the padding is
        # not needed when the next item follows directly after the frame.
        buffer.write_tag_of_vr_and_length(PixelDataTag, "OB")
        expected_frame_index = self._write_frames(buffer, lengths, has_table)
        buffer.write_tag(SequenceDelimiterTag)
        buffer.write_UL(0)
        parser_type = (
            BasicOffsetTableFrameIndexParser if has_table else PixelDataFrameIndexParser
        )

        # Act
        frame_index = parser_type(buffer, 0, len(lengths)).parse_frame_index()

        # Assert
        assert list(frame_index) == expected_frame_index

    @pytest.mark.parametrize("lengths", [[3], [3, 2, 4], [2, 3, 4], [2, 4, 3], [1, 1]])
    @pytest.mark.parametrize("has_table", [True, False])
    def test_encapsulated_frames_with_padding_not_counted_in_length(
        self, buffer: WsiDicomWriteIO, lengths: list[int], has_table: bool
    ) -> None:
        # Arrange - the stated length should count the padding. It is read as part of
        # the frame, as when it is counted.
        buffer.write_tag_of_vr_and_length(PixelDataTag, "OB")
        written_frame_index = self._write_frames(
            buffer, lengths, has_table, padding=b"\x00"
        )
        buffer.write_tag(SequenceDelimiterTag)
        buffer.write_UL(0)
        parser_type = (
            BasicOffsetTableFrameIndexParser if has_table else PixelDataFrameIndexParser
        )

        # Act
        frame_index = parser_type(buffer, 0, len(lengths)).parse_frame_index()

        # Assert
        assert list(frame_index) == [
            (position, length + length % 2) for position, length in written_frame_index
        ]

    @pytest.mark.parametrize("has_table", [True, False])
    def test_last_encapsulated_frame_with_odd_length_not_followed_by_delimiter(
        self, buffer: WsiDicomWriteIO, has_table: bool
    ) -> None:
        # Arrange - a byte between the frame and the delimiter, so that the stated
        # length does not lead to the delimiter.
        lengths = [2, 3]
        buffer.write_tag_of_vr_and_length(PixelDataTag, "OB")
        self._write_frames(buffer, lengths, has_table)
        buffer.write(b"\x01")
        buffer.write_tag(SequenceDelimiterTag)
        buffer.write_UL(0)
        parser_type = (
            BasicOffsetTableFrameIndexParser if has_table else PixelDataFrameIndexParser
        )

        # Act & Assert
        with pytest.raises(WsiDicomFileError, match="Invalid frame length"):
            parser_type(buffer, 0, len(lengths)).parse_frame_index()

    @staticmethod
    def _write_frames(
        buffer: WsiDicomWriteIO,
        lengths: list[int],
        has_table: bool,
        padding: bytes = b"",
    ) -> list[tuple[int, int]]:
        """Write offset table and frames, and return position and length of frames.

        Parameters
        ----------
        buffer: WsiDicomWriteIO
            Buffer to write to.
        lengths: list[int]
            Length of every frame, stated as is also when odd.
        has_table: bool
            If the offset table should have offsets or be empty.
        padding: bytes
            Bytes to write after every frame of odd length.

        Returns
        -------
        list[tuple[int, int]]
            Position and stated length of every frame.
        """
        ITEM_TAG_AND_LENGTH = 8
        offsets: list[int] = []
        offset = 0
        for length in lengths:
            offsets.append(offset)
            offset += ITEM_TAG_AND_LENGTH + length + length % 2 * len(padding)
        table = pack(f"<{len(offsets)}L", *offsets) if has_table else b""
        buffer.write_tag(ItemTag)
        buffer.write_UL(len(table))
        buffer.write(table)
        frame_index: list[tuple[int, int]] = []
        for length in lengths:
            buffer.write_tag(ItemTag)
            buffer.write_UL(length)
            frame_index.append((buffer.tell(), length))
            buffer.write(b"\x01" * length + padding * (length % 2))
        return frame_index

    @pytest.mark.parametrize("bits", [8])
    def test_basic_offset_table_with_an_offset_that_runs_backwards(
        self, buffer: WsiDicomWriteIO, tiles: list[bytes]
    ) -> None:
        # Arrange - offsets that do not grow give a frame a length of zero or less.
        ITEM_TAG_AND_LENGTH = 8
        SECOND_OFFSET = slice(ITEM_TAG_AND_LENGTH + 4, ITEM_TAG_AND_LENGTH + 8)
        buffer.write_tag_of_vr_and_length(PixelDataTag, "OB")
        encapsulated = bytearray(encapsulate(tiles, has_bot=True))
        encapsulated[SECOND_OFFSET] = pack("<L", 0)
        buffer.write(bytes(encapsulated))
        buffer.write_tag(SequenceDelimiterTag)
        buffer.write_UL(0)
        parser = BasicOffsetTableFrameIndexParser(buffer, 0, len(tiles))

        # Act & Assert
        with pytest.raises(WsiDicomFileError):
            parser.parse_frame_index()

    @pytest.mark.parametrize("bits", [8, 16])
    def test_basic_offset_table(
        self, buffer: WsiDicomWriteIO, tiles: list[bytes]
    ) -> None:
        # Arrange
        BOT = 16 + len(tiles) * 4
        ITEM_TAG_AND_LENGTH = 8
        FRAME_LENGTH = 2
        ITEM_LENGTH = ITEM_TAG_AND_LENGTH + FRAME_LENGTH
        buffer.write_tag_of_vr_and_length(PixelDataTag, "OB")
        encapsulated = encapsulate(tiles, has_bot=True)
        bot_start = buffer.tell()
        buffer.write(encapsulated)
        buffer.write_tag(SequenceDelimiterTag)
        buffer.write_UL(0)
        expected_frame_index: list[tuple[int, int]] = [
            ((bot_start + BOT + index * ITEM_LENGTH), FRAME_LENGTH)
            for index in range(len(tiles))
        ]

        # Act
        parser = BasicOffsetTableFrameIndexParser(buffer, 0, len(tiles))
        frame_index = parser.parse_frame_index()

        # Assert
        assert list(frame_index) == expected_frame_index

    @pytest.mark.parametrize("bits", [8])
    def test_basic_offset_table_with_an_offset_giving_an_odd_length(
        self, buffer: WsiDicomWriteIO, tiles: list[bytes]
    ) -> None:
        # Arrange - an odd length derived from the offsets that is not the length the
        # item states, so the offsets are wrong.
        ITEM_TAG_AND_LENGTH = 8
        SECOND_OFFSET = slice(ITEM_TAG_AND_LENGTH + 4, ITEM_TAG_AND_LENGTH + 8)
        buffer.write_tag_of_vr_and_length(PixelDataTag, "OB")
        encapsulated = bytearray(encapsulate(tiles, has_bot=True))
        second_offset = int.from_bytes(encapsulated[SECOND_OFFSET], "little")
        encapsulated[SECOND_OFFSET] = pack("<L", second_offset + 1)
        buffer.write(bytes(encapsulated))
        buffer.write_tag(SequenceDelimiterTag)
        buffer.write_UL(0)
        parser = BasicOffsetTableFrameIndexParser(buffer, 0, len(tiles))

        # Act & Assert
        with pytest.raises(WsiDicomFileError, match="Invalid frame length"):
            parser.parse_frame_index()

    @pytest.mark.parametrize("bits", [8])
    def test_basic_offset_table_with_non_zero_first_offset(
        self, buffer: WsiDicomWriteIO, tiles: list[bytes]
    ) -> None:
        # Arrange
        ITEM_TAG_AND_LENGTH = 8
        FIRST_OFFSET = slice(ITEM_TAG_AND_LENGTH, ITEM_TAG_AND_LENGTH + 4)
        buffer.write_tag_of_vr_and_length(PixelDataTag, "OB")
        encapsulated = bytearray(encapsulate(tiles, has_bot=True))
        # The first item in the table is required to be at offset 0.
        encapsulated[FIRST_OFFSET] = pack("<L", ITEM_TAG_AND_LENGTH)
        buffer.write(bytes(encapsulated))
        buffer.write_tag(SequenceDelimiterTag)
        buffer.write_UL(0)
        parser = BasicOffsetTableFrameIndexParser(buffer, 0, len(tiles))

        # Act & Assert
        with pytest.raises(WsiDicomFileError):
            parser.parse_frame_index()

    @pytest.mark.parametrize("bits", [8, 16])
    def test_extended_offset_table(
        self, buffer: WsiDicomWriteIO, tiles: list[bytes]
    ) -> None:
        # Arrange
        EMPTY_BOT = 16
        ITEM_TAG_AND_LENGTH = 8
        FRAME_LENGTH = 2
        ITEM_LENGTH = ITEM_TAG_AND_LENGTH + FRAME_LENGTH

        def ensure_tile_is_even_length(tile: bytes) -> bytes:
            if len(tile) % 2 != 0:
                return tile + bytes([0])
            return tile

        encapsulated, eot_positions, eot_length = encapsulate_extended(
            [ensure_tile_is_even_length(tile) for tile in tiles]
        )
        buffer.write_tag_of_vr_and_length(
            ExtendedOffsetTableTag, "OV", len(eot_positions)
        )
        buffer.write(eot_positions)

        buffer.write_tag_of_vr_and_length(
            ExtendedOffsetTableLengthsTag, "OV", len(eot_length)
        )
        buffer.write(eot_length)
        buffer.write_tag_of_vr_and_length(PixelDataTag, "OB")
        bot_start = buffer.tell()
        buffer.write(encapsulated)
        buffer.write_tag(SequenceDelimiterTag)
        buffer.write_UL(0)
        expected_frame_index: list[tuple[int, int]] = [
            ((bot_start + EMPTY_BOT + index * ITEM_LENGTH), FRAME_LENGTH)
            for index in range(len(tiles))
        ]

        # Act
        parser = ExtendedOffsetFrameIndexParser(buffer, 0, len(tiles))
        frame_index = parser.parse_frame_index()

        # Assert
        assert list(frame_index) == expected_frame_index

    def test_extended_offset_table_with_odd_lengths(
        self, buffer: WsiDicomWriteIO
    ) -> None:
        # Arrange - an odd frame is padded to make its item even, but the lengths
        # table may state the frame without the padding (PS3.3 C.7.6.3, CP-2388).
        EMPTY_BOT = 8
        ITEM_TAG_AND_LENGTH = 8
        tiles = [bytes([1] * 3), bytes([2] * 2), bytes([3] * 5)]
        encapsulated, eot_positions, _ = encapsulate_extended(tiles)
        eot_lengths = b"".join(pack("<Q", len(tile)) for tile in tiles)
        buffer.write_tag_of_vr_and_length(
            ExtendedOffsetTableTag, "OV", len(eot_positions)
        )
        buffer.write(eot_positions)
        buffer.write_tag_of_vr_and_length(
            ExtendedOffsetTableLengthsTag, "OV", len(eot_lengths)
        )
        buffer.write(eot_lengths)
        buffer.write_tag_of_vr_and_length(PixelDataTag, "OB")
        bot_start = buffer.tell()
        buffer.write(encapsulated)
        buffer.write_tag(SequenceDelimiterTag)
        buffer.write_UL(0)
        expected_frame_index: list[tuple[int, int]] = []
        position = bot_start + EMPTY_BOT
        for tile in tiles:
            expected_frame_index.append((position + ITEM_TAG_AND_LENGTH, len(tile)))
            position += ITEM_TAG_AND_LENGTH + len(tile) + len(tile) % 2

        # Act
        parser = ExtendedOffsetFrameIndexParser(buffer, 0, len(tiles))
        frame_index = parser.parse_frame_index()

        # Assert
        assert list(frame_index) == expected_frame_index
