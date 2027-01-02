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

"""Frame index for empty BOT, parsing the positions from the pixel data."""

from typing import ClassVar

import numpy as np

from wsidicom.errors import WsiDicomFileError
from wsidicom.file.io.constants import (
    ITEM_TAG_BYTES,
    SEQUENCE_DELIMITER_TAG_BYTES,
    TAG_AND_LENGTH_SIZE,
)
from wsidicom.file.io.frame_index.basic import EmptyBasicTableOffsetException
from wsidicom.file.io.frame_index.encapsulated_pixel_data import (
    EncapsulatedPixelDataFrameIndexParser,
)
from wsidicom.file.io.frame_index.frame_index import FrameIndex
from wsidicom.file.io.frame_index.offset_table_type import OffsetTableType


class PixelDataFrameIndexParser(EncapsulatedPixelDataFrameIndexParser):
    """Frame index parsed from reading the sequence of pixel data delimiters."""

    BUFFER_BYTES: ClassVar[int] = 4 * 1024 * 1024
    """Bytes to read at a time when reading through the sequence of frames.

    Measured as the best of sizes from 8 KiB to 64 MiB, on slides whose frames differ
    in size by more than ten times, and it matters most when the file is not already
    in the page cache."""

    @property
    def offset_table_type(self) -> OffsetTableType:
        return OffsetTableType.EMPTY

    def _get_index(self) -> FrameIndex:
        """Get frame positions and length from the sequence of frames.

        The sequence ends with a tag that is not the item tag. An odd length, of a
        frame that lacks padding or whose padding is not counted, is accepted if an item
        or the sequence delimiter follows directly after the frame or its padding.

        Each frame contains:
        item tag (4 bytes)
        item length (4 bytes)
        item data (item length)

        Returns
        -------
        FrameIndex
            Position and length of every frame.
        """
        lengths: list[int] = []
        with self._file.buffered(self.BUFFER_BYTES) as stream:
            stream.seek(self._pixels_start)
            while True:
                header = stream.read(TAG_AND_LENGTH_SIZE)
                if header[:4] != ITEM_TAG_BYTES:
                    break
                length = int.from_bytes(header[4:], "little")
                if length == 0:
                    raise WsiDicomFileError(str(self._file), "Invalid frame length")
                stream.seek(length, 1)
                if length % 2:
                    # Check if padding not counted in the length follows.
                    next_byte = stream.read(1)
                    if next_byte == b"\x00":
                        length += 1
                    else:
                        stream.seek(-1, 1)
                lengths.append(length)
            if header[:4] != SEQUENCE_DELIMITER_TAG_BYTES:
                if lengths and lengths[-1] % 2:
                    raise WsiDicomFileError(str(self._file), "Invalid frame length")
                raise WsiDicomFileError(str(self._file), "No sequence delimiter tag")
        return self._create_index(lengths)

    def _create_index(self, lengths: list[int]) -> FrameIndex:
        """Return the index of frames of the given lengths, one after the other.

        The position of a frame is where the frame before it ended, so the positions
        are the lengths added up. The lengths are kept as the array that is made to add
        them up, which holds a quarter of what the numbers they came from hold.

        Parameters
        ----------
        lengths: list[int]
            Length of every frame, in the order they are in the pixel data.

        Returns
        -------
        FrameIndex
            Position and length of every frame.
        """
        frame_lengths = np.asarray(lengths, dtype=np.int64)
        header_bytes = TAG_AND_LENGTH_SIZE
        sizes = frame_lengths + header_bytes
        positions = self._pixels_start + header_bytes + np.cumsum(sizes) - sizes
        return FrameIndex(positions, frame_lengths)

    def _get_pixels_start(self) -> int:
        self._validate_pixel_data_start()
        bot_length = self._read_bot_length()
        if bot_length is not None:
            raise EmptyBasicTableOffsetException()
        return self._file.tell()
