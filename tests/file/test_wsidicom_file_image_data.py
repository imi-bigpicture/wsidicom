#    Copyright 2026 SECTRA AB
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

from collections.abc import Sequence

import pytest

from wsidicom.errors import WsiDicomNotFoundError
from wsidicom.file.wsidicom_file_image_data import WsiDicomFileImageData


class RecordingReader:
    """Stands in for a reader of a file holding `count` frames from `frame_offset`."""

    def __init__(self, frame_offset: int, count: int) -> None:
        self.frame_offset = frame_offset
        self.frame_count = count
        self.batches: list[list[int]] = []

    def read_frames(self, frame_indices: Sequence[int]) -> list[bytes]:
        self.batches.append(list(frame_indices))
        return [str(frame_index).encode() for frame_index in frame_indices]


def create_image_data(readers: list[RecordingReader]) -> WsiDicomFileImageData:
    image_data = object.__new__(WsiDicomFileImageData)
    image_data._readers = readers  # type: ignore[assignment]
    image_data._reader_frame_starts = [reader.frame_offset for reader in readers]
    image_data._reader_frame_ends = [
        reader.frame_offset + reader.frame_count for reader in readers
    ]
    return image_data


@pytest.mark.unittest
class TestWsiDicomFileImageDataGetTileFrames:
    def test_frames_of_one_file_are_read_together(self) -> None:
        # Arrange
        reader = RecordingReader(0, 10)
        image_data = create_image_data([reader])

        # Act
        frames = list(image_data._get_tile_frames([3, 1, 2]))

        # Assert
        assert frames == [b"3", b"1", b"2"]
        assert reader.batches == [[3, 1, 2]]

    def test_frames_keep_their_order_across_files(self) -> None:
        # Arrange
        first = RecordingReader(0, 5)
        second = RecordingReader(5, 5)
        image_data = create_image_data([first, second])

        # Act
        frames = list(image_data._get_tile_frames([4, 5, 6, 0, 7]))

        # Assert
        assert frames == [b"4", b"5", b"6", b"0", b"7"]
        assert first.batches == [[4], [0]]
        assert second.batches == [[5, 6], [7]]

    def test_frames_are_read_in_batches(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Arrange
        monkeypatch.setattr(WsiDicomFileImageData, "_FRAME_BATCH_SIZE", 4)
        reader = RecordingReader(0, 10)
        image_data = create_image_data([reader])

        # Act
        frames = list(image_data._get_tile_frames(range(10)))

        # Assert
        assert frames == [str(index).encode() for index in range(10)]
        assert reader.batches == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]]

    def test_frames_are_not_read_before_they_are_asked_for(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Arrange
        monkeypatch.setattr(WsiDicomFileImageData, "_FRAME_BATCH_SIZE", 4)
        reader = RecordingReader(0, 10)
        image_data = create_image_data([reader])
        frames = image_data._get_tile_frames(range(10))

        # Act
        next(frames)

        # Assert
        assert reader.batches == [[0, 1, 2, 3]]

    def test_frame_in_no_file_raises(self) -> None:
        # Arrange
        image_data = create_image_data([RecordingReader(0, 5)])

        # Act & Assert
        with pytest.raises(WsiDicomNotFoundError):
            list(image_data._get_tile_frames([1, 5]))

    def test_no_frames_reads_nothing(self) -> None:
        # Arrange
        reader = RecordingReader(0, 5)
        image_data = create_image_data([reader])

        # Act
        frames = list(image_data._get_tile_frames([]))

        # Assert
        assert frames == []
        assert reader.batches == []
