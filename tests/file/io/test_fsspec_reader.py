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

from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest
from fsspec.implementations.memory import MemoryFileSystem
from upath import UPath

from wsidicom.file.io.fsspec_reader import FsspecReader
from wsidicom.file.io.wsidicom_io import WsiDicomReadIO

CONTENT = bytes(range(256)) * 64


class CountingFileSystem(MemoryFileSystem):
    """Memory file system that records `cat_file` and `cat_ranges` calls."""

    protocol = "s3"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.calls: list[tuple[str, int | None, int | None]] = []
        self.range_calls: list[tuple[list[str], list[int], list[int]]] = []

    def cat_file(
        self, path: str, start: Any = None, end: Any = None, **kwargs: Any
    ) -> bytes:
        self.calls.append((path, start, end))
        return super().cat_file(path, start=start, end=end, **kwargs)

    def cat_ranges(
        self,
        paths: list[str],
        starts: list[int],
        ends: list[int],
        max_gap: Any = None,
        on_error: str = "return",
        **kwargs: Any,
    ) -> list[bytes]:
        self.range_calls.append((paths, starts, ends))
        return super().cat_ranges(paths, starts, ends, max_gap, on_error, **kwargs)


@pytest.fixture
def filesystem() -> CountingFileSystem:
    filesystem = CountingFileSystem(skip_instance_cache=True)
    filesystem.pipe_file("/file.bin", CONTENT)
    return filesystem


@pytest.mark.unittest
class TestFsspecReader:
    @pytest.mark.parametrize(["position", "length"], [(0, 10), (1000, 4096)])
    def test_read_returns_bytes_with_one_ranged_request(
        self, filesystem: CountingFileSystem, position: int, length: int
    ) -> None:
        # Arrange
        reader = FsspecReader(filesystem, "/file.bin")

        # Act
        data = reader.read(position, length)

        # Assert
        assert data == CONTENT[position : position + length]
        assert filesystem.calls == [("/file.bin", position, position + length)]

    def test_read_zero_length_returns_empty_without_request(
        self, filesystem: CountingFileSystem
    ) -> None:
        # Arrange
        reader = FsspecReader(filesystem, "/file.bin")

        # Act
        data = reader.read(100, 0)

        # Assert
        assert data == b""
        assert filesystem.calls == []

    def test_read_multiple_returns_bytes_in_order_with_one_request(
        self, filesystem: CountingFileSystem
    ) -> None:
        # Arrange
        reader = FsspecReader(filesystem, "/file.bin")
        ranges = [(1000, 50), (0, 10), (500, 100)]

        # Act
        data = reader.read_multiple(ranges)

        # Assert
        assert data == [CONTENT[start : start + length] for start, length in ranges]
        assert filesystem.range_calls == [
            (["/file.bin"] * 3, [1000, 0, 500], [1050, 10, 600])
        ]

    def test_read_multiple_gives_empty_bytes_for_zero_length(
        self, filesystem: CountingFileSystem
    ) -> None:
        # Arrange
        reader = FsspecReader(filesystem, "/file.bin")

        # Act
        data = reader.read_multiple([(0, 0), (10, 5), (20, 0)])

        # Assert
        assert data == [b"", CONTENT[10:15], b""]
        assert filesystem.range_calls == [(["/file.bin"], [10], [15])]

    def test_read_multiple_of_nothing_makes_no_request(
        self, filesystem: CountingFileSystem
    ) -> None:
        # Arrange
        reader = FsspecReader(filesystem, "/file.bin")

        # Act
        data = reader.read_multiple([])

        # Assert
        assert data == []
        assert filesystem.range_calls == []

    def test_reads_from_many_threads_get_their_own_bytes(
        self, filesystem: CountingFileSystem
    ) -> None:
        # Arrange
        reader = FsspecReader(filesystem, "/file.bin")
        positions = [position for _ in range(20) for position in range(0, 16000, 97)]

        # Act
        with ThreadPoolExecutor(16) as executor:
            data = list(
                executor.map(lambda position: reader.read(position, 100), positions)
            )

        # Assert
        assert data == [CONTENT[position : position + 100] for position in positions]
        assert len(filesystem.calls) == len(positions)

    @pytest.mark.parametrize(
        ["protocol", "expected"],
        [
            ("s3", True),
            (("s3", "s3a"), True),
            (("gcs", "gs"), True),
            ("https", True),
            ("sftp", False),
            ("memory", False),
            (("abfss", "sftp"), False),
        ],
    )
    def test_supports_listed_protocols_only(
        self, protocol: str | tuple[str, ...], expected: bool
    ) -> None:
        # Arrange
        filesystem = CountingFileSystem(skip_instance_cache=True)
        filesystem.protocol = protocol

        # Act
        supported = FsspecReader.supports(filesystem)

        # Assert
        assert supported == expected


@pytest.mark.unittest
class TestWsiDicomReadIOFrameReader:
    def test_create_frame_reader_for_listed_remote_file(
        self, filesystem: CountingFileSystem
    ) -> None:
        # Arrange
        filepath = UPath("memory:///file.bin")
        filepath._fs_cached = filesystem

        # Act
        reader = WsiDicomReadIO._create_frame_reader(filepath)

        # Assert
        assert isinstance(reader, FsspecReader)
        assert reader.read(5, 10) == CONTENT[5:15]

    def test_create_frame_reader_for_unlisted_protocol_is_none(self) -> None:
        # Arrange
        unlisted = CountingFileSystem(skip_instance_cache=True)
        unlisted.protocol = "sftp"
        unlisted.pipe_file("/file.bin", CONTENT)
        filepath = UPath("memory:///file.bin")
        filepath._fs_cached = unlisted

        # Act
        reader = WsiDicomReadIO._create_frame_reader(filepath)

        # Assert
        assert reader is None
