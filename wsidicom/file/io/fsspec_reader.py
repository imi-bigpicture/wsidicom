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

"""Reader of a file on a remote file system, using ranged requests."""

from collections.abc import Sequence
from typing import ClassVar, cast

from fsspec.spec import AbstractFileSystem


class FsspecReader:
    """Reads a file on a remote file system with ranged requests.

    A read keeps no position, so reads on different threads do not wait for each other.
    Only for file systems that implement `cat_file` as a ranged request. Others open
    the file for each read, which is slower than reading through one stream.
    """

    PROTOCOLS: ClassVar[frozenset[str]] = frozenset(
        {"s3", "s3a", "gs", "gcs", "abfs", "az", "http", "https"}
    )
    """Protocols of the file systems that read a range with one request."""

    def __init__(self, filesystem: AbstractFileSystem, path: str) -> None:
        """Create a reader of a file.

        Parameters
        ----------
        filesystem: AbstractFileSystem
            File system the file is on.
        path: str
            Path of the file on the file system.
        """
        self._filesystem = filesystem
        self._path = path

    def __str__(self) -> str:
        return f"{type(self).__name__}({self._path})"

    @classmethod
    def supports(cls, filesystem: AbstractFileSystem) -> bool:
        """Return True if a protocol of the file system is in `PROTOCOLS`.

        Parameters
        ----------
        filesystem: AbstractFileSystem
            File system to check.
        """
        protocols = filesystem.protocol
        if isinstance(protocols, str):
            protocols = (protocols,)
        return any(protocol in cls.PROTOCOLS for protocol in protocols)

    def read(self, position: int, length: int) -> bytes:
        """Return `length` bytes from `position`, which must lie within the file.

        Parameters
        ----------
        position: int
            Position to read from.
        length: int
            Number of bytes to read.
        """
        if length <= 0:
            return b""
        data = self._filesystem.cat_file(
            self._path, start=position, end=position + length
        )
        return cast(bytes, data)

    def read_multiple(self, ranges: Sequence[tuple[int, int]], /) -> list[bytes]:
        """Return the bytes of each range, which must lie within the file.

        Parameters
        ----------
        ranges: Sequence[tuple[int, int]]
            Position and number of bytes to read.
        """
        wanted = [index for index, (_, length) in enumerate(ranges) if length > 0]
        data = [b""] * len(ranges)
        if not wanted:
            return data
        starts = [ranges[index][0] for index in wanted]
        ends = [ranges[index][0] + ranges[index][1] for index in wanted]
        read = self._filesystem.cat_ranges([self._path] * len(wanted), starts, ends)
        for index, part in zip(wanted, read, strict=True):
            data[index] = cast(bytes, part)
        return data

    def close(self) -> None:
        """Do nothing, as there is nothing to release."""
