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

"""Tests for PyramidLevelWriter."""

from collections.abc import Iterable
from threading import Semaphore

import pytest
from decoy import Decoy

from wsidicom.geometry import Size
from wsidicom.instance.dataset import WsiDataset
from wsidicom.thread import CancellationToken
from wsidicom.writing.instance_writers import PyramidLevelWriter
from wsidicom.writing.models import EncodingTaskResult, PyramidTilePosition
from wsidicom.writing.tile_cache import DictTileCache


class SignallingTileCache(DictTileCache):
    """Tile cache that tells when tiles have been saved."""

    def __init__(self) -> None:
        super().__init__()
        self.saved = Semaphore(0)

    def save_sequential(
        self, key: int, start_index: int, tiles: Iterable[bytes]
    ) -> None:
        super().save_sequential(key, start_index, tiles)
        self.saved.release()


class ListTileWriter:
    """Keeps the written tiles."""

    def __init__(self) -> None:
        self.tiles: list[bytes] = []

    def write_tiles(self, tiles: Iterable[bytes]) -> int:
        written = list(tiles)
        self.tiles.extend(written)
        return len(written)


def result(x: int, tile: bytes) -> EncodingTaskResult:
    return EncodingTaskResult(PyramidTilePosition(0, x, 0, 0, 0), [tile])


@pytest.mark.unittest
class TestPyramidLevelWriter:
    def test_writers_of_one_level_keep_their_own_early_tiles(
        self, decoy: Decoy
    ) -> None:
        """A level split into several instances has a writer per instance."""
        # Arrange
        token = CancellationToken()
        tile_cache = SignallingTileCache()
        writers = [
            PyramidLevelWriter(
                level_index=0,
                dataset=decoy.mock(cls=WsiDataset),
                tile_cache=tile_cache,
                cache_key=key,
                tiled_size=Size(2, 1),
                focal_planes=[focal_plane],
                optical_paths=["0"],
                token=token,
            )
            for key, focal_plane in enumerate((0.0, 1.0))
        ]
        outputs = [ListTileWriter(), ListTileWriter()]
        for writer, output in zip(writers, outputs, strict=True):
            writer.start(output)

        # Act - the second tile of both arrives before the first of either
        for writer, tile in zip(writers, [b"first-1", b"second-1"], strict=True):
            writer.tile_queue.put(result(1, tile), token)
            assert tile_cache.saved.acquire(timeout=5)
        for writer, tile in zip(writers, [b"first-0", b"second-0"], strict=True):
            writer.tile_queue.put(result(0, tile), token)
        for writer in writers:
            writer.finalize_writers()

        # Assert
        assert outputs[0].tiles == [b"first-0", b"first-1"]
        assert outputs[1].tiles == [b"second-0", b"second-1"]
