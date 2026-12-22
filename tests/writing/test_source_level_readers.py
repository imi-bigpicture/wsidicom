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

"""Tests for the source level readers."""

from collections.abc import Iterable, Iterator

import numpy as np
import pytest
from decoy import Decoy, matchers

from wsidicom.geometry import Point, Size
from wsidicom.group import Instances
from wsidicom.instance import ImageData
from wsidicom.thread import CancellationToken, ReadExecutor
from wsidicom.writing.source_level_readers import FeedingSourceLevelReader
from wsidicom.writing.tile_readers import TileAccumulator


class OrderRecordingAccumulator(TileAccumulator):
    """Keeps the positions of the tiles in the order they are added."""

    def __init__(self, chain_depth: int) -> None:
        self._chain_depth = chain_depth
        self.positions: list[tuple[int, int]] = []

    @property
    def chain_depth(self) -> int:
        return self._chain_depth

    def add_tile(self, x: int, y: int, z: int, path: int, tile: np.ndarray) -> None:
        self.positions.append((x, y))


@pytest.mark.unittest
class TestSourceLevelReader:
    @pytest.mark.parametrize("chain_depth", [1, 2, 3, 5])
    @pytest.mark.parametrize("tiled_size", [Size(64, 8), Size(37, 21)])
    def test_blocks_of_every_level_are_completed_one_after_another(
        self, decoy: Decoy, chain_depth: int, tiled_size: Size
    ) -> None:
        """An accumulator then only holds the tiles of a few incomplete blocks."""
        # Arrange
        image_data = decoy.mock(cls=ImageData)
        decoy.when(image_data.suggested_minimum_chunk_size).then_return(1)

        def decode(
            positions: Iterable[Point], z: float, path: str, cache: bool
        ) -> Iterator[np.ndarray]:
            return iter([np.zeros((1, 1)) for _ in positions])

        decoy.when(
            image_data.get_decoded_tiles(matchers.Anything(), 0.0, "0", cache=False)
        ).then_do(decode)
        source_group = decoy.mock(cls=Instances)
        decoy.when(source_group.image_data_map).then_return({("0", 0.0): image_data})
        accumulator = OrderRecordingAccumulator(chain_depth)
        reader = FeedingSourceLevelReader(
            0,
            source_group,
            tiled_size,
            accumulator,
            None,
            [0.0],
            ["0"],
            CancellationToken(),
        )

        # Act
        with ReadExecutor() as pool:
            reader.run(pool, 1)

        # Assert - every tile once
        assert sorted(accumulator.positions) == sorted(
            (x, y) for y in range(tiled_size.height) for x in range(tiled_size.width)
        )
        # Assert - at each level of the chain, the number of blocks
        # that are started but not completed does not grow with the level size.
        for level in range(1, chain_depth + 1):
            block = 2**level
            remaining: dict[tuple[int, int], int] = {}
            for x, y in accumulator.positions:
                remaining[(x // block, y // block)] = (
                    remaining.get((x // block, y // block), 0) + 1
                )
            started: dict[tuple[int, int], int] = {}
            most_incomplete = 0
            for x, y in accumulator.positions:
                key = (x // block, y // block)
                started[key] = started.get(key, 0) + 1
                if started[key] == remaining[key]:
                    del started[key]
                most_incomplete = max(most_incomplete, len(started))
            assert most_incomplete <= 1
