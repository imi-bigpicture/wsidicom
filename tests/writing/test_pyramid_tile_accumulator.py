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

"""Tests for PyramidTileAccumulator."""

import numpy as np
import pytest
from decoy import Decoy

from wsidicom.codec import Encoder
from wsidicom.geometry import Size
from wsidicom.thread import CancellationToken, PriorityCancelableQueue
from wsidicom.writing.block_downsampler import BlockDownsampler
from wsidicom.writing.models import CascadedTile, PyramidTilePosition
from wsidicom.writing.pyramid_tile_accumulator import (
    PyramidTileAccumulator,
    SubmittingTileAccumulator,
)
from wsidicom.writing.tasks import DownsampleEncodeTask


def make_tile() -> np.ndarray:
    return np.zeros((256, 256, 3), dtype=np.uint8)


@pytest.fixture
def token() -> CancellationToken:
    """Create a cancellation token for accumulator construction."""
    return CancellationToken()


@pytest.fixture
def block_downsampler() -> BlockDownsampler:
    """Create a mock block downsampler for the downsample tasks."""
    return Decoy().mock(cls=BlockDownsampler)


@pytest.fixture
def encoder() -> Encoder:
    """Create a mock encoder for the downsample tasks the accumulators create."""
    return Decoy().mock(cls=Encoder)


@pytest.mark.unittest
class TestChainDepth:
    """Tests for chain_depth traversal."""

    def test_single_accumulator_has_depth_1(
        self,
        block_downsampler: BlockDownsampler,
        encoder: Encoder,
    ) -> None:
        # Arrange
        accumulator = PyramidTileAccumulator(
            block_downsampler=block_downsampler,
            encoder=encoder,
            level_index=1,
            input_tiled_size=Size(4, 4),
        )

        # Act
        depth = accumulator.chain_depth

        # Assert
        assert depth == 1

    def test_two_level_chain(
        self,
        block_downsampler: BlockDownsampler,
        encoder: Encoder,
    ) -> None:
        # Arrange
        upper = PyramidTileAccumulator(
            block_downsampler=block_downsampler,
            encoder=encoder,
            level_index=2,
            input_tiled_size=Size(2, 2),
        )
        lower = PyramidTileAccumulator(
            block_downsampler=block_downsampler,
            encoder=encoder,
            level_index=1,
            input_tiled_size=Size(4, 4),
            next_accumulator=upper,
        )

        # Act
        lower_depth = lower.chain_depth
        upper_depth = upper.chain_depth

        # Assert
        assert lower_depth == 2
        assert upper_depth == 1

    def test_three_level_chain(
        self,
        block_downsampler: BlockDownsampler,
        encoder: Encoder,
    ) -> None:
        # Arrange
        top = PyramidTileAccumulator(
            block_downsampler=block_downsampler,
            encoder=encoder,
            level_index=3,
            input_tiled_size=Size(1, 1),
        )
        middle = PyramidTileAccumulator(
            block_downsampler=block_downsampler,
            encoder=encoder,
            level_index=2,
            input_tiled_size=Size(2, 2),
            next_accumulator=top,
        )
        bottom = PyramidTileAccumulator(
            block_downsampler=block_downsampler,
            encoder=encoder,
            level_index=1,
            input_tiled_size=Size(4, 4),
            next_accumulator=middle,
        )

        # Act
        bottom_depth = bottom.chain_depth
        middle_depth = middle.chain_depth
        top_depth = top.chain_depth

        # Assert
        assert bottom_depth == 3
        assert middle_depth == 2
        assert top_depth == 1


@pytest.mark.unittest
class TestBlockPositions:
    """Tests for _block_positions edge-block handling."""

    def test_full_2x2_block_interior(
        self,
        block_downsampler: BlockDownsampler,
        encoder: Encoder,
    ) -> None:
        # Arrange
        accumulator = PyramidTileAccumulator(
            block_downsampler=block_downsampler,
            encoder=encoder,
            level_index=1,
            input_tiled_size=Size(10, 10),
        )

        # Act — output (2, 3) maps to input columns 4-5, rows 6-7
        positions = accumulator._block_positions(output_x=2, output_y=3)

        # Assert
        assert positions == [[(4, 6), (5, 6)], [(4, 7), (5, 7)]]

    def test_right_edge_block(
        self,
        block_downsampler: BlockDownsampler,
        encoder: Encoder,
    ) -> None:
        # Arrange — input width=5 means input column 5 is out of bounds
        accumulator = PyramidTileAccumulator(
            block_downsampler=block_downsampler,
            encoder=encoder,
            level_index=1,
            input_tiled_size=Size(5, 10),
        )

        # Act
        positions = accumulator._block_positions(output_x=2, output_y=0)

        # Assert — only one column per row
        assert positions == [[(4, 0)], [(4, 1)]]

    def test_bottom_edge_block(
        self,
        block_downsampler: BlockDownsampler,
        encoder: Encoder,
    ) -> None:
        # Arrange — input height=5 means input row 5 is out of bounds
        accumulator = PyramidTileAccumulator(
            block_downsampler=block_downsampler,
            encoder=encoder,
            level_index=1,
            input_tiled_size=Size(10, 5),
        )

        # Act
        positions = accumulator._block_positions(output_x=0, output_y=2)

        # Assert — only one row
        assert positions == [[(0, 4), (1, 4)]]

    def test_corner_1x1_block(
        self,
        block_downsampler: BlockDownsampler,
        encoder: Encoder,
    ) -> None:
        # Arrange
        accumulator = PyramidTileAccumulator(
            block_downsampler=block_downsampler,
            encoder=encoder,
            level_index=1,
            input_tiled_size=Size(5, 5),
        )

        # Act
        positions = accumulator._block_positions(output_x=2, output_y=2)

        # Assert — single tile at the corner
        assert positions == [[(4, 4)]]


@pytest.fixture
def accumulator(
    block_downsampler: BlockDownsampler, encoder: Encoder
) -> PyramidTileAccumulator:
    """Accumulator of level 1, over a 2x2 input grid."""
    return PyramidTileAccumulator(
        level_index=1,
        input_tiled_size=Size(2, 2),
        output_queue=PriorityCancelableQueue(),
        block_downsampler=block_downsampler,
        encoder=encoder,
    )


@pytest.mark.unittest
class TestAccumulate:
    """Tests for block completion."""

    def test_completed_block_gives_task(
        self, accumulator: PyramidTileAccumulator
    ) -> None:
        # Arrange
        tiles = [make_tile() for _ in range(4)]
        positions = [(0, 0), (1, 0), (0, 1), (1, 1)]

        # Act
        tasks = [
            accumulator.accumulate(CascadedTile(x, y, 0, 0, tile))
            for (x, y), tile in zip(positions, tiles, strict=True)
        ]

        # Assert
        assert tasks[:3] == [None, None, None]
        task = tasks[3]
        assert task is not None
        assert task.coordinates == PyramidTilePosition(1, 0, 0, 0, 0)
        # Arrays compare elementwise, so assert pass-through identity.
        assert task.tiles[0][0] is tiles[0]
        assert task.tiles[0][1] is tiles[1]
        assert task.tiles[1][0] is tiles[2]
        assert task.tiles[1][1] is tiles[3]
        assert task.output_queue is not None

    def test_unwritten_level_gives_task_without_output_queue(
        self, block_downsampler: BlockDownsampler, encoder: Encoder
    ) -> None:
        # Arrange
        accumulator = PyramidTileAccumulator(
            level_index=1,
            input_tiled_size=Size(1, 1),
            block_downsampler=block_downsampler,
            encoder=encoder,
        )

        # Act
        task = accumulator.accumulate(CascadedTile(0, 0, 0, 0, make_tile()))

        # Assert
        assert task is not None
        assert task.output_queue is None

    def test_tile_outside_input_grid_raises(
        self, accumulator: PyramidTileAccumulator
    ) -> None:
        # Arrange

        # Act & Assert
        with pytest.raises(ValueError, match="outside its input grid"):
            accumulator.accumulate(CascadedTile(5, 0, 0, 0, make_tile()))


@pytest.mark.unittest
class TestSubmittingTileAccumulator:
    """Tests for the feeder of the source level readers."""

    def test_add_tile_submits_completed_block(
        self,
        accumulator: PyramidTileAccumulator,
        token: CancellationToken,
    ) -> None:
        # Arrange
        queue: PriorityCancelableQueue = PriorityCancelableQueue()
        feeder = SubmittingTileAccumulator(accumulator, queue, token)

        # Act
        for x, y in [(0, 0), (1, 0), (0, 1), (1, 1)]:
            feeder.add_tile(x, y, 0, 0, make_tile())

        # Assert
        assert queue.qsize() == 1
        assert isinstance(queue.get(token), DownsampleEncodeTask)
