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

"""Accumulator for cascaded tiles in pyramid generation."""

from threading import Lock
from typing import Optional

import numpy as np

from wsidicom.codec import Encoder
from wsidicom.geometry import Size
from wsidicom.thread import CancellationToken, WriteOnlyQueue
from wsidicom.writing.block_downsampler import BlockDownsampler
from wsidicom.writing.models import (
    CascadedTile,
    EncodingTaskResult,
    PyramidTilePosition,
)
from wsidicom.writing.tasks import BlockAccumulator, DownsampleEncodeTask
from wsidicom.writing.tile_readers import TileAccumulator


class PyramidTileAccumulator(BlockAccumulator):
    """Buffers tiles from the higher-resolution pyramid level into 2x2 blocks.

    Each accumulator handles one generated pyramid level. It only collects: a
    completed block is returned as a `DownsampleEncodeTask`, for the caller to
    run or submit.

    A level with no `output_queue` produces no output: its blocks are downsampled
    and cascaded to feed the level above, but never encoded. That is a level which
    only bridges a gap in the pyramid to reach one that is written.

    The buffer holds the tiles of incomplete blocks. It has no limit of its own,
    and is kept small by the order the source level is read in.

    Thread-safe.
    """

    def __init__(
        self,
        level_index: int,
        input_tiled_size: Size,
        next_accumulator: Optional["PyramidTileAccumulator"] = None,
        output_queue: WriteOnlyQueue[EncodingTaskResult] | None = None,
        *,
        block_downsampler: BlockDownsampler,
        encoder: Encoder,
    ) -> None:
        """Create an accumulator for one generated pyramid level.

        Parameters
        ----------
        level_index: int
            Pyramid level index for the tiles this accumulator produces.
        input_tiled_size: Size
            Tiled size (columns, rows) of the level below — used to detect
            edge blocks that are smaller than 2x2.
        next_accumulator: Optional[PyramidTileAccumulator]
            The accumulator one level higher in the pyramid (smaller image).
        output_queue: Optional[WriteOnlyQueue[EncodingTaskResult]]
            Queue the encoded result of each downsampled block is put on. None if
            this level produces no output.
        block_downsampler: BlockDownsampler
            Downsampler the blocks are downsampled with.
        encoder: Encoder
            Encoder the downsampled blocks are encoded with.
        """
        self._level_index = level_index
        self._input_tiled_size = input_tiled_size
        self._block_downsampler = block_downsampler
        self._encoder = encoder
        self._next = next_accumulator
        self._output_queue = output_queue
        self._buffer: dict[tuple[int, int, int, int], np.ndarray] = {}
        # Only held to add a tile and take out a completed block.
        self._lock = Lock()

    @property
    def chain_depth(self) -> int:
        """Count of this accumulator plus every accumulator higher up the chain.

        The source level reader reads tiles in nested 2x2 Z-order to this depth,
        so each accumulator in the chain receives its input tiles grouped into
        complete 2x2 blocks.
        """
        if self._next is None:
            return 1
        return 1 + self._next.chain_depth

    def accumulate(self, item: CascadedTile) -> DownsampleEncodeTask | None:
        """Add a tile, and return the task of the block it completes, if any."""
        x, y, z, path = (
            item.x_index,
            item.y_index,
            item.z_index,
            item.optical_path_index,
        )
        # A tile outside the input grid means the cascade is miswired (e.g. this
        # accumulator was fed by a level other than the one below it). Fail here,
        # where the offending coordinate is known: otherwise `_block_positions`
        # returns no positions, the completeness check below passes vacuously
        # (`all()` of nothing is True), and an empty block reaches the encoder
        # pool as an unrelated stitching error.
        if x >= self._input_tiled_size.width or y >= self._input_tiled_size.height:
            raise ValueError(
                f"Level {self._level_index} accumulator received tile ({x}, {y}), "
                f"which is outside its input grid {self._input_tiled_size}"
            )
        output_x, output_y = x // 2, y // 2
        position_rows = self._block_positions(output_x, output_y)
        with self._lock:
            self._buffer[(x, y, z, path)] = item.tile
            if not all(
                (tile_x, tile_y, z, path) in self._buffer
                for row in position_rows
                for tile_x, tile_y in row
            ):
                return None
            block_tiles = [
                [self._buffer.pop((tile_x, tile_y, z, path)) for tile_x, tile_y in row]
                for row in position_rows
            ]
        return DownsampleEncodeTask(
            coordinates=PyramidTilePosition(
                level=self._level_index,
                x_index=output_x,
                y_index=output_y,
                z_index=z,
                optical_path_index=path,
            ),
            tiles=block_tiles,
            block_downsampler=self._block_downsampler,
            encoder=self._encoder,
            output_queue=self._output_queue,
            next_accumulator=self._next,
        )

    def _block_positions(
        self, output_x: int, output_y: int
    ) -> list[list[tuple[int, int]]]:
        rows: list[list[tuple[int, int]]] = []
        for tile_y in [output_y * 2, output_y * 2 + 1]:
            if tile_y >= self._input_tiled_size.height:
                break
            row = [
                (tile_x, tile_y)
                for tile_x in [output_x * 2, output_x * 2 + 1]
                if tile_x < self._input_tiled_size.width
            ]
            if row:
                rows.append(row)
        return rows


class SubmittingTileAccumulator(TileAccumulator):
    """Feeds an accumulator with source tiles, and submits the completed blocks.

    Waits while the pool queue is full, so is only for the source level readers.
    An encoder worker waiting for the queue could deadlock the pool.
    """

    def __init__(
        self,
        accumulator: PyramidTileAccumulator,
        encoder_pool_queue: WriteOnlyQueue[DownsampleEncodeTask],
        token: CancellationToken,
    ) -> None:
        """Create a feeder of the first generated level above a source level.

        Parameters
        ----------
        accumulator: PyramidTileAccumulator
            Accumulator of the first generated level.
        encoder_pool_queue: WriteOnlyQueue[DownsampleEncodeTask]
            Queue the completed blocks are submitted to.
        token: CancellationToken
            Shared cancellation token.
        """
        self._accumulator = accumulator
        self._encoder_pool_queue = encoder_pool_queue
        self._token = token

    @property
    def chain_depth(self) -> int:
        """Number of generated levels in the cascade starting from this one."""
        return self._accumulator.chain_depth

    def add_tile(self, x: int, y: int, z: int, path: int, tile: np.ndarray) -> None:
        """Add a tile, and submit the block it completes, if any."""
        task = self._accumulator.accumulate(
            CascadedTile(
                x_index=x, y_index=y, z_index=z, optical_path_index=path, tile=tile
            )
        )
        if task is not None:
            self._encoder_pool_queue.put(task, self._token)
