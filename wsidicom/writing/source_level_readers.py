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

"""Readers of the pyramid levels that are read from the source."""

from abc import ABCMeta, abstractmethod
from collections.abc import Iterable, Sequence
from concurrent.futures import Future
from threading import Semaphore

from wsidicom.geometry import Point, Size
from wsidicom.group import Instances
from wsidicom.instance import ImageData
from wsidicom.thread import (
    CancellationToken,
    Cancelled,
    ReadExecutor,
    WriteOnlyQueue,
)
from wsidicom.writing.models import EncodingTaskResult
from wsidicom.writing.tile_readers import TileAccumulator, TileReader


class SourceLevelReader(metaclass=ABCMeta):
    """Reads the tiles of a level from the source in batches."""

    def __init__(
        self,
        level_index: int,
        source_group: Instances,
        tiled_size: Size,
        chunk_size: int | None,
        focal_planes: Sequence[float],
        optical_paths: Sequence[str],
        token: CancellationToken,
    ) -> None:
        """Create a reader of one level.

        Parameters
        ----------
        level_index: int
            Pyramid level index of the level.
        source_group: Instances
            Instances to read from.
        tiled_size: Size
            Tiled size of the level.
        chunk_size: int | None
            Batch width in tiles. If None, as suggested by the source.
        focal_planes: Sequence[float]
            Focal planes to read.
        optical_paths: Sequence[str]
            Optical paths to read.
        token: CancellationToken
            Shared cancellation token.
        """
        self._level_index = level_index
        self._source_group = source_group
        self._tiled_size = tiled_size
        self._chunk_size = chunk_size
        self._focal_planes = focal_planes
        self._optical_paths = optical_paths
        self._token = token

    @property
    def level_index(self) -> int:
        """Pyramid level index of the level."""
        return self._level_index

    @property
    def source_image_data(self) -> Iterable[ImageData]:
        """The ImageData tiles are read from."""
        return self._source_group.image_data_map.values()

    @property
    @abstractmethod
    def accumulator_chain_depth(self) -> int:
        """Depth of the accumulator chain fed, 0 if none."""
        raise NotImplementedError()

    @abstractmethod
    def _read_batch(
        self,
        image_data: ImageData,
        positions: Sequence[Point],
        z: float,
        path: str,
        z_index: int,
        path_index: int,
    ) -> None:
        """Read a batch of tiles and pass them on.

        Parameters
        ----------
        image_data: ImageData
            ImageData to read the tiles from.
        positions: Sequence[Point]
            Positions of the tiles.
        z: float
            Focal plane of the tiles.
        path: str
            Optical path of the tiles.
        z_index: int
            Index of the focal plane among those read.
        path_index: int
            Index of the optical path among those read.
        """
        raise NotImplementedError()

    def run(self, pool: ReadExecutor, max_inflight: int) -> None:
        """Read all tiles of the level, or until the token is cancelled.

        Parameters
        ----------
        pool: ReadExecutor
            Pool the batches are read on.
        max_inflight: int
            Maximum number of batches submitted but not yet read.
        """
        inflight = Semaphore(max_inflight)

        futures: list[Future[None]] = []
        for path_index, path in enumerate(self._optical_paths):
            for z_index, z in enumerate(self._focal_planes):
                image_data = self._source_group.image_data_map[(path, z)]
                for positions in self._iter_batches(image_data):
                    if self._token.is_cancelled():
                        return
                    inflight.acquire()
                    futures.append(
                        pool.submit(
                            self._process_batch,
                            image_data,
                            positions,
                            z,
                            z_index,
                            path,
                            path_index,
                            inflight,
                        )
                    )

        for future in futures:
            try:
                future.result()
            except Cancelled:
                return

    def _process_batch(
        self,
        image_data: ImageData,
        positions: list[Point],
        z: float,
        z_index: int,
        path: str,
        path_index: int,
        inflight: Semaphore,
    ) -> None:
        """Read a batch, and then release its place among those in flight.

        Parameters
        ----------
        image_data: ImageData
            ImageData to read the tiles from.
        positions: list[Point]
            Positions of the tiles.
        z: float
            Focal plane of the tiles.
        z_index: int
            Index of the focal plane among those read.
        path: str
            Optical path of the tiles.
        path_index: int
            Index of the optical path among those read.
        inflight: Semaphore
            Limits the batches in flight.
        """
        try:
            self._read_batch(image_data, positions, z, path, z_index, path_index)
        finally:
            inflight.release()

    def _iter_batches(self, image_data: ImageData) -> Iterable[list[Point]]:
        """Generate tile position batches in Z-order or raster order.

        Parameters
        ----------
        image_data: ImageData
            ImageData the tiles are read from.
        """
        height = self._tiled_size.height
        width = self._tiled_size.width
        chunk_width = max(
            (
                self._chunk_size
                if self._chunk_size is not None
                else image_data.suggested_minimum_chunk_size
            ),
            2,
        )
        depth = self.accumulator_chain_depth
        if depth > 1:
            # Read one block of the top of the chain at a time, so that every
            # accumulator completes its blocks before the next is started.
            block = 2**depth
            for block_y in range(0, height, block):
                for block_x in range(0, width, block):
                    yield from self._iter_block_recursive(
                        block_x,
                        block_y,
                        min(block_x + block, width),
                        min(block_y + block, height),
                        chunk_width,
                        depth,
                    )
        elif depth == 1:
            # Rows in pairs complete the blocks, and allow wide batches.
            yield from self._iter_block_recursive(
                0, 0, width, height, chunk_width, depth
            )
        else:
            for y in range(height):
                for x in range(0, width, chunk_width):
                    end_x = min(x + chunk_width, width)
                    yield [Point(xi, y) for xi in range(x, end_x)]

    def _iter_block_recursive(
        self,
        start_x: int,
        start_y: int,
        end_x: int,
        end_y: int,
        chunk_width: int,
        depth: int,
    ) -> Iterable[list[Point]]:
        """Recursively yield batches in Z-order.

        Parameters
        ----------
        start_x: int
            First tile column of the block.
        start_y: int
            First tile row of the block.
        end_x: int
            Tile column after the last of the block.
        end_y: int
            Tile row after the last of the block.
        chunk_width: int
            Batch width in tiles.
        depth: int
            Accumulator levels left to order the tiles for.
        """
        if start_x >= end_x or start_y >= end_y:
            return

        if depth <= 1:
            for y in range(start_y, end_y, 2):
                has_second_row = y + 1 < end_y
                for x in range(start_x, end_x, chunk_width):
                    batch_end_x = min(x + chunk_width, end_x)
                    positions: list[Point] = []
                    for xi in range(x, batch_end_x, 2):
                        xi_end = min(xi + 2, batch_end_x)
                        for yi in [y, y + 1] if has_second_row else [y]:
                            for xj in range(xi, xi_end):
                                positions.append(Point(xj, yi))
                    yield positions
        else:
            half = 2 ** (depth - 1)
            mid_x = min(start_x + half, end_x)
            mid_y = min(start_y + half, end_y)
            yield from self._iter_block_recursive(
                start_x, start_y, mid_x, mid_y, chunk_width, depth - 1
            )
            yield from self._iter_block_recursive(
                mid_x, start_y, end_x, mid_y, chunk_width, depth - 1
            )
            yield from self._iter_block_recursive(
                start_x, mid_y, mid_x, end_y, chunk_width, depth - 1
            )
            yield from self._iter_block_recursive(
                mid_x, mid_y, end_x, end_y, chunk_width, depth - 1
            )


class SubmittingSourceLevelReader(SourceLevelReader):
    """Reads a level that is written, submitting its tiles for writing."""

    def __init__(
        self,
        level_index: int,
        source_group: Instances,
        tiled_size: Size,
        tile_reader: TileReader,
        output_queue: WriteOnlyQueue[EncodingTaskResult],
        chunk_size: int | None,
        focal_planes: Sequence[float],
        optical_paths: Sequence[str],
        token: CancellationToken,
    ) -> None:
        """Create a reader of a written level.

        Parameters
        ----------
        level_index: int
            Pyramid level index of the level.
        source_group: Instances
            Instances to read from.
        tiled_size: Size
            Tiled size of the level.
        tile_reader: TileReader
            Reads and submits each batch.
        output_queue: WriteOnlyQueue[EncodingTaskResult]
            Queue for the tiles to write.
        chunk_size: int | None
            Batch width in tiles. If None, as suggested by the source.
        focal_planes: Sequence[float]
            Focal planes to read.
        optical_paths: Sequence[str]
            Optical paths to read.
        token: CancellationToken
            Shared cancellation token.
        """
        super().__init__(
            level_index,
            source_group,
            tiled_size,
            chunk_size,
            focal_planes,
            optical_paths,
            token,
        )
        self._tile_reader = tile_reader
        self._output_queue = output_queue

    @property
    def accumulator_chain_depth(self) -> int:
        return self._tile_reader.accumulator_chain_depth

    def _read_batch(
        self,
        image_data: ImageData,
        positions: Sequence[Point],
        z: float,
        path: str,
        z_index: int,
        path_index: int,
    ) -> None:
        self._tile_reader.read_and_submit(
            image_data,
            positions,
            z,
            path,
            z_index,
            path_index,
            self._output_queue,
        )


class FeedingSourceLevelReader(SourceLevelReader):
    """Reads a level that is not written, to downsample from it."""

    def __init__(
        self,
        level_index: int,
        source_group: Instances,
        tiled_size: Size,
        accumulator: TileAccumulator,
        chunk_size: int | None,
        focal_planes: Sequence[float],
        optical_paths: Sequence[str],
        token: CancellationToken,
    ) -> None:
        """Create a reader of a level that is not written.

        Parameters
        ----------
        level_index: int
            Pyramid level index of the level.
        source_group: Instances
            Instances to read from.
        tiled_size: Size
            Tiled size of the level.
        accumulator: TileAccumulator
            Accumulator fed the decoded tiles.
        chunk_size: int | None
            Batch width in tiles. If None, as suggested by the source.
        focal_planes: Sequence[float]
            Focal planes to read.
        optical_paths: Sequence[str]
            Optical paths to read.
        token: CancellationToken
            Shared cancellation token.
        """
        super().__init__(
            level_index,
            source_group,
            tiled_size,
            chunk_size,
            focal_planes,
            optical_paths,
            token,
        )
        self._accumulator = accumulator

    @property
    def accumulator_chain_depth(self) -> int:
        return self._accumulator.chain_depth

    def _read_batch(
        self,
        image_data: ImageData,
        positions: Sequence[Point],
        z: float,
        path: str,
        z_index: int,
        path_index: int,
    ) -> None:
        decoded_tiles = image_data.get_decoded_tiles(positions, z, path, cache=False)
        for position, decoded in zip(positions, decoded_tiles, strict=True):
            self._accumulator.add_tile(
                position.x, position.y, z_index, path_index, decoded
            )
