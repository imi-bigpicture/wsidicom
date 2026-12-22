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

"""Instance writers: orchestrators that produce tiles for one DICOM instance.

An instance is a pyramid level or an ancillary group, and the tiles are handed to an
injected `TileWriter`.
"""

import contextlib
from collections.abc import Sequence

from wsidicom.geometry import Size
from wsidicom.group import Instances
from wsidicom.instance.dataset import WsiDataset
from wsidicom.thread import (
    CancellationToken,
    Cancelled,
    PriorityCancelableQueue,
    ShutdownSentinel,
    WriteOnlyQueue,
)
from wsidicom.writing.group_tile_sources import GroupTileSource
from wsidicom.writing.models import EncodingTaskResult
from wsidicom.writing.tile_cache import TileCache
from wsidicom.writing.tile_sequencer import TileSequencer, TileWriter


class GroupInstanceWriter:
    """Writes one group instance (label, overview, thumbnail) sequentially."""

    def __init__(
        self,
        dataset: WsiDataset,
        instances: Instances,
        tile_source: GroupTileSource,
        focal_planes: Sequence[float],
        optical_paths: Sequence[str],
    ) -> None:
        """Create a writer for one group instance.

        Parameters
        ----------
        dataset: WsiDataset
            Dataset of the instance.
        instances: Instances
            Source instances to read tiles from.
        tile_source: GroupTileSource
            Gives the encoded tiles to write from the source instances.
        focal_planes: Sequence[float]
            Focal planes of the instance.
        optical_paths: Sequence[str]
            Optical paths of the instance.
        """
        self._dataset = dataset
        self._instances = instances
        self._tile_source = tile_source
        self._focal_planes = focal_planes
        self._optical_paths = optical_paths

    @property
    def dataset(self) -> WsiDataset:
        return self._dataset

    def write(self, tile_writer: TileWriter) -> None:
        """Write all tiles to the given writer. Does not finalize the writer."""
        tile_writer.write_tiles(
            self._tile_source.iter_tiles(
                self._instances, self._focal_planes, self._optical_paths
            )
        )


class PyramidLevelWriter:
    """Orchestrator for one pyramid level.

    Owns the queue the encoded tiles of the level are put on, and the sequencer
    that writes them in order.
    """

    def __init__(
        self,
        level_index: int,
        dataset: WsiDataset,
        tile_cache: TileCache,
        cache_key: int,
        tiled_size: Size,
        queue_maxsize: int = 100,
        *,
        focal_planes: Sequence[float],
        optical_paths: Sequence[str],
        token: CancellationToken,
    ) -> None:
        """Create a pyramid-level orchestrator.

        Parameters
        ----------
        level_index: int
            Pyramid level index this writer handles.
        dataset: WsiDataset
            DICOM dataset describing this level's instance.
        tile_cache: TileCache
            Cache for out-of-order tile reordering inside the sequencer.
        cache_key: int
            Key of the tiles of this writer in the tile cache. Must not be used
            by another writer of the cache.
        tiled_size: Size
            Tiled size (columns, rows) of this level.
        queue_maxsize: int = 100
            Maximum number of items on the tile queue.
        focal_planes: Sequence[float]
            Ordered focal-plane z-coordinates for this level.
        optical_paths: Sequence[str]
            Ordered optical-path identifiers for this level.
        token: CancellationToken
            Shared cancellation token for fail-fast teardown, passed to the
            `TileSequencer`.
        """
        self._level_index = level_index
        self._dataset = dataset
        self._tile_cache = tile_cache
        self._cache_key = cache_key
        self._focal_planes = focal_planes
        self._optical_paths = optical_paths
        self._tiled_size = tiled_size
        self._token = token
        self._tile_queue: PriorityCancelableQueue[
            EncodingTaskResult | ShutdownSentinel
        ] = PriorityCancelableQueue(maxsize=queue_maxsize)
        self._tile_sequencer: TileSequencer | None = None

    @property
    def tile_queue(self) -> WriteOnlyQueue[EncodingTaskResult]:
        """Queue the tiles to write are put on."""
        return self._tile_queue

    @property
    def level_index(self) -> int:
        return self._level_index

    @property
    def dataset(self) -> WsiDataset:
        return self._dataset

    @property
    def focal_planes(self) -> Sequence[float]:
        """Focal planes of this level's instance, in um."""
        return self._focal_planes

    @property
    def optical_paths(self) -> Sequence[str]:
        """Optical path identifiers of this level's instance."""
        return self._optical_paths

    def start(self, tile_writer: TileWriter) -> None:
        """Create the tile sequencer with the given writer and start its thread."""
        self._tile_sequencer = TileSequencer(
            tile_writer=tile_writer,
            tile_cache=self._tile_cache,
            cache_key=self._cache_key,
            tiled_size=self._tiled_size,
            focal_planes=self._focal_planes,
            optical_paths=self._optical_paths,
            input_queue=self._tile_queue,
            token=self._token,
        )
        self._tile_sequencer.start()

    def finalize_writers(self) -> None:
        """Emit the shutdown sentinel, then finalize the sequencer.

        Call when all tiles of the level are on the queue, i.e. when the source is
        read and the encoder pool is shut down.

        The emission is cancel-aware so it cannot block if the token cancels
        concurrently; the sequencer's `finalize` then surfaces the cause.
        """
        with contextlib.suppress(Cancelled):
            self._tile_queue.put(ShutdownSentinel(), self._token)
        assert self._tile_sequencer is not None
        self._tile_sequencer.finalize()

    def cleanup(self) -> None:
        """Best-effort pipeline shutdown on error."""
        if self._tile_sequencer is not None:
            with contextlib.suppress(Exception):
                self._tile_sequencer.shutdown()
