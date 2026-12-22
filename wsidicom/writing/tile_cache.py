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

"""Two-tier cache for out-of-order tiles during sequential writing."""

import os
import threading
from abc import ABCMeta, abstractmethod
from collections.abc import Iterable
from itertools import count

from upath import UPath


class TileCache(metaclass=ABCMeta):
    """Tile-byte cache keyed by a caller-chosen key and linear tile index.

    Supports storing and draining runs of consecutive tiles for use
    when output tiles arrive out of order and need to be held until
    their position is ready to write.

    The tiles of a key are kept apart from the tiles of every other key. All keys
    share the memory budget of the cache.
    """

    @abstractmethod
    def save_sequential(
        self, key: int, start_index: int, tiles: Iterable[bytes]
    ) -> None:
        """Save consecutive tiles starting at `start_index` for `key`.

        Parameters
        ----------
        key: int
            Key of the tile sequence.
        start_index: int
            Linear index of the first tile in the run.
        tiles: Iterable[bytes]
            Encoded tiles, in order from `start_index` onwards.
        """
        raise NotImplementedError()

    @abstractmethod
    def load_sequential(self, key: int, index: int) -> Iterable[bytes]:
        """Load and remove consecutive tiles starting at `index` for `key`.

        Stops at the first missing index — the returned iterable contains
        only the contiguous run found in the cache.

        Parameters
        ----------
        key: int
            Key of the tile sequence.
        index: int
            Linear index to start loading from.

        Returns
        -------
        Iterable[bytes]
            The contiguous run of cached tiles starting at `index`.
        """
        raise NotImplementedError()

    @abstractmethod
    def clear(self, key: int) -> None:
        """Remove all cached tiles for `key`."""
        raise NotImplementedError()


class TileSegment:
    """A file with tiles of one key, and where each tile is in it."""

    def __init__(self, path: UPath) -> None:
        """Create the file of a segment.

        Parameters
        ----------
        path: UPath
            Path of the file to create.
        """
        self._path = path
        self._file = path.open("w+b")
        # Maps the index of a tile to its offset and length in the file.
        self._locations: dict[int, tuple[int, int]] = {}

    @property
    def size(self) -> int:
        """Size of the file in bytes."""
        return self._file.seek(0, os.SEEK_END)

    @property
    def pending(self) -> int:
        """Number of tiles saved and not yet loaded."""
        return len(self._locations)

    def save(self, index: int, tile: bytes) -> None:
        """Append a tile to the file."""
        offset = self._file.seek(0, os.SEEK_END)
        self._file.write(tile)
        self._locations[index] = (offset, len(tile))

    def load(self, index: int) -> bytes:
        """Read a tile, and forget it."""
        offset, length = self._locations.pop(index)
        self._file.seek(offset)
        return self._file.read(length)

    def reset(self) -> None:
        """Empty the file, so that it is appended to from the start."""
        self._locations.clear()
        self._file.seek(0)
        self._file.truncate()

    def remove(self) -> None:
        """Close and delete the file."""
        self._file.close()
        self._path.unlink(missing_ok=True)


class FileTileStore:
    """Disk-based cache for tiles.

    The tiles of a key are appended to a segment file until it reaches the segment
    size, and then to a new one. A segment is removed when all its tiles are
    loaded, so the disk use follows the tiles that are waiting.

    Thread-safe.
    """

    def __init__(self, cache_dir: UPath, segment_size: int = 64 * 1024 * 1024) -> None:
        """Create a file cache for tiles.

        The cache directory is created lazily on first save.

        Parameters
        ----------
        cache_dir: UPath
            Directory to store cached tiles.
        segment_size: int = 64 * 1024 * 1024
            Size in bytes after which tiles are appended to a new file.
        """
        self._cache_dir = cache_dir
        self._segment_size = segment_size
        self._lock = threading.Lock()
        self._file_numbers = count()
        # The segments of each key, oldest first. Tiles are appended to the last.
        self._segments: dict[int, list[TileSegment]] = {}
        # Maps (key, index) to the segment holding the tile.
        self._segment_map: dict[tuple[int, int], TileSegment] = {}

    def save(self, key: int, index: int, tile: bytes) -> None:
        """Save tile to disk cache as raw bytes."""
        with self._lock:
            segments = self._segments.setdefault(key, [])
            if not segments or segments[-1].size >= self._segment_size:
                self._cache_dir.mkdir(parents=True, exist_ok=True)
                path = self._cache_dir / f"{key}-{next(self._file_numbers)}.bin"
                segments.append(TileSegment(path))
            segment = segments[-1]
            segment.save(index, tile)
            self._segment_map[(key, index)] = segment

    def load(self, key: int, index: int) -> bytes | None:
        """Load and remove tile from disk cache."""
        with self._lock:
            segment = self._segment_map.pop((key, index), None)
            if segment is None:
                return None
            tile = segment.load(index)
            if segment.pending == 0:
                if segment is self._segments[key][-1]:
                    # Reused rather than removed, as it is appended to again.
                    segment.reset()
                else:
                    self._segments[key].remove(segment)
                    segment.remove()
            return tile

    def has(self, key: int, index: int) -> bool:
        """Check if tile exists in disk cache."""
        with self._lock:
            return (key, index) in self._segment_map

    def clear_key(self, key: int) -> None:
        """Remove all cached tiles of a key, and their files."""
        with self._lock:
            self._clear_key(key)

    def clear(self) -> None:
        """Remove all cached tiles and files."""
        with self._lock:
            for key in list(self._segments):
                self._clear_key(key)

    def _clear_key(self, key: int) -> None:
        for position in [
            position for position in self._segment_map if position[0] == key
        ]:
            del self._segment_map[position]
        for segment in self._segments.pop(key, []):
            segment.remove()


class ByteBudgetMemoryTileStore:
    """In-memory cache for tiles with byte-budget capacity.

    Thread-safe: the shared budget is protected by a lock.
    """

    def __init__(self, budget_bytes: int) -> None:
        """Create a byte-budget memory cache.

        Parameters
        ----------
        budget_bytes: int
            Maximum number of bytes to store in memory.
        """
        self._budget_bytes = budget_bytes
        self._current_bytes = 0
        self._lock = threading.Lock()

        # Maps (key, index) to tile bytes.
        self._cache: dict[tuple[int, int], bytes] = {}

    def try_save(self, key: int, index: int, tile: bytes) -> bool:
        """Try to save tile to memory cache.

        Returns False if adding the tile would exceed the budget.
        """
        with self._lock:
            if self._current_bytes + len(tile) > self._budget_bytes:
                return False
            self._cache[(key, index)] = tile
            self._current_bytes += len(tile)
            return True

    def load(self, key: int, index: int) -> bytes | None:
        """Load and remove tile from memory cache."""
        with self._lock:
            tile = self._cache.pop((key, index), None)
            if tile is not None:
                self._current_bytes -= len(tile)
            return tile

    def has(self, key: int, index: int) -> bool:
        """Check if tile exists in memory cache."""
        with self._lock:
            return (key, index) in self._cache

    def clear_key(self, key: int) -> None:
        """Clear all tiles of a key from memory cache."""
        with self._lock:
            positions = [k for k in self._cache if k[0] == key]
            for position in positions:
                tile = self._cache.pop(position)
                self._current_bytes -= len(tile)

    @property
    def has_tiles(self) -> bool:
        """Whether the cache contains any tiles."""
        return len(self._cache) > 0

    def clear(self) -> None:
        """Clear all tiles from memory cache."""
        with self._lock:
            self._cache.clear()
            self._current_bytes = 0


class DictTileCache(TileCache):
    """Simple dict-based tile cache for near-raster-order tile arrival.

    Uses a plain dict keyed by (key, index). Thread-safe via lock.
    """

    def __init__(self) -> None:
        super().__init__()
        # Maps (key, index) to tile bytes.
        self._cache: dict[tuple[int, int], bytes] = {}
        self._lock = threading.Lock()

    def save_sequential(
        self, key: int, start_index: int, tiles: Iterable[bytes]
    ) -> None:
        with self._lock:
            for i, tile in enumerate(tiles):
                self._cache[(key, start_index + i)] = tile

    def load_sequential(self, key: int, index: int) -> Iterable[bytes]:
        result: list[bytes] = []
        with self._lock:
            while (key, index) in self._cache:
                result.append(self._cache.pop((key, index)))
                index += 1
        return result

    def clear(self, key: int) -> None:
        with self._lock:
            positions = [k for k in self._cache if k[0] == key]
            for position in positions:
                del self._cache[position]


class ByteBudgetTileCache(TileCache):
    """Two-tier cache with byte-budget memory and disk overflow.

    Tiles are stored in memory until the budget is exceeded, then overflow
    to disk. The memory budget is shared across all keys.
    """

    def __init__(
        self,
        cache_dir: UPath,
        memory_budget_bytes: int,
    ) -> None:
        """Create a byte-budget two-tier tile cache.

        Parameters
        ----------
        cache_dir: UPath
            Directory for disk cache.
        memory_budget_bytes: int
            Maximum bytes to keep in memory. Tiles that would exceed this
            budget are stored on disk.
        """
        super().__init__()
        self._memory_store = ByteBudgetMemoryTileStore(budget_bytes=memory_budget_bytes)
        self._file_store = FileTileStore(cache_dir)
        self._lock = threading.Lock()

    def save_sequential(
        self, key: int, start_index: int, tiles: Iterable[bytes]
    ) -> None:
        for i, tile in enumerate(tiles):
            tile_index = start_index + i
            if not self._memory_store.try_save(key, tile_index, tile):
                self._file_store.save(key, tile_index, tile)

    def load_sequential(self, key: int, index: int) -> Iterable[bytes]:
        tile = self._load(key, index)
        while tile is not None:
            yield tile
            index += 1
            tile = self._load(key, index)

    def clear(self, key: int) -> None:
        self._memory_store.clear_key(key)
        self._file_store.clear_key(key)

    def _load(self, key: int, index: int) -> bytes | None:
        """Load and remove tile from cache, checking memory first then disk."""
        tile = self._memory_store.load(key, index)
        if tile is not None:
            return tile
        return self._file_store.load(key, index)
