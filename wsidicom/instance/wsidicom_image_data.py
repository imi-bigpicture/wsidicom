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

from abc import ABCMeta, abstractmethod
from collections.abc import Iterable, Iterator, Sequence
from functools import cached_property
from uuid import uuid4

import numpy as np

from wsidicom.cache import DecodedFrameCache
from wsidicom.codec import Codec, Decoder, Encoder
from wsidicom.errors import WsiDicomOutOfBoundsError
from wsidicom.geometry import Point, Size, SizeMm
from wsidicom.instance.dataset import TileType, WsiDataset
from wsidicom.instance.image_data import ImageData
from wsidicom.instance.tile_index.full_tile_index import FullTileIndex
from wsidicom.instance.tile_index.sparse_tile_index import SparseTileIndex
from wsidicom.instance.tile_index.tile_index import TileIndex
from wsidicom.metadata import ImageCoordinateSystem, LossyCompression


class WsiDicomImageData(ImageData, metaclass=ABCMeta):
    def __init__(
        self,
        datasets: Sequence[WsiDataset],
        codec: Codec,
        decoded_frame_cache: DecodedFrameCache,
    ) -> None:
        """Create image data for the frames of DICOM datasets.

        Parameters
        ----------
        datasets: Sequence[WsiDataset]
            Datasets of the image.
        codec: Codec
            Codec of the frames.
        decoded_frame_cache: DecodedFrameCache
            Cache of decoded frames.
        """
        self._datasets = datasets
        self._decoder = codec.decoder
        self._decoded_frame_cache = decoded_frame_cache
        self._cache_id = uuid4().int
        super().__init__(codec.encoder)

    @abstractmethod
    def _get_tile_frame(self, frame_index: int) -> bytes:
        """Return tile frame for frame index.

        Parameters
        ----------
        frame_index: int
             Frame index to get

        Returns
        -------
        bytes
            The frame in bytes
        """
        raise NotImplementedError()

    def _get_tile_frames(self, frame_indices: Iterable[int]) -> Iterator[bytes]:
        return (self._get_tile_frame(frame_index) for frame_index in frame_indices)

    def _get_decoded_tile_frame(self, frame_index: int) -> np.ndarray:
        return self.decoder.decode(self._get_tile_frame(frame_index))

    def _get_decoded_tile_frames(
        self, frame_indices: Iterable[int]
    ) -> Iterator[np.ndarray]:
        for frame in self._get_tile_frames(frame_indices):
            yield self.decoder.decode(frame)

    def _decode_encoded_tile_frame(self, frame_index: int) -> np.ndarray:
        """Return the pixels of a frame to cache as decoded.

        The frame is read as one to serve as an encoded tile, so that an image data
        that caches those reads it only once for both.
        """
        return self.decoder.decode(self._get_encoded_tile_frame(frame_index))

    def _decode_encoded_tile_frames(
        self, frame_indices: Iterable[int]
    ) -> Iterator[np.ndarray]:
        """Return the pixels of frames to cache as decoded.

        See `_decode_encoded_tile_frame()`.
        """
        for frame in self._get_encoded_tile_frames(list(frame_indices)):
            yield self.decoder.decode(frame)

    @cached_property
    def tiles(self) -> TileIndex:
        """Return tile index for image."""
        if self._datasets[0].tile_type == TileType.FULL:
            return FullTileIndex(self._datasets)
        else:
            return SparseTileIndex(self._datasets)

    @property
    def image_size(self) -> Size:
        """The pixel size of the image."""
        return self._datasets[0].image_size

    @property
    def tile_size(self) -> Size:
        """The pixel tile size of the image."""
        return self._datasets[0].tile_size

    @property
    def focal_planes(self) -> list[float]:
        """Focal planes available in the image defined in um."""
        return self.tiles.focal_planes

    @property
    def optical_paths(self) -> list[str]:
        """Optical paths available in the image."""
        return self.tiles.optical_paths

    @property
    def pixel_spacing(self) -> SizeMm | None:
        """Size of the pixels in mm/pixel."""
        return self._datasets[0].pixel_spacing

    @property
    def imaged_size(self) -> SizeMm | None:
        return self._datasets[0].mm_size

    @property
    def photometric_interpretation(self) -> str:
        """Return photometric interpretation."""
        return self._datasets[0].photometric_interpretation

    @property
    def bits(self) -> int:
        """Return the number of bits stored for each sample."""
        return self._datasets[0].bits

    @property
    def samples_per_pixel(self) -> int:
        """Return samples per pixel (1 or 3)."""
        return self._datasets[0].samples_per_pixel

    @property
    def image_coordinate_system(self) -> ImageCoordinateSystem | None:
        """Return the image origin of the image data."""
        return self._datasets[0].image_coordinate_system

    @property
    def thread_safe(self) -> bool:
        return True

    @property
    def lossy_compression(self) -> list[LossyCompression] | None:
        return self._datasets[0].lossy_compressions

    @property
    def transcoder(self) -> Encoder | None:
        return None

    @property
    def decoder(self) -> Decoder:
        return self._decoder

    def get_encoded_tile(self, tile: Point, z: float, path: str) -> bytes:
        """
        Return bytes for tile.

        Parameters
        ----------
        tile: Point
            Tiles to get.
        z: float
            Z coordinate.
        path: str
            Optical path.

        Returns
        -------
        bytes
            Tile as bytes.
        """
        frame_index = self._get_frame_index(tile, z, path)
        if frame_index == -1:
            return self.blank_encoded_tile
        return self._get_encoded_tile_frame(frame_index)

    def get_decoded_tile(
        self,
        tile_point: Point,
        z: float,
        path: str,
        cache: bool = True,
    ) -> np.ndarray:
        """
        Return the pixels of a tile.

        Parameters
        ----------
        tile_point: Point
            Tiles to get.
        z: float
            Z coordinate.
        path: str
            Optical path.
        cache: bool = True
            Whether to cache the decoded tile. An image data that caches encoded
            frames, as of DICOMweb, then also reads the tile through that cache.

        Returns
        -------
        np.ndarray
            Tile pixels.
        """
        frame_index = self._get_frame_index(tile_point, z, path)
        if frame_index == -1:
            return self.blank_tile
        if not cache:
            return self._get_decoded_tile_frame(frame_index)
        return self._decoded_frame_cache.get_tile_frame(
            self._cache_id,
            frame_index,
            self._decode_encoded_tile_frame,
        )

    def get_decoded_tiles(
        self,
        tiles: Iterable[Point],
        z: float,
        path: str,
        cache: bool = True,
    ) -> Iterator[np.ndarray]:
        """Return the pixels for multiple tiles, fetching frames in a batch."""
        frame_indices = [self._get_frame_index(tile, z, path) for tile in tiles]
        wanted = [frame_index for frame_index in frame_indices if frame_index != -1]
        if cache:
            frames = self._decoded_frame_cache.get_tile_frames(
                self._cache_id,
                wanted,
                self._decode_encoded_tile_frames,
            )
        else:
            frames = self._get_decoded_tile_frames(wanted)
        for frame_index in frame_indices:
            if frame_index == -1:
                yield self.blank_tile
            else:
                yield next(frames)

    def get_encoded_tiles(
        self, tiles: Iterable[Point], z: float, path: str
    ) -> Iterator[bytes]:
        """Return bytes for multiple tiles, fetching frames in a batch."""
        frame_indices = [self._get_frame_index(tile, z, path) for tile in tiles]
        frames = self._get_encoded_tile_frames(
            [frame_index for frame_index in frame_indices if frame_index != -1]
        )
        for frame_index in frame_indices:
            if frame_index == -1:
                yield self.blank_encoded_tile
            else:
                yield next(frames)

    def get_encoded_and_decoded_tile(
        self, tile: Point, z: float, path: str
    ) -> tuple[bytes, np.ndarray]:
        frame_index = self._get_frame_index(tile, z, path)
        return self._get_encoded_and_decoded_tile(frame_index)

    def get_encoded_and_decoded_tiles(
        self, tiles: Iterable[Point], z: float, path: str
    ) -> Iterator[tuple[bytes, np.ndarray]]:
        frame_indices = (self._get_frame_index(tile, z, path) for tile in tiles)
        return (
            self._get_encoded_and_decoded_tile(frame_index)
            for frame_index in frame_indices
        )

    def _get_encoded_and_decoded_tile(
        self, frame_index: int
    ) -> tuple[bytes, np.ndarray]:
        if frame_index == -1:
            return self.blank_encoded_tile, self.blank_tile
        encoded = self._get_encoded_tile_frame(frame_index)
        decoded = self.decoder.decode(encoded)
        return encoded, decoded

    def _get_encoded_tile_frame(self, frame_index: int) -> bytes:
        """Return the tile frame at the frame index, to serve as an encoded tile.

        Override to serve it from a cache, when reading a frame again costs more than
        getting it from a cache.
        """
        return self._get_tile_frame(frame_index)

    def _get_encoded_tile_frames(self, frame_indices: Sequence[int]) -> Iterator[bytes]:
        """Return tile frames for frame indices to serve as encoded tiles.

        See `_get_encoded_tile_frame()`.
        """
        return self._get_tile_frames(frame_indices)

    def _get_frame_index(self, tile: Point, z: float, path: str) -> int:
        """
        Return frame index for tile.

        Raises WsiDicomOutOfBoundsError if tile, z, or path is not valid.

        Parameters
        ----------
        tile: Point
             Tile coordinate
        z: float
            Z coordinate
        path: str
            Optical identifier

        Returns
        -------
        int
            Tile frame index
        """
        tiled_size = self.tiles.tiled_size
        # Compared directly rather than as a region, because this runs for every tile
        # read. A tile one past the last column or row is outside. Its frame index would
        # be that of a tile in the next row or plane.
        if not (
            0 <= tile.x < tiled_size.width
            and 0 <= tile.y < tiled_size.height
            and z in self.focal_planes
            and path in self.optical_paths
        ):
            raise WsiDicomOutOfBoundsError(
                f"Tile {tile} of z {z} and path {path}", f"plane {tiled_size}"
            )
        return self.tiles.get_frame_index(tile, z, path)

    def is_sparse(self, tile: Point, z: float, path: str) -> bool:
        return self.tiles.get_frame_index(tile, z, path) == -1
