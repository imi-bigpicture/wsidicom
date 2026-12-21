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

"""Data models of the write pipeline."""

from dataclasses import dataclass, field
from functools import total_ordering

import numpy as np


@dataclass(frozen=True)
class CascadedTile:
    """Decoded tile tagged with its source-grid position for cascade forwarding.

    Parameters
    ----------
    x_index: int
        Column index of the tile in the source (input) grid.
    y_index: int
        Row index of the tile in the source (input) grid.
    z_index: int
        Focal plane index.
    optical_path_index: int
        Optical path index.
    tile: np.ndarray
        The tile pixels.
    """

    x_index: int
    y_index: int
    z_index: int
    optical_path_index: int
    tile: np.ndarray = field(compare=False)


@total_ordering
@dataclass(frozen=True)
class PyramidTilePosition:
    """Coordinates identifying a tile position in the pyramid.

    Parameters
    ----------
    level: int
        Pyramid level index (0 = base).
    x_index: int
        Column index of the tile at this level.
    y_index: int
        Row index of the tile at this level.
    z_index: int
        Focal plane index.
    optical_path_index: int
        Optical path index.
    """

    level: int
    x_index: int
    y_index: int
    z_index: int
    optical_path_index: int

    def __lt__(self, other: object) -> bool:
        """Compare from slowest to fastest changing index.

        Order: level -> optical path -> focal plane (z) -> row (y) -> column (x).
        """
        if not isinstance(other, PyramidTilePosition):
            return NotImplemented
        return (
            self.level,
            self.optical_path_index,
            self.z_index,
            self.y_index,
            self.x_index,
        ) < (
            other.level,
            other.optical_path_index,
            other.z_index,
            other.y_index,
            other.x_index,
        )


@dataclass(order=True, frozen=True)
class EncodingTaskResult:
    """A batch of successfully encoded tiles.

    A failed encoding cancels the shared `CancellationToken` rather than
    producing a result, so a result always carries encoded tiles.

    Parameters
    ----------
    coordinates: PyramidTilePosition
        Position of the first tile in the batch. Used as the priority key.
    tiles: List[bytes]
        Encoded tile bytes.
    """

    coordinates: PyramidTilePosition = field(compare=True)
    tiles: list[bytes] = field(compare=False, default_factory=list)
