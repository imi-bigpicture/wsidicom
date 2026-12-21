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

"""Tasks run by the encoder pool in the write pipeline."""

from abc import ABCMeta, abstractmethod
from dataclasses import dataclass, field
from functools import total_ordering

import numpy as np

from wsidicom.codec import Encoder, Recoder
from wsidicom.thread import CancellationToken, WriteOnlyQueue
from wsidicom.writing.block_downsampler import BlockDownsampler
from wsidicom.writing.models import (
    CascadedTile,
    EncodingTaskResult,
    PyramidTilePosition,
)


class BlockAccumulator(metaclass=ABCMeta):
    """Collects the tiles of a level into the blocks of the level above it."""

    @abstractmethod
    def accumulate(self, item: CascadedTile) -> "DownsampleEncodeTask | None":
        """Add a tile, and return the task of the block it completes, if any."""
        raise NotImplementedError()


@total_ordering
@dataclass(frozen=True)
class CoordinatePriority(metaclass=ABCMeta):
    """Base for tasks of the encoder pool, ordered by their `coordinates`.

    Comparison succeeds across any subclass; returns `NotImplemented`
    for unrelated types so Python's reflection falls through to the
    other side's `__gt__`.

    Parameters
    ----------
    coordinates: PyramidTilePosition
        Position used as the priority key.
    """

    coordinates: PyramidTilePosition

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, CoordinatePriority):
            return NotImplemented
        return self.coordinates < other.coordinates

    @abstractmethod
    def run(self, token: CancellationToken) -> "CoordinatePriority | None":
        """Run the task.

        Parameters
        ----------
        token: CancellationToken
            Shared cancellation token.

        Returns
        -------
        CoordinatePriority | None
            Task that follows from this one, to be run by the same worker.

        Raises
        ------
        Cancelled
            If the token is cancelled while handing off the result.
        """
        raise NotImplementedError()


@dataclass(frozen=True)
class EncodeTask(CoordinatePriority):
    """Encode decoded tiles and submit the result to an output queue.

    Parameters
    ----------
    tiles: List[np.ndarray]
        Decoded tiles to encode.
    encoder: Encoder
        Encoder to encode the tiles with.
    output_queue: WriteOnlyQueue[EncodingTaskResult]
        Queue to put the encoded result on.
    """

    tiles: list[np.ndarray] = field(compare=False)
    encoder: Encoder = field(compare=False)
    output_queue: WriteOnlyQueue[EncodingTaskResult] = field(compare=False)

    def run(self, token: CancellationToken) -> None:
        self.output_queue.put(
            EncodingTaskResult(
                coordinates=self.coordinates,
                tiles=[self.encoder.encode(tile) for tile in self.tiles],
            ),
            token,
        )


@dataclass(frozen=True)
class RecodeTask(CoordinatePriority):
    """Recode encoded tiles into other encoded tiles and submit the result.

    Parameters
    ----------
    tiles: List[bytes]
        Encoded tiles to recode.
    recoder: Recoder
        Recoder to recode the tiles with.
    output_queue: WriteOnlyQueue[EncodingTaskResult]
        Queue to put the recoded tiles on.
    """

    tiles: list[bytes] = field(compare=False)
    recoder: Recoder = field(compare=False)
    output_queue: WriteOnlyQueue[EncodingTaskResult] = field(compare=False)

    def run(self, token: CancellationToken) -> None:
        self.output_queue.put(
            EncodingTaskResult(
                coordinates=self.coordinates,
                tiles=[self.recoder.recode(tile) for tile in self.tiles],
            ),
            token,
        )


@dataclass(frozen=True)
class DownsampleEncodeTask(CoordinatePriority):
    """Stitch, downsample, and encode a row-major 2D block of tiles.

    At pyramid edges the block can be smaller than 2x2.

    Parameters
    ----------
    tiles: List[List[np.ndarray]]
        Decoded tiles forming the input block, as a row-major 2D matrix.
    block_downsampler: BlockDownsampler
        Downsampler to downsample the block into one tile with.
    encoder: Encoder
        Encoder to encode the downsampled tile with.
    output_queue: Optional[WriteOnlyQueue[EncodingTaskResult]]
        Queue to put the encoded result on. None if this level produces no
        output: it is downsampled only to feed the cascade, and is not written.
    next_accumulator: Optional[BlockAccumulator]
        The accumulator of the next level, to give the downsampled tile to, or
        None if this is the top of the cascade.
    """

    tiles: list[list[np.ndarray]] = field(compare=False)
    block_downsampler: BlockDownsampler = field(compare=False)
    encoder: Encoder = field(compare=False)
    output_queue: WriteOnlyQueue[EncodingTaskResult] | None = field(compare=False)
    next_accumulator: BlockAccumulator | None = field(default=None, compare=False)

    def run(self, token: CancellationToken) -> "DownsampleEncodeTask | None":
        """Downsample the block, encode it, and add it to the next level.

        A level with no output queue is downsampled only to feed the level above,
        and is not encoded.
        """
        downsampled = self.block_downsampler.downsample(self.tiles)
        if self.output_queue is not None:
            self.output_queue.put(
                EncodingTaskResult(
                    coordinates=self.coordinates,
                    tiles=[self.encoder.encode(downsampled)],
                ),
                token,
            )
        if self.next_accumulator is None:
            return None
        return self.next_accumulator.accumulate(
            CascadedTile(
                x_index=self.coordinates.x_index,
                y_index=self.coordinates.y_index,
                z_index=self.coordinates.z_index,
                optical_path_index=self.coordinates.optical_path_index,
                tile=downsampled,
            )
        )
