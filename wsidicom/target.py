#    Copyright 2023 SECTRA AB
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
from collections.abc import Mapping, Sequence
from types import TracebackType
from typing import Self

from wsidicom.codec import Encoder, Transcoding
from wsidicom.codec import Settings as EncoderSettings
from wsidicom.instance import ImageCriteria
from wsidicom.metadata.uid_generator import UidGenerator
from wsidicom.options import TranscodingMode
from wsidicom.series import Labels, Overviews, Pyramids
from wsidicom.writing.output_encoding import EncodingResolver


class Target(metaclass=ABCMeta):
    """A target for saving instances.

    A target should be initiated with a path or similar, and enable saving of
    instances into that path.
    """

    def __init__(
        self,
        uid_generator: UidGenerator,
        workers: int,
        include_pyramids: Sequence[int] | None = None,
        include_levels: Sequence[int] | None = None,
        add_missing_levels: bool = False,
        regenerate_pyramid: bool = False,
        transcoding: (
            EncoderSettings
            | Encoder
            | Transcoding
            | Mapping[ImageCriteria, EncoderSettings | Encoder | Transcoding]
            | None
        ) = None,
        transcoding_mode: TranscodingMode = TranscodingMode.MATCH,
    ) -> None:
        """Initiate a target.

        Parameters
        ----------
        uid_generator: UidGenerator
            Generator for producing UIDs.
        workers: int
            Maximum number of thread workers to use.
        include_pyramids: Sequence[int] | None = None
            Optional list indices (in present pyramids) to include.
        include_levels: Sequence[int] | None = None
            Optional list indices (in present levels) to include, e.g. [0, 1]
            includes the two lowest levels. Negative indices can be used,
            e.g. [-1, -2] includes the two highest levels.
        add_missing_levels: bool = False
            If to add missing dyadic levels up to the single tile level.
        regenerate_pyramid: bool = False
            If to re-derive every non-base level by downsampling from the base
            level instead of reading the source's stored pyramid. Orthogonal to
            `add_missing_levels`.
        transcoding: EncoderSettings | Encoder | Transcoding | Mapping | None = None
            Optional settings, encoder or `Transcoding` for transcoding image data,
            or a mapping from `ImageCriteria` to any of those, to transcode images
            differently. If None, and for images no criteria match, image data will
            be copied as is.
        transcoding_mode: TranscodingMode = TranscodingMode.MATCH
            Which images are transcoded with `transcoding`. By default those in
            another transfer syntax than it, see `TranscodingMode`. A
            `Transcoding` states the mode of its own settings.
        """
        self._uid_generator = uid_generator
        self._workers = workers
        self._include_pyramids = include_pyramids
        self._include_levels = include_levels
        self._add_missing_levels = add_missing_levels
        self._regenerate_pyramid = regenerate_pyramid
        self._instance_number = 1
        self._encoding_resolver = EncodingResolver(transcoding, transcoding_mode)
        self.__enter__()

    @abstractmethod
    def save(
        self,
        pyramids: Pyramids,
        labels: Labels | None,
        overviews: Overviews | None,
        include_thumbnails: bool,
    ) -> None:
        """Save pyramids, labels, and overviews to the target.

        Parameters
        ----------
        pyramids: Pyramids
            Pyramids to save.
        labels: Labels | None
            Labels to save, or None to skip.
        overviews: Overviews | None
            Overviews to save, or None to skip.
        include_thumbnails: bool
            If to include thumbnails from pyramids.
        """
        raise NotImplementedError()

    @abstractmethod
    def close(self) -> None:
        """Close any resources opened by the object."""
        raise NotImplementedError()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()
