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

"""A target for writing WSI DICOM files to disk."""

from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import (
    Any,
)

from upath import UPath

from wsidicom.codec import Encoder, Transcoding
from wsidicom.codec import Settings as EncoderSettings
from wsidicom.file.file_writer import (
    BaseFileWriter,
    GroupFileWriter,
    PyramidFileWriter,
)
from wsidicom.file.io import OffsetTableType
from wsidicom.file.wsi_file import WsiFile
from wsidicom.group import Label, Overview, Thumbnail
from wsidicom.instance import ImageCriteria
from wsidicom.metadata import WsiMetadata
from wsidicom.metadata.uid_generator import UidGenerator
from wsidicom.options import (
    ConcatenationByBytes,
    ConcatenationByFrames,
    InstanceSplit,
    TranscodingMode,
)
from wsidicom.paths import as_upath
from wsidicom.series import Labels, Overviews, Pyramids
from wsidicom.target import Target


class WsiDicomFileTarget(Target):
    """Target for writing WSI DICOM instances to disk."""

    def __init__(
        self,
        output_path: str | Path | UPath,
        uid_generator: UidGenerator,
        workers: int,
        chunk_size: int | None = None,
        offset_table: OffsetTableType | None = None,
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
        file_options: dict[str, Any] | None = None,
        metadata: WsiMetadata | None = None,
        replace_metadata: bool = True,
        instance_split: InstanceSplit = InstanceSplit.NONE,
        concatenation: ConcatenationByFrames | ConcatenationByBytes | None = None,
    ) -> None:
        """
        Create a WsiDicomFileTarget.

        Parameters
        ----------
        output_path: str | Path | UPath
            Folder path to save files to.
        uid_generator: UidGenerator
            Generator for producing UIDs.
        workers: int
            Maximum number of thread workers to use.
        chunk_size: Optional[int] = None
            Per-batch tile width hint for source tile reading. When None,
            each source's `ImageData.suggested_minimum_chunk_size` is used.
        offset_table: Optional[OffsetTableType]
            Offset table to use. If None, determined automatically.
        include_pyramids: Optional[Sequence[int]] = None
            Optional list indices (in present pyramids) to include.
        include_levels: Sequence[int] | None = None
            Optional list indices (in all pyramids) to include, e.g. [0, 1]
            includes the two lowest levels. Negative indices can be used,
            e.g. [-1, -2] includes the two highest levels.
        add_missing_levels: bool
            If to add missing dyadic levels up to the single tile level.
        regenerate_pyramid: bool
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
        file_options: dict[str, Any] | None = None
            Keyword arguments for saving files to output path.
        metadata: WsiMetadata | None = None
            Optional metadata to apply to the written files. See
            `replace_metadata` for how it is applied.
        replace_metadata: bool = True
            Only used when `metadata` is set. If True (default), the output
            datasets are rebuilt from `metadata` combined with the technical
            attributes of the source image data, dropping any attributes not
            modeled by the metadata schema (e.g. private tags). If False,
            `metadata` is overlaid on the source datasets instead.
        instance_split: InstanceSplit = InstanceSplit.NONE
            Controls how optical paths and focal planes are split across output
            instances. See `InstanceSplit`.
        concatenation: ConcatenationByFrames | ConcatenationByBytes | None = None
            If set, split each pyramid level into concatenated instances by frame
            count (`ConcatenationByFrames`) or byte size (`ConcatenationByBytes`).
        """
        self._output_path = self._prepare_output_path(
            as_upath(output_path, file_options)
        )
        self._offset_table = offset_table
        self._created_files: dict[UPath, WsiFile] = {}
        self._chunk_size = chunk_size
        self._metadata = metadata
        self._replace_metadata = replace_metadata
        self._instance_split = instance_split
        self._concatenation = concatenation
        super().__init__(
            uid_generator,
            workers,
            include_pyramids,
            include_levels,
            add_missing_levels,
            regenerate_pyramid,
            transcoding,
            transcoding_mode,
        )

    @property
    def filepaths(self) -> list[UPath]:
        """Return filepaths for created files."""
        return list(self._created_files)

    @property
    def created_files(self) -> dict[UPath, WsiFile]:
        """Return the created files, by path, in the order they were written."""
        return dict(self._created_files)

    @staticmethod
    def _prepare_output_path(output_path: UPath) -> UPath:
        """Return output path, created if it does not exist.

        The instances of a wsi belong together in a folder of their own, so a
        folder that holds files already is refused. It is checked by listing the
        folder rather than by `mkdir()` raising, as `mkdir()` on a key prefix
        does nothing on filesystems without directories (object stores).

        Missing parents are created, as they are for the files written into the
        folder.
        """
        if output_path.exists():
            if not output_path.is_dir():
                raise ValueError(f"Output path {output_path} is not a folder")
            if any(output_path.iterdir()):
                raise ValueError(f"Output path {output_path} is not empty")
            return output_path
        try:
            output_path.mkdir(parents=True)
        except FileExistsError:
            # Created by someone else since the check above, so what it holds is
            # not known.
            raise ValueError(f"Output path {output_path} already exists") from None
        return output_path

    def save(
        self,
        pyramids: Pyramids,
        labels: Labels | None,
        overviews: Overviews | None,
        include_thumbnails: bool,
    ) -> None:
        """Save pyramids, labels, and overviews to target.

        Parameters
        ----------
        pyramids: Pyramids
            Pyramids to save.
        labels: Optional[Labels]
            Labels to save, or None to skip.
        overviews: Optional[Overviews]
            Overviews to save, or None to skip.
        include_thumbnails: bool
            If to include thumbnails from pyramids.
        """
        for writer in self._collect_writers(
            pyramids, labels, overviews, include_thumbnails
        ):
            created_files = writer.write()
            self._created_files.update(created_files)
            self._instance_number += len(created_files)

    def close(self) -> None:
        pass

    def _collect_writers(
        self,
        pyramids: Pyramids,
        labels: Labels | None,
        overviews: Overviews | None,
        include_thumbnails: bool,
    ) -> Iterator[BaseFileWriter]:
        """Collect all writers needed for the save operation."""
        all_indices = range(len(pyramids))
        if self._include_pyramids is not None:
            # Through the range, so that negative indices are given as the
            # position they point to.
            pyramid_indices = [all_indices[index] for index in self._include_pyramids]
        else:
            pyramid_indices = list(all_indices)

        for pyramid_index in pyramid_indices:
            pyramid = pyramids[pyramid_index]
            yield PyramidFileWriter(
                pyramid=pyramid,
                pyramid_index=pyramid_index,
                output_path=self._output_path,
                uid_generator=self._uid_generator,
                max_threads=self._workers,
                offset_table=self._offset_table,
                encoding_resolver=self._encoding_resolver,
                include_levels=self._include_levels,
                add_missing_levels=self._add_missing_levels,
                regenerate_pyramid=self._regenerate_pyramid,
                instance_number_start=self._instance_number,
                chunk_size=self._chunk_size,
                metadata=self._metadata,
                replace_metadata=self._replace_metadata,
                instance_split=self._instance_split,
                concatenation=self._concatenation,
            )
            if include_thumbnails and pyramid.thumbnails is not None:
                for group in pyramid.thumbnails.groups:
                    yield self._make_group_writer(group, pyramid_index)

        if overviews is not None:
            for overview in overviews:
                yield self._make_group_writer(overview)

        if labels is not None:
            for label in labels:
                yield self._make_group_writer(label)

    def _make_group_writer(
        self,
        group: Label | Overview | Thumbnail,
        pyramid_index: int | None = None,
    ) -> GroupFileWriter:
        """Create a GroupFileWriter for a group.

        `pyramid_index` is the index of the pyramid a thumbnail belongs to.
        """
        return GroupFileWriter(
            group=group,
            output_path=self._output_path,
            uid_generator=self._uid_generator,
            encoding_resolver=self._encoding_resolver,
            offset_table=self._offset_table,
            instance_number_start=self._instance_number,
            metadata=self._metadata,
            replace_metadata=self._replace_metadata,
            instance_split=self._instance_split,
            pyramid_index=pyramid_index,
        )
