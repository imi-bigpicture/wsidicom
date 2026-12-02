# wsidicom changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `WsiFile.instance_number`, the InstanceNumber of the file, or None if the file has none. Files created in one save are numbered consecutively from 1, so the next free number is the highest one plus one.
- `Settings.adapted_to()`, giving encoder settings where the bits and channels not specified at creation follow the given bits and samples per pixel.
- `FrameGetter` and `FramesGetter` in `wsidicom.cache`, protocols for the functions that `get_tile_frame()` and `get_tile_frames()` of the frame caches read missing frames with.
- `size` of the frame caches, the most bytes of frames the cache keeps, as given at creation or to `resize()`.
- `ImageCriteria` in `wsidicom.instance`, describing images by type, samples per pixel and bits, with `ImageCriteria.select()` giving the value of the criteria that match an image best, and `Transcoding` in `wsidicom.codec`, encoder settings with their own transcoding mode.
- `transcoding` of `WsiDicom.save()` and of the targets also takes a `Transcoding`, and a mapping from `ImageCriteria` to settings, encoders or `Transcoding`, to transcode images differently by type, samples per pixel and bits. Images no criteria match are copied as is.
- Color images with 16 bits stored are opened, read and downsampled. Reading decoded image data from them is only supported with `as_array=True`.

### Changed

- Saving a level without the level it is downsampled from, such as `include_levels=[3]` of a slide with only a base level, writes just that level, where it previously raised `ValueError`.
- Files on s3, gcs, abfs and http file systems are read with ranged requests, so tiles and the tiles of a region are read concurrently.
- `bits` and `channels` of the encoder settings default to None, meaning not given. The properties still report 8 bits and the color channels of the format for them.
- Settings given as `transcoding` when saving are adapted to the pixel format of each image, so that for instance `Jpeg2kSettings()` encodes a 16-bit grayscale image as such, where it previously raised `ValueError`. An `Encoder` is used as it is.
- `JpegLosslessSettings` raises `ValueError` on creation for a predictor other than 1-7, including None, which previously gave JPEG Lossless SV1 (1.2.840.10008.1.2.4.70). Use 1 instead.
- `Settings.create()` for JPEG Lossless (1.2.840.10008.1.2.4.57) uses predictor 4, as predictor 1 gives SV1.
- `JpegLosslessSettings` and `JpegXlSettings` default to `Channels.RGB`. `Settings.create()` gives RGB for a lossless JPEG or JPEG XL image stated as `YBR_FULL`.
- `JpegLosslessSettings`, `JpegLsSettings`, `JpegXlSettings`, `NumpySettings` and `RleSettings` raise `ValueError` for `Channels.YBR`, as they can not store the samples as YBR.
- RLE images stated as `YBR_FULL` are not opened, as decoded samples are not color converted. This includes images written with `RleSettings(channels=Channels.YBR)`.
- Encoder settings raise `ValueError` for bits their format does not support, where it previously failed when encoding, or not at all. `bits` of `JpegSettings` is typed as 8 or 12, and of `NumpySettings` and `RleSettings` as 8 or 16.
- Pillow 10.2 or later is required, for the `keep_rgb` option that stores the samples of a JPEG as RGB.
- Encoder settings are for color only with 8 or 16 bits. They raise `ValueError` for color channels given with other bits, and when settings with other bits are adapted to a color image. Without channels given, settings with other bits are grayscale.
- Saving an image with other than 8 or 16 bits raises `ValueError`, as the bits stored of a whole slide image are 8 or 16. Such images are still opened and read.
- `add_missing_levels` and `regenerate_pyramid` of `WsiDicom.save()` default to None, following the new `Source.prefer_regenerated_pyramid`, which is false for DICOM sources.

### Fixed

- The default focal plane is the one closest to the middle of the z range, also when the lowest focal plane is not at 0.
- Images with 9-15 bits stated 8 bits allocated instead of 16.
- Color images encoded with lossless JPEG were stated as `YBR_FULL` unless `Channels.RGB` was given, though their samples are stored as RGB.
- Color images encoded with JPEG XL were stated as `YBR_FULL` unless `Channels.RGB` was given. They are now stated as RGB, the color space of the samples for lossless JPEG XL. Lossy JPEG XL stores the samples as XYB, which the codestream states, and is also stated as RGB as XYB is not a photometric interpretation of whole slide images.
- `PillowEncoder`, used when imagecodecs is not installed, stored JPEG with `Channels.RGB` as YBR while stating RGB, so that the colors were wrong when read. The samples are now stored as RGB, and the chroma subsampling is ignored, as it is with imagecodecs.
- RLE encoded with `Channels.YBR` was stated as `YBR_FULL` though the samples were stored as given, normally RGB.
- RLE and uncompressed images with 9-15 bits are no longer opened. Uncompressed ones were cut to 8 bits when read, and when levels were added to them.
- `JpegLosslessSettings` with predictor 1, the default, gave JPEG Lossless instead of SV1. So did `Settings.create()` for SV1, so that levels added to an SV1 image were written as JPEG Lossless.
- A batch read of encoded tiles that were all in the encoded frame cache sent a DICOMweb request without frame numbers. `get_tile_frames()` of the frame caches now only reads frames if any are missing.
- A frame larger than a frame cache emptied the cache. It is now not cached, and the other frames are kept.
- A tile of a DICOMweb instance read both encoded and decoded was requested twice. Decoded tiles that are cached are now read through the encoded frame cache, which then also holds the frames of those reads.

## [0.37.0] - 2026-11-20

### Added

- `kernels` extra, installing wsidicom-kernels for faster downsampling, which is then the default downsampler (`DownsamplerOption.KERNELS`).
- `WsiFile` (`WsiLevelFile`, `WsiThumbnailFile` or `WsiAssociatedFile`) describes a file of a WSI, as opened or as written.
- `FileUids.matches_concatenation()` tells if two files are parts of the same concatenation.
- `ImageData.get_tile_byte_ranges()` and `ImageData.get_frame_readers()`, for a source to tell where the encoded tiles of a plane are stored (a `TileByteRanges`) and to give a `FrameReader` for each file to read them with. Both return None by default, and the tiles are then read through the image data as before. Implemented for local DICOM files.
- `WsiDataset.get_optical_path_dataset()` returns a copy of the Optical Path Sequence item of an optical path, and `Instances.get_optical_path_datasets()` those of several optical paths.
- `Settings.max_file_handles_per_file` (default 8), the most handles open to a local file at once. A read beyond waits for a handle.
- `JpegSettings(optimize=True)` encodes with Huffman tables optimized for each tile, which makes the files smaller.
- Saving with `transcoding=JpegSettings(optimize=True)` also rewrites copied JPEG Baseline tiles with optimized Huffman tables, without changing their pixels.

### Changed

- `WsiDicom.save()` and `WsiDicom.files` return a `dict` from path to `WsiFile` instead of a list of paths. Indexing such as `files[0]` no longer works.
- `WsiDataset.as_tiled_full()` takes the optical paths as a mapping from identifier to the Optical Path Sequence item to describe the optical path with where the dataset does not.
- `FileUids` compare equal when all their UIDs are equal. Previously they compared equal only when both were parts of the same concatenation, which is now `matches_concatenation()`.
- Thumbnails without Pixel Spacing are ignored with a warning when opening, and `Thumbnail` raises `WsiDicomNoResolutionError` if created without it.
- `WsiDicom.read_encoded_tile()` reads a tile of a local DICOM file with a single read at its byte range, instead of through the level, instance and image data. Tiles to be cropped are read as before. Local files are read through a pool of file handles, so reads from several threads no longer wait for each other.
- Only DICOMweb instances cache encoded frames. `Settings.encoded_frame_cache_size` is renamed `web_encoded_frame_cache_size`.
- Assembling a region from tiles moved from `WsiInstance.get_region()` to `ImageData.get_decoded_region()`, which image data can override for more efficient reading.
- Saving with `transcoding`, the levels generated from a level that is copied are encoded with the transcoding settings rather than with the encoding of the source, if those settings can encode its pixels.
- Arrays read with `as_array=True` are read-only. They could share memory with a cached tile, so writing into one changed what later reads returned. Copy the array to modify it.
- `save()` takes `transcoding_mode` instead of `force_transcoding`. `TranscodingMode.ALWAYS` replaces `force_transcoding=True`, and the new `TranscodingMode.WHEN_REQUIRED` transcodes only images that must be encoded, copying the others in their own transfer syntax.

### Removed

- Support for Python 3.11. wsidicom requires Python 3.12 or later.

### Fixed

- `WsiInstance.create_label()` and `WsiInstance.create_instance()` changed the base dataset they were given into the new instance's dataset. With `WsiDicom.save(label=...)` on a source whose base dataset is the base level's dataset (such as a wsidicomizer source), the base level was then written as a label; instances created from one shared base dataset overwrote each other. Both now use a copy.
- Saving a level whose optical paths are stored in separate instances, one per optical path, wrote an instance that described only one of them, so it reopened with a single optical path.
- `WsiDicom.files` listed files left out for not belonging to the slide.
- Files whose Extended Offset Table Lengths state an odd frame length failed to open with "Invalid frame length" (#240).
- Extended Offset Table Lengths are written without the byte an odd frame is padded with, as the standard specifies.
- Saving a pyramid level whose instances differ in transfer syntax, photometric interpretation, bits stored, extended depth of field or focus method wrote them into the same instance, described as the first of them. They are now written to separate instances. Labels and overviews whose instances differ only in bits stored are now also written to separate instances.
- Encoding pixels that are not contiguous in memory, such as a tile decoded from RLE or a cropped tile, failed with the imagecodecs JPEG encoder and the pylibjpeg-openjpeg JPEG 2000 encoder. Transcoding RLE images to JPEG therefore failed.
- Saving with `transcoding` a pyramid whose levels use different transfer syntaxes transcoded or copied every level as the base level was, so a level could be transcoded needlessly or left in another transfer syntax. Each level is now transcoded only if its own transfer syntax differs.
- Levels generated when saving from a level that is copied rather than transcoded kept the lossy compression ratio and method of that level, though their tiles are downsampled and encoded again. They now state their own.
- Saving a pyramid whose levels use different transfer syntaxes, without transcoding, wrote every level with the base level's transfer syntax, so the other levels were labelled with the wrong encoding.
- Code values that Code Value (SH, at most 16 characters) cannot hold, such as SNOMED CT extension concept ids or URN and URL codes, are written as Long Code Value or URN Code Value. Previously such a code made writing metadata fail, and a graphical annotation wrote it as an invalid Code Value. Codes are also read from whichever of the three attributes holds the value, so codes with only Long Code Value or URN Code Value no longer fail to read.
- Reading a tile one past the last column or row served another tile instead of raising `WsiDicomOutOfBoundsError`.

## [0.36.1] - 2026-09-28

### Fixed

- Writing an optical path raised `TypeError` when an objective stated no lenses, or a light path or image path filter stated no filters, such as an objective with only a power or a filter with only a pass band.

## [0.36.0] - 2026-09-28

### Added

- `Settings.dicom_value_validation`, whether to check that the values wsidicom writes conform to their DICOM value representation. `written`, the default, checks what wsidicom builds from the metadata; `none` checks nothing. Values carried over from a source file are left alone, and pydicom's global validation mode is never used or modified.
- `Image.content_datetime`, when the pixel data of an image was created, read and written as `Content Date` and `Content Time`. A dataset holding a date with no time is read at midnight, both attributes being Type 1 for a whole slide image.

### Changed

- Parsing of a non-WSI file, or a file with an unsupported image type, is now aborted earlier.
- Opening a sparse image is now faster and holds less memory. `PerFrameFunctionalGroupsSequence` is read when a frame of the instance is read rather than when the instance is opened, and reading it no longer creates a pydicom `Sequence`. The `Dataset` no longer holds the sequence.
- Building the frame index of an image with an offset table is faster. The table is parsed in one pass rather than one frame at a time, and an extended offset table takes its frame lengths from `Extended Offset Table Lengths` rather than deriving them from the distance between offsets.
- Opening an image without an offset table is now faster, as pixel data is read in blocks rather than one frame at a time.
- ICC profiles in `OpticalPathSequence` are now deferred on open.
- Faster opening of files with undefined length sequences. Top level sequences that are not needed for opening, such as `Specimen Description Sequence`, `Acquisition Context Sequence` and `Dimension Organization Sequence`, are now skipped instead of parsed, and read when needed. Defined length sequences are not affected, as pydicom already defers parsing them. Neither are private sequences in implicit VR files.
- wsidicom logs through a logger per module rather than the root logger, so `logging.getLogger("wsidicom")` controls the package and a single module can be silenced on its own.

### Fixed

- A pyramid or overview with no optical paths was written without `Optical Path Sequence`, which is Type 1 and has to be there holding at least one item. Both now fall back to a single default optical path, as a label already did.
- Reading the z offset of an image whose `Total Pixel Matrix Origin Sequence` is present but holds no item raised `IndexError` instead of falling back to the shared functional groups.
- Saving metadata onto an instance rebuilt every attribute from its tag, so an attribute written as one of two value representations, such as `Smallest Image Pixel Value`, got the literal `US or SS` rather than the one it was read as. The elements are now carried over as they are.
- `Pixel Spacing` was written and read by the metadata schema as the column spacing before the row spacing, the opposite of what DICOM states, so a spacing that was not square came out with its axes swapped. `WsiDataset` already wrote them in the stated order.
- `truncate_long_dicom_strings_on_validation_error` was gated on `pydicom.settings.writing_validation_mode`, which does not govern value validation, so the truncation only ever ran when something else had set that mode. It no longer depends on pydicom's global state.
- `Jpeg2kSettings` and `HTJpeg2000Settings` raised `TypeError` on a bare float compression level, which is both the documented type and what the encoders take. `levels` is now typed `float | Sequence[float]`.
- `Extended Offset Table Lengths` was written as the distance from one frame to the next, eight bytes more than the frame itself, so a reader that trusts the stated lengths read past the end of every frame.
- A DICOM-TIFF dual file whose `TileOffsets` and `TileByteCounts` hold a different number of entries had the longer silently truncated to the shorter. Such a file is now read from the pixel data instead.
- A basic or extended offset table whose first item was not at offset 0 raised `ValueError`, and one shorter than a single entry raised `struct.error`. Both are now `WsiDicomFileError`.
- Reading a frame by an index below the first frame a file holds returned the last frame of that file, as a negative index reads from the end of the frame index rather than being rejected. Such an index now raises `WsiDicomOutOfBoundsError`, as does one past the last frame, which raised `IndexError`. Neither is reachable through `WsiDicom.open`.
- A point index or annotation index of zero or less in an annotation instance - both lists are one-based in DICOM - became a negative index, so a polyline or polygon came back with the wrong points and no error at all, and a measurement given such an index was attached to an annotation that does not exist and was dropped. Both lists are now validated when read.
- Searching for instances over DICOMweb reported any error other than `400 Bad Request` as a `KeyError` naming the status code, hiding the `HTTPError` it came from, and a status code the standard library does not know, or an error carrying no response, raised `ValueError` or `AttributeError`. An error that cannot be worked around is now raised as the `HTTPError` it is.
- `WsiDicom.clear_cache` and `Source.clear_cache` emptied the frame caches without resetting the size they account for, so a cache that had filled up stayed at its limit with nothing in it and evicted every frame put in from then on, leaving the caches unable to hold anything for the rest of the process.
- Storing a frame in a cache under a key already held there added its size without discounting the size of the entry it replaced, so the caches gradually accounted for more than they held and evicted early. Replacing an entry now also counts as a use of it, so it is evicted no sooner than a newly stored one.
- Image data were identified in the shared frame caches by `id()`, which is reused once an object is collected, so an image data created after another had been collected could be served that other one's frames. Each image data is now given an id of its own that is never reused. This is not reachable through `WsiDicom.open`, but is from a `Source` that creates image data on demand.
- Reading a DICOM-TIFF dual file set Pillow's `Image.MAX_IMAGE_PIXELS` to `None` while parsing the tiff tags, disabling decompression bomb protection for every Pillow decode in the process rather than only for wsidicom's. The tags are now read from the image file directory alone, without opening the file as an image, so the limit is never changed.
- `Series Description` was written as `LT` and `Image Comments` as `LO`, the opposite of the value representations those attributes have, so a long series description was written over-length rather than truncated and image comments were cut to 64 characters where `LT` allows 10240.
- The scheme version of a code was both written and read as `CodeSchemeVersion`, which is not the keyword of a DICOM attribute, so `Coding Scheme Version` was never written and a code read from a dataset that states one came back without it.

## [0.35.0] - 2026-08-15

### Added

- Keyword-only `settings` parameter on `WsiDicom.open`, `open_dicomdir` and `open_web`, taking a `Settings` used for that slide instead of the process-wide default.
- `use_settings`, a context manager that applies a `Settings` to a block of code.
- `set_default_settings` to change the process-wide default settings.
- `concatenation` parameter on `WsiDicom.save`: `ConcatenationByFrames(n)` or `ConcatenationByBytes(size)` splits each pyramid level into concatenated SOP Instances of at most `n` frames, or `size` bytes of encapsulated pixel data (`size` also accepts a binary suffix string, e.g. `"100M"`, `"2G"`).
- `concatenation_uid` and `concatenation_source_uid` roles on `UidGenerator`.
- `institution_name` on `ContributingEquipment`, written as `InstitutionName` (0008,0080) in the Contributing Equipment Sequence.
- `OpticalPath.validate_icc_profile()`, returning the DICOM conformance problems (per PS3.3 C.11.15.1.1) with the embedded ICC profile, or an empty list if it is conformant or missing.

### Removed

- The mutable `settings` global (`settings.<field> = ...`). Change the process-wide default with `set_default_settings(Settings(...))` instead.
- `WsiDicom.open_streams`. Opening a whole WSI from raw seekable streams is not feasible at typical slide sizes (100 MB–5 GB); use `WsiDicom.open` with an fsspec URL instead, implementing a small custom filesystem for stores fsspec doesn't cover so reads stay lazy. See the README.

### Changed

- Writing an optical path whose embedded ICC profile is not DICOM-conformant (per PS3.3 C.11.15.1.1) now logs a warning; the profile is still written unchanged.
- `WsiDicom.save` refuses an output path that holds files already, or that is not a folder, instead of writing the instances alongside whatever is there. An empty folder is accepted and one that does not exist is created, as before.
- `WsiDicom.save` now supports pyramids whose levels have differing focal planes or optical paths (e.g. fewer focal planes on downsampled levels), previously rejected with `NotImplementedError`. Each level's instances take the focal planes and optical paths of the source level they are read from or downsampled from, so no uniform-membership across levels is required.

### Fixed

- Paths on an fsspec filesystem lost their protocol: `WsiDicom.save` returned the written instances as local paths and created the output folder under the current drive instead of at the given path, and `WsiDicom.files` named local files that do not exist. Local paths are now also made absolute, when reading as well as when writing.
- `file_options` were passed on to the opening of each file as well as to the filesystem, where fsspec forwards unknown keyword arguments to the backend. On S3 they became request parameters, so the documented `file_options={"s3": {"anon": True}}` failed on the first request. They now configure the filesystem only.
- `file_options` were not applied to the paths returned by `WsiDicom.save`, so they could not be opened as returned, nor to a label given to it as a path. A path given as a `UPath` is now written to with its own filesystem configuration, as it was already read with.
- Writing an instance to an fsspec output path failed when its basic offset table overflowed and it was rewritten with an extended offset table.
- The default sRGB ICC profile inserted into generated DICOM now declares the DICOM-required Input Device class (`scnr`) instead of the Display class (`mntr`) that lcms produces, per PS3.3 C.11.15.1.1. Only the class signature changes; the colorimetry is unchanged.
- A Specimen Description that does not state where a sample came from was dropped when read, leaving the slide with no samples, and could not be serialized to json. Both come of the sampling such a description parses into, which has no method and was not counted among the samplings done on the specimen.

## [0.34.0] - 2026-07-17

### Added

- `as_array` parameter on `WsiDicom.read_region`, `read_region_mm`, `read_region_mpp`, `read_tile`, `read_thumbnail`, `read_label` and `read_overview`, returning the pixels as a numpy array instead of a Pillow image, typically faster.
- `opencv` optional extra. When installed, downsampling can run on OpenCV (`Cv2Downsampler`), typically faster than Pillow, producing bit-identical output for the two filters it handles: `INTER_AREA` matches Pillow's BOX at the exact-2x pyramid reduce, and `INTER_NEAREST_EXACT` matches NEAREST. Selected by the new `settings.preferred_downsampler` (a `DownsamplerOption`, or its string value `"opencv"`/`"pillow"`, or `None` to pick the best available).
- `settings.pyramid_resampling_filter` (default BOX), the filter used to generate pyramid levels, separate from `settings.resampling_filter` (reads).
- `read_executor` parameter on `WsiDicom.open`, `open_dicomdir`, `open_streams`, and `open_web`: an optional shared, thread-based executor reused across region reads. When supplied, reads parallelize across it by default (pass `threads=1` to a read to opt out).
- `threads` parameter on `read_thumbnail`, controlling how many worker threads the read fans its tile fetches across (matching `read_region`).

### Changed

- imagecodecs is now preferred over Pillow when both can decode a transfer syntax (`settings.preferred_decoder` still overrides).
- `settings.pillow_resampling_filter` is renamed to `settings.resampling_filter`, now applies to reads only and is a backend-neutral `ResampleFilterOption` enum instead of Pillow's `Image.Resampling`.
- `settings.preferred_decoder` is now a `DecoderOption` enum rather than a plain string (the string name is still accepted).

### Fixed

- Generated pyramid levels (`add_missing_levels`, `regenerate_pyramid`) mishandled partial edge blocks: with the default resampling filter the written frame was smaller than the `Rows`/`Columns` declared in the dataset, and with a non-commuting filter the block was stretched to fill the tile. The block is now halved by exactly 2x and padded to a full tile with the background color.
- Generating a level more than one downsample step above the level it derives from failed, which could happen when regenerating a pyramid with non-consecutive levels, or when `include_levels` omitted the level below a generated one. The levels in between are now built to bridge the cascade: downsampled and cascaded, but not encoded or written.

## [0.33.1] - 2026-07-10

### Fixed

- Non-label instances no longer emit a Slide Label module missing the required Type 2 `BarcodeValue`. `LabelText` and `BarcodeValue` are now written together when either is set (the unset one empty), and omitted only when both are empty.

## [0.33.0] - 2026-07-10

### Added

- `OpticalPath.add_color_space_from_icc()` returns a copy with `color_space` populated from the embedded ICC profile's profile description.
- `ContributingEquipment` metadata model (`ContributingEquipmentSequence`, `(0018,A001)`) with `purpose` (`ContributingEquipmentPurposeCode`, CID 7005), `manufacturer`, `model_name`, `software_versions`, `description`, and `contribution_datetime`. Exposed as `WsiMetadata.contributing_equipment` and loaded/dumped for both DICOM and JSON, so equipment that contributed to an instance (e.g. a format converter) is available as structured metadata.

### Changed

- DICOM `CS` (Code String) attributes are now coerced to the CS character repertoire on serialization: uppercased with any character outside `A-Z`, `0-9`, space and underscore replaced by `_`.
- The default `OpticalPathIdentifier` now starts at `1` instead of `0`, following the DICOM convention of 1-based indexing.
- The generated default sRGB ICC profile is now reproducible. Previously `ImageCms.createProfile` stamped the current time into the profile header, so identical inputs produced byte-different output; the header creation date is now zeroed.

## [0.32.1] - 2026-06-24

### Fixed

- `ContentDate`/`ContentTime` are now written from the image `acquisition_datetime` (mirroring `AcquisitionDateTime`).

## [0.32.0] - 2026-06-24

### Added

- `OpticalPath.color_space` maps to the DICOM `ColorSpace` attribute (0028,2002) in the Optical Path Sequence.
- `WsiDicom.save()` gained an `instance_split` parameter (`InstanceSplit` flag) controlling how optical paths and focal planes are split across output instances: all combined into one instance per pyramid level (`InstanceSplit.NONE`, default), one instance per focal plane (`InstanceSplit.FOCAL_PLANE`), one per optical path (`InstanceSplit.OPTICAL_PATH`), or both. Unequally-spaced focal planes and sparse (optical path × focal plane) grids are always split as needed to produce valid `TILED_FULL` instances.
- `WsiDicom.save()` gained a `regenerate_pyramid` parameter. When `True`, only the base level is read from the source and every other written level is re-derived by downsampling from the base instead of being read from the source's stored pyramid. Orthogonal to `add_missing_levels`: combine the two to rebuild a complete pyramid up to the single tile level, e.g. to replace a source's stored levels with consistently downsampled ones. The base level must be among the selected `include_levels`.

### Changed

- `InstanceNumber` now starts at 1 instead of 0, following the DICOM convention of 1-based indexing.
- The default ICC profile inserted by `WsiDicom.save()` is now labelled with `ColorSpace` `SRGB`, since it describes the sRGB color space.

### Fixed

- Passed-through (non-transcoded) instances now declare their original transfer syntax in the file meta instead of the fallback encoder's. Previously, when the source's native transfer syntax differed from the encoder's (e.g. JPEG 2000 tiles passed through with a default JPEG encoder), the file was written with the encoder's transfer syntax while carrying the original frames, producing non-conformant DICOM.
- The file creation timestamp is now written as `InstanceCreationDate`/`InstanceCreationTime` instead of `ContentDate`/`ContentTime`. `ContentDate`/`ContentTime` are no longer overwritten with the creation time and reflect the source image content.
- Written datasets now declare `SpecificCharacterSet` (defaults to `ISO_IR 192`/UTF-8), so non-ASCII metadata such as ideographic/phonetic `PatientName` groups is encoded correctly instead of being corrupted or failing to write. A `SpecificCharacterSet` already present in the supplied metadata is respected.
- `PillowDecoder` and `ImageCodecsDecoder` now honor a `PhotometricInterpretation` of `RGB` when decoding baseline JPEG frames that store RGB samples without signalling RGB in the stream (no Adobe APP14 marker and no `R`, `G`, `B` component ids). Such frames are decoded as RGB instead of being misinterpreted as YCbCr and producing wrong colors.
- Optical path identifiers are now read in the order of the items in the Optical Path Sequence (DICOM PS3.3 C.7.6.17.3), which defines the optical path frame order for `TILED_FULL`. Previously they were read in an arbitrary set order, which could attribute frames to the wrong optical path in instances with multiple optical paths (non-deterministically between processes).

## [0.31.0] - 2026-06-17

### Added

- Improved control of uid generation by use of an user-supplied `UidGenerator` (abstract) or `CallableUidGenerator` (default implementation).
- `WsiDicom.save()` can rewrite the output metadata via a `metadata` parameter. With `replace_metadata=True` (default) the output datasets are rebuilt from the supplied `WsiMetadata` together with the technical attributes of the source image data, so attributes not modeled by the metadata schema (e.g. private tags) are dropped; with `replace_metadata=False` the metadata is instead overlaid on the source datasets, preserving any attributes it does not set. A default ICC profile is inserted when the standard requires one (Photometric Interpretation not MONOCHROME2) and none is present in the metadata.

### Changed

- Pyramid writing now runs as a multi-threaded pipeline (source read → downsample → encode → write). An error in any stage aborts the save promptly and re-raises the original exception.
- Relaxed the `imagecodecs` optional dependency upper bound from `<2025.0.0` to unbounded.
- Default UID generation by `Study.default_uid`, `Series.default_uid`, `SlideSample.default_uid`, `WsiMetadata.default_frame_of_reference_uid`, and `WsiMetadata.default_dimension_organization_uids` have been removed.
- Serializing a `WsiMetadata` (or its sub-models) to DICOM no longer silently mints UIDs for unset fields. `StudyInstanceUID`, `SeriesInstanceUID`, `FrameOfReferenceUID`, `DimensionOrganizationSequence`, `SpecimenDescriptionSequence`, `SpecimenUID`, and `PyramidUID` raise `ValidationError` on dump when their source field is `None`/empty.

### Fixed

- `add_missing_levels=True` in `WsiDicom.save()` now respects `include_levels`.

## [0.30.0] - 2026-05-22

### Added

- `ImageCoordinateSystem.default_for()` for creating a default image coordinate system for a given rotation and image type, placing the image at the matching corner of a standard slide. Optional slide-size parameters support non-standard (e.g. large-format) slides.

### Changed

- `ImageType` is now exported from `wsidicom.metadata` instead of `wsidicom.instance`.
- `WsiDataset.is_supported_wsi_dicom()` now rejects a dataset up front when it is missing any attribute the library dereferences while opening an instance (identity, image/tile geometry, and pixel format). Previously such datasets passed the check and failed later with an `AttributeError`.

### Removed

- `settings.strict_attribute_check`. It defaulted to disabled and, when enabled, only enforced a handful of volume-image attributes; the required-attribute check is now always applied (see Changed).
- `WsiDicomRequirementError`, which was only raised by the removed attribute-requirement machinery. `WsiDicomStrictRequirementError` is unchanged (still used by `strict_uid_check`).

## [0.29.1] - 2026-04-21

### Fixed

- Memory leak from `lru_cache` on instance methods (metadata, file readers, and tile-index lookups) keeping opened files alive for the lifetime of the process; these caches are now per-instance and released with the instance.

## [0.29.0] - 2025-12-09

### Added

- Parameter `crop_to_image_boundary` to `read_tile()` and `read_encoded_tile()` to allow control of if the tile should be cropped to the image boundary (default, old behavior) or not.
- Parameter `force_transcoding` to `save()` to control if transcoding should be forced when the image data transfer syntax is the same as the transfer syntax in the `transcoding` parameter.

### Fixed

- Corrected errors in `HTJpeg2000Settings` (@HarmvZ)

### Changed

- Change from poetry to uv.

## [0.28.1] - 2025-09-30

### Fixed

- Correct default origin positions for label instances.

## [0.28.0] - 2025-09-29

### Added

- `Pyramid` and `Overview` metadata classes to describe pyramid and overview specific metadata.
- Additional fields to `Label` metadata class to describe label instance metadata.
- Fields `description` and `body_part_examined` to `Series` metadata and `comments` to `Patient` metadata.
- Support for JPEG XL.

### Changed

- Moved `image` and `optical_paths` from `WsiMetadata` to `Pyramid`. The same metadata is thus now located under at `pyramid.image` and `pyramid.optical_paths`.

### Fixed

- Corrected `vr` for `PixelData` element from `OB` to `OW` when writing non-encapsulated pixel data.
- Resetting `LossyImageCompressionRatio` and `LossyImageCompressionMethod` when creating scaled image data.

## [0.27.1] - 2025-05-15

### Fixed

- Offsets for focal planes in `TILED_FULL` images where the offset is stored in `TotalPixelMatrixOriginSequence`.
- Improved rounding of focal planes in `TILED_FULL` images.
- Sort list of available focal planes.

## [0.27.0] - 2025-04-25

### Changed

- Changed default for `Label.label_in_overview_image` from `False` to `True` to reflect the DICOM standard.
- Use imaged size from image data when setting `ImagedVolumeWidth` and `ImagedVolumeHeight`in `WsiDataset.create_instance_dataset()` instead of deriving from image size and pixel spacing, in order to get same value for all levels.

### Fixed

- Missing modality for saved annotation files.

## [0.26.0] - 2025-03-29

### Added

- Parameter `include_thumbnails` to `save()` to optionally exclude saving thumbnail instances.

### Fixed

- Raise exception if thumbnail image lacks pixel spacing.

## [0.25.0] - 2025-03-13

### Added

- Metadata fields `comments` to `Image` and `description` to `Study`.

### Changed

- Size restriction of frame cache changed from number of frames to byte size, with a default of 100 MB.

## [0.24.0] - 2025-01-30

### Added

- Support for using instances of `THUMBNAIL` image flavor. If found these are grouped together with the corresponding pyramid, and possible used as image data in `read_thumbnail`.

### Fixed

- Setting of `LossyImageCompression`, `LossyImageCompressionRatio`, and `LossyImageCompressionMethod` when image data requires transcoding.

## [0.23.0] - 2025-01-29

### Added

- Configuration `level_scale_tolerance` for setting the tolerance when assigning pyramid levels.
- Added `ImageData` property `thread_safe` to indicate if image data can be accessed in multiple threads.

### Changed

- Use provided filesystem when opening files from UPath.
- Changed to absolute tolerance instead of relative tolerance when determining if pyramid levels are dyadic to the base level.
- Somewhat faster sequence parsing.
- Replaced `ImageData` abstract property `lossy_compressed`, returning a boolean, with `lossy_compression`, returning a list of compression methods and ratios.

### Fixed

- Returning proper value for WsiDataset property `ext_depth_of_field_plane_distance`.

## [0.22.0] - 2024-11-22

### Added

- Cache for compressed and decompressed tiles.
- Setting `strict_tile_size_check`, defaulting to `True`, to enable parsing of levels with  different tile size.

### Changed

- Default to placing the image at the middle of the slide if no `TotalPixelMatrixOriginSequence` is set when producing DICOM metadata .
- Use Unix epoch as default datetime when producing DICOM metadata.
- Group instances to pyramids with a configurable threshold to allow small differences in `TotalPixelMatrixOriginSequence`.

### Fixed

- Parsing of native pixel data with padded length.
- Check for supported transfer syntax when DICOMWeb client returns an iterable of frames.
- Fix for order of transfer syntax to check.
- Use `ImageType` `DERIVED` instead of `ORIGINAL` when saving resampled volume instances.
- Thread-safe parsing of pixel data frame index.

## [0.21.4] - 2024-10-30

### Fixed

- Loading of files with missing TotalPixelMatrixOriginSequence.

## [0.21.3] - 2024-10-28

### Fixed

- Missing `WholeSlideMicroscopyImageFrameTypeSequence` in produced DICOM dataset for some image types.
- Do not insert empty `ContainerComponentSequence` and `PrimaryAnatomicStructureSequence` into produced DICOM dataset.
- Only insert `SpacingBetweenSlices` into produced DICOM dataset if multiple focal planes.
- Prefer use of `ZOffsetInSlideCoordinateSystem` in main DICOM dataset to attribute in `SharedFunctionalGroupsSequence`/`PlanePositionSlideSequence`.

## [0.21.2] - 2024-10-21

### Fixed

- Unpinned requirement for numpy to support numpy 2.

## [0.21.1] - 2024-10-17

### Fixed

- Restricted imagecodecs to exclude version 2024.9.22 due failing bug when encoding jpeg.

## [0.21.0] - 2024-10-08

### Added

- Support for pydicom 3.0. This requires Python >3.10.

### Removed

- Support for Python 3.9.
- Support for pydicom <3.

### Fixed

- Missing support for using fsspec in some methods.

## [0.20.6] - 2024-09-12

### Fixed

- Fixed version of pydicom to <3.0 to avoid breaking changes.

## [0.20.5] - 2024-07-25

### Fixed

- Removed debug printing.

## [0.20.4] - 2024-03-25

### Fixed

- Error when calculating downscaled image size causing `save()` with `add_missing_levels` to fail.
- Missing sort when creating new pyramid levels, causing new levels to be created from a to high resolution level.

## [0.20.3] - 2024-03-20

### Fixed

- Missing handling of pyramid index when creating `WsiInstance` using `create_instance()`.

## [0.20.2] - 2024-03-18

### Fixed

- Fixed handling of string values longer than allowed by value representation.
- Corrected staining substances to be either a single string or a list of codes instead of a list of strings or codes.
- Added `allow_none` for json metadata fields where it was missing.
- Do not add empty `CodingSchemeVersion` to concept code name.

## [0.20.1] - 2024-02-22

### Fixed

- Changed default for parameter `source_owned` in `__init__` of `WsiDicom` to be True, to by default close opened file handles.

## [0.20.0] - 2024-02-21

### Added

- Support for opening files using fsspec.
- Support for reading tile offset from TIFF tags if dual DICOM TIFF file.

### Fixed

- Matching of slide uids between groups when validating opened instances.
- Handling of missing dataset values if no default value.
- Wrong concept name used when serializing and deserializing DICOM specimen samplings.

## [0.19.1] - 2024-02-14

### Fixed

- Correct handling of missing image coordinate system when loading metadata.

## [0.19.0] - 2024-02-12

### Added

- Support for decoding HT-JPEG2000 using Pillow, imagecodecs and/or pylibjpeg-openjpeg.
- Optional codec pyjpegls for JPEG-LS support.

### Fixed

- Handling of non-conformant DICOM Web responses.

## [0.18.3] - 2024-01-22

### Fixed

- Fixed missing `levels` property.

## [0.18.2] - 2024-01-12

### Fixed

- Missing KeyError in exception catch for Pyramid.get(), that made getting image data for non-existing levels (by downscaling) not work.
- Handle loading metadata if `ExtendedDepthOfField` not set.
- Metadata for pyramid is now lazy loaded.

## [0.18.1] - 2024-01-12

### Fixed

- Missing indentation in `Patient` and `Equipment` metadata classes.

## [0.18.0] - 2024-01-12

### Added

- Models for DICOM WSI metadata.
- Serializers from DICOM WSI to and from DICOM and json.
- Support for multiple pyramids within the same slide. A pyramid must have the same image coordinate system and extended depth of field (if any). Use the `pyramid`-parameter to set the pyramid in for example `read_region()`, or use `set_selected_pyramid()` to set the pyramid to use. By default the first detected pyramid is used.
- RLE encoding using image codecs.
- JPEG 2000 encoding of lossless YBR using image codecs.

### Changed

- Levels with different extended depth of fields are no longer considered to be the same pyramid.

### Removed

- `OpticalManager`, replaced by new metadata model.

## [0.17.0] - 2023-12-10

### Added

- Option to not include label and overview in `save()`.

### Changed

- Moved option to change label from `open()` to `save()`.

## [0.16.0] - 2023-12-07

### Added

- Option to transcode when saving.
- Option to limit levels to save.
- Fallback to extended offset table if basic offset table is overflown.
- Setting for what Pillow filter to use when scaling.
- RGB support for Jpeg LS.

### Changed

- Refactored frame index reading (basic, extended, and no offset table and native pixel data) and table writing (basic and extended offset table).
- Refactored methods for getting multiple tiles for `ImageData` to make it easier to implement more efficient methods.

## [0.15.2] - 2023-12-01

### Fixed

- Pillow handling of 16 bit grayscale images as 32 bit instead of 8 bit.
- Using Pillow instead of Codec to decode frames from DICOM web, resulting in `PIL.UnidentifiedImageError` for transfer syntaxes not supported by Pillow.
- Fix decoding of non-square images with `PydicomDecoder` and `PylibjpegRleDecoder`.

## [0.15.1] - 2023-11-30

### Fixed

- Correct order of pixel spacing.
- Correct `photometric_interpretation` for `Jpeg2kSettings`
- `PillowEncoder` encoding Jpeg2000 as `Jpeg2kEncoder`.

## [0.15.0] - 2023-11-30

### Added

- Fallback to EOT when overflowing BOT.
- Use AvailableTransferSyntaxUID if provided to determine transfer syntax to use when opening DICOM Web instances.

### Fixed

- Missing empty BOT when writing EOT.
- Fixed accessing settings for PillowEncoder.

## [0.14.0] - 2023-11-29

### Added

- Support for additional transfer syntaxes both for reading and writing, using pydicom pixel handlers, (optional) image codecs, and (optional) pylibjpeg-rle.
- Additional decoders and encoders to Pillow. Decoder and encoder is selected automatically. Decoder to use can be overridden with the `preferred_decoder`-setting.
- Detection of suitable available transfer syntax when opening slide with DICOM web.
- Support for opening DICOMDIR files using `open_dicomdir()`.

### Changed

- Opening DICOM web instances in parallel. Configurable with `open_web_threads`-setting.
- `open_web()` now takes a list of requested transfer syntaxes to test if available from the server.
- When fetching multiple frames from DICOM web, fetch multiple frames per request instead of making several requests.
- Renamed `OffsetTableType` option `NONE` to `EMPTY`, and added type `NONE` for use with unencapsulated data.

### Removed

- Support for Python 3.8.

### Fixed

- Loading annotation instances using DICOM web.

## [0.13.0] - 2023-11-11

### Added

- Allow a `requests.Session` object to be passed to `WsiDicomWebClient.create_client()`.

### Changed

- Refactored `WsiDicomWebClient.__init__()` to take a `DICOMwebClient` instance, and moved the old `__init__()` method into `WsiDicomWebClient.create_client()`.
- Make some arguments optional for `WsiDicomWebClient.create_client()`.
- Removed `WsiDicomFileClient` since it is no longer needed.
- Fetching multiple frames in one request instead of one request per frame when using DICOM Web.
- Allow multiple series UIDs to be passed to `WsiDicom.open_web()`.
- Loosen UID matching to just `study_instance`.
- Require equality of 'TotalPixelMatrixOriginSequence' when matching datasets.

## [0.12.0] - 2023-10-04

### Changed

- Updated dependency of Pillow to include Pillow 10.
- Tests written as pytests instead of unittest.

## [0.11.0] - 2023-08-09

### Added

- Override image size for labels and overviews if it is likely to be wrong.

### Changed

- Use logger instead of issuing warnings.

### Fixed

- Error in documentation of read_overview() in readme.
- Spellings.

## [0.10.0] - 2023-06-01

### Added

- Support for using opened streams.

### Changed

- Consider image as full tiled if only one tile.

### Removed

- CidConceptCode.from_meaning(), use constructor with only meaning instead.

### Fixed

- Correct formatting of decimal string values when writing dataset.

## [0.9.0] - 2023-03-31

### Added

- Support for opening DICOM WSI using DICOMWeb.
- save() now takes the optional parameter add_missing_levels, that enables adding missing pyramid levels up to the single-tile level.
- read_region(), read_region_mm(), and read_region_mpp() takes an optional parameter threads, that allows multiple threads to be used for stitching together the region.

### Changed

- WsiDicom is now initialized using a Source, that is responsible for provides the instances to view.
- Saving a WsiDicom is now handled by WsiDicomFileTarget.
- Refactoring due to adding support for DICOMWeb and opening instances using Source and saving using Target.
- Frame positions and tiling for levels are now parsed lazily, e.g. on first tile access.

### Removed

- The construct_pyramid() method of the Levels-class has been removed in favour of the add_missing_levels-parameter in save()

## [0.8.0] - 2023-03-21

### Added

- Set TotalPixelMatrixOriginSequence and ImageOrientationSlide from ImageOrigin object.

## [0.7.0] - 2023-02-13

### Added

- Parameter to change label to given image.

### Changed

- Label and overview series can now be None.

## [0.6.0] - 2023-01-24

### Changed

- Raise WsiDicomNotFoundError if no files found for open().
- Added Python 3.11 as supported version.

## [0.5.0] - 2022-12-13

### Added

- Method to center-zoom a Region or RegionMm.

### Changed

- Do not use threads in method WsiDicomFileWriter._write_pixel_data() if only one worker.

## [0.4.0] - 2022-06-30

### Added

- Focal planes are considered equal if configurable within threshold distance, see config.focal_plane_distance_threshold
- Option to read region defined in slide coordinate system for get_region_mm().

### Changed

- Default chunk size for saving is now set to 16 tiles.
- Drop support for python 3.7.

### Fixed

- Focal planes are now written to file in correct order.

## [0.3.2] - 2022-05-08

### Fixed

- Fix version in __init__.py.

## [0.3.2] - 2022-05-08

### Fixed

- Fix version in __init__.py

## [0.3.1] - 2022-05-04

### Fixed

- Order of parameters for ConceptCode matches pydicom Code.

## [0.3.0] - 2022-04-20

### Added

- Simple check for if DICOM WSI is formatted for fast viewing (WsiDicom.ready_for_viewing()).
- __version__ added.

### Changed

- Action for downloading test data.
- Do not set pydicom configuration parameters.

### Fixed

- Use correct data type for 32 bit integer in numpy arrays.
- Fix check for if focal planes are sparse.

## [0.2.0] - 2022-02-14

### Added

- Configuration through global variable settings.
- Relaxed requirements for some DICOM attributes.
- Writing BOT and EOT, and reading EOT.
- Pyramid creation.

### Changed

- save() converts the dataset to TILED_FULL.

### Removed

- Using null path as output path for save().

### Fixed

- Fix NumberOfFrames when saving.

## [0.1.0] - 2021-11-26

### Added

- Initial release of wsidicom

[Unreleased]: https://github.com/imi-bigpicture/wsidicom/compare/v0.37.0..HEAD
[0.37.0]: https://github.com/imi-bigpicture/wsidicom/compare/v0.36.1..v0.37.0
[0.36.1]: https://github.com/imi-bigpicture/wsidicom/compare/v0.36.0..v0.36.1
[0.36.0]: https://github.com/imi-bigpicture/wsidicom/compare/v0.35.0..v0.36.0
[0.35.0]: https://github.com/imi-bigpicture/wsidicom/compare/v0.34.0..v0.35.0
[0.34.0]: https://github.com/imi-bigpicture/wsidicom/compare/v0.33.1..v0.34.0
[0.33.1]: https://github.com/imi-bigpicture/wsidicom/compare/v0.33.0..v0.33.1
[0.33.0]: https://github.com/imi-bigpicture/wsidicom/compare/v0.32.1..v0.33.0
[0.32.1]: https://github.com/imi-bigpicture/wsidicom/compare/v0.32.0..v0.32.1
[0.32.0]: https://github.com/imi-bigpicture/wsidicom/compare/v0.31.0..v0.32.0
[0.31.0]: https://github.com/imi-bigpicture/wsidicom/compare/v0.30.0..v0.31.0
[0.30.0]: https://github.com/imi-bigpicture/wsidicom/compare/v0.29.1..v0.30.0
[0.29.1]: https://github.com/imi-bigpicture/wsidicom/compare/v0.29.0..v0.29.1
[0.29.0]: https://github.com/imi-bigpicture/wsidicom/compare/v0.28.1..v0.29.0
[0.28.1]: https://github.com/imi-bigpicture/wsidicom/compare/v0.28.0..v0.28.1
[0.28.0]: https://github.com/imi-bigpicture/wsidicom/compare/v0.27.1..v0.28.0
[0.27.1]: https://github.com/imi-bigpicture/wsidicom/compare/v0.27.0..v0.27.1
[0.27.0]: https://github.com/imi-bigpicture/wsidicom/compare/v0.26.0..v0.27.0
[0.26.0]: https://github.com/imi-bigpicture/wsidicom/compare/v0.25.0..v0.26.0
[0.25.0]: https://github.com/imi-bigpicture/wsidicom/compare/v0.24.0..v0.25.0
[0.24.0]: https://github.com/imi-bigpicture/wsidicom/compare/v0.23.0..v0.24.0
[0.23.0]: https://github.com/imi-bigpicture/wsidicom/compare/v0.22.0..v0.23.0
[0.22.0]: https://github.com/imi-bigpicture/wsidicom/compare/v0.21.4..v0.22.0
[0.21.4]: https://github.com/imi-bigpicture/wsidicom/compare/v0.21.3..v0.21.4
[0.21.3]: https://github.com/imi-bigpicture/wsidicom/compare/v0.21.2..v0.21.3
[0.21.2]: https://github.com/imi-bigpicture/wsidicom/compare/v0.21.1..v0.21.2
[0.21.1]: https://github.com/imi-bigpicture/wsidicom/compare/v0.21.0..v0.21.1
[0.21.0]: https://github.com/imi-bigpicture/wsidicom/compare/v0.20.6..v0.21.0
[0.20.6]: https://github.com/imi-bigpicture/wsidicom/compare/v0.20.5..v0.20.6
[0.20.5]: https://github.com/imi-bigpicture/wsidicom/compare/v0.20.4..v0.20.5
[0.20.4]: https://github.com/imi-bigpicture/wsidicom/compare/v0.20.3..v0.20.4
[0.20.3]: https://github.com/imi-bigpicture/wsidicom/compare/v0.20.2..v0.20.3
[0.20.2]: https://github.com/imi-bigpicture/wsidicom/compare/v0.20.1..v0.20.2
[0.20.1]: https://github.com/imi-bigpicture/wsidicom/compare/v0.20.0..v0.20.1
[0.20.0]: https://github.com/imi-bigpicture/wsidicom/compare/v0.19.1..v0.20.0
[0.19.1]: https://github.com/imi-bigpicture/wsidicom/compare/v0.19.0..v0.19.1
[0.19.0]: https://github.com/imi-bigpicture/wsidicom/compare/v0.18.3..v0.19.0
[0.18.3]: https://github.com/imi-bigpicture/wsidicom/compare/v0.18.2..v0.18.3
[0.18.2]: https://github.com/imi-bigpicture/wsidicom/compare/v0.18.1..v0.18.2
[0.18.1]: https://github.com/imi-bigpicture/wsidicom/compare/v0.18.0..v0.18.1
[0.18.0]: https://github.com/imi-bigpicture/wsidicom/compare/v0.17.0..v0.18.0
[0.17.0]: https://github.com/imi-bigpicture/wsidicom/compare/v0.16.0..v0.17.0
[0.16.0]: https://github.com/imi-bigpicture/wsidicom/compare/v0.15.2..v0.16.0
[0.15.2]: https://github.com/imi-bigpicture/wsidicom/compare/v0.15.1..v0.15.2
[0.15.1]: https://github.com/imi-bigpicture/wsidicom/compare/v0.15.0..v0.15.1
[0.15.0]: https://github.com/imi-bigpicture/wsidicom/compare/v0.14.0..v0.15.0
[0.14.0]: https://github.com/imi-bigpicture/wsidicom/compare/v0.13.0..v0.14.0
[0.13.0]: https://github.com/imi-bigpicture/wsidicom/compare/v0.12.0..v0.13.0
[0.12.0]: https://github.com/imi-bigpicture/wsidicom/compare/v0.11.0..v0.12.0
[0.11.0]: https://github.com/imi-bigpicture/wsidicom/compare/v0.10.0..v0.11.0
[0.10.0]: https://github.com/imi-bigpicture/wsidicom/compare/v0.9.0..v0.10.0
[0.9.0]: https://github.com/imi-bigpicture/wsidicom/compare/v0.8.0..v0.9.0
[0.8.0]: https://github.com/imi-bigpicture/wsidicom/compare/v0.7.0..v0.8.0
[0.7.0]: https://github.com/imi-bigpicture/wsidicom/compare/v0.6.0..v0.7.0
[0.6.0]: https://github.com/imi-bigpicture/wsidicom/compare/v0.5.0..v0.6.0
[0.5.0]: https://github.com/imi-bigpicture/wsidicom/compare/v0.4.0..v0.5.0
[0.4.0]: https://github.com/imi-bigpicture/wsidicom/compare/v0.3.2..v0.4.0
[0.3.2]: https://github.com/imi-bigpicture/wsidicom/compare/v0.3.1..v0.3.2
[0.3.1]: https://github.com/imi-bigpicture/wsidicom/compare/v0.3.0..v0.3.1
[0.3.0]: https://github.com/imi-bigpicture/wsidicom/compare/v0.2.0..v0.3.0
[0.2.0]: https://github.com/imi-bigpicture/wsidicom/compare/v0.1.0..v0.2.0
[0.1.0]: https://github.com/imi-bigpicture/wsidicom/tree/refs/tags/v0.1.0
