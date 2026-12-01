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

from pathlib import Path

import numpy as np
import pytest
from decoy import Decoy
from pydicom import Dataset

from tests.conftest import SyntheticImageData
from wsidicom import WsiDicom
from wsidicom.codec import Encoder, JpegSettings
from wsidicom.instance import WsiInstance
from wsidicom.metadata import ImageType
from wsidicom.source import Source

IMAGE_SIZE = 1024
"""Width and height of the base level, which with 128 pixel tiles gives 4 levels."""


@pytest.fixture
def source(decoy: Decoy, main_dataset: Dataset, preferred: bool) -> Source:
    """Return a source with a white base level and a black level 1.

    Parameters
    ----------
    decoy: Decoy
        Decoy to mock the source with.
    main_dataset: Dataset
        Dataset the instances are described with.
    preferred: bool
        If the source prefers a regenerated pyramid.
    """
    encoder = Encoder.create_for_settings(JpegSettings())
    instances = [
        WsiInstance.create_instance(
            SyntheticImageData(
                np.full((size, size, 3), value, np.uint8), encoder, scale
            ),
            main_dataset,
            ImageType.VOLUME,
            level,
        )
        for level, (size, scale, value) in enumerate(
            [(IMAGE_SIZE, 1, 255), (IMAGE_SIZE // 2, 2, 0)]
        )
    ]
    source = decoy.mock(cls=Source)
    decoy.when(source.level_instances).then_return(instances)
    decoy.when(source.thumbnail_instances).then_return([])
    decoy.when(source.label_instances).then_return([])
    decoy.when(source.overview_instances).then_return([])
    decoy.when(source.annotation_instances).then_return([])
    decoy.when(source.prefer_regenerated_pyramid).then_return(preferred)
    return source


@pytest.mark.unittest
class TestWsiDicomSave:
    @pytest.mark.parametrize(
        ["preferred", "given", "expected"],
        [
            (False, None, False),
            (True, None, True),
            (True, False, False),
            (False, True, True),
        ],
    )
    def test_add_missing_levels_follows_the_source_unless_given(
        self,
        given: bool | None,
        expected: bool,
        source: Source,
        tmp_path: Path,
    ) -> None:
        # Act
        with WsiDicom(source) as wsi:
            wsi.save(tmp_path, add_missing_levels=given, regenerate_pyramid=False)

        # Assert
        with WsiDicom.open(tmp_path) as saved:
            added = len(saved.pyramids[0]) > 2
        assert added is expected

    @pytest.mark.parametrize(
        ["preferred", "given", "expected"],
        [
            (False, None, False),
            (True, None, True),
            (True, False, False),
            (False, True, True),
        ],
    )
    def test_regenerate_pyramid_follows_the_source_unless_given(
        self,
        given: bool | None,
        expected: bool,
        source: Source,
        tmp_path: Path,
    ) -> None:
        # Act
        with WsiDicom(source) as wsi:
            wsi.save(tmp_path, add_missing_levels=False, regenerate_pyramid=given)

        # Assert - level 1 is white if made from the base, black if copied
        with WsiDicom.open(tmp_path) as saved:
            level_pixels = saved.read_tile(1, (0, 0), as_array=True)
        assert bool(level_pixels.mean() > 128) is expected
