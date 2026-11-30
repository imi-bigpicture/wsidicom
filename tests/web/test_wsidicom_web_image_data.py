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

from collections.abc import Iterator

import pytest
from decoy import Decoy, matchers
from pydicom.uid import UID

from wsidicom import WsiDicom
from wsidicom.cache import DecodedFrameCache, EncodedFrameCache
from wsidicom.geometry import Point
from wsidicom.web.wsidicom_web_client import WsiDicomWebClient
from wsidicom.web.wsidicom_web_image_data import WsiDicomWebImageData

CACHE_SIZE = 100 * 1024 * 1024


@pytest.fixture
def requests() -> list[list[int]]:
    """Return a list of the frame numbers of each request, in order."""
    return []


@pytest.fixture
def image_data(
    wsi: WsiDicom, decoy: Decoy, requests: list[list[int]]
) -> WsiDicomWebImageData:
    """Return DICOMweb image data that serves the first tile of a file."""
    instance = next(iter(wsi.pyramid.levels[0].instances.values()))
    file_image_data = instance.image_data
    frame = file_image_data.get_encoded_tile(
        Point(0, 0), instance.default_z, instance.default_path
    )

    def get_frames(
        study_uid: UID,
        series_uid: UID,
        instance_uid: UID,
        frame_numbers: list[int],
        transfer_syntax: UID,
    ) -> Iterator[bytes]:
        requests.append(frame_numbers)
        return iter([frame] * len(frame_numbers))

    client = decoy.mock(cls=WsiDicomWebClient)
    decoy.when(
        client.get_frames(
            matchers.Anything(),
            matchers.Anything(),
            matchers.Anything(),
            matchers.Anything(),
            matchers.Anything(),
        )
    ).then_do(get_frames)
    return WsiDicomWebImageData(
        client,
        instance.datasets[0],
        file_image_data.transfer_syntax,
        DecodedFrameCache(CACHE_SIZE),
        EncodedFrameCache(CACHE_SIZE),
    )


@pytest.mark.unittest
class TestWsiDicomWebImageData:
    @staticmethod
    def read_encoded(image_data: WsiDicomWebImageData, batch: bool) -> None:
        """Read the first tile as encoded."""
        tile = Point(0, 0)
        z = image_data.default_z
        path = image_data.default_path
        if batch:
            list(image_data.get_encoded_tiles([tile], z, path))
        else:
            image_data.get_encoded_tile(tile, z, path)

    @staticmethod
    def read_decoded(
        image_data: WsiDicomWebImageData, batch: bool, cache: bool = True
    ) -> None:
        """Read the first tile as decoded."""
        tile = Point(0, 0)
        z = image_data.default_z
        path = image_data.default_path
        if batch:
            list(image_data.get_decoded_tiles([tile], z, path, cache))
        else:
            image_data.get_decoded_tile(tile, z, path, cache)

    def test_batch_of_cached_encoded_tiles_is_not_requested(
        self, image_data: WsiDicomWebImageData, requests: list[list[int]]
    ) -> None:
        # Arrange
        self.read_encoded(image_data, batch=True)
        requests.clear()

        # Act
        self.read_encoded(image_data, batch=True)

        # Assert
        assert requests == []

    @pytest.mark.parametrize("batch", [False, True])
    def test_tile_read_encoded_then_decoded_is_requested_once(
        self,
        image_data: WsiDicomWebImageData,
        requests: list[list[int]],
        batch: bool,
    ) -> None:
        # Arrange
        self.read_encoded(image_data, batch)

        # Act
        self.read_decoded(image_data, batch)

        # Assert
        assert requests == [[1]]

    @pytest.mark.parametrize("batch", [False, True])
    def test_tile_read_decoded_then_encoded_is_requested_once(
        self,
        image_data: WsiDicomWebImageData,
        requests: list[list[int]],
        batch: bool,
    ) -> None:
        # Arrange
        self.read_decoded(image_data, batch)

        # Act
        self.read_encoded(image_data, batch)

        # Assert
        assert requests == [[1]]

    @pytest.mark.parametrize("batch", [False, True])
    def test_tile_read_decoded_without_cache_is_not_kept_encoded(
        self,
        image_data: WsiDicomWebImageData,
        requests: list[list[int]],
        batch: bool,
    ) -> None:
        # Arrange
        self.read_decoded(image_data, batch, cache=False)

        # Act
        self.read_encoded(image_data, batch)

        # Assert
        assert requests == [[1], [1]]
