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

"""Tests of selecting what applies to an image by criteria."""

import pytest

from wsidicom.instance import ImageCriteria
from wsidicom.metadata import ImageType


@pytest.mark.unittest
class TestImageCriteria:
    @pytest.mark.parametrize(
        ["criteria", "expected"],
        [
            (ImageCriteria(), True),
            (ImageCriteria(image_type=ImageType.VOLUME), True),
            (ImageCriteria(samples_per_pixel=3), True),
            (ImageCriteria(bits=8), True),
            (ImageCriteria(ImageType.VOLUME, 3, 8), True),
            (ImageCriteria(image_type=ImageType.LABEL), False),
            (ImageCriteria(samples_per_pixel=1), False),
            (ImageCriteria(bits=16), False),
            (ImageCriteria(ImageType.VOLUME, 3, 16), False),
        ],
    )
    def test_matches_images_fulfilling_every_given_criterion(
        self, criteria: ImageCriteria, expected: bool
    ) -> None:
        # Arrange

        # Act
        matches = criteria.matches(ImageType.VOLUME, 3, 8)

        # Assert
        assert matches == expected

    @pytest.mark.parametrize(
        ["preferred", "other"],
        [
            # image type before samples per pixel and bits
            (
                ImageCriteria(image_type=ImageType.VOLUME),
                ImageCriteria(samples_per_pixel=3, bits=8),
            ),
            # samples per pixel before bits
            (ImageCriteria(samples_per_pixel=3), ImageCriteria(bits=8)),
            # more criteria before fewer
            (ImageCriteria(bits=8), ImageCriteria()),
            (
                ImageCriteria(image_type=ImageType.VOLUME, bits=8),
                ImageCriteria(image_type=ImageType.VOLUME),
            ),
        ],
    )
    @pytest.mark.parametrize("preferred_first", [True, False])
    def test_selects_value_of_best_matching_criteria(
        self, preferred: ImageCriteria, other: ImageCriteria, preferred_first: bool
    ) -> None:
        # Arrange
        entries = [(preferred, "preferred"), (other, "other")]
        values = dict(entries if preferred_first else reversed(entries))

        # Act
        selected = ImageCriteria.select(values, ImageType.VOLUME, 3, 8)

        # Assert
        assert selected == "preferred"

    def test_selects_matching_value_over_more_precise_not_matching(self) -> None:
        # Arrange
        values = {
            ImageCriteria(ImageType.LABEL, 3, 8): "label",
            ImageCriteria(): "any",
        }

        # Act
        selected = ImageCriteria.select(values, ImageType.VOLUME, 3, 8)

        # Assert
        assert selected == "any"

    def test_selects_nothing_if_no_criteria_match(self) -> None:
        # Arrange
        values = {ImageCriteria(image_type=ImageType.LABEL): "label"}

        # Act
        selected = ImageCriteria.select(values, ImageType.VOLUME, 3, 8)

        # Assert
        assert selected is None

    @pytest.mark.parametrize(
        ["samples_per_pixel", "bits", "message"],
        [
            (4, None, "Samples per pixel must be 1 or 3"),
            (None, 12, "Bits must be 8 or 16"),
        ],
    )
    def test_criteria_no_image_can_fulfill_raise(
        self, samples_per_pixel: int | None, bits: int | None, message: str
    ) -> None:
        # Arrange

        # Act & Assert
        with pytest.raises(ValueError, match=message):
            ImageCriteria(samples_per_pixel=samples_per_pixel, bits=bits)
