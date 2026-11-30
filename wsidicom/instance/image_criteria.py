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

"""Criteria for which images something applies to."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TypeVar

from wsidicom.metadata import ImageType

ValueType = TypeVar("ValueType")


@dataclass(frozen=True)
class ImageCriteria:
    """Criteria for which images something applies to.

    A criterion that is not given matches any image.

    Raises
    ------
    ValueError
        If the samples per pixel are not 1 or 3, or the bits not 8 or 16.
    """

    image_type: ImageType | None = None
    """Type of the images."""
    samples_per_pixel: int | None = None
    """Samples per pixel of the images, 1 for grayscale and 3 for color."""
    bits: int | None = None
    """Bits per sample of the images, 8 or 16."""

    def __post_init__(self) -> None:
        if self.samples_per_pixel not in (None, 1, 3):
            raise ValueError(
                f"Samples per pixel must be 1 or 3, got {self.samples_per_pixel}."
            )
        if self.bits not in (None, 8, 16):
            raise ValueError(f"Bits must be 8 or 16, got {self.bits}.")

    def matches(self, image_type: ImageType, samples_per_pixel: int, bits: int) -> bool:
        """Return True if an image fulfills every given criterion.

        Parameters
        ----------
        image_type: ImageType
            Type of the image.
        samples_per_pixel: int
            Samples per pixel of the image.
        bits: int
            Bits per sample of the image.

        Returns
        -------
        bool
            True if the image matches.
        """
        return (
            self.image_type in (None, image_type)
            and self.samples_per_pixel in (None, samples_per_pixel)
            and self.bits in (None, bits)
        )

    @classmethod
    def select(
        cls,
        values: Mapping["ImageCriteria", ValueType],
        image_type: ImageType,
        samples_per_pixel: int,
        bits: int,
    ) -> ValueType | None:
        """Return the value of the criteria that match an image best.

        Of the criteria matching the image, those giving the image type are
        preferred over those that do not, then those giving the samples per pixel,
        and then those giving the bits. The order of the criteria does not matter.

        Parameters
        ----------
        values: Mapping[ImageCriteria, ValueType]
            Values by the criteria of the images they apply to.
        image_type: ImageType
            Type of the image.
        samples_per_pixel: int
            Samples per pixel of the image.
        bits: int
            Bits per sample of the image.

        Returns
        -------
        ValueType | None
            Value of the best matching criteria, or None if none match.
        """
        best = max(
            (
                criteria
                for criteria in values
                if criteria.matches(image_type, samples_per_pixel, bits)
            ),
            key=lambda criteria: criteria._precedence,
            default=None,
        )
        if best is None:
            return None
        return values[best]

    @property
    def _precedence(self) -> tuple[bool, bool, bool]:
        """Which criteria are given, the most significant first.

        Criteria that match the same image with the same precedence are equal.
        """
        return (
            self.image_type is not None,
            self.samples_per_pixel is not None,
            self.bits is not None,
        )
