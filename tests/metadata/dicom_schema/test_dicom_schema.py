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

import importlib
import inspect
import logging
import pkgutil
from dataclasses import replace
from datetime import date, datetime, time

import pytest
from marshmallow import ValidationError
from PIL import ImageCms
from pydicom import Dataset
from pydicom.datadict import dictionary_VR, tag_for_keyword
from pydicom.uid import generate_uid
from pydicom.valuerep import MAX_VALUE_LEN

import wsidicom.metadata.schema.dicom as dicom_schemas
from tests.metadata.dicom_schema.helpers import (
    assert_dicom_code_dataset_equals_code,
    assert_dicom_code_sequence_equals_codes,
    assert_dicom_equipment_equals_equipment,
    assert_dicom_image_equals_image,
    assert_dicom_issuer_of_identifier_equals_issuer_of_identifier,
    assert_dicom_label_equals_label,
    assert_dicom_optical_path_equals_optical_path,
    assert_dicom_overview_equals_overview,
    assert_dicom_patient_equals_patient,
    assert_dicom_series_equals_series,
    assert_dicom_study_equals_study,
    bool_to_dicom_literal,
)
from wsidicom.codec import LossyCompressionIsoStandard
from wsidicom.conceptcode import (
    IlluminationColorCode,
    ImagePathFilterCode,
    LenseCode,
    LightPathFilterCode,
)
from wsidicom.config import Settings, use_settings
from wsidicom.geometry import Orientation, PointMm, SizeMm
from wsidicom.metadata import (
    Equipment,
    ExtendedDepthOfField,
    FocusMethod,
    Image,
    ImageCoordinateSystem,
    ImagePathFilter,
    ImageType,
    Label,
    LightPathFilter,
    LocalIssuerOfIdentifier,
    LossyCompression,
    Objectives,
    OpticalPath,
    Overview,
    Patient,
    Pyramid,
    Series,
    Slide,
    SlideSample,
    SpecimenIdentifier,
    Study,
    UniversalIssuerOfIdentifier,
    UniversalIssuerType,
    WsiMetadata,
)
from wsidicom.metadata.schema.dicom.defaults import defaults
from wsidicom.metadata.schema.dicom.equipment import EquipmentDicomSchema
from wsidicom.metadata.schema.dicom.image import (
    ImageCoordinateSystemDicomSchema,
    ImageDicomSchema,
)
from wsidicom.metadata.schema.dicom.label import (
    LabelDicomSchema,
    LabelOnlyDicomSchema,
)
from wsidicom.metadata.schema.dicom.optical_path import (
    OpticalPathDicomSchema,
)
from wsidicom.metadata.schema.dicom.overview import OverviewDicomSchema
from wsidicom.metadata.schema.dicom.patient import PatientDicomSchema
from wsidicom.metadata.schema.dicom.schema import DicomSchema
from wsidicom.metadata.schema.dicom.series import SeriesDicomSchema
from wsidicom.metadata.schema.dicom.slide import SlideDicomSchema
from wsidicom.metadata.schema.dicom.study import StudyDicomSchema
from wsidicom.metadata.schema.dicom.wsi import WsiMetadataDicomSchema


def _dicom_schema_classes() -> list[type[DicomSchema]]:
    """Every DICOM schema in the package, so a new one is covered as it is added."""
    classes: set[type[DicomSchema]] = set()
    for module_info in pkgutil.iter_modules(dicom_schemas.__path__):
        module = importlib.import_module(f"{dicom_schemas.__name__}.{module_info.name}")
        for _, cls in inspect.getmembers(module, inspect.isclass):
            if (
                issubclass(cls, DicomSchema)
                and cls is not DicomSchema
                and not inspect.isabstract(cls)
            ):
                classes.add(cls)
    return sorted(classes, key=lambda cls: cls.__name__)


@pytest.mark.unittest
class TestDicomSchema:
    @pytest.mark.parametrize(
        ["manufacturer", "model_name", "serial_number", "versions"],
        [
            ("manufacturer", "model_name", "serial_number", ["version"]),
            ("manufacturer", "model_name", "serial_number", ["version 1", "version 2"]),
        ],
    )
    def test_serialize_eqipment(self, equipment: Equipment) -> None:
        # Arrange
        schema = EquipmentDicomSchema()
        assert equipment.software_versions is not None

        # Act
        serialized = schema.dump(equipment)

        # Assert
        assert isinstance(serialized, Dataset)
        assert_dicom_equipment_equals_equipment(serialized, equipment)

    def test_serialize_defaualt_eqipment(self) -> None:
        # Arrange
        equipment = Equipment()
        schema = EquipmentDicomSchema()

        # Act
        serialized = schema.dump(equipment)

        # Assert
        assert isinstance(serialized, Dataset)
        assert serialized.Manufacturer == defaults.string
        assert serialized.ManufacturerModelName == defaults.string
        assert serialized.DeviceSerialNumber == defaults.string
        assert serialized.SoftwareVersions == defaults.string

    @pytest.mark.parametrize(
        ["manufacturer", "model_name", "serial_number", "versions"],
        [
            ("manufacturer", "model_name", "serial_number", ["version"]),
            ("manufacturer", "model_name", "serial_number", ["version 1", "version 2"]),
            (None, None, None, None),
        ],
    )
    def test_deserialize_equipment(
        self, dicom_equipment: Dataset, equipment: Equipment
    ) -> None:
        # Arrange
        schema = EquipmentDicomSchema()

        # Act
        deserialized = schema.load(dicom_equipment)

        # Assert
        assert isinstance(deserialized, Equipment)
        assert deserialized == equipment

    @pytest.mark.parametrize(
        [
            "acquisition_datetime",
            "focus_method",
            "extended_depth_of_field",
            "image_coordinate_system",
            "pixel_spacing",
            "focal_plane_spacing",
            "depth_of_field",
            "lossy_compressions",
        ],
        [
            (
                datetime(2023, 8, 5),
                FocusMethod.AUTO,
                ExtendedDepthOfField(5, 0.5),
                ImageCoordinateSystem(PointMm(20.0, 30.0), 90.0),
                SizeMm(0.5, 0.5),
                0.25,
                2.5,
                None,
            ),
            (
                datetime(2023, 8, 5, 12, 13, 14, 150),
                FocusMethod.MANUAL,
                ExtendedDepthOfField(15, 0.5),
                ImageCoordinateSystem(PointMm(50.0, 20.0), 180.0, 1.0),
                SizeMm(0.5, 0.5),
                0.25,
                2.5,
                [
                    LossyCompression(LossyCompressionIsoStandard.JPEG_LOSSY, 0.5),
                    LossyCompression(
                        LossyCompressionIsoStandard.JPEG_2000_IRREVERSIBLE, 0.2
                    ),
                ],
            ),
        ],
    )
    def test_serialize_image(self, image: Image) -> None:
        # Arrange
        schema = ImageDicomSchema()

        # Act
        serialized = schema.dump(image)

        # Assert
        assert isinstance(serialized, Dataset)
        assert_dicom_image_equals_image(serialized, image)

    def test_serialize_default_image(self) -> None:
        # Arrange
        image = Image()
        schema = ImageDicomSchema()

        # Act
        serialized = schema.dump(image)

        # Assert
        assert isinstance(serialized, Dataset)
        assert serialized.AcquisitionDateTime == defaults.date_time
        assert serialized.ContentDate == defaults.date_time.date()
        assert serialized.ContentTime == defaults.date_time.time()
        assert serialized.FocusMethod == defaults.focus_method.name
        assert serialized.ExtendedDepthOfField == "NO"
        assert "LossyImageCompressionMethod" not in serialized
        assert "LossyImageCompressionRatio" not in serialized
        assert serialized.LossyImageCompression == "00"

    @pytest.mark.parametrize(
        [
            "acquisition_datetime",
            "focus_method",
            "extended_depth_of_field",
            "image_coordinate_system",
            "pixel_spacing",
            "focal_plane_spacing",
            "depth_of_field",
            "lossy_compressions",
        ],
        [
            (
                datetime(2023, 8, 5),
                FocusMethod.AUTO,
                ExtendedDepthOfField(5, 0.5),
                ImageCoordinateSystem(PointMm(20.0, 30.0), 90.0),
                SizeMm(0.5, 0.5),
                0.25,
                2.5,
                None,
            ),
            (
                datetime(2023, 8, 5, 12, 13, 14, 150),
                FocusMethod.MANUAL,
                ExtendedDepthOfField(15, 0.5),
                ImageCoordinateSystem(PointMm(50.0, 20.0), 180.0, 1.0),
                SizeMm(0.5, 0.5),
                0.25,
                2.5,
                [
                    LossyCompression(LossyCompressionIsoStandard.JPEG_LOSSY, 0.5),
                    LossyCompression(
                        LossyCompressionIsoStandard.JPEG_2000_IRREVERSIBLE, 0.2
                    ),
                ],
            ),
            (None, None, None, None, None, None, None, None),
        ],
    )
    @pytest.mark.parametrize("valid_dicom", [True, False])
    def test_deserialize_image(self, dicom_image: Dataset, image: Image) -> None:
        # Arrange
        schema = ImageDicomSchema()

        # Act
        deserialized = schema.load(dicom_image)
        assert isinstance(deserialized, Image)
        assert deserialized == image

    @pytest.mark.parametrize(
        ["content_date", "content_time", "expected"],
        [
            ("20200102", "030405.000060", datetime(2020, 1, 2, 3, 4, 5, 60)),
            # A date with no time is read at midnight, a time with no date is
            # dropped.
            ("20200102", None, datetime(2020, 1, 2, 0, 0)),
            (None, "030405.000060", None),
            (None, None, None),
        ],
    )
    def test_deserialize_image_content_datetime(
        self,
        content_date: str | None,
        content_time: str | None,
        expected: datetime | date | None,
    ) -> None:
        # Arrange
        dataset = Dataset()
        dataset.AcquisitionDateTime = "20230805121314.000150"
        if content_date is not None:
            dataset.ContentDate = content_date
        if content_time is not None:
            dataset.ContentTime = content_time
        schema = ImageDicomSchema()

        # Act
        deserialized = schema.load(dataset)

        # Assert
        assert deserialized.content_datetime == expected
        assert type(deserialized.content_datetime) is type(expected)
        assert deserialized.acquisition_datetime == datetime(
            2023, 8, 5, 12, 13, 14, 150
        )

    def test_deserialize_image_content_time_without_content_date_warns(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        # Arrange
        dataset = Dataset()
        dataset.ContentTime = "030405.000060"
        schema = ImageDicomSchema()

        # Act
        with caplog.at_level(logging.WARNING):
            deserialized = schema.load(dataset)

        # Assert
        assert deserialized.content_datetime is None
        assert "holds a time but no date" in caplog.text

    def test_serialize_image_content_datetime(self) -> None:
        # Arrange
        image = Image(
            acquisition_datetime=datetime(2023, 8, 5, 12, 13, 14, 150),
            content_datetime=datetime(2020, 1, 2, 3, 4, 5, 60),
        )
        schema = ImageDicomSchema()

        # Act
        serialized = schema.dump(image)

        # Assert
        assert serialized.AcquisitionDateTime == datetime(2023, 8, 5, 12, 13, 14, 150)
        assert serialized.ContentDate == date(2020, 1, 2)
        assert serialized.ContentTime == time(3, 4, 5, 60)

    def test_image_content_datetime_round_trip(self) -> None:
        # Arrange
        content_datetime = datetime(2020, 1, 2, 3, 4, 5, 60)
        image = Image(content_datetime=content_datetime)
        schema = ImageDicomSchema()

        # Act
        round_tripped = schema.load(schema.dump(image))

        # Assert
        assert round_tripped.content_datetime == content_datetime
        assert type(round_tripped.content_datetime) is type(content_datetime)

    def test_serialize_image_content_datetime_defaults_to_acquisition_datetime(
        self,
    ) -> None:
        # Arrange
        image = Image(acquisition_datetime=datetime(2023, 8, 5, 12, 13, 14, 150))
        schema = ImageDicomSchema()

        # Act
        serialized = schema.dump(image)

        # Assert
        assert serialized.ContentDate == date(2023, 8, 5)
        assert serialized.ContentTime == time(12, 13, 14, 150)

    def test_remove_confidential_removes_content_datetime(self) -> None:
        # Arrange
        image = Image(
            acquisition_datetime=datetime(2023, 8, 5, 12, 13, 14, 150),
            content_datetime=datetime(2023, 8, 5, 12, 13, 14, 150),
        )

        # Act
        without_confidential = image.remove_confidential()

        # Assert
        assert without_confidential.acquisition_datetime is None
        assert without_confidential.content_datetime is None

    def test_serialize_label_base(self, label: Label) -> None:
        # Arrange
        schema = LabelOnlyDicomSchema()

        # Act
        serialized = schema.dump(label)

        # Assert
        assert isinstance(serialized, Dataset)
        assert_dicom_label_equals_label(serialized, label)
        assert "SpecimenLabelInImage" not in serialized

    def test_serialize_label_image(self, label: Label) -> None:
        # Arrange
        schema = LabelDicomSchema()

        # Act
        serialized = schema.dump(label)

        # Assert
        assert isinstance(serialized, Dataset)
        assert_dicom_label_equals_label(serialized, label)
        assert serialized.SpecimenLabelInImage == bool_to_dicom_literal(True)

    def test_serialize_default_label_base(self) -> None:
        # Arrange
        label = Label()
        schema = LabelOnlyDicomSchema()

        # Act
        serialized = schema.dump(label)

        # Assert
        assert isinstance(serialized, Dataset)

        assert "LabelText" not in serialized
        assert "BarcodeValue" not in serialized
        assert "SpecimenLabelInImage" not in serialized
        assert "BurnedInAnnotation" not in serialized

    @pytest.mark.parametrize(
        ["text", "barcode"],
        [("text", None), (None, "barcode")],
    )
    def test_serialize_partial_label_base(
        self, text: str | None, barcode: str | None
    ) -> None:
        # Arrange
        label = Label(text=text, barcode=barcode)
        schema = LabelOnlyDicomSchema()

        # Act
        serialized = schema.dump(label)

        # Assert
        # Slide Label module attributes are Type 2: if either is set, both must be
        # present (the unset one empty), so the module stays conformant.
        assert isinstance(serialized, Dataset)
        assert "LabelText" in serialized
        assert "BarcodeValue" in serialized
        assert serialized.LabelText == text
        assert serialized.BarcodeValue == barcode

    def test_serialize_default_label_image(self) -> None:
        # Arrange
        label = Label()
        schema = LabelDicomSchema()

        # Act
        serialized = schema.dump(label)

        # Assert
        assert isinstance(serialized, Dataset)
        assert serialized.LabelText is None
        assert serialized.BarcodeValue is None
        assert serialized.SpecimenLabelInImage == "YES"
        assert serialized.BurnedInAnnotation == "YES"

    @pytest.mark.parametrize("image_type", [ImageType.OVERVIEW, ImageType.VOLUME])
    def test_deserialize_label_base(self, dicom_label: Dataset, label: Label) -> None:
        # Arrange
        schema = LabelOnlyDicomSchema()

        # Act
        deserialized = schema.load(dicom_label)

        # Assert
        assert isinstance(deserialized, Label)
        assert deserialized.text == label.text
        assert deserialized.barcode == label.barcode
        assert deserialized.image is None
        assert deserialized.optical_paths is None

    @pytest.mark.parametrize("image_type", [ImageType.LABEL])
    def test_deserialize_label_image(self, dicom_label: Dataset, label: Label) -> None:
        # Arrange
        schema = LabelDicomSchema()

        # Act
        deserialized = schema.load(dicom_label)

        # Assert
        assert isinstance(deserialized, Label)
        assert deserialized == label

    @pytest.mark.parametrize(
        "schema", _dicom_schema_classes(), ids=lambda schema: schema.__name__
    )
    def test_fields_state_the_value_representation_of_the_attribute_they_write(
        self, schema: type[DicomSchema]
    ) -> None:
        """A field decides what is truncated, the tag decides what is written.

        They have to agree: a field stating a longer value representation than
        the attribute has writes a value too long for it, and one stating a
        shorter cuts a value that would have fitted.
        """
        # Arrange

        # Act
        stated = [
            (field.data_key, str(vr), dictionary_VR(tag))
            for field in schema().fields.values()
            if isinstance(field.data_key, str)
            and (tag := tag_for_keyword(field.data_key)) is not None
            and (vr := getattr(field, "value_representation", None)) is not None
        ]

        # Assert
        assert [entry for entry in stated if entry[1] != entry[2]] == []

    def test_serialize_series_description_truncates_at_the_length_of_its_vr(
        self,
    ) -> None:
        """Series Description is LO, so a value over 64 characters is truncated."""
        # Arrange
        series = Series(uid=generate_uid(), description="S" * 100)
        schema = SeriesDicomSchema()

        # Act
        with use_settings(
            Settings(truncate_long_dicom_strings_on_validation_error=True)
        ):
            serialized = schema.dump(series)

        # Assert
        assert isinstance(serialized, Dataset)
        assert len(str(serialized.SeriesDescription)) == MAX_VALUE_LEN["LO"]

    def test_serialize_image_comments_keeps_what_its_vr_allows(self) -> None:
        """Image Comments is LT, so a value over 64 characters is kept whole."""
        # Arrange
        comments = "C" * 200
        label = Label(comments=comments)
        schema = LabelDicomSchema()

        # Act
        with use_settings(
            Settings(truncate_long_dicom_strings_on_validation_error=True)
        ):
            serialized = schema.dump(label)

        # Assert
        assert isinstance(serialized, Dataset)
        assert str(serialized.ImageComments) == comments

    def test_serialize_overview(self, overview: Overview) -> None:
        # Arrange
        schema = OverviewDicomSchema()

        # Act
        serialized = schema.dump(overview)

        # Assert
        assert isinstance(serialized, Dataset)
        assert_dicom_overview_equals_overview(serialized, overview)

    def test_serialize_default_overview(self) -> None:
        # Arrange
        overview = Overview(image=Image(), optical_paths=[OpticalPath()])
        schema = OverviewDicomSchema()

        # Act
        serialized = schema.dump(overview)

        # Assert
        assert isinstance(serialized, Dataset)

    def test_deserialize_overview(
        self, dicom_overview: Dataset, overview: Overview
    ) -> None:
        # Arrange
        schema = OverviewDicomSchema()

        # Act
        deserialized = schema.load(dicom_overview)

        # Assert
        assert isinstance(deserialized, Overview)

    @pytest.mark.parametrize(
        "illumination", [IlluminationColorCode("Full Spectrum"), 400.0]
    )
    def test_serialize_optical_path(self, optical_path: OpticalPath) -> None:
        # Arrange
        schema = OpticalPathDicomSchema()

        # Act
        serialized = schema.dump(optical_path)

        # Assert
        assert isinstance(serialized, Dataset)
        assert_dicom_optical_path_equals_optical_path(serialized, optical_path)

    @pytest.mark.parametrize(
        ["description", "expected"],
        [
            ("ScanScope v1\n", "SCANSCOPE V1"),
            ("0123456789abcdef", "0123456789ABCDEF"),
            ("sRGB IEC61966-2.1", None),
            ("sRGB_ICC_v4_appearance_beta.icc\n", None),
            ("0123456789abcdeß", None),  # Uppercasing expands ß to SS.
        ],
    )
    def test_serialize_color_space_from_icc(
        self, description: str, expected: str | None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Arrange
        profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        monkeypatch.setattr(ImageCms, "getProfileDescription", lambda _: description)
        optical_path = OpticalPath(icc_profile=profile)

        # Act
        serialized = OpticalPathDicomSchema().dump(
            optical_path.add_color_space_from_icc()
        )

        # Assert
        assert isinstance(serialized, Dataset)
        assert serialized.ICCProfile == profile
        if expected is None:
            assert "ColorSpace" not in serialized
        else:
            assert serialized.ColorSpace == expected

    # Device-class values seen violating C.11.15.1.1 in real WSI files: mntr
    # (Display) and spac (ColorSpace); the required class is scnr (Input).
    @pytest.mark.parametrize("device_class", [b"mntr", b"spac"])
    def test_serialize_warns_on_non_conformant_icc_profile(
        self, device_class: bytes, caplog: pytest.LogCaptureFixture
    ) -> None:
        # Arrange
        profile = bytearray(
            ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        )
        profile[12:16] = device_class
        optical_path = OpticalPath(icc_profile=bytes(profile))
        schema = OpticalPathDicomSchema()

        # Act
        with caplog.at_level(logging.WARNING):
            serialized = schema.dump(optical_path)

        # Assert: warned, but the profile is written through unchanged (not
        # coerced to scnr) — the non-conformant class survives the round trip.
        assert isinstance(serialized, Dataset)
        assert serialized.ICCProfile == bytes(profile)
        assert serialized.ICCProfile[12:16] == device_class
        assert "not DICOM-conformant" in caplog.text

    def test_serialize_does_not_warn_on_conformant_icc_profile(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        # Arrange
        profile = bytearray(
            ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        )
        profile[12:16] = b"scnr"
        optical_path = OpticalPath(icc_profile=bytes(profile))
        schema = OpticalPathDicomSchema()

        # Act
        with caplog.at_level(logging.WARNING):
            schema.dump(optical_path)

        # Assert
        assert "not DICOM-conformant" not in caplog.text

    def test_serialize_default_optical_path(self) -> None:
        # Arrange
        optical_path = OpticalPath()
        schema = OpticalPathDicomSchema()

        # Act
        serialized = schema.dump(optical_path)

        # Assert
        assert isinstance(serialized, Dataset)
        assert "OpticalPathIdentifier" in serialized
        assert_dicom_code_sequence_equals_codes(
            serialized.IlluminationTypeCodeSequence, [defaults.illumination_type]
        )
        assert "OpticalPathDescription" not in serialized
        assert "IlluminationWaveLength" not in serialized
        assert_dicom_code_dataset_equals_code(
            serialized.IlluminationColorCodeSequence[0], defaults.illumination
        )
        assert "LensesCodeSequence" not in serialized
        assert "CondenserLensPower" not in serialized
        assert "ObjectiveLensPower" not in serialized
        assert "ObjectiveLensNumericalAperture" not in serialized
        assert "LightPathFilterTypeStackCodeSequence" not in serialized
        assert "LightPathFilterPassThroughWavelength" not in serialized
        assert "LightPathFilterPassBand" not in serialized
        assert "ImagePathFilterTypeStackCodeSequence" not in serialized
        assert "ImagePathFilterPassThroughWavelength" not in serialized
        assert "ImagePathFilterPassBand" not in serialized
        assert "ICCProfile" not in serialized

    @pytest.mark.parametrize(
        ["optical_path", "unset_attribute", "set_attribute"],
        [
            (
                OpticalPath(objective=Objectives(objective_power=20.0)),
                "LensesCodeSequence",
                "ObjectiveLensPower",
            ),
            (
                OpticalPath(
                    light_path_filter=LightPathFilter(low_pass=400, high_pass=600)
                ),
                "LightPathFilterTypeStackCodeSequence",
                "LightPathFilterPassBand",
            ),
            (
                OpticalPath(
                    image_path_filter=ImagePathFilter(low_pass=400, high_pass=600)
                ),
                "ImagePathFilterTypeStackCodeSequence",
                "ImagePathFilterPassBand",
            ),
        ],
    )
    def test_serialize_optical_path_with_unset_list(
        self, optical_path: OpticalPath, unset_attribute: str, set_attribute: str
    ) -> None:
        # Arrange
        schema = OpticalPathDicomSchema()

        # Act
        serialized = schema.dump(optical_path)

        # Assert
        assert isinstance(serialized, Dataset)
        assert unset_attribute not in serialized
        assert set_attribute in serialized

    @pytest.mark.parametrize(
        "illumination", [IlluminationColorCode("Full Spectrum"), 400.0, None]
    )
    @pytest.mark.parametrize(
        ["light_path_filter", "image_path_filter", "objectives"],
        [
            (
                LightPathFilter(
                    [LightPathFilterCode("Green optical filter")],
                    500,
                    400,
                    600,
                ),
                ImagePathFilter(
                    [ImagePathFilterCode("Red optical filter")],
                    500,
                    400,
                    600,
                ),
                Objectives(
                    [LenseCode("High power non-immersion lens")], 10.0, 20.0, 0.5
                ),
            ),
            (None, None, None),
        ],
    )
    def test_deserialize_optical_path(
        self, dicom_optical_path: Dataset, optical_path: OpticalPath
    ) -> None:
        # Arrange
        schema = OpticalPathDicomSchema()

        # Act
        deserialized = schema.load(dicom_optical_path)

        # Assert
        assert deserialized == optical_path

    def test_serialize_patient(self, patient: Patient) -> None:
        # Arrange
        schema = PatientDicomSchema()

        # Act
        serialized = schema.dump(patient)

        # Assert
        assert isinstance(serialized, Dataset)
        assert_dicom_patient_equals_patient(serialized, patient)

    def test_serialize_default_patient(self) -> None:
        # Arrange
        patient = Patient()
        schema = PatientDicomSchema()

        # Act
        serialized = schema.dump(patient)
        assert isinstance(serialized, Dataset)
        assert serialized.PatientName is None
        assert serialized.PatientID is None
        assert serialized.PatientBirthDate is None
        assert serialized.PatientSex is None
        assert "PatientSpeciesDescription" not in serialized
        assert "PatientSpeciesCodeSequence" not in serialized
        assert "PatientIdentityRemoved" not in serialized
        assert "DeidentificationMethod" not in serialized
        assert "DeidentificationMethodCodeSequence" not in serialized

    def test_deserialize_patient(
        self, dicom_patient: Dataset, patient: Patient
    ) -> None:
        # Arrange

        schema = PatientDicomSchema()

        # Act
        deserialized = schema.load(dicom_patient)

        # Assert
        assert isinstance(deserialized, Patient)
        assert deserialized == patient

    def test_serialize_series(self, series: Series) -> None:
        # Arrange
        schema = SeriesDicomSchema()

        # Act
        serialized = schema.dump(series)

        # Assert
        assert isinstance(serialized, Dataset)
        assert_dicom_series_equals_series(serialized, series)

    def test_serialize_default_series(self) -> None:
        # Arrange
        series = Series()
        schema = SeriesDicomSchema()

        # Act / Assert: SeriesInstanceUID is Type 1 — dumping with `uid=None`
        # must raise so unresolved metadata can't silently produce a
        # non-conforming DICOM.
        with pytest.raises(ValidationError, match="SeriesInstanceUID"):
            schema.dump(series)

    def test_deserialize_series(self, dicom_series: Dataset, series: Series) -> None:
        # Arrange

        schema = SeriesDicomSchema()

        # Act
        deserialized = schema.load(dicom_series)

        # Assert
        assert isinstance(deserialized, Series)
        assert deserialized == series

    def test_serialize_study(self, study: Study) -> None:
        # Arrange
        schema = StudyDicomSchema()

        # Act
        serialized = schema.dump(study)

        # Assert
        assert isinstance(serialized, Dataset)
        assert_dicom_study_equals_study(serialized, study)

    def test_serialize_default_study(self) -> None:
        # Arrange
        study = Study()
        schema = StudyDicomSchema()

        # Act / Assert: StudyInstanceUID is Type 1 — dumping with `uid=None`
        # must raise so unresolved metadata can't silently produce a
        # non-conforming DICOM.
        with pytest.raises(ValidationError, match="StudyInstanceUID"):
            schema.dump(study)

    def test_deserialize_study(self, dicom_study: Dataset, study: Study) -> None:
        # Arrange
        schema = StudyDicomSchema()

        # Act
        deserialized = schema.load(dicom_study)

        # Assert
        assert isinstance(deserialized, Study)
        assert deserialized == study

    @pytest.mark.parametrize(
        "slide_identifier",
        [
            None,
            "identifier",
            SpecimenIdentifier("identifier"),
            SpecimenIdentifier("identifier", LocalIssuerOfIdentifier("issuer")),
            SpecimenIdentifier(
                "identifier",
                UniversalIssuerOfIdentifier("issuer", UniversalIssuerType.UUID),
            ),
        ],
    )
    def test_serialize_slide(self, slide: Slide) -> None:
        # Arrange
        schema = SlideDicomSchema()
        if slide.samples is not None:
            expected_samples = slide.samples
        else:
            expected_samples = [SlideSample(identifier=defaults.string)]

        # Act
        serialized = schema.dump(slide)

        # Assert
        assert isinstance(serialized, Dataset)
        if slide.identifier is None:
            assert serialized.ContainerIdentifier == defaults.string
        elif isinstance(slide.identifier, str):
            assert serialized.ContainerIdentifier == slide.identifier
        else:
            assert serialized.ContainerIdentifier == slide.identifier.value
            if slide.identifier.issuer is not None:
                assert "IssuerOfTheContainerIdentifierSequence" in serialized
                assert len(serialized.IssuerOfTheContainerIdentifierSequence) == 1
                assert_dicom_issuer_of_identifier_equals_issuer_of_identifier(
                    serialized.IssuerOfTheContainerIdentifierSequence[0],
                    slide.identifier.issuer,
                )
        assert_dicom_code_dataset_equals_code(
            serialized.ContainerTypeCodeSequence[0], defaults.slide_container_type
        )
        assert len(serialized.SpecimenDescriptionSequence) == len(expected_samples)
        for specimen_description, sample in zip(
            serialized.SpecimenDescriptionSequence, expected_samples, strict=True
        ):
            assert specimen_description.SpecimenIdentifier == sample.identifier
            assert specimen_description.SpecimenUID == sample.uid

    def test_serialize_default_slide_raises(self) -> None:
        # Arrange: an unset slide has no samples.
        slide = Slide()
        schema = SlideDicomSchema()

        # Act / Assert: SpecimenDescriptionSequence is Type 1 with VM >= 1 —
        # dumping a slide with no samples must raise.
        with pytest.raises(ValidationError, match="SpecimenDescriptionSequence"):
            schema.dump(slide)

    @pytest.mark.parametrize(
        "slide_identifier",
        [
            None,
            "identifier",
            SpecimenIdentifier("identifier"),
            SpecimenIdentifier("identifier", LocalIssuerOfIdentifier("issuer")),
            SpecimenIdentifier(
                "identifier",
                UniversalIssuerOfIdentifier("issuer", UniversalIssuerType.UUID),
            ),
        ],
    )
    def test_deserialize_slide(self, slide: Slide) -> None:
        # Arrange
        schema = SlideDicomSchema()
        serialized = schema.dump(slide)

        # Act
        deserialized = schema.load(serialized)

        # Assert
        assert isinstance(deserialized, Slide)
        # assert deserialized == slide

    @pytest.mark.parametrize(
        "illumination", [IlluminationColorCode("Full Spectrum"), 400.0]
    )
    @pytest.mark.parametrize(
        [
            "acquisition_datetime",
            "focus_method",
            "extended_depth_of_field",
            "image_coordinate_system",
            "pixel_spacing",
            "focal_plane_spacing",
            "depth_of_field",
        ],
        [
            (
                datetime(2023, 8, 5),
                FocusMethod.AUTO,
                ExtendedDepthOfField(5, 0.5),
                ImageCoordinateSystem(PointMm(20.0, 30.0), 90.0),
                None,
                None,
                None,
            ),
            (
                datetime(2023, 8, 5, 12, 13, 14, 150),
                FocusMethod.MANUAL,
                ExtendedDepthOfField(15, 0.5),
                ImageCoordinateSystem(PointMm(50.0, 20.0), 180.0),
                None,
                None,
                None,
            ),
        ],
    )
    @pytest.mark.parametrize(
        "image_type", [ImageType.LABEL, ImageType.OVERVIEW, ImageType.VOLUME]
    )
    def test_serialize_wsi_metadata(
        self,
        wsi_metadata: WsiMetadata,
        equipment: Equipment,
        pyramid: Pyramid,
        label: Label,
        overview: Overview,
        study: Study,
        series: Series,
        patient: Patient,
        image_type: ImageType,
    ) -> None:
        # Arrange
        schema = WsiMetadataDicomSchema()

        # Act
        serialized = schema.dump(
            wsi_metadata, image_type=image_type, require_icc_profile=False
        )

        # Assert
        assert isinstance(serialized, Dataset)
        assert_dicom_equipment_equals_equipment(serialized, equipment)
        assert_dicom_series_equals_series(serialized, series)
        assert_dicom_study_equals_study(serialized, study)
        if image_type == ImageType.VOLUME:
            assert_dicom_image_equals_image(serialized, pyramid.image)
        elif image_type == ImageType.OVERVIEW:
            assert_dicom_image_equals_image(serialized, overview.image)
            assert_dicom_overview_equals_overview(serialized, overview)
        elif image_type == ImageType.LABEL:
            if label.image is None:
                assert_dicom_image_equals_image(
                    serialized,
                    Image(
                        acquisition_datetime=defaults.date_time,
                        focus_method=defaults.focus_method,
                    ),
                )
            else:
                assert_dicom_image_equals_image(serialized, label.image)
            if label.optical_paths is None:
                assert len(serialized.OpticalPathSequence) == 1
                assert_dicom_optical_path_equals_optical_path(
                    serialized.OpticalPathSequence[0],
                    OpticalPath(
                        identifier=defaults.optical_path_identifier,
                        illumination_types=[defaults.illumination_type],
                    ),
                )
            else:
                assert len(serialized.OpticalPathSequence) == len(label.optical_paths)
                for dicom_optical_path, optical_path in zip(
                    serialized.OpticalPathSequence, label.optical_paths, strict=True
                ):
                    assert_dicom_optical_path_equals_optical_path(
                        dicom_optical_path,
                        optical_path,
                    )
        assert_dicom_label_equals_label(serialized, label)
        assert_dicom_patient_equals_patient(serialized, patient)

    @pytest.mark.parametrize(
        "image_type", [ImageType.VOLUME, ImageType.OVERVIEW, ImageType.LABEL]
    )
    def test_optical_path_sequence_defaults_when_there_are_no_optical_paths(
        self,
        wsi_metadata: WsiMetadata,
        image_type: ImageType,
    ) -> None:
        # Arrange
        assert wsi_metadata.overview is not None
        metadata = replace(
            wsi_metadata,
            pyramid=replace(wsi_metadata.pyramid, optical_paths=[]),
            overview=replace(wsi_metadata.overview, optical_paths=[]),
            label=replace(wsi_metadata.label, optical_paths=[]),
        )
        schema = WsiMetadataDicomSchema()

        # Act
        serialized = schema.dump(
            metadata, image_type=image_type, require_icc_profile=False
        )

        # Assert: Optical Path Sequence is Type 1 and holds at least one item
        assert isinstance(serialized, Dataset)
        assert len(serialized.OpticalPathSequence) == 1
        assert_dicom_optical_path_equals_optical_path(
            serialized.OpticalPathSequence[0],
            OpticalPath(
                identifier=defaults.optical_path_identifier,
                illumination_types=[defaults.illumination_type],
            ),
        )

    def test_require_icc_profile_sets_srgb_color_space(
        self,
        wsi_metadata: WsiMetadata,
    ) -> None:
        # Arrange: no optical paths, so require_icc_profile inserts the default one
        metadata = replace(
            wsi_metadata, pyramid=replace(wsi_metadata.pyramid, optical_paths=[])
        )
        schema = WsiMetadataDicomSchema()

        # Act
        serialized = schema.dump(
            metadata, image_type=ImageType.VOLUME, require_icc_profile=True
        )

        # Assert: the inserted default sRGB profile is labelled SRGB (C.11.15.1.2)
        assert isinstance(serialized, Dataset)
        optical_path = serialized.OpticalPathSequence[0]
        assert "ICCProfile" in optical_path
        assert optical_path.ColorSpace == "SRGB"
        # Input Device class profile required by C.11.15.1.1
        assert optical_path.ICCProfile[12:16] == b"scnr"

    def test_serialize_wsi_metadata_sets_utf8_character_set(
        self,
        wsi_metadata: WsiMetadata,
    ) -> None:
        # Regression test for wsidicomizer#162: without SpecificCharacterSet a
        # non-ASCII PatientName (ideographic + phonetic groups) corrupts or
        # crashes on write.
        # Arrange
        name = "ﾔﾏﾀﾞ^ﾀﾛｳ=山田^太郎=やまだ^たろう"
        metadata = replace(
            wsi_metadata, patient=replace(wsi_metadata.patient, name=name)
        )

        # Act
        serialized = WsiMetadataDicomSchema().dump(
            metadata, image_type=ImageType.VOLUME
        )

        # Assert
        assert serialized.SpecificCharacterSet == "ISO_IR 192"
        assert str(serialized.PatientName) == name

    def test_serialize_wsi_metadata_without_uids(
        self,
        equipment: Equipment,
        pyramid: Pyramid,
        label: Label,
        overview: Overview,
        study: Study,
        series: Series,
        patient: Patient,
        image_type: ImageType,
    ) -> None:
        # Arrange
        slide = Slide(stainings=[], samples=[])
        wsi_metadata = WsiMetadata(
            study=study,
            series=series,
            patient=patient,
            equipment=equipment,
            slide=slide,
            pyramid=pyramid,
            label=label,
            overview=overview,
        )
        schema = WsiMetadataDicomSchema()

        # Act / Assert: dumping unresolved metadata must raise — Type-1
        # attributes such as FrameOfReferenceUID and SpecimenDescriptionSequence
        # are required.
        with pytest.raises(ValidationError, match="Type 1"):
            schema.dump(wsi_metadata, image_type=image_type, require_icc_profile=False)

    def test_deserialize_wsi_metadata_from_multiple_datasets(
        self,
        wsi_metadata: WsiMetadata,
        equipment: Equipment,
        pyramid: Pyramid,
        label: Label,
        overview: Overview,
        study: Study,
        series: Series,
        patient: Patient,
        pyramid_dataset: Dataset,
        dicom_label_label: Dataset,
        dicom_overview: Dataset,
    ) -> None:
        # Arrange
        schema = WsiMetadataDicomSchema()

        # Act
        deserialized = schema.load(pyramid_dataset, dicom_label_label, dicom_overview)

        # Assert
        assert isinstance(deserialized, WsiMetadata)
        assert deserialized.equipment == equipment
        assert deserialized.pyramid == pyramid
        assert deserialized.label == label
        assert deserialized.overview == overview
        assert deserialized.study == study
        assert deserialized.series == series
        assert deserialized.patient == patient
        assert (
            deserialized.frame_of_reference_uid == wsi_metadata.frame_of_reference_uid
        )
        assert (
            deserialized.dimension_organization_uids
            == wsi_metadata.dimension_organization_uids
        )

    def test_deserialize_wsi_metadata_from_empty_dataset(
        self,
    ) -> None:
        # Arrange
        dataset = Dataset()
        schema = WsiMetadataDicomSchema()

        # Act
        deserialized = schema.load(dataset)

        # Assert
        assert isinstance(deserialized, WsiMetadata)

    @pytest.mark.parametrize("z_offset", [1.0, None])
    def test_serialize_image_coordinate_system(
        self,
        z_offset: float | None,
    ) -> None:
        # Arrange
        image_coordinate_system = ImageCoordinateSystem(
            PointMm(20.0, 30.0), 90, z_offset
        )

        schema = ImageCoordinateSystemDicomSchema()
        # Act
        serialized = schema.dump(image_coordinate_system)

        # Assert
        assert isinstance(serialized, Dataset)
        assert "TotalPixelMatrixOriginSequence" in serialized
        assert len(serialized.TotalPixelMatrixOriginSequence) == 1
        total_pixel_matrix_origin = serialized.TotalPixelMatrixOriginSequence[0]

        assert (
            total_pixel_matrix_origin.XOffsetInSlideCoordinateSystem
            == image_coordinate_system.origin.x
        )
        assert (
            total_pixel_matrix_origin.YOffsetInSlideCoordinateSystem
            == image_coordinate_system.origin.y
        )
        if z_offset is not None:
            assert total_pixel_matrix_origin.ZOffsetInSlideCoordinateSystem == z_offset
        assert "ImageOrientationSlide" in serialized
        assert len(serialized.ImageOrientationSlide) == 6
        assert serialized.ImageOrientationSlide == list(
            image_coordinate_system.orientation.values
        )

    @pytest.mark.parametrize("origin", [PointMm(20.0, 30.0), None])
    @pytest.mark.parametrize("orientation", [Orientation.from_rotation(90), None])
    @pytest.mark.parametrize("z_offset", [1.0, None])
    def test_deserialize_image_coordinate_system(
        self,
        origin: PointMm | None,
        orientation: Orientation | None,
        z_offset: float | None,
    ) -> None:
        # Arrange
        dataset = Dataset()
        origin_dataset = Dataset()
        if origin is not None:
            origin_dataset.XOffsetInSlideCoordinateSystem = origin.x
            origin_dataset.YOffsetInSlideCoordinateSystem = origin.y
        if z_offset is not None:
            origin_dataset.ZOffsetInSlideCoordinateSystem = z_offset
        if len(origin_dataset) > 0:
            dataset.TotalPixelMatrixOriginSequence = [origin_dataset]
        if orientation is not None:
            dataset.ImageOrientationSlide = list(orientation.values)

        schema = ImageCoordinateSystemDicomSchema()

        # Act
        deserialized = schema.load(dataset)

        # Assert
        if origin is not None and orientation is not None:
            assert isinstance(deserialized, ImageCoordinateSystem)
            assert deserialized.origin == origin
            assert deserialized.rotation == orientation.rotation
            assert deserialized.z_offset == z_offset
        else:
            assert deserialized is None
