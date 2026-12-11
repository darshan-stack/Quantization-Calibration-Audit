from qca.datasets import SampleRecord
from qca.representativeness import audit_calibration_representativeness


def _record(sample_id, split, label=None, slices=None):
    return SampleRecord(
        sample_id=sample_id,
        path=f"{sample_id}.png",
        split=split,
        label=label,
        slices=slices or {},
    )


def test_reports_class_and_slice_coverage_and_divergence():
    calibration = [
        _record("c1", "calibration", "0", {"lighting": "day"}),
        _record("c2", "calibration", "0", {"lighting": "day"}),
        _record("c3", "calibration", "1", {"lighting": "night"}),
    ]
    evaluation = [
        _record("v1", "validation", "0", {"lighting": "day"}),
        _record("v2", "validation", "1", {"lighting": "night"}),
        _record("v3", "validation", "2", {"lighting": "rain"}),
    ]

    result = audit_calibration_representativeness(calibration, evaluation)

    assert result["label_distribution"]["evaluation_categories_missing_from_calibration"] == ["2"]
    assert result["label_distribution"]["evaluation_category_coverage"] == 2 / 3
    assert result["label_distribution"]["jensen_shannon_divergence_bits"] > 0
    assert (
        result["slice_distributions"]["lighting"][
            "evaluation_categories_missing_from_calibration"
        ]
        == ["rain"]
    )
    assert any("absent from selected calibration" in warning for warning in result["warnings"])


def test_class_comparison_is_unavailable_for_unlabelled_calibration():
    result = audit_calibration_representativeness(
        [_record("c1", "calibration")],
        [_record("v1", "validation", "0")],
    )
    assert result["label_distribution"] is None
    assert any("labels are missing" in warning for warning in result["warnings"])


def test_slice_comparison_reports_missing_metadata_key():
    result = audit_calibration_representativeness(
        [_record("c1", "calibration", slices={"camera": "front"})],
        [_record("v1", "validation")],
    )
    assert result["slice_distributions"]["camera"]["available"] is False


def test_rejects_empty_inputs():
    import pytest

    with pytest.raises(ValueError, match="selected calibration records"):
        audit_calibration_representativeness([], [_record("v1", "validation")])
    with pytest.raises(ValueError, match="evaluation records"):
        audit_calibration_representativeness([_record("c1", "calibration")], [])
