from __future__ import annotations

import pytest

from qca.detection_runner import (
    DetectionRunnerError,
    build_detection_quality_gates,
    build_detection_slice_deltas,
)


def _metrics(
    *,
    small: float = 0.80,
    medium: float = 0.70,
    large: float = 0.60,
    class_3: float = 0.75,
    class_8: float = 0.65,
    small_count: int = 30,
    medium_count: int = 40,
    large_count: int = 50,
) -> dict:
    def area_result(ap: float, count: int) -> dict:
        return {
            "map_50_95": ap,
            "per_class": {
                "3": {
                    "average_precision_50_95": ap,
                    "ground_truth_count": count,
                }
            },
        }

    return {
        "per_area": {
            "all": {
                "map_50_95": (class_3 + class_8) / 2,
                "per_class": {
                    "3": {
                        "average_precision_50_95": class_3,
                        "ground_truth_count": 70,
                    },
                    "8": {
                        "average_precision_50_95": class_8,
                        "ground_truth_count": 50,
                    },
                },
            },
            "small": area_result(small, small_count),
            "medium": area_result(medium, medium_count),
            "large": area_result(large, large_count),
        }
    }


def test_slice_deltas_report_object_area_and_class_percentage_point_drops():
    fp32 = _metrics(small=0.80, class_3=0.80)
    int8 = _metrics(small=0.672, class_3=0.672)

    deltas = build_detection_slice_deltas(
        fp32,
        int8,
        categories=[
            {"class_id": 3, "name": "vehicle"},
            {"class_id": 8, "name": "person"},
        ],
    )

    assert deltas["drop_unit"] == "percentage_points"
    assert deltas["by_object_area"]["small"]["map_drop_pp"] == pytest.approx(12.8)
    assert deltas["by_object_area"]["small"]["ground_truth_count"] == 30
    assert deltas["by_class"]["3"]["class_name"] == "vehicle"
    assert deltas["by_class"]["3"]["map_drop_pp"] == pytest.approx(12.8)
    assert deltas["by_class"]["8"]["class_name"] == "person"


def test_object_area_gate_fails_when_small_object_regression_exceeds_threshold():
    fp32 = _metrics(small=0.80)
    int8 = _metrics(small=0.672)
    deltas = build_detection_slice_deltas(fp32, int8)

    result = build_detection_quality_gates(
        deltas,
        max_area_map_drop_pp=5.0,
        min_detection_slice_ground_truths=20,
    )

    small_gate = next(
        gate for gate in result["gates"] if gate["slice"] == "small"
    )
    assert small_gate["observed_drop_pp"] == pytest.approx(12.8)
    assert small_gate["status"] == "failed"
    assert small_gate["passed"] is False
    assert result["decision"] == "failed"
    assert result["overall_passed"] is False


def test_per_class_gate_fails_for_class_specific_regression():
    fp32 = _metrics(class_3=0.80)
    int8 = _metrics(class_3=0.70)
    deltas = build_detection_slice_deltas(fp32, int8)

    result = build_detection_quality_gates(
        deltas,
        max_class_map_drop_pp=5.0,
        min_detection_slice_ground_truths=20,
    )

    class_gate = next(
        gate for gate in result["gates"] if gate["slice_type"] == "class"
        and gate["slice"] == "class_id=3"
    )
    assert class_gate["observed_drop_pp"] == pytest.approx(10.0)
    assert class_gate["status"] == "failed"
    assert result["overall_passed"] is False


def test_insufficient_ground_truth_support_blocks_instead_of_passing():
    fp32 = _metrics(small=0.80, small_count=5)
    int8 = _metrics(small=0.79, small_count=5)
    deltas = build_detection_slice_deltas(fp32, int8)

    result = build_detection_quality_gates(
        deltas,
        max_area_map_drop_pp=5.0,
        min_detection_slice_ground_truths=20,
    )

    small_gate = next(
        gate for gate in result["gates"] if gate["slice"] == "small"
    )
    assert small_gate["status"] == "insufficient_data"
    assert small_gate["passed"] is None
    assert result["decision"] == "blocked_insufficient_data"
    assert result["overall_passed"] is False


def test_no_slice_thresholds_preserves_existing_non_gated_behavior():
    result = build_detection_quality_gates(
        {"by_object_area": {}, "by_class": {}}
    )

    assert result["enabled"] is False
    assert result["decision"] == "not_configured"
    assert result["overall_passed"] is None
    assert result["gates"] == []


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"max_area_map_drop_pp": -1.0}, "max_area_map_drop_pp"),
        ({"max_class_map_drop_pp": float("nan")}, "max_class_map_drop_pp"),
        ({"min_detection_slice_ground_truths": 0}, "positive integer"),
        ({"min_detection_slice_ground_truths": True}, "positive integer"),
    ],
)
def test_invalid_gate_configuration_is_rejected(kwargs, message):
    with pytest.raises(DetectionRunnerError, match=message):
        build_detection_quality_gates(
            {"by_object_area": {}, "by_class": {}},
            **kwargs,
        )


def test_fp32_int8_class_count_mismatch_is_rejected():
    fp32 = _metrics()
    int8 = _metrics()
    int8["per_area"]["small"]["per_class"]["3"]["ground_truth_count"] += 1

    with pytest.raises(DetectionRunnerError, match="ground-truth counts differ"):
        build_detection_slice_deltas(fp32, int8)
