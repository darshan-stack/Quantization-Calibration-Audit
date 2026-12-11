"""Calibration-versus-evaluation metadata coverage and distribution diagnostics."""
from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence

from qca.datasets import SampleRecord


def _distribution(values: Sequence[str]) -> dict[str, int]:
    return dict(sorted(Counter(values).items()))


def _js_divergence(left: dict[str, int], right: dict[str, int]) -> float | None:
    """Return Jensen-Shannon divergence in bits for two categorical count maps."""
    if not left or not right:
        return None
    categories = sorted(set(left) | set(right))
    left_total = sum(left.values())
    right_total = sum(right.values())
    p = {key: left.get(key, 0) / left_total for key in categories}
    q = {key: right.get(key, 0) / right_total for key in categories}
    midpoint = {key: (p[key] + q[key]) / 2.0 for key in categories}

    def kl_divergence(source: dict[str, float]) -> float:
        return sum(
            value * math.log2(value / midpoint[key])
            for key, value in source.items()
            if value > 0
        )

    return (kl_divergence(p) + kl_divergence(q)) / 2.0


def _compare_category(
    calibration: Sequence[str], evaluation: Sequence[str]
) -> dict:
    calibration_counts = _distribution(calibration)
    evaluation_counts = _distribution(evaluation)
    calibration_categories = set(calibration_counts)
    evaluation_categories = set(evaluation_counts)
    missing = sorted(evaluation_categories - calibration_categories)
    return {
        "calibration_counts": calibration_counts,
        "evaluation_counts": evaluation_counts,
        "evaluation_categories_missing_from_calibration": missing,
        "calibration_categories_not_in_evaluation": sorted(
            calibration_categories - evaluation_categories
        ),
        "evaluation_category_coverage": (
            (len(evaluation_categories) - len(missing)) / len(evaluation_categories)
            if evaluation_categories
            else None
        ),
        "jensen_shannon_divergence_bits": _js_divergence(
            calibration_counts, evaluation_counts
        ),
    }


def audit_calibration_representativeness(
    calibration_records: Sequence[SampleRecord],
    evaluation_records: Sequence[SampleRecord],
) -> dict:
    """Compare selected calibration metadata with the chosen evaluation split.

    Labels are compared only when every record in both sets has a label. Slice
    metadata is compared independently for each shared key. These are metadata
    diagnostics, not proof that image pixels or deployment conditions are
    representative.
    """
    if not calibration_records:
        raise ValueError("Calibration representativeness requires selected calibration records")
    if not evaluation_records:
        raise ValueError("Calibration representativeness requires evaluation records")

    result: dict = {
        "calibration_sample_count": len(calibration_records),
        "evaluation_sample_count": len(evaluation_records),
        "label_distribution": None,
        "slice_distributions": {},
        "warnings": [],
        "interpretation": (
            "Metadata-only comparison. Jensen-Shannon divergence is descriptive; "
            "it does not establish visual or deployment representativeness."
        ),
    }

    if all(record.label is not None for record in calibration_records) and all(
        record.label is not None for record in evaluation_records
    ):
        result["label_distribution"] = _compare_category(
            [str(record.label) for record in calibration_records],
            [str(record.label) for record in evaluation_records],
        )
        missing_labels = result["label_distribution"][
            "evaluation_categories_missing_from_calibration"
        ]
        if missing_labels:
            result["warnings"].append(
                "Evaluation classes absent from selected calibration metadata: "
                + ", ".join(missing_labels)
            )
    else:
        result["warnings"].append(
            "Class coverage comparison unavailable: labels are missing from calibration "
            "or evaluation records. Calibration labels are optional."
        )

    calibration_keys = set().union(*(record.slices.keys() for record in calibration_records))
    evaluation_keys = set().union(*(record.slices.keys() for record in evaluation_records))
    for key in sorted(calibration_keys | evaluation_keys):
        calibration_values = [
            record.slices[key] for record in calibration_records if key in record.slices
        ]
        evaluation_values = [
            record.slices[key] for record in evaluation_records if key in record.slices
        ]
        if not calibration_values or not evaluation_values:
            result["slice_distributions"][key] = {
                "available": False,
                "reason": (
                    "Slice metadata is absent from calibration records"
                    if not calibration_values
                    else "Slice metadata is absent from evaluation records"
                ),
            }
            result["warnings"].append(
                f"Slice coverage comparison unavailable for metadata key {key!r}"
            )
            continue
        comparison = _compare_category(calibration_values, evaluation_values)
        comparison["available"] = True
        result["slice_distributions"][key] = comparison
        missing_values = comparison["evaluation_categories_missing_from_calibration"]
        if missing_values:
            result["warnings"].append(
                f"Evaluation slice values absent from calibration for {key!r}: "
                + ", ".join(missing_values)
            )

    return result
