"""Intermediate-activation debugging built on ONNX Runtime's public quantization APIs."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import numpy as np


def _activation_error(
    reference: np.ndarray, candidate: np.ndarray
) -> dict[str, float | int | None]:
    """Summarize numerical disagreement for matched activation tensors."""
    ref = np.asarray(reference, dtype=np.float64)
    cand = np.asarray(candidate, dtype=np.float64)
    if ref.shape != cand.shape:
        return {
            "shape_mismatch": 1,
            "reference_elements": int(ref.size),
            "candidate_elements": int(cand.size),
            "max_absolute_error": None,
            "mean_absolute_error": None,
            "normalized_rmse": None,
        }
    if ref.size == 0 or not np.isfinite(ref).all() or not np.isfinite(cand).all():
        return {
            "shape_mismatch": 0,
            "reference_elements": int(ref.size),
            "candidate_elements": int(cand.size),
            "max_absolute_error": None,
            "mean_absolute_error": None,
            "normalized_rmse": None,
        }
    delta = ref - cand
    rmse = float(np.sqrt(np.mean(np.square(delta))))
    scale = float(np.sqrt(np.mean(np.square(ref))))
    return {
        "shape_mismatch": 0,
        "reference_elements": int(ref.size),
        "candidate_elements": int(cand.size),
        "max_absolute_error": float(np.max(np.abs(delta))),
        "mean_absolute_error": float(np.mean(np.abs(delta))),
        "normalized_rmse": rmse / scale if scale > 0 else None,
    }


def _collect(model_path: Path, reader: Any, destination: Path) -> dict[str, list[np.ndarray]]:
    from onnxruntime.quantization.qdq_loss_debug import (
        collect_activations,
        modify_model_output_intermediate_tensors,
    )

    modify_model_output_intermediate_tensors(str(model_path), str(destination))
    reader.rewind()
    return collect_activations(str(destination), reader)


def debug_quantization_loss(
    float_model: str | Path,
    quantized_model: str | Path,
    output_dir: str | Path,
    *,
    reader: Any | None = None,
    sample_limit: int = 8,
) -> dict[str, Any]:
    """Compare intermediate activations via ORT's QDQ loss-debug helpers."""
    fp32 = Path(float_model).resolve(strict=True)
    int8 = Path(quantized_model).resolve(strict=True)
    if fp32 == int8:
        raise ValueError("FP32 and quantized model paths must be different")
    if sample_limit < 1:
        raise ValueError("sample_limit must be at least one")

    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    float_augmented = output / "fp32.augmented.onnx"
    int8_augmented = output / "int8.augmented.onnx"

    try:
        from onnxruntime.quantization.qdq_loss_debug import (
            create_activation_matching,
            modify_model_output_intermediate_tensors,
        )
    except ImportError as exc:
        raise RuntimeError("Quantization debug requires ONNX Runtime's qdq_loss_debug API") from exc

    base: dict[str, Any] = {
        "debugger": "onnxruntime.quantization.qdq_loss_debug",
        "float_model": str(fp32),
        "quantized_model": str(int8),
        "sample_limit": sample_limit,
        "notes": [
            "Activation comparison is diagnostic, not a deployment gate.",
            "Graph rewrites can prevent some tensor pairs from matching.",
        ],
    }
    if reader is None:
        modify_model_output_intermediate_tensors(str(fp32), str(float_augmented))
        modify_model_output_intermediate_tensors(str(int8), str(int8_augmented))
        return {
            **base,
            "status": "instrumented_only",
            "instrumented_models": [str(float_augmented), str(int8_augmented)],
            "next_step": (
                "Call debug_quantization_loss with a rewindable calibration reader "
                "to collect measured activation differences."
            ),
        }

    with tempfile.TemporaryDirectory(prefix="qca-activation-") as temporary:
        temp = Path(temporary)
        fp32_values = _collect(fp32, reader, temp / "fp32.augmented.onnx")
        int8_values = _collect(int8, reader, temp / "int8.augmented.onnx")
    matches = create_activation_matching(fp32_values, int8_values)
    errors: list[dict[str, Any]] = []
    for name, pairs in matches.items():
        if not isinstance(pairs, (tuple, list)) or len(pairs) != 2:
            continue
        ref_values, cand_values = pairs
        for sample_index, (ref, cand) in enumerate(zip(ref_values, cand_values, strict=False)):
            errors.append(
                {
                    "tensor": str(name),
                    "sample_index": sample_index,
                    **_activation_error(ref, cand),
                }
            )
    errors.sort(
        key=lambda item: (
            item["normalized_rmse"] is None,
            -(item["normalized_rmse"] or 0.0),
        )
    )
    report = {
        **base,
        "status": "completed",
        "activation_comparisons": errors[:sample_limit],
        "matched_comparison_count": len(errors),
    }
    report_path = output / "activation-diff.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return {**report, "report_path": str(report_path)}
