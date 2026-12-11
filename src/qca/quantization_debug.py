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


def _rank_activation_errors(errors: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate paired activation error observations into a tensor-level ranking."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for item in errors:
        grouped.setdefault(item["tensor"], []).append(item)
    ranking: list[dict[str, Any]] = []
    for tensor_name, observations in grouped.items():
        valid = [
            float(item["normalized_rmse"])
            for item in observations
            if item["normalized_rmse"] is not None
        ]
        absolute = [
            float(item["mean_absolute_error"])
            for item in observations
            if item["mean_absolute_error"] is not None
        ]
        ranking.append({
            "tensor": tensor_name,
            "producer_op": observations[0].get("producer_op"),
            "sample_count": len(observations),
            "valid_sample_count": len(valid),
            "mean_normalized_rmse": float(np.mean(valid)) if valid else None,
            "max_normalized_rmse": float(np.max(valid)) if valid else None,
            "mean_absolute_error": float(np.mean(absolute)) if absolute else None,
        })
    ranking.sort(
        key=lambda item: (
            item["mean_normalized_rmse"] is None,
            -(item["mean_normalized_rmse"] or 0.0),
        )
    )
    return ranking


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
    try:
        import onnx

        source_graph = onnx.load_model(str(fp32), load_external_data=False).graph
        producer_ops = {
            output: node.op_type for node in source_graph.node for output in node.output if output
        }
    except Exception:
        producer_ops = {}
    errors: list[dict[str, Any]] = []
    for name, pairs in matches.items():
        if not isinstance(pairs, (tuple, list)) or len(pairs) != 2:
            continue
        ref_values, cand_values = pairs
        for sample_index, (ref, cand) in enumerate(zip(ref_values, cand_values, strict=False)):
            errors.append(
                {
                    "tensor": str(name),
                    "producer_op": producer_ops.get(str(name)),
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
        "layer_error_ranking": _rank_activation_errors(errors),
        "matched_comparison_count": len(errors),
        "matched_tensor_count": len(_rank_activation_errors(errors)),
        "interpretation": (
            "Layer ranking is based on normalized activation RMSE across the supplied "
            "calibration samples. It identifies numerical divergence, not causal "
            "accuracy sensitivity or runtime latency contribution."
        ),
    }
    report_path = output / "activation-diff.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return {**report, "report_path": str(report_path)}
