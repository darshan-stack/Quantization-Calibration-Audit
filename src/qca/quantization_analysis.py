"""Graph-level quantization diagnostics for ONNX artifacts.

The analysis is intentionally descriptive: it reports tensor distributions and
quantization parameters present in the serialized graph. It does not claim to
measure per-layer accuracy sensitivity or hardware execution coverage.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np


_WEIGHT_OPS = {"Conv", "ConvTranspose", "Gemm", "MatMul"}
_QUANTIZED_OPS = {
    "QLinearConv",
    "QLinearMatMul",
    "QLinearAdd",
    "QLinearMul",
    "QLinearAveragePool",
    "QLinearConcat",
    "QLinearSigmoid",
    "QLinearLeakyRelu",
}


def _load(path: str | Path) -> tuple[Any, Any]:
    try:
        import onnx
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Install ONNX support: pip install -e '.[onnx]'") from exc
    try:
        # Load external tensor payloads so initializer statistics are based on
        # actual values rather than external-data descriptors.
        return onnx, onnx.load_model(str(path), load_external_data=True)
    except Exception as exc:
        raise ValueError(f"Could not load ONNX graph for quantization analysis: {exc}") from exc


def _array(tensor: Any, numpy_helper: Any) -> np.ndarray | None:
    try:
        return np.asarray(numpy_helper.to_array(tensor))
    except Exception:
        return None


def _distribution(array: np.ndarray) -> dict[str, Any]:
    values = np.asarray(array, dtype=np.float64).reshape(-1)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return {
            "element_count": int(values.size),
            "finite_count": 0,
            "non_finite_count": int(values.size),
        }
    absolute = np.abs(finite)
    return {
        "element_count": int(values.size),
        "finite_count": int(finite.size),
        "non_finite_count": int(values.size - finite.size),
        "min": float(np.min(finite)),
        "max": float(np.max(finite)),
        "mean": float(np.mean(finite)),
        "stddev": float(np.std(finite)),
        "abs_max": float(np.max(absolute)),
        "zero_fraction": float(np.mean(finite == 0)),
        "percentiles": {
            "p01": float(np.percentile(finite, 1)),
            "p50": float(np.percentile(finite, 50)),
            "p99": float(np.percentile(finite, 99)),
        },
    }


def _attribute_int(node: Any, name: str, onnx: Any) -> int | None:
    for attribute in node.attribute:
        if attribute.name == name:
            try:
                return int(onnx.helper.get_attribute_value(attribute))
            except (TypeError, ValueError):
                return None
    return None


def analyze_quantization_graph(
    source_model: str | Path,
    quantized_model: str | Path,
    *,
    max_weight_tensors: int = 200,
) -> dict[str, Any]:
    """Summarize source weights, quantized graph operators and Q/DQ parameters."""
    if max_weight_tensors < 1:
        raise ValueError("max_weight_tensors must be positive")

    onnx, source = _load(source_model)
    _, quantized = _load(quantized_model)
    numpy_helper = onnx.numpy_helper

    source_initializers = {item.name: item for item in source.graph.initializer}
    source_arrays: dict[str, np.ndarray] = {}
    source_weight_names: set[str] = set()
    for node in source.graph.node:
        if node.op_type not in _WEIGHT_OPS or len(node.input) < 2:
            continue
        if node.input[1] in source_initializers:
            source_weight_names.add(node.input[1])

    weight_distributions: list[dict[str, Any]] = []
    for name in sorted(source_weight_names):
        tensor = source_initializers[name]
        array = _array(tensor, numpy_helper)
        if array is None or array.dtype.kind not in "fiu":
            continue
        source_arrays[name] = array
        if array.dtype.kind == "f":
            weight_distributions.append({
                "tensor": name,
                "shape": list(array.shape),
                "dtype": str(array.dtype),
                "distribution": _distribution(array),
            })
        if len(weight_distributions) >= max_weight_tensors:
            break

    quantized_initializers = {item.name: item for item in quantized.graph.initializer}
    producer_by_tensor = {
        output: node for node in quantized.graph.node for output in node.output if output
    }
    consumer_by_tensor: dict[str, list[Any]] = defaultdict(list)
    for node in quantized.graph.node:
        for input_name in node.input:
            if input_name:
                consumer_by_tensor[input_name].append(node)

    qdq_parameters: list[dict[str, Any]] = []
    quantized_weight_tensors: set[str] = set()
    for node in quantized.graph.node:
        if node.op_type != "DequantizeLinear" or len(node.input) < 2:
            continue
        quantized_name = node.input[0]
        quantized_tensor = quantized_initializers.get(quantized_name)
        scale_tensor = quantized_initializers.get(node.input[1])
        zero_tensor = (
            quantized_initializers.get(node.input[2])
            if len(node.input) > 2 and node.input[2]
            else None
        )
        if quantized_tensor is None or scale_tensor is None:
            continue
        quantized_array = _array(quantized_tensor, numpy_helper)
        scale_array = _array(scale_tensor, numpy_helper)
        zero_array = _array(zero_tensor, numpy_helper) if zero_tensor is not None else None
        if quantized_array is None or scale_array is None:
            continue
        downstream = consumer_by_tensor.get(node.output[0], [])
        weight_consumers = [
            item for item in downstream
            if item.op_type in _WEIGHT_OPS and len(item.input) > 1
            and item.input[1] == node.output[0]
        ]
        is_weight = bool(weight_consumers)
        if is_weight:
            quantized_weight_tensors.add(quantized_name)
        qdq_parameters.append({
            "quantized_tensor": quantized_name,
            "dequantized_tensor": node.output[0],
            "tensor_shape": list(quantized_array.shape),
            "quantized_dtype": str(quantized_array.dtype),
            "scale_count": int(scale_array.size),
            "scale_min": float(np.min(scale_array)),
            "scale_max": float(np.max(scale_array)),
            "zero_point_min": (
                int(np.min(zero_array)) if zero_array is not None else None
            ),
            "zero_point_max": (
                int(np.max(zero_array)) if zero_array is not None else None
            ),
            "axis": _attribute_int(node, "axis", onnx),
            "is_weight": is_weight,
            "consumer_operators": sorted({item.op_type for item in weight_consumers}),
        })

    source_operator_counts = Counter(node.op_type for node in source.graph.node)
    quantized_operator_counts = Counter(node.op_type for node in quantized.graph.node)
    qdq_outputs = {
        output
        for node in quantized.graph.node
        if node.op_type in {"DequantizeLinear", "QuantizeLinear"}
        for output in node.output
    }
    quantized_compute_counts: Counter[str] = Counter()
    unquantized_compute_counts: Counter[str] = Counter()
    for node in quantized.graph.node:
        if node.op_type in {"QuantizeLinear", "DequantizeLinear"}:
            continue
        if node.op_type in _QUANTIZED_OPS or any(
            input_name in qdq_outputs for input_name in node.input
        ):
            quantized_compute_counts[node.op_type] += 1
        else:
            unquantized_compute_counts[node.op_type] += 1

    source_float_weight_count = len(weight_distributions)
    return {
        "schema_version": "1.0",
        "source_model_sha256": _sha256(source_model),
        "quantized_model_sha256": _sha256(quantized_model),
        "source_operator_counts": dict(sorted(source_operator_counts.items())),
        "quantized_graph_operator_counts": dict(sorted(quantized_operator_counts.items())),
        "operator_quantization_coverage": {
            "method": (
                "Graph adjacency heuristic: compute nodes consuming a Q/DQ output, "
                "plus QLinear operators. This is not a runtime kernel coverage claim."
            ),
            "source_compute_operator_count": int(sum(source_operator_counts.values())),
            "quantized_graph_compute_operator_count": int(
                sum(quantized_compute_counts.values())
            ),
            "qdq_adjacent_operator_counts": dict(sorted(quantized_compute_counts.items())),
            "non_qdq_adjacent_operator_counts": dict(sorted(unquantized_compute_counts.items())),
            "qdq_node_count": int(sum(
                count for op, count in quantized_operator_counts.items()
                if op in {"QuantizeLinear", "DequantizeLinear"}
            )),
            "qlinear_operator_count": int(sum(
                count for op, count in quantized_operator_counts.items()
                if op in _QUANTIZED_OPS
            )),
        },
        "source_weight_distributions": weight_distributions,
        "source_weight_tensor_count": source_float_weight_count,
        "source_weight_tensor_limit": max_weight_tensors,
        "source_weight_tensor_truncated": len(source_weight_names) > len(weight_distributions)
        and len(weight_distributions) >= max_weight_tensors,
        "quantized_weight_tensor_count": len(quantized_weight_tensors),
        "qdq_parameters": qdq_parameters,
        "interpretation": [
            "Weight statistics describe stored source initializer values, not activation distributions.",
            "Q/DQ scales and zero points are read from the quantized ONNX graph.",
            "Graph adjacency does not prove that a provider executes an operator with an INT8 kernel.",
            "Per-layer accuracy sensitivity requires controlled layer-wise perturbation or ablation experiments and is not inferred here.",
        ],
    }


def _sha256(path: str | Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
