"""Non-destructive ONNX preprocessing and graph optimization artifacts."""

from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np


class PreprocessingError(ValueError):
    """Raised when a derived ONNX preprocessing artifact cannot be produced."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _graph_summary(model: Any) -> dict[str, Any]:
    operators = Counter(node.op_type for node in model.graph.node)
    return {
        "node_count": len(model.graph.node),
        "operator_counts": dict(sorted(operators.items())),
        "input_names": [item.name for item in model.graph.input],
        "output_names": [item.name for item in model.graph.output],
    }


def _verify_numerical_equivalence(
    source_path: Path,
    derived_path: Path,
    provider: str,
    *,
    rtol: float = 1e-4,
    atol: float = 1e-6,
    num_samples: int = 3,
) -> dict[str, Any]:
    """Verify that derived model produces numerically equivalent outputs to source.

    Generates random inputs matching the source model's input signatures and compares
    outputs using relative and absolute tolerances.
    """
    try:
        import onnxruntime as ort
    except ImportError as exc:
        return {"status": "skipped", "reason": f"ONNX Runtime not available: {exc}"}

    try:
        source_model = ort.InferenceSession(str(source_path), providers=[provider])
        derived_model = ort.InferenceSession(str(derived_path), providers=[provider])

        source_inputs = {item.name: item for item in source_model.get_inputs()}
        derived_inputs = {item.name: item for item in derived_model.get_inputs()}

        if set(source_inputs.keys()) != set(derived_inputs.keys()):
            return {
                "status": "failed",
                "reason": (
                    f"Input signature mismatch: source={sorted(source_inputs.keys())}, "
                    f"derived={sorted(derived_inputs.keys())}"
                ),
            }

        source_outputs = [item.name for item in source_model.get_outputs()]
        derived_outputs = [item.name for item in derived_model.get_outputs()]
        if source_outputs != derived_outputs:
            return {
                "status": "failed",
                "reason": (
                    f"Output signature mismatch: source={source_outputs}, "
                    f"derived={derived_outputs}"
                ),
            }

        mismatches = 0
        max_rel_error = 0.0
        max_abs_error = 0.0

        for _ in range(num_samples):
            feed = {}
            for name, info in source_inputs.items():
                shape = tuple(dim if isinstance(dim, int) and dim > 0 else 1 for dim in info.shape)
                feed[name] = np.random.randn(*shape).astype(np.float32)

            source_result = source_model.run(None, feed)
            derived_result = derived_model.run(None, feed)

            for src, der in zip(source_result, derived_result, strict=True):
                abs_diff = np.abs(src - der)
                rel_diff = np.abs((src - der) / (np.abs(src) + 1e-8))
                max_abs_error = max(max_abs_error, float(abs_diff.max()))
                max_rel_error = max(max_rel_error, float(rel_diff.max()))
                if not np.allclose(src, der, rtol=rtol, atol=atol):
                    mismatches += 1

        return {
            "status": "passed" if mismatches == 0 else "failed",
            "samples_tested": num_samples,
            "output_pairs_tested": len(source_outputs) * num_samples,
            "mismatched_pairs": mismatches,
            "max_absolute_error": max_abs_error,
            "max_relative_error": max_rel_error,
            "tolerance": {"rtol": rtol, "atol": atol},
        }
    except Exception as exc:
        return {"status": "error", "reason": str(exc)}


def preprocess_onnx_model(
    source_model: str | Path,
    output_dir: str | Path,
    *,
    provider: str = "CPUExecutionProvider",
) -> dict[str, Any]:
    """Create shape-inferred and ORT-optimized ONNX artifacts without changing source.

    Shape inference and ORT graph optimization are separate artifacts. ORT optimization
    uses a fresh session with the requested execution provider; it does not imply that
    every graph node executes on that provider at runtime.
    """
    source = Path(source_model).expanduser().resolve(strict=True)
    if not source.is_file() or source.suffix.lower() != ".onnx":
        raise PreprocessingError("Source model must be an existing .onnx file")

    destination = Path(output_dir).expanduser().resolve()
    if destination == source.parent or source.is_relative_to(destination):
        raise PreprocessingError("Output directory must not contain or replace the source model")
    destination.mkdir(parents=True, exist_ok=True)

    shape_path = destination / "model.shape-inferred.onnx"
    optimized_path = destination / "model.ort-optimized.onnx"
    report_path = destination / "preprocessing.json"
    for artifact in (shape_path, optimized_path, report_path):
        if artifact.exists():
            raise FileExistsError(f"Refusing to overwrite existing artifact: {artifact}")

    try:
        import onnx
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise PreprocessingError(
            "Install ONNX support: pip install -e '.[onnx]'"
        ) from exc

    try:
        import onnxruntime as ort
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise PreprocessingError(
            "Install ONNX Runtime: pip install -e '.[onnx]'"
        ) from exc

    available = ort.get_available_providers()
    if provider not in available:
        raise PreprocessingError(
            f"Execution provider {provider!r} is unavailable. Available providers: "
            f"{', '.join(available)}"
        )

    try:
        source_model_proto = onnx.load_model(str(source), load_external_data=True)
        onnx.checker.check_model(source_model_proto)
        inferred = onnx.shape_inference.infer_shapes(source_model_proto)
        onnx.checker.check_model(inferred)
        onnx.save_model(inferred, str(shape_path))
    except Exception as exc:
        shape_path.unlink(missing_ok=True)
        raise PreprocessingError(f"ONNX shape inference failed: {exc}") from exc

    shape_equiv = _verify_numerical_equivalence(source, shape_path, provider)

    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.optimized_model_filepath = str(optimized_path)
    try:
        session = ort.InferenceSession(
            str(shape_path),
            sess_options=options,
            providers=[provider],
        )
        active_providers = session.get_providers()
        del session
    except Exception as exc:
        shape_path.unlink(missing_ok=True)
        optimized_path.unlink(missing_ok=True)
        raise PreprocessingError(
            f"ONNX Runtime graph optimization failed with {provider}: {exc}"
        ) from exc

    optimized_equiv = _verify_numerical_equivalence(source, optimized_path, provider)

    try:
        original_graph = _graph_summary(onnx.load_model(str(source), load_external_data=False))
        shape_graph = _graph_summary(onnx.load_model(str(shape_path), load_external_data=False))
        optimized_graph = _graph_summary(
            onnx.load_model(str(optimized_path), load_external_data=False)
        )
        report = {
            "schema_version": "1.0",
            "source": {
                "path": str(source),
                "sha256": _sha256(source),
                "size_bytes": source.stat().st_size,
                "graph": original_graph,
            },
            "artifacts": {
                "shape_inferred": {
                    "path": str(shape_path),
                    "sha256": _sha256(shape_path),
                    "size_bytes": shape_path.stat().st_size,
                    "graph": shape_graph,
                    "numerical_equivalence": shape_equiv,
                },
                "ort_optimized": {
                    "path": str(optimized_path),
                    "sha256": _sha256(optimized_path),
                    "size_bytes": optimized_path.stat().st_size,
                    "graph": optimized_graph,
                    "numerical_equivalence": optimized_equiv,
                },
            },
            "runtime": {
                "onnx_version": onnx.__version__,
                "onnxruntime_version": ort.__version__,
                "requested_provider": provider,
                "session_providers": active_providers,
                "optimization_level": "ORT_ENABLE_ALL",
            },
            "graph_diff": {
                "source_to_shape_inferred_node_delta": (
                    shape_graph["node_count"] - original_graph["node_count"]
                ),
                "shape_inferred_to_ort_optimized_node_delta": (
                    optimized_graph["node_count"] - shape_graph["node_count"]
                ),
                "source_operator_counts": original_graph["operator_counts"],
                "optimized_operator_counts": optimized_graph["operator_counts"],
            },
            "numerical_equivalence": {
                "shape_inferred": shape_equiv,
                "ort_optimized": optimized_equiv,
                "interpretation": (
                    "Numerical equivalence uses random Gaussian inputs with rtol=1e-4, atol=1e-6. "
                    "Pass means all output tensors match within tolerance. "
                    "Failure may indicate optimization changed semantics; evaluate on real data."
                ),
            },
            "interpretation": [
                "All derived artifacts are written separately; the source model is unchanged.",
                "Shape inference adds metadata and may not resolve dynamic dimensions.",
                "ORT graph optimization is provider- and version-dependent.",
                "Session provider availability does not prove every node uses that provider.",
                "Optimized graph structure is not a latency or accuracy measurement; evaluate it.",
                "Numerical equivalence is verified on random inputs; "
                "not a guarantee for real data.",
            ],
        }
        import json

        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    except Exception as exc:
        shape_path.unlink(missing_ok=True)
        optimized_path.unlink(missing_ok=True)
        report_path.unlink(missing_ok=True)
        raise PreprocessingError(f"Could not write preprocessing report: {exc}") from exc

    return report
