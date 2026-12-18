"""Non-destructive ONNX preprocessing and graph optimization artifacts."""

from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path
from typing import Any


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
                },
                "ort_optimized": {
                    "path": str(optimized_path),
                    "sha256": _sha256(optimized_path),
                    "size_bytes": optimized_path.stat().st_size,
                    "graph": optimized_graph,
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
            "interpretation": [
                "All derived artifacts are written separately; the source model is unchanged.",
                "Shape inference adds metadata and may not resolve dynamic dimensions.",
                "ORT graph optimization is provider- and version-dependent.",
                "Session provider availability does not prove every node uses that provider.",
                "Optimized graph structure is not a latency or accuracy measurement; evaluate it.",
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
