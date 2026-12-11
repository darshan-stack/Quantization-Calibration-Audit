"""Read-only ONNX model validation and provenance capture.

This module does not rewrite or optimize the supplied model. It validates the artifact,
records its interface and graph characteristics, and hashes referenced external data.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class TensorPort(BaseModel):
    """A graph input or output as declared by ONNX."""

    name: str
    element_type: str
    shape: list[int | str | None]


class ExternalDataArtifact(BaseModel):
    """A tensor payload stored outside the primary ONNX protobuf."""

    location: str
    sha256: str
    size_bytes: int


class ModelManifest(BaseModel):
    """Stable, JSON-serializable description of an inspected ONNX artifact."""

    model_config = ConfigDict(extra="forbid")
    schema_version: str = "1.0"
    model_path: str
    model_sha256: str
    model_size_bytes: int = Field(ge=0)
    ir_version: int
    opsets: dict[str, int]
    producer_name: str
    producer_version: str
    graph_name: str
    node_count: int = Field(ge=0)
    operator_counts: dict[str, int]
    inputs: list[TensorPort]
    outputs: list[TensorPort]
    external_data: list[ExternalDataArtifact] = Field(default_factory=list)


class ModelIntakeError(ValueError):
    """Raised when an ONNX artifact cannot be safely inspected."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tensor_port(value_info: Any, onnx: Any) -> TensorPort:
    tensor_type = value_info.type.tensor_type
    element_type = (
        onnx.TensorProto.DataType.Name(tensor_type.elem_type)
        if tensor_type.elem_type
        else "UNDEFINED"
    )
    dimensions: list[int | str | None] = []
    for dim in tensor_type.shape.dim:
        if dim.HasField("dim_value"):
            dimensions.append(int(dim.dim_value))
        elif dim.dim_param:
            dimensions.append(dim.dim_param)
        else:
            dimensions.append(None)
    return TensorPort(name=value_info.name, element_type=element_type, shape=dimensions)


def inspect_onnx_model(model_path: str | Path, *, run_checker: bool = True) -> ModelManifest:
    """Validate and describe an ONNX model without mutating its bytes.

    External tensor payloads are resolved relative to the model directory and rejected
    if they escape that directory or do not exist.
    """
    path = Path(model_path).expanduser()
    if not path.exists() or not path.is_file():
        raise ModelIntakeError(f"ONNX model does not exist or is not a file: {path}")
    if path.suffix.lower() != ".onnx":
        raise ModelIntakeError(f"Expected a .onnx file, received: {path.name}")
    try:
        import onnx
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ModelIntakeError(
            "ONNX support is optional. Install it with: pip install -e '.[onnx]'"
        ) from exc

    try:
        if run_checker:
            onnx.checker.check_model(str(path))
        model = onnx.load_model(str(path), load_external_data=False)
    except Exception as exc:
        raise ModelIntakeError(f"ONNX validation failed for {path.name}: {exc}") from exc

    base_dir = path.resolve().parent
    external_artifacts: list[ExternalDataArtifact] = []
    seen_external: set[str] = set()
    for initializer in model.graph.initializer:
        if initializer.data_location != onnx.TensorProto.EXTERNAL:
            continue
        metadata = {item.key: item.value for item in initializer.external_data}
        location = metadata.get("location")
        if not location:
            raise ModelIntakeError(f"External tensor {initializer.name!r} has no data location")
        payload = (base_dir / location).resolve()
        try:
            payload.relative_to(base_dir)
        except ValueError as exc:
            raise ModelIntakeError(
                f"External tensor data escapes model directory: {location}"
            ) from exc
        if not payload.is_file():
            raise ModelIntakeError(f"External tensor data file is missing: {location}")
        normalized_location = payload.relative_to(base_dir).as_posix()
        if normalized_location not in seen_external:
            external_artifacts.append(
                ExternalDataArtifact(
                    location=normalized_location,
                    sha256=_sha256(payload),
                    size_bytes=payload.stat().st_size,
                )
            )
            seen_external.add(normalized_location)

    operator_counts: dict[str, int] = {}
    for node in model.graph.node:
        operator_counts[node.op_type] = operator_counts.get(node.op_type, 0) + 1
    initializer_names = {item.name for item in model.graph.initializer}
    graph_inputs = [item for item in model.graph.input if item.name not in initializer_names]
    opsets = {item.domain or "ai.onnx": int(item.version) for item in model.opset_import}

    return ModelManifest(
        model_path=str(path.resolve()),
        model_sha256=_sha256(path),
        model_size_bytes=path.stat().st_size,
        ir_version=int(model.ir_version),
        opsets=opsets,
        producer_name=model.producer_name,
        producer_version=model.producer_version,
        graph_name=model.graph.name,
        node_count=len(model.graph.node),
        operator_counts=dict(sorted(operator_counts.items())),
        inputs=[_tensor_port(item, onnx) for item in graph_inputs],
        outputs=[_tensor_port(item, onnx) for item in model.graph.output],
        external_data=external_artifacts,
    )
