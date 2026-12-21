"""OpenVINO implementation of QCA's runtime-neutral inference contract."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from qca.runtime_adapters.base import (
    ModelMetadata,
    RuntimeSessionConfig,
    RuntimeSessionError,
)


def _device_name(provider: str) -> str:
    aliases = {
        "CPUExecutionProvider": "CPU",
        "GPUExecutionProvider": "GPU",
        "NPUExecutionProvider": "NPU",
    }
    return aliases.get(provider, provider)


def _provider_name(device: str) -> str:
    aliases = {"CPU": "CPUExecutionProvider", "GPU": "GPUExecutionProvider",
               "NPU": "NPUExecutionProvider"}
    return aliases.get(device, f"{device}ExecutionProvider")


def _shape(port: Any) -> tuple[int | str, ...]:
    partial_shape = port.get_partial_shape()
    result: list[int | str] = []
    for dimension in partial_shape:
        if dimension.is_dynamic:
            result.append(-1)
        elif hasattr(dimension, "get_length"):
            result.append(int(dimension.get_length()))
        else:
            result.append(int(dimension))
    return tuple(result)


def _dtype(port: Any) -> str:
    element_type = port.get_element_type().to_string()
    mapping = {
        "f32": "tensor(float)",
        "f16": "tensor(float16)",
        "i8": "tensor(int8)",
        "u8": "tensor(uint8)",
        "i32": "tensor(int32)",
        "i64": "tensor(int64)",
        "boolean": "tensor(bool)",
    }
    return mapping.get(element_type, f"tensor({element_type})")


def _metadata(port: Any) -> ModelMetadata:
    names = list(port.get_names())
    name = port.get_any_name() if names else str(port.get_node().get_friendly_name())
    return ModelMetadata(name=name, shape=_shape(port), dtype=_dtype(port))


class _OpenVINOSession:
    def __init__(self, compiled_model: Any, *, version: str, device: str) -> None:
        self._compiled_model = compiled_model
        self._request = compiled_model.create_infer_request()
        self._version = version
        self._device = device
        self._closed = False
        self._inputs = tuple(_metadata(port) for port in compiled_model.inputs)
        self._outputs = tuple(_metadata(port) for port in compiled_model.outputs)
        self._input_ports = {
            _metadata(port).name: port for port in compiled_model.inputs
        }
        self._output_ports = {
            _metadata(port).name: port for port in compiled_model.outputs
        }

    @property
    def runtime_name(self) -> str:
        return "openvino"

    @property
    def runtime_version(self) -> str:
        return self._version

    @property
    def requested_provider(self) -> str:
        return _provider_name(self._device)

    @property
    def active_providers(self) -> tuple[str, ...]:
        return (self.requested_provider,)

    @property
    def inputs(self) -> tuple[ModelMetadata, ...]:
        return self._inputs

    @property
    def outputs(self) -> tuple[ModelMetadata, ...]:
        return self._outputs

    @property
    def supports_profiling(self) -> bool:
        return False

    def run(self, output_names: list[str] | None, feeds: dict[str, Any]) -> list[Any]:
        if self._closed:
            raise RuntimeSessionError("Runtime session is closed")
        unknown_inputs = set(feeds) - set(self._input_ports)
        if unknown_inputs:
            raise RuntimeSessionError(f"Unknown input names: {sorted(unknown_inputs)}")
        infer_inputs = {self._input_ports[name]: value for name, value in feeds.items()}
        try:
            results = self._request.infer(infer_inputs)
            names = output_names if output_names is not None else list(self._output_ports)
            return [results[self._output_ports[name]] for name in names]
        except Exception as exc:
            raise RuntimeSessionError(f"OpenVINO inference failed: {exc}") from exc

    def end_profiling(self) -> str | None:
        if self._closed:
            raise RuntimeSessionError("Runtime session is closed")
        return None

    def close(self) -> None:
        self._closed = True
        self._request = None
        self._compiled_model = None
        self._input_ports = {}
        self._output_ports = {}


class OpenVINOAdapter:
    """Create OpenVINO inference sessions; CPU is the default execution device."""

    @property
    def runtime_name(self) -> str:
        return "openvino"

    @property
    def available_providers(self) -> tuple[str, ...]:
        try:
            import openvino as ov
        except ImportError as exc:
            raise RuntimeSessionError(
                "Install the OpenVINO extra: pip install -e '.[openvino]'"
            ) from exc
        return tuple(_provider_name(device) for device in ov.Core().available_devices)

    def create_session(
        self, model_path: str | Path, config: RuntimeSessionConfig
    ) -> _OpenVINOSession:
        try:
            import openvino as ov
        except ImportError as exc:
            raise RuntimeSessionError(
                "Install the OpenVINO extra: pip install -e '.[openvino]'"
            ) from exc

        if config.profile_output_prefix is not None:
            raise RuntimeSessionError(
                "OpenVINO profiling is not exposed by this adapter; omit profile_output_prefix."
            )
        if config.inter_op_num_threads != 0:
            raise RuntimeSessionError(
                "OpenVINO adapter does not expose inter-op thread configuration."
            )

        device = _device_name(config.provider)
        available = list(ov.Core().available_devices)
        if device not in available:
            raise RuntimeSessionError(
                f"Requested device {device!r} is not available; available devices: {available}"
            )

        properties: dict[str, Any] = dict(config.options or {})
        if config.intra_op_num_threads:
            properties["INFERENCE_NUM_THREADS"] = config.intra_op_num_threads
        try:
            core = ov.Core()
            model = core.read_model(str(Path(model_path)))
            compiled = core.compile_model(model, device, properties)
        except Exception as exc:
            raise RuntimeSessionError(f"OpenVINO could not compile model: {exc}") from exc

        return _OpenVINOSession(
            compiled, version=str(ov.__version__), device=device
        )
