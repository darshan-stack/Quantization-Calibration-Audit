"""ONNX Runtime implementation of QCA's runtime-neutral session contract."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from qca.runtime_adapters.base import (
    ModelMetadata,
    RuntimeSessionConfig,
    RuntimeSessionError,
)


class _ONNXRuntimeSession:
    def __init__(self, session: Any, *, version: str, requested_provider: str) -> None:
        self._session = session
        self._runtime_version = version
        self._requested_provider = requested_provider
        self._closed = False

    @property
    def runtime_name(self) -> str:
        return "onnxruntime"

    @property
    def runtime_version(self) -> str:
        return self._runtime_version

    @property
    def requested_provider(self) -> str:
        return self._requested_provider

    @property
    def active_providers(self) -> tuple[str, ...]:
        return tuple(self._session.get_providers())

    @property
    def inputs(self) -> tuple[ModelMetadata, ...]:
        return tuple(
            ModelMetadata(
                name=item.name,
                shape=tuple(item.shape),
                dtype=getattr(item, "type", None),
            )
            for item in self._session.get_inputs()
        )

    @property
    def outputs(self) -> tuple[ModelMetadata, ...]:
        return tuple(
            ModelMetadata(
                name=item.name,
                shape=tuple(item.shape),
                dtype=getattr(item, "type", None),
            )
            for item in self._session.get_outputs()
        )

    @property
    def supports_profiling(self) -> bool:
        return True

    def run(self, output_names: list[str] | None, feeds: dict[str, Any]) -> list[Any]:
        if self._closed:
            raise RuntimeSessionError("Runtime session is closed")
        return self._session.run(output_names, feeds)

    def end_profiling(self) -> str | None:
        if self._closed:
            raise RuntimeSessionError("Runtime session is closed")
        return self._session.end_profiling()

    def close(self) -> None:
        self._closed = True
        self._session = None


class ONNXRuntimeAdapter:
    """Construct ONNX Runtime sessions without exposing ORT to evaluators."""

    @property
    def runtime_name(self) -> str:
        return "onnxruntime"

    @property
    def available_providers(self) -> tuple[str, ...]:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeSessionError(
                "Install the ONNX extra: pip install -e '.[onnx]'"
            ) from exc
        return tuple(ort.get_available_providers())

    def create_session(
        self, model_path: str | Path, config: RuntimeSessionConfig
    ) -> _ONNXRuntimeSession:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeSessionError(
                "Install the ONNX extra: pip install -e '.[onnx]'"
            ) from exc

        available = list(ort.get_available_providers())
        if config.provider not in available:
            raise RuntimeSessionError(
                f"Requested provider {config.provider!r} is not available; available: {available}"
            )

        options = ort.SessionOptions()
        options.intra_op_num_threads = config.intra_op_num_threads
        options.inter_op_num_threads = config.inter_op_num_threads
        if config.profile_output_prefix is not None:
            options.enable_profiling = True
            options.profile_file_prefix = str(config.profile_output_prefix)

        try:
            session = ort.InferenceSession(
                str(Path(model_path)), sess_options=options, providers=[config.provider]
            )
        except Exception as exc:
            raise RuntimeSessionError(f"ONNX Runtime could not load model: {exc}") from exc

        active = list(session.get_providers())
        if not active or active[0] != config.provider:
            raise RuntimeSessionError(
                f"Requested provider {config.provider!r} was not selected; "
                f"active providers: {active}"
            )
        return _ONNXRuntimeSession(
            session, version=str(ort.__version__), requested_provider=config.provider
        )
