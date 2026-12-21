"""Stable, runtime-neutral execution contracts.

Runtime adapters own engine/session construction and expose measured inference.
They do not quantize models or define task-specific evaluation semantics.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable


class RuntimeSessionError(RuntimeError):
    """Raised when a runtime cannot create or use a requested model session."""


@dataclass(frozen=True)
class RuntimeSessionConfig:
    """Portable session options plus opaque runtime-specific settings."""

    provider: str = "CPUExecutionProvider"
    intra_op_num_threads: int = 0
    inter_op_num_threads: int = 0
    profile_output_prefix: Path | None = None
    options: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if not self.provider:
            raise ValueError("provider must be a non-empty string")
        if self.intra_op_num_threads < 0 or self.inter_op_num_threads < 0:
            raise ValueError("thread counts must be non-negative")


@dataclass(frozen=True)
class ModelMetadata:
    """Runtime-reported model tensor metadata; shapes may contain symbolic axes."""

    name: str
    shape: tuple[Any, ...]
    dtype: str | None = None


@runtime_checkable
class RuntimeSession(Protocol):
    """Minimal synchronous inference session consumed by QCA evaluators."""

    @property
    def runtime_name(self) -> str: ...

    @property
    def runtime_version(self) -> str: ...

    @property
    def requested_provider(self) -> str: ...

    @property
    def active_providers(self) -> tuple[str, ...]: ...

    @property
    def inputs(self) -> tuple[ModelMetadata, ...]: ...

    @property
    def outputs(self) -> tuple[ModelMetadata, ...]: ...

    @property
    def supports_profiling(self) -> bool: ...

    def run(self, output_names: list[str] | None, feeds: dict[str, Any]) -> list[Any]: ...

    def end_profiling(self) -> str | None: ...

    def close(self) -> None: ...


@runtime_checkable
class RuntimeAdapter(Protocol):
    """Factory for runtime-specific synchronous inference sessions."""

    @property
    def runtime_name(self) -> str: ...

    @property
    def available_providers(self) -> tuple[str, ...]: ...

    def create_session(
        self, model_path: str | Path, config: RuntimeSessionConfig
    ) -> RuntimeSession: ...
