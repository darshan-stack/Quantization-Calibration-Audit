"""Strict, safe YAML project configuration loading."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class AuditConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    project_name: str = "Quantization Calibration Audit"
    output_dir: Path = Path("runs")
    max_accuracy_drop_pp: float = Field(default=1.0, ge=0.0)
    min_slice_samples: int = Field(
        default=0,
        ge=0,
        description="Slices with fewer samples are flagged in diagnostics and warnings, not gated.",
    )
    warmup_runs: int = Field(default=10, ge=0)
    benchmark_runs: int = Field(default=100, ge=1)
    intra_op_num_threads: int = Field(default=0, ge=0)
    inter_op_num_threads: int = Field(default=0, ge=0)
    calibration_samples: int = Field(default=256, ge=1)
    activation_debug_samples: int = Field(
        default=0, ge=0,
        description="Calibration samples for intermediate activation diagnostics; 0 disables it.",
    )
    enable_runtime_profiling: bool = Field(
        default=False,
        description="Collect ONNX Runtime node/provider trace diagnostics for FP32 and INT8.",
    )
    quant_format: str = "QDQ"
    activation_type: str = "QUInt8"
    weight_type: str = "QInt8"
    calibration_method: str = "MinMax"
    model_path: str | None = None
    dataset_manifest: str | None = None
    dataset_root: str | None = None
    preprocessing: dict[str, Any] = Field(default_factory=dict)
    seed: int = 0
    per_channel: bool = True
    reduce_range: bool = False
    execution_provider: str = "CPUExecutionProvider"
    evaluation_split: str = "validation"
    max_p95_latency_ms: float | None = Field(default=None, gt=0)
    allow_test_split_for_evaluation: bool = Field(
        default=False,
        description=(
            "If true, permit evaluation_split=test. Test split must remain held out "
            "for final confirmation only."
        ),
    )

    @model_validator(mode="after")
    def validate_choices(self) -> AuditConfig:
        if self.quant_format not in {"QDQ", "QOperator"}:
            raise ValueError("quant_format must be QDQ or QOperator")
        if self.calibration_method not in {"MinMax", "Entropy", "Percentile"}:
            raise ValueError("Unsupported calibration_method")
        if self.activation_type not in {"QUInt8", "QInt8"}:
            raise ValueError("activation_type must be QUInt8 or QInt8")
        if self.weight_type not in {"QUInt8", "QInt8"}:
            raise ValueError("weight_type must be QUInt8 or QInt8")
        if self.evaluation_split not in {"validation", "test"}:
            raise ValueError("evaluation_split must be validation or test")
        if self.evaluation_split == "test" and not self.allow_test_split_for_evaluation:
            raise ValueError(
                "evaluation_split=test is not allowed by default. "
                "The test split must remain held out for final deployment confirmation only. "
                "Set allow_test_split_for_evaluation=true to override "
                "(not recommended for iterative tuning)."
            )
        if self.seed < 0:
            raise ValueError("seed cannot be negative")
        return self


def load_config(path: str | Path) -> AuditConfig:
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        raw: Any = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ValueError("Configuration root must be a YAML mapping")
    return AuditConfig.model_validate(raw)
