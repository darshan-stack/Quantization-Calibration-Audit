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
    warmup_runs: int = Field(default=10, ge=0)
    benchmark_runs: int = Field(default=100, ge=1)
    calibration_samples: int = Field(default=256, ge=1)
    quant_format: str = "QDQ"
    activation_type: str = "QUInt8"
    weight_type: str = "QInt8"
    calibration_method: str = "MinMax"\n    model_path: str | None = None\n    dataset_manifest: str | None = None\n    dataset_root: str | None = None\n    preprocessing: dict[str, Any] = Field(default_factory=dict)\n    seed: int = 0\n    per_channel: bool = True\n    reduce_range: bool = False\n    execution_provider: str = "CPUExecutionProvider"\n    evaluation_split: str = "validation"\n    max_p95_latency_ms: float | None = Field(default=None, gt=0)\n

    @model_validator(mode="after")
    def validate_choices(self) -> AuditConfig:
        if self.quant_format not in {"QDQ", "QOperator"}:
            raise ValueError("quant_format must be QDQ or QOperator")
        if self.calibration_method not in {"MinMax", "Entropy", "Percentile"}:
            raise ValueError("Unsupported calibration_method")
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
