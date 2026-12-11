"""Stable experiment provenance and environment fingerprinting."""

from __future__ import annotations

import hashlib
import json
import os
import platform
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

from qca.calibration import ImagePreprocessing
from qca.config import AuditConfig


def sha256_file(path: str | Path) -> str:
    """Hash a file incrementally without loading it into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    """Hash canonical JSON so mapping insertion order does not affect identity."""
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _package_version(distribution: str) -> str | None:
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return None


def collect_environment(requested_provider: str, active_providers: list[str]) -> dict[str, Any]:
    """Collect descriptive host/runtime facts; these are not hardware certification."""
    return {
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "processor": platform.processor() or None,
        "logical_cpu_count": os.cpu_count(),
        "numpy": np.__version__,
        "onnx": _package_version("onnx"),
        "onnxruntime": ort.__version__,
        "pillow": _package_version("Pillow"),
        "qca": _package_version("quantization-calibration-audit"),
        "execution_provider_requested": requested_provider,
        "execution_providers_available": ort.get_available_providers(),
        "execution_providers_active": active_providers,
        "git_commit": os.environ.get("GIT_COMMIT") or os.environ.get("GITHUB_SHA"),
        "metadata_note": (
            "Host metadata is descriptive and may be incomplete; it does not establish "
            "target-device equivalence, accelerator utilization, power, or real-time guarantees."
        ),
    }


def build_provenance(
    *,
    config: AuditConfig,
    config_path: str | Path,
    manifest_path: str | Path,
    source_model_path: str | Path,
    quantized_model_path: str | Path,
    preprocessing: ImagePreprocessing,
    calibration_sample_ids: list[str],
    active_providers: list[str],
) -> dict[str, Any]:
    """Build content fingerprints and exact run settings for a completed audit."""
    config_snapshot_hash = sha256_file(config_path)
    normalized_config = config.model_dump(mode="json")
    sample_ids_hash = sha256_json(calibration_sample_ids)
    return {
        "fingerprints": {
            "config_snapshot_sha256": config_snapshot_hash,
            "normalized_config_sha256": sha256_json(normalized_config),
            "dataset_manifest_sha256": sha256_file(manifest_path),
            "source_model_sha256": sha256_file(source_model_path),
            "quantized_model_sha256": sha256_file(quantized_model_path),
            "preprocessing_sha256": preprocessing.fingerprint(),
            "calibration_sample_ids_sha256": sample_ids_hash,
        },
        "inputs": {
            "config_snapshot": Path(config_path).name,
            "dataset_manifest": Path(manifest_path).name,
            "source_model": Path(source_model_path).name,
            "quantized_model": Path(quantized_model_path).name,
            "calibration_sample_count": len(calibration_sample_ids),
            "calibration_sample_ids": list(calibration_sample_ids),
        },
        "settings": {
            "seed": config.seed,
            "calibration_samples_limit": config.calibration_samples,
            "activation_debug_samples": config.activation_debug_samples,
            "evaluation_split": config.evaluation_split,
            "execution_provider_requested": config.execution_provider,
            "warmup_runs_per_sample": config.warmup_runs,
            "benchmark_runs_per_sample": config.benchmark_runs,
            "intra_op_num_threads": config.intra_op_num_threads,
            "inter_op_num_threads": config.inter_op_num_threads,
            "quantization": {
                "format": config.quant_format,
                "activation_type": config.activation_type,
                "weight_type": config.weight_type,
                "calibration_method": config.calibration_method,
                "per_channel": config.per_channel,
                "reduce_range": config.reduce_range,
            },
            "preprocessing": preprocessing.model_dump(mode="json"),
        },
        "environment": collect_environment(config.execution_provider, active_providers),
        "reproducibility_note": (
            "Fingerprints identify the recorded inputs and settings. Exact bitwise "
            "reproduction is not guaranteed across hardware, runtime builds, providers, "
            "thread scheduling, or nondeterministic kernels."
        ),
    }
