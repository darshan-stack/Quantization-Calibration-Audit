"""ONNX Runtime static post-training quantization adapter."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from qca.calibration import DeterministicCalibrationDataReader
from qca.config import AuditConfig


def quantize_onnx_model(
    source_model: str | Path,
    destination_model: str | Path,
    reader: DeterministicCalibrationDataReader,
    config: AuditConfig,
) -> dict[str, Any]:
    """Quantize an ONNX model using ORT static PTQ without modifying the source."""
    try:
        from onnxruntime.quantization import (
            CalibrationMethod,
            QuantFormat,
            QuantType,
            quantize_static,
        )
    except ImportError as exc:
        raise RuntimeError("Install the ONNX extra: pip install -e '.[onnx]'") from exc

    source = Path(source_model).resolve(strict=True)
    destination = Path(destination_model).resolve()
    if source == destination:
        raise ValueError("Quantized destination must not overwrite the source model")
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite existing artifact: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)

    format_map = {"QDQ": QuantFormat.QDQ, "QOperator": QuantFormat.QOperator}
    activation_map = {"QUInt8": QuantType.QUInt8, "QInt8": QuantType.QInt8}
    weight_map = {"QInt8": QuantType.QInt8, "QUInt8": QuantType.QUInt8}
    method_map = {
        "MinMax": CalibrationMethod.MinMax,
        "Entropy": CalibrationMethod.Entropy,
        "Percentile": CalibrationMethod.Percentile,
    }
    quantize_static(
        model_input=str(source),
        model_output=str(destination),
        calibration_data_reader=reader,
        quant_format=format_map[config.quant_format],
        activation_type=activation_map[config.activation_type],
        weight_type=weight_map[config.weight_type],
        calibrate_method=method_map[config.calibration_method],
        per_channel=config.per_channel,
        reduce_range=config.reduce_range,
    )
    if not destination.is_file() or destination.stat().st_size == 0:
        raise RuntimeError("ONNX Runtime did not produce a non-empty quantized model")
    return {
        "path": str(destination),
        "size_bytes": destination.stat().st_size,
        "quant_format": config.quant_format,
        "activation_type": config.activation_type,
        "weight_type": config.weight_type,
        "calibration_method": config.calibration_method,
        "per_channel": config.per_channel,
        "reduce_range": config.reduce_range,
        "calibration": reader.summary(),
    }
