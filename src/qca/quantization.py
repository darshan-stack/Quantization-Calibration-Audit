"""ONNX Runtime static post-training quantization adapter."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from qca.calibration import DeterministicCalibrationDataReader
from qca.config import AuditConfig


def validate_quantization_opset(model_path: str | Path, *, per_channel: bool) -> int:
    """Reject ONNX opsets that cannot represent the requested ORT PTQ graph.

    ONNX Runtime static quantization requires the standard ONNX opset 10 or newer.
    Per-channel Q/DQ quantization uses the axis attribute introduced in opset 13.
    QCA deliberately does not rewrite the caller's source model implicitly.
    """
    try:
        import onnx
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("Install the ONNX extra: pip install -e '.[onnx]'") from exc

    try:
        model = onnx.load_model(str(model_path), load_external_data=False)
    except Exception as exc:
        raise ValueError(f"Could not read ONNX model opset metadata: {exc}") from exc

    standard_opset = next(
        (
            int(item.version)
            for item in model.opset_import
            if item.domain in {"", "ai.onnx"}
        ),
        None,
    )
    if standard_opset is None:
        raise ValueError("ONNX model does not declare the standard ai.onnx opset")
    if standard_opset < 10:
        raise ValueError(
            f"ONNX opset {standard_opset} is not supported for ONNX Runtime static "
            "quantization; opset 10 or newer is required. Convert the model with the "
            "ONNX version converter, validate it with onnx.checker and compare FP32 "
            "outputs before using the converted model."
        )
    if per_channel and standard_opset < 13:
        raise ValueError(
            f"Per-channel Q/DQ quantization requires ONNX opset 13 or newer because "
            f"DequantizeLinear axis is unavailable at opset {standard_opset}. "
            "Upgrade and validate the model, or explicitly disable per_channel."
        )
    return standard_opset


def quantize_onnx_model(
    source_model: str | Path,
    destination_model: str | Path,
    reader: DeterministicCalibrationDataReader,
    config: AuditConfig,
) -> dict[str, Any]:
    """Quantize an ONNX model using ORT static PTQ without modifying the source."""
    source = Path(source_model).resolve(strict=True)
    destination = Path(destination_model).resolve()
    if source == destination:
        raise ValueError("Quantized destination must not overwrite the source model")
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite existing artifact: {destination}")

    source_opset = validate_quantization_opset(source, per_channel=config.per_channel)

    try:
        from onnxruntime.quantization import (
            CalibrationMethod,
            QuantFormat,
            QuantType,
            quantize_static,
        )
    except ImportError as exc:
        raise RuntimeError("Install the ONNX extra: pip install -e '.[onnx]'") from exc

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
        "source_opset": source_opset,
        "quant_format": config.quant_format,
        "activation_type": config.activation_type,
        "weight_type": config.weight_type,
        "calibration_method": config.calibration_method,
        "per_channel": config.per_channel,
        "reduce_range": config.reduce_range,
        "calibration": reader.summary(),
    }
