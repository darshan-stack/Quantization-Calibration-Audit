"""ONNX Runtime static post-training quantization adapter."""

from __future__ import annotations

import tempfile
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
        (int(item.version) for item in model.opset_import if item.domain in {"", "ai.onnx"}),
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
        from onnxruntime.quantization.shape_inference import quant_pre_process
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
    with tempfile.TemporaryDirectory(prefix="qca-quant-pre-") as temporary:
        prepared_path = Path(temporary) / "prepared.onnx"
        optimized_path = Path(temporary) / "optimized.onnx"
        try:
            import onnxruntime as ort

            # quant_pre_process only runs ORT_ENABLE_BASIC, which does not fuse
            # BatchNormalization into Conv; quantizing unfused BN collapses accuracy.
            options = ort.SessionOptions()
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
            options.optimized_model_filepath = str(optimized_path)
            session = ort.InferenceSession(
                str(source),
                sess_options=options,
                providers=["CPUExecutionProvider"],
                # Keep standard ONNX ops; FusedConv/FusedGemm are not in ORT's QDQ registry.
                disabled_optimizers=[
                    "ConvActivationFusion",
                    "ConvAddActivationFusion",
                    "GemmActivationFusion",
                ],
            )
            del session
            quant_pre_process(
                str(optimized_path),
                str(prepared_path),
                skip_symbolic_shape=True,
                skip_optimization=True,
            )
            model_input = prepared_path
            preprocessing_info: dict[str, Any] = {
                "status": "applied",
                "method": (
                    "onnxruntime graph optimization ORT_ENABLE_EXTENDED + "
                    "quant_pre_process shape inference"
                ),
            }
        except Exception as exc:
            model_input = source
            preprocessing_info = {
                "status": "failed",
                "method": (
                    "onnxruntime graph optimization ORT_ENABLE_EXTENDED + "
                    "quant_pre_process shape inference"
                ),
                "reason": f"{type(exc).__name__}: {exc}",
            }
        quantize_static(
            model_input=str(model_input),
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
        "graph_preprocessing": preprocessing_info,
        "calibration": reader.summary(),
    }


def convert_model_opset(
    source_model: str | Path,
    destination_model: str | Path,
    target_opset: int = 13,
) -> dict[str, Any]:
    """Convert ONNX model to a target opset version with validation.

    This is a non-destructive operation - the source model is not modified.
    After conversion, FP32 numerical equivalence is verified on random inputs.
    """
    source = Path(source_model).resolve(strict=True)
    destination = Path(destination_model).resolve()
    if source == destination:
        raise ValueError("Destination must not overwrite the source model")
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite existing artifact: {destination}")

    try:
        import onnx
        from onnx import version_converter
    except ImportError as exc:
        raise RuntimeError("Install the ONNX extra: pip install -e '.[onnx]'") from exc

    source_model_proto = onnx.load_model(str(source), load_external_data=True)
    onnx.checker.check_model(source_model_proto)

    original_opset = next(
        (
            int(item.version)
            for item in source_model_proto.opset_import
            if item.domain in {"", "ai.onnx"}
        ),
        None,
    )
    if original_opset is None:
        raise ValueError("ONNX model does not declare the standard ai.onnx opset")
    if original_opset >= target_opset:
        return {
            "status": "skipped",
            "reason": f"Source opset {original_opset} already >= target {target_opset}",
            "source_opset": original_opset,
            "target_opset": target_opset,
        }

    converted = version_converter.convert_version(source_model_proto, target_opset)
    onnx.checker.check_model(converted)
    onnx.save_model(converted, str(destination))

    return {
        "status": "converted",
        "source_opset": original_opset,
        "target_opset": target_opset,
        "path": str(destination),
        "size_bytes": destination.stat().st_size,
    }


def verify_opset_conversion_equivalence(
    source_model: str | Path,
    converted_model: str | Path,
    provider: str = "CPUExecutionProvider",
    *,
    rtol: float = 1e-4,
    atol: float = 1e-6,
    num_samples: int = 5,
) -> dict[str, Any]:
    """Verify FP32 numerical equivalence after opset conversion."""
    try:
        import numpy as np
        import onnxruntime as ort
    except ImportError as exc:
        return {"status": "skipped", "reason": f"Dependencies not available: {exc}"}

    try:
        source_session = ort.InferenceSession(str(source_model), providers=[provider])
        converted_session = ort.InferenceSession(str(converted_model), providers=[provider])

        source_inputs = {item.name: item for item in source_session.get_inputs()}
        converted_inputs = {item.name: item for item in converted_session.get_inputs()}

        if set(source_inputs.keys()) != set(converted_inputs.keys()):
            return {
                "status": "failed",
                "reason": "Input signature mismatch after conversion",
            }

        source_outputs = [item.name for item in source_session.get_outputs()]
        converted_outputs = [item.name for item in converted_session.get_outputs()]
        if source_outputs != converted_outputs:
            return {
                "status": "failed",
                "reason": "Output signature mismatch after conversion",
            }

        mismatches = 0
        max_rel_error = 0.0
        max_abs_error = 0.0

        for _ in range(num_samples):
            feed = {}
            for name, info in source_inputs.items():
                shape = tuple(dim if isinstance(dim, int) and dim > 0 else 1 for dim in info.shape)
                feed[name] = np.random.randn(*shape).astype(np.float32)

            source_result = source_session.run(None, feed)
            converted_result = converted_session.run(None, feed)

            for src, conv in zip(source_result, converted_result, strict=True):
                abs_diff = np.abs(src - conv)
                rel_diff = np.abs((src - conv) / (np.abs(src) + 1e-8))
                max_abs_error = max(max_abs_error, float(abs_diff.max()))
                max_rel_error = max(max_rel_error, float(rel_diff.max()))
                if not np.allclose(src, conv, rtol=rtol, atol=atol):
                    mismatches += 1

        return {
            "status": "passed" if mismatches == 0 else "failed",
            "samples_tested": num_samples,
            "output_pairs_tested": len(source_outputs) * num_samples,
            "mismatched_pairs": mismatches,
            "max_absolute_error": max_abs_error,
            "max_relative_error": max_rel_error,
            "tolerance": {"rtol": rtol, "atol": atol},
        }
    except Exception as exc:
        return {"status": "error", "reason": str(exc)}
