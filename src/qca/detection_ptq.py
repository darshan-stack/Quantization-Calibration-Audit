"""Reproducible YOLOv8 ONNX Runtime static-PTQ benchmark orchestration."""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path
from typing import Any

import numpy as np

from qca.calibration import DeterministicCalibrationDataReader
from qca.config import AuditConfig
from qca.detection_dataset import load_coco_detection_dataset
from qca.detection_runner import evaluate_yolov8_onnx_pair
from qca.detector_adapters.preprocessing import DetectionPreprocessingContract
from qca.quantization import quantize_onnx_model


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class DetectionCalibrationReader(DeterministicCalibrationDataReader):
    """Deterministic rewindable reader over a COCO image partition only."""

    def __init__(
        self,
        dataset: dict[str, Any],
        image_root: str | Path,
        contract: DetectionPreprocessingContract,
        input_name: str,
        sample_limit: int | None = None,
    ) -> None:
        if sample_limit is not None and (
            isinstance(sample_limit, bool)
            or not isinstance(sample_limit, int)
            or sample_limit < 1
        ):
            raise ValueError("sample_limit must be a positive integer")
        self._root = Path(image_root).expanduser().resolve(strict=True)
        self._contract = contract
        self._input_name = input_name
        self._images = list(dataset["images"])
        if sample_limit is not None:
            self._images = self._images[:sample_limit]
        if not self._images:
            raise ValueError("Calibration partition contains no images")
        self._index = 0

    def get_next(self) -> dict[str, np.ndarray] | None:
        if self._index >= len(self._images):
            return None
        item = self._images[self._index]
        self._index += 1
        image_path = (self._root / item["file_name"]).resolve(strict=True)
        if not image_path.is_relative_to(self._root):
            raise ValueError(f"Calibration image path escapes image root: {item['file_name']}")
        tensor, _, _, _, _ = self._contract.preprocess(image_path)
        return {self._input_name: tensor}

    def rewind(self) -> None:
        self._index = 0

    def summary(self) -> dict[str, Any]:
        return {
            "sample_count": len(self._images),
            "sample_ids": [item["image_id"] for item in self._images],
            "image_manifest_sha256": hashlib.sha256(
                json.dumps(
                    [(item["image_id"], item["sha256"]) for item in self._images],
                    separators=(",", ":"),
                ).encode("utf-8")
            ).hexdigest(),
        }


def run_yolov8_ptq_benchmark(
    fp32_model: str | Path,
    calibration_annotations: str | Path,
    calibration_image_root: str | Path,
    evaluation_annotations: str | Path,
    evaluation_image_root: str | Path,
    output_dir: str | Path,
    *,
    layout: str,
    category_ids: list[int],
    input_width: int,
    input_height: int,
    evaluation_role: str = "validation",
    input_name: str | None = None,
    input_layout: str = "NCHW",
    color_order: str = "RGB",
    scale: float = 1.0 / 255.0,
    mean: tuple[float, float, float] = (0.0, 0.0, 0.0),
    std: tuple[float, float, float] = (1.0, 1.0, 1.0),
    interpolation: str = "bilinear",
    resize_mode: str = "stretch",
    letterbox_pad_value: int = 114,
    score_threshold: float = 0.25,
    nms_iou_threshold: float = 0.45,
    max_detections: int = 300,
    warmup_runs: int = 10,
    repeats: int = 30,
    provider: str = "CPUExecutionProvider",
    quant_format: str = "QDQ",
    activation_type: str = "QUInt8",
    weight_type: str = "QInt8",
    calibration_method: str = "MinMax",
    per_channel: bool = True,
    reduce_range: bool = False,
    calibration_samples: int | None = None,
) -> dict[str, Any]:
    """Quantize from a calibration partition and evaluate on a separate partition."""
    if evaluation_role not in {"validation", "locked_test"}:
        raise ValueError("evaluation_role must be 'validation' or 'locked_test'")
    if (
        not category_ids
        or any(type(category_id) is not int or category_id < 0 for category_id in category_ids)
        or len(category_ids) != len(set(category_ids))
    ):
        raise ValueError("category_ids must be unique non-negative integers")
    source = Path(fp32_model).expanduser().resolve(strict=True)
    if not source.is_file() or source.suffix.lower() != ".onnx":
        raise ValueError("fp32_model must be an existing ONNX file")
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    quantized = output / f"{source.stem}.ort-ptq.int8.onnx"
    report_path = output / "benchmark.json"
    if quantized.exists():
        raise FileExistsError(f"Refusing to overwrite existing artifact: {quantized}")
    if report_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing benchmark report: {report_path}")

    calibration = load_coco_detection_dataset(calibration_annotations, calibration_image_root)
    evaluation = load_coco_detection_dataset(evaluation_annotations, evaluation_image_root)
    expected_categories = set(category_ids)
    if expected_categories != {item["class_id"] for item in calibration["categories"]}:
        raise ValueError("category_ids must match calibration COCO categories")
    if expected_categories != {item["class_id"] for item in evaluation["categories"]}:
        raise ValueError("category_ids must match evaluation COCO categories")
    calibration_hashes = {item["sha256"] for item in calibration["images"]}
    evaluation_hashes = {item["sha256"] for item in evaluation["images"]}
    overlap = calibration_hashes.intersection(evaluation_hashes)
    if overlap:
        raise ValueError(
            "Calibration and evaluation partitions contain identical image content "
            f"({len(overlap)} shared SHA-256 hashes)"
        )

    contract = DetectionPreprocessingContract(
        width=input_width, height=input_height, layout=input_layout,
        color_order=color_order, scale=scale, mean=mean, std=std,
        interpolation=interpolation, resize_mode=resize_mode, pad_value=letterbox_pad_value,
    )
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError("Install the ONNX extra: pip install -e '.[onnx]'") from exc
    session = ort.InferenceSession(str(source), providers=[provider])
    inputs = session.get_inputs()
    if len(inputs) != 1:
        raise ValueError(f"Expected exactly one detector input; found {len(inputs)}")
    model_input = inputs[0]
    if input_name is not None and input_name != model_input.name:
        raise ValueError(f"input_name {input_name!r} does not match {model_input.name!r}")
    if model_input.type != "tensor(float)" or len(model_input.shape) != 4:
        raise ValueError("Detector calibration requires one float32 rank-4 image input")
    expected = ([1, 3, input_height, input_width] if input_layout == "NCHW"
                else [1, input_height, input_width, 3])
    for axis, (actual, wanted) in enumerate(zip(model_input.shape, expected, strict=True)):
        if isinstance(actual, int) and actual > 0 and actual != wanted:
            raise ValueError(
                f"Model input axis {axis} is {actual}; preprocessing requires {wanted}"
            )

    reader = DetectionCalibrationReader(
        calibration, calibration_image_root, contract, model_input.name, calibration_samples
    )
    calibration_count = reader.summary()["sample_count"]
    audit_config = AuditConfig(
        quant_format=quant_format, activation_type=activation_type, weight_type=weight_type,
        calibration_method=calibration_method, per_channel=per_channel, reduce_range=reduce_range,
        calibration_samples=calibration_count, execution_provider=provider,
        warmup_runs=warmup_runs, benchmark_runs=repeats,
    )
    quantization = quantize_onnx_model(source, quantized, reader, audit_config)

    try:
        import onnx
        from onnx import TensorProto
    except ImportError as exc:
        raise RuntimeError("Install the ONNX extra: pip install -e '.[onnx]'") from exc
    quantized_graph = onnx.load(quantized)
    onnx.checker.check_model(quantized_graph)
    operators = [node.op_type for node in quantized_graph.graph.node]
    graph_evidence = {
        "quantize_linear_nodes": operators.count("QuantizeLinear"),
        "dequantize_linear_nodes": operators.count("DequantizeLinear"),
        "int8_initializers": sum(
            initializer.data_type == TensorProto.INT8
            for initializer in quantized_graph.graph.initializer
        ),
        "uint8_initializers": sum(
            initializer.data_type == TensorProto.UINT8
            for initializer in quantized_graph.graph.initializer
        ),
        "onnx_checker": "passed",
    }
    if quant_format == "QDQ" and (
        graph_evidence["quantize_linear_nodes"] == 0
        or graph_evidence["dequantize_linear_nodes"] == 0
    ):
        raise RuntimeError("Expected ORT QDQ graph, but Q/DQ operators were not found")

    paired = evaluate_yolov8_onnx_pair(
        source, quantized, evaluation_annotations, evaluation_image_root,
        layout=layout, category_ids=category_ids, input_width=input_width,
        input_height=input_height, input_layout=input_layout, color_order=color_order,
        scale=scale, mean=mean, std=std, interpolation=interpolation,
        resize_mode=resize_mode, letterbox_pad_value=letterbox_pad_value,
        score_threshold=score_threshold, nms_iou_threshold=nms_iou_threshold,
        max_detections=max_detections, warmup_runs=warmup_runs, repeats=repeats,
        provider=provider,
    )
    if not all(paired["protocol"].values()):
        raise RuntimeError("FP32/INT8 paired evaluation protocol equality check failed")

    result = {
        "schema_version": "1.0",
        "task": "yolov8_static_ptq_benchmark",
        "model": {
            "fp32_path": str(source), "fp32_sha256": _sha256(source),
            "fp32_size_bytes": source.stat().st_size,
            "int8_path": str(quantized), "int8_sha256": _sha256(quantized),
            "int8_size_bytes": quantized.stat().st_size,
        },
        "partitions": {
            "calibration": {
                "annotation_sha256": calibration["annotation_sha256"],
                "image_manifest_sha256": reader.summary()["image_manifest_sha256"],
                "image_count": calibration_count,
            },
            "evaluation": {
                "role": evaluation_role,
                "annotation_sha256": evaluation["annotation_sha256"],
                "image_manifest_sha256": paired["fp32"]["dataset"]["image_manifest_sha256"],
                "image_count": evaluation["image_count"],
            },
            "identical_image_content_overlap": 0,
        },
        "preprocessing": contract.to_dict(),
        "quantization": {
            "config": audit_config.model_dump(mode="json"),
            "result": quantization,
            "graph_evidence": graph_evidence,
        },
        "environment": {
            "python": sys.version, "platform": platform.platform(),
            "onnxruntime": ort.__version__, "provider_requested": provider,
        },
        "paired_evaluation": paired,
        "limitations": [
            "Calibration/evaluation overlap checks detect identical file content, "
            "not near-duplicates.",
            "The caller must ensure the evaluation role matches the dataset governance policy.",
            "Latency measures synchronous session.run and excludes image decoding "
            "and preprocessing.",
            "QCA COCO-style AP/AR summaries are not full COCOeval parity.",
            "A single run does not establish universal INT8 speed or quality claims.",
        ],
    }
    result["report_path"] = str(report_path)
    report_path.write_text(
        json.dumps(result, indent=2, sort_keys=True, default=str), encoding="utf-8"
    )
    return result
