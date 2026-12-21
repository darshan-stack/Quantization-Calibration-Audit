"""ONNX Runtime evaluation for the explicitly supported YOLOv8 raw-output contract."""
from __future__ import annotations

import hashlib
import json
import math
import time
from contextlib import closing
from pathlib import Path
from typing import Any

import numpy as np

from qca.detection_dataset import load_coco_detection_dataset
from qca.detection_evaluation import (
    evaluate_detection_map,
    evaluate_detection_map_coco_style,
)
from qca.detector_adapters.yolov8 import decode_yolov8_raw_output
from qca.runtime_adapters import (
    ONNXRuntimeAdapter,
    RuntimeAdapter,
    RuntimeSessionConfig,
)


class DetectionRunnerError(ValueError):
    """Raised when an ONNX detector or its evaluation contract is unsupported."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _image_tensor(
    path: Path,
    *,
    width: int,
    height: int,
    layout: str,
    color_order: str,
    scale: float,
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
    interpolation: str,
    resize_mode: str,
    pad_value: int = 114,
) -> tuple[np.ndarray, float, float, float, float]:
    try:
        from PIL import Image
    except ImportError as exc:
        raise DetectionRunnerError("Install the ONNX extra: pip install -e '.[onnx]'") from exc
    resampling = {
        "nearest": Image.Resampling.NEAREST,
        "bilinear": Image.Resampling.BILINEAR,
        "bicubic": Image.Resampling.BICUBIC,
    }[interpolation]
    try:
        with Image.open(path) as source:
            image = source.convert("RGB")
            original_width, original_height = image.size
            if resize_mode == "stretch":
                resized_width, resized_height = width, height
                pad_x = pad_y = 0.0
            elif resize_mode == "letterbox":
                ratio = min(width / original_width, height / original_height)
                resized_width = min(width, max(1, round(original_width * ratio)))
                resized_height = min(height, max(1, round(original_height * ratio)))
                pad_x = float((width - resized_width) // 2)
                pad_y = float((height - resized_height) // 2)
            else:
                raise DetectionRunnerError("resize_mode must be 'stretch' or 'letterbox'")
            image = image.resize((resized_width, resized_height), resampling)
            if resize_mode == "letterbox":
                canvas = Image.new("RGB", (width, height), (pad_value, pad_value, pad_value))
                canvas.paste(image, (int(pad_x), int(pad_y)))
                image = canvas
            array = np.asarray(image, dtype=np.float32)
            scale_x = resized_width / original_width
            scale_y = resized_height / original_height
    except DetectionRunnerError:
        raise
    except Exception as exc:
        raise DetectionRunnerError(f"Cannot decode image {path.name}: {exc}") from exc
    if color_order == "BGR":
        array = array[:, :, ::-1]
    array = array * np.float32(scale)
    array = np.asarray(
        (array - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32),
        dtype=np.float32,
    )
    if layout == "NCHW":
        array = array.transpose(2, 0, 1)
    tensor = np.ascontiguousarray(array[None, ...], dtype=np.float32)
    return tensor, scale_x, scale_y, pad_x, pad_y


def _percentile(values: list[float], percentile: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), percentile))


def evaluate_yolov8_onnx_detection(
    model_path: str | Path,
    annotation_path: str | Path,
    image_root: str | Path,
    *,
    layout: str,
    category_ids: list[int],
    input_width: int,
    input_height: int,
    input_name: str | None = None,
    output_name: str | None = None,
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
    metric_iou_threshold: float = 0.5,
    match_policy: str = "greedy",
    max_detections: int = 300,
    warmup_runs: int = 5,
    repeats: int = 1,
    provider: str = "CPUExecutionProvider",
    runtime_adapter: RuntimeAdapter | None = None,
) -> dict[str, Any]:
    """Run one YOLOv8 raw-output ONNX model over a COCO bbox dataset.

    Images use the declared stretch or centered letterbox resize policy.
    Timing covers synchronous session.run only; image decode/preprocessing is excluded.
    """
    model = Path(model_path).expanduser().resolve(strict=True)
    if not model.is_file() or model.suffix.lower() != ".onnx":
        raise DetectionRunnerError("model_path must point to an existing .onnx file")
    if layout not in {"BCN", "BNC"}:
        raise DetectionRunnerError("layout must be explicitly declared as BCN or BNC")
    if match_policy != "greedy":
        raise DetectionRunnerError(
            "match_policy must be 'greedy'; global assignment is not valid for "
            "confidence-ranked average precision"
        )
    if input_layout not in {"NCHW", "NHWC"}:
        raise DetectionRunnerError("input_layout must be NCHW or NHWC")
    if color_order not in {"RGB", "BGR"}:
        raise DetectionRunnerError("color_order must be RGB or BGR")
    if interpolation not in {"nearest", "bilinear", "bicubic"}:
        raise DetectionRunnerError("Unsupported interpolation")
    if resize_mode not in {"stretch", "letterbox"}:
        raise DetectionRunnerError("resize_mode must be stretch or letterbox")
    if type(letterbox_pad_value) is not int or not 0 <= letterbox_pad_value <= 255:
        raise DetectionRunnerError("letterbox_pad_value must be an integer in [0, 255]")
    if input_width < 1 or input_height < 1 or warmup_runs < 0 or repeats < 1:
        raise DetectionRunnerError("Input dimensions/repeats are invalid")
    if not math.isfinite(scale) or scale <= 0:
        raise DetectionRunnerError("scale must be finite and positive")
    if len(mean) != 3 or len(std) != 3 or not all(math.isfinite(v) for v in mean + std):
        raise DetectionRunnerError("mean and std must contain three finite values")
    if any(value <= 0 for value in std):
        raise DetectionRunnerError("std values must be positive")

    dataset = load_coco_detection_dataset(annotation_path, image_root)
    dataset_categories = {item["class_id"] for item in dataset["categories"]}
    if len(category_ids) != len(set(category_ids)) or set(category_ids) != dataset_categories:
        raise DetectionRunnerError(
            "category_ids must uniquely map every COCO category in model class-channel order"
        )
    adapter = runtime_adapter or ONNXRuntimeAdapter()
    try:
        session = adapter.create_session(
            model, RuntimeSessionConfig(provider=provider)
        )
    except Exception as exc:
        raise DetectionRunnerError(f"Runtime could not load model: {exc}") from exc
    with closing(session):
        inputs, outputs = session.inputs, session.outputs
        if len(inputs) != 1:
            raise DetectionRunnerError(f"Expected exactly one model input; found {len(inputs)}")
        if len(outputs) != 1:
            raise DetectionRunnerError(f"Expected exactly one model output; found {len(outputs)}")
        input_meta, output_meta = inputs[0], outputs[0]
        if input_name is not None and input_name != input_meta.name:
            raise DetectionRunnerError(
                f"input_name {input_name!r} does not match {input_meta.name!r}"
            )
        if output_name is not None and output_name != output_meta.name:
            raise DetectionRunnerError(
                f"output_name {output_name!r} does not match {output_meta.name!r}"
            )
        if input_meta.dtype != "tensor(float)":
            raise DetectionRunnerError(f"Expected float32 input, found {input_meta.dtype}")
        if output_meta.dtype != "tensor(float)":
            raise DetectionRunnerError(f"Expected float32 raw output, found {output_meta.dtype}")
        if len(input_meta.shape) != 4:
            raise DetectionRunnerError(f"Expected rank-4 image input, found {input_meta.shape}")
        expected = ([1, 3, input_height, input_width] if input_layout == "NCHW"
                    else [1, input_height, input_width, 3])
        for axis, (actual, wanted) in enumerate(zip(input_meta.shape, expected, strict=True)):
            if isinstance(actual, int) and actual > 0 and actual != wanted:
                raise DetectionRunnerError(
                    f"Model input axis {axis} is {actual}; "
                    f"requested input contract requires {wanted}"
                )
        if len(output_meta.shape) != 3:
            raise DetectionRunnerError(
                f"YOLOv8 raw output must be rank 3; found {output_meta.shape}"
            )
        active_providers = list(session.active_providers)
        if provider not in active_providers:
            raise DetectionRunnerError(
                f"Requested provider {provider} is not active; active providers: {active_providers}"
            )

        image_root_path = Path(image_root).expanduser().resolve(strict=True)
        images = dataset["images"]
        first = images[0]
        first_path = (image_root_path / first["file_name"]).resolve(strict=True)
        try:
            first_path.relative_to(image_root_path)
        except ValueError as exc:
            raise DetectionRunnerError("Dataset image path escapes image root") from exc
        warmup_tensor, _, _, _, _ = _image_tensor(
            first_path, width=input_width, height=input_height, layout=input_layout,
            color_order=color_order, scale=scale, mean=mean, std=std,
            interpolation=interpolation, resize_mode=resize_mode,
            pad_value=letterbox_pad_value,
        )
        for _ in range(warmup_runs):
            session.run([output_meta.name], {input_meta.name: warmup_tensor})

        predictions: list[dict[str, Any]] = []
        latencies_ms: list[float] = []
        for image in images:
            image_path = (image_root_path / image["file_name"]).resolve(strict=True)
            try:
                image_path.relative_to(image_root_path)
            except ValueError as exc:
                raise DetectionRunnerError("Dataset image path escapes image root") from exc
            tensor, scale_x, scale_y, pad_x, pad_y = _image_tensor(
                image_path, width=input_width, height=input_height, layout=input_layout,
                color_order=color_order, scale=scale, mean=mean, std=std,
                interpolation=interpolation, resize_mode=resize_mode,
                pad_value=letterbox_pad_value,
            )
            raw_output: np.ndarray | None = None
            for _ in range(repeats):
                started = time.perf_counter()
                raw_output = session.run([output_meta.name], {input_meta.name: tensor})[0]
                latencies_ms.append((time.perf_counter() - started) * 1000.0)
            if raw_output is None:
                raise DetectionRunnerError("Detector produced no output")
            original_width, original_height = image["width"], image["height"]
            predictions.extend(decode_yolov8_raw_output(
                raw_output, image_id=str(image["image_id"]), category_ids=category_ids,
                original_width=original_width, original_height=original_height,
                input_width=input_width, input_height=input_height, layout=layout,
                score_threshold=score_threshold, iou_threshold=nms_iou_threshold,
                max_detections=max_detections,
                scale_x=scale_x, scale_y=scale_y, pad_x=pad_x, pad_y=pad_y,
            ))

        metrics = evaluate_detection_map(
            dataset["ground_truth"],
            predictions,
            iou_threshold=metric_iou_threshold,
            match_policy=match_policy,
        )
        coco_style_metrics = evaluate_detection_map_coco_style(
            dataset["ground_truth"], predictions
        )
        mean_latency = float(np.mean(latencies_ms))
        return {
            "schema_version": "1.0",
            "task": "object_detection",
            "model": {
                "path": model.name, "sha256": _sha256(model), "size_bytes": model.stat().st_size,
                "input": {"name": input_meta.name, "shape": input_meta.shape,
                          "layout": input_layout, "dtype": input_meta.dtype},
                "output": {"name": output_meta.name, "shape": output_meta.shape,
                           "layout": layout, "dtype": output_meta.dtype},
            },
            "dataset": {
                "annotation_sha256": dataset["annotation_sha256"],
                "image_count": dataset["image_count"],
                "annotation_count": dataset["annotation_count"],
                "image_manifest_sha256": hashlib.sha256(json.dumps(
                    [(item["image_id"], item["sha256"]) for item in images],
                    separators=(",", ":"), sort_keys=True,
                ).encode()).hexdigest(),
                "categories": dataset["categories"],
            },
            "runtime": {
                "name": adapter.runtime_name,
                "version": session.runtime_version,
                "onnxruntime_version": (
                    session.runtime_version if adapter.runtime_name == "onnxruntime" else None
                ),
                "requested_provider": provider,
                "active_providers": active_providers,
            },
            "preprocessing": {
                "method": resize_mode, "width": input_width, "height": input_height,
                "letterbox_pad_value": (
                    letterbox_pad_value if resize_mode == "letterbox" else None
                ),
                "letterbox_alignment": "center" if resize_mode == "letterbox" else None,
                "layout": input_layout, "color_order": color_order, "scale": scale,
                "mean": list(mean), "std": list(std), "interpolation": interpolation,
                "fingerprint": hashlib.sha256(json.dumps({
                    "width": input_width, "height": input_height, "layout": input_layout,
                    "color_order": color_order, "scale": scale, "mean": mean, "std": std,
                    "interpolation": interpolation, "resize_mode": resize_mode,
                    "letterbox_pad_value": (
                        letterbox_pad_value if resize_mode == "letterbox" else None
                    ),
                    "letterbox_alignment": "center" if resize_mode == "letterbox" else None,
                }, sort_keys=True).encode()).hexdigest(),
            },
            "decoder": {"name": "yolov8_raw", "layout": layout,
                        "category_ids_in_model_order": category_ids,
                        "score_threshold": score_threshold, "nms_iou_threshold": nms_iou_threshold,
                        "match_policy": match_policy, "max_detections": max_detections},
            "metrics": metrics,
            "coco_style_metrics": coco_style_metrics,
            "benchmark": {
                "measurement": "synchronous runtime session.run per image; preprocessing excluded",
                "warmup_runs": warmup_runs, "repeats_per_image": repeats,
                "timed_invocations": len(latencies_ms),
                "mean_latency_ms": mean_latency,
                "p50_latency_ms": _percentile(latencies_ms, 50),
                "p95_latency_ms": _percentile(latencies_ms, 95),
                "p99_latency_ms": _percentile(latencies_ms, 99),
                "throughput_images_per_second": 1000.0 / mean_latency if mean_latency > 0 else None,
            },
            "prediction_count": len(predictions),
            "limitations": [
                (
                    "Only a single-input, single-output float32 YOLOv8 raw detection "
                    "export is supported."
                ),
                (
                    "The declared output layout, class-channel order and post-sigmoid score "
                    "contract must be verified against the exact export."
                ),
                (
                    "The selected stretch or centered letterbox resize policy must match "
                    "the exact model export contract."
                ),
                "QCA COCO-style AP/AR summaries are reported; they are not full COCOeval parity.",
                (
                    "Latency excludes image decoding and preprocessing; throughput is "
                    "single-stream session.run throughput."
                ),
                (
                    "Only the selected execution provider is requested; provider assignment "
                    "must be inspected before hardware claims."
                ),
            ],
        }


def evaluate_yolov8_onnx_pair(
    fp32_model: str | Path,
    int8_model: str | Path,
    annotation_path: str | Path,
    image_root: str | Path,
    **kwargs: Any,
) -> dict[str, Any]:
    """Evaluate FP32 and INT8 artifacts under one identical declared protocol."""
    fp32 = evaluate_yolov8_onnx_detection(
        fp32_model, annotation_path, image_root, **kwargs
    )
    int8 = evaluate_yolov8_onnx_detection(
        int8_model, annotation_path, image_root, **kwargs
    )
    return {
        "schema_version": "1.0",
        "task": "paired_object_detection_quantization_audit",
        "protocol": {
            "same_annotation_file": fp32["dataset"]["annotation_sha256"]
            == int8["dataset"]["annotation_sha256"],
            "same_image_manifest": fp32["dataset"]["image_manifest_sha256"]
            == int8["dataset"]["image_manifest_sha256"],
            "same_preprocessing": fp32["preprocessing"]["fingerprint"]
            == int8["preprocessing"]["fingerprint"],
            "same_decoder_contract": fp32["decoder"] == int8["decoder"],
            "same_runtime_provider": fp32["runtime"]["requested_provider"]
            == int8["runtime"]["requested_provider"],
        },
        "fp32": fp32,
        "int8": int8,
        "delta": {
            "map_absolute": (int8["metrics"]["mean_average_precision"]
                             - fp32["metrics"]["mean_average_precision"]),
            "map_50_95_absolute": (int8["coco_style_metrics"]["map_50_95"]
                                   - fp32["coco_style_metrics"]["map_50_95"]),
            "p95_latency_ms": (int8["benchmark"]["p95_latency_ms"]
                               - fp32["benchmark"]["p95_latency_ms"]),
            "model_size_bytes": (int8["model"]["size_bytes"]
                                 - fp32["model"]["size_bytes"]),
        },
        "limitations": [
            (
                "This paired evaluator does not quantize models; it compares supplied "
                "FP32 and INT8 ONNX artifacts."
            ),
            (
                "A fair comparison requires equivalent model semantics and an "
                "explicitly verified export contract."
            ),
            "QCA COCO-style IoU-averaged AP is not full COCOeval parity.",
        ],
    }
