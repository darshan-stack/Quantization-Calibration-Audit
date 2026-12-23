"""Command-line entry point."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from qca.baseline import BaselineRegistry, compare_reports, export_ci_gate_results
from qca.calibration import ImagePreprocessing
from qca.config import load_config
from qca.contracts import ExperimentReport
from qca.datasets import DatasetManifest, audit_manifest
from qca.detection_dataset import load_coco_detection_dataset
from qca.detection_runner import evaluate_yolov8_onnx_pair
from qca.model_validation import validate_classifier_contract
from qca.onnx_intake import inspect_onnx_model
from qca.onnx_preprocessing import preprocess_onnx_model
from qca.optimization_search import run_optimization_search
from qca.pipeline import load_dataset_manifest, run_audit
from qca.quantization_debug import debug_quantization_loss


def _validate_dataset(
    manifest_path: str | Path,
    dataset_root: str | Path,
    evaluation_split: str,
) -> dict[str, Any]:
    """Validate manifest paths, content leakage and classification labels."""
    path = Path(manifest_path).expanduser().resolve(strict=True)
    with path.open("r", encoding="utf-8") as handle:
        manifest = DatasetManifest.model_validate(json.load(handle))

    summary = audit_manifest(manifest, dataset_root)
    calibration_records = [
        sample for sample in manifest.samples if sample.split == "calibration"
    ]
    evaluation_records = [
        sample for sample in manifest.samples if sample.split == evaluation_split
    ]
    if not calibration_records:
        raise ValueError("Dataset must contain at least one calibration sample")
    if not evaluation_records:
        raise ValueError(f"No samples found for evaluation split {evaluation_split!r}")

    for sample in evaluation_records:
        if sample.label is None:
            raise ValueError(
                f"Every sample in evaluation split {evaluation_split!r} must have a label"
            )
        try:
            label_index = int(sample.label)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Evaluation label for sample {sample.sample_id!r} must be an integer "
                "class index matching the model output."
            ) from exc
        if label_index < 0:
            raise ValueError(
                f"Evaluation label for sample {sample.sample_id!r} cannot be negative"
            )

    return {
        "status": "passed",
        "evaluation_split": evaluation_split,
        "manifest": str(path),
        "dataset_root": str(Path(dataset_root).expanduser().resolve(strict=True)),
        "summary": summary,
        "checks": {
            "calibration_samples_present": len(calibration_records),
            "evaluation_samples_labelled": len(evaluation_records),
            "cross_split_content_leakage": summary["cross_split_content_duplicates"],
            "duplicate_content_groups": summary["duplicate_content_groups"],
        },
    }


def _float_triplet(value: str) -> tuple[float, float, float]:
    try:
        items = tuple(float(part.strip()) for part in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected three comma-separated numbers") from exc
    if len(items) != 3:
        raise argparse.ArgumentTypeError("Expected three comma-separated numbers")
    return items


def _int_list(value: str) -> list[int]:
    try:
        items = [int(part.strip()) for part in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected comma-separated integer category IDs") from exc
    if not items or len(items) != len(set(items)) or any(item < 0 for item in items):
        raise argparse.ArgumentTypeError("Category IDs must be unique non-negative integers")
    return items


def _load_report(path: str | Path) -> ExperimentReport:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    return ExperimentReport.model_validate(data)


def main() -> None:
    parser = argparse.ArgumentParser(prog="qca", description="Quantization Calibration Audit")
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate_parser = subparsers.add_parser(
        "validate-config", help="Validate a YAML experiment config"
    )
    validate_parser.add_argument("config")

    dataset_parser = subparsers.add_parser(
        "validate-dataset",
        help="Validate a dataset manifest, sample files, split leakage and labels",
    )
    dataset_parser.add_argument("manifest", help="Path to dataset manifest JSON")
    dataset_parser.add_argument("dataset_root", help="Directory containing manifest sample files")
    dataset_parser.add_argument(
        "--evaluation-split",
        choices=("validation", "test"),
        default="validation",
        help="Classification split whose labels must be integer class indices",
    )

    inspect_parser = subparsers.add_parser(
        "inspect-model", help="Validate and describe an ONNX model"
    )
    inspect_parser.add_argument("model", help="Path to the source .onnx model")
    inspect_parser.add_argument(
        "--no-checker",
        action="store_true",
        help="Skip ONNX checker validation (not recommended)",
    )

    preprocess_parser = subparsers.add_parser(
        "preprocess-model",
        help="Create non-destructive shape-inferred and ONNX Runtime-optimized artifacts",
    )
    preprocess_parser.add_argument("model", help="Path to the source .onnx model")
    preprocess_parser.add_argument("--output-dir", required=True)
    preprocess_parser.add_argument(
        "--provider",
        default="CPUExecutionProvider",
        help="ONNX Runtime execution provider used to create the optimized graph",
    )

    model_validation_parser = subparsers.add_parser(
        "validate-model",
        help="Preflight ONNX classifier I/O, preprocessing and dataset labels",
    )
    model_validation_parser.add_argument("config", help="Path to YAML audit configuration")

    detection_dataset_parser = subparsers.add_parser(
        "validate-detection-dataset",
        help="Validate COCO bbox annotations and image files",
    )
    detection_dataset_parser.add_argument("annotations", help="Path to COCO annotations JSON")
    detection_dataset_parser.add_argument("--image-root", required=True)

    detection_parser = subparsers.add_parser(
        "evaluate-detection-pair",
        help="Compare supplied FP32 and INT8 YOLOv8 raw ONNX detection models",
    )
    detection_parser.add_argument("fp32_model")
    detection_parser.add_argument("int8_model")
    detection_parser.add_argument("annotations", help="COCO bbox annotation JSON")
    detection_parser.add_argument("--image-root", required=True)
    detection_parser.add_argument("--layout", choices=["BCN", "BNC"], required=True)
    detection_parser.add_argument("--category-ids", type=_int_list, required=True,
                                   help="COCO category IDs in model class-channel order")
    detection_parser.add_argument("--input-width", type=int, required=True)
    detection_parser.add_argument("--input-height", type=int, required=True)
    detection_parser.add_argument("--input-layout", choices=["NCHW", "NHWC"], default="NCHW")
    detection_parser.add_argument("--color-order", choices=["RGB", "BGR"], default="RGB")
    detection_parser.add_argument("--scale", type=float, default=1.0 / 255.0)
    detection_parser.add_argument("--mean", type=_float_triplet, default=(0.0, 0.0, 0.0))
    detection_parser.add_argument("--std", type=_float_triplet, default=(1.0, 1.0, 1.0))
    detection_parser.add_argument("--interpolation",
                                  choices=["nearest", "bilinear", "bicubic"], default="bilinear")
    detection_parser.add_argument("--resize-mode", choices=["stretch", "letterbox"],
                                  default="stretch",
                                  help="Image resize policy; letterbox uses centered padding")
    detection_parser.add_argument("--letterbox-pad-value", type=int, default=114,
                                  help="RGB padding value for letterbox mode (0-255)")
    detection_parser.add_argument("--score-threshold", type=float, default=0.25)
    detection_parser.add_argument("--nms-iou-threshold", type=float, default=0.45)
    detection_parser.add_argument("--metric-iou-threshold", type=float, default=0.5)
    detection_parser.add_argument("--match-policy", choices=["greedy"],
                                  default="greedy")
    detection_parser.add_argument("--max-detections", type=int, default=300)
    detection_parser.add_argument("--warmup-runs", type=int, default=5)
    detection_parser.add_argument("--repeats", type=int, default=1)
    detection_parser.add_argument("--provider", default="CPUExecutionProvider")
    detection_parser.add_argument(
        "--max-area-map-drop-pp",
        type=float,
        help=(
            "Maximum FP32-to-INT8 COCO-style AP drop for each object-size "
            "slice, in percentage points"
        ),
    )
    detection_parser.add_argument(
        "--max-class-map-drop-pp",
        type=float,
        help="Maximum FP32-to-INT8 COCO-style AP drop for each class, in percentage points",
    )
    detection_parser.add_argument(
        "--min-detection-slice-ground-truths",
        type=int,
        default=20,
        help="Minimum ground-truth instances required for a configured slice gate (default: 20)",
    )
    detection_parser.add_argument("--output", help="Optional path for the JSON result")

    audit_parser = subparsers.add_parser(
        "audit", help="Run the complete FP32-to-INT8 classification audit"
    )
    audit_parser.add_argument("config", help="Path to YAML audit configuration")

    search_parser = subparsers.add_parser(
        "optimize", help="Run a bounded, validation-only PTQ candidate search"
    )
    search_parser.add_argument("config", help="Path to YAML audit configuration")
    search_parser.add_argument("--output-dir", required=True)
    search_parser.add_argument("--max-candidates", type=int, default=8)

    debug_parser = subparsers.add_parser(
        "debug-quantization",
        help="Instrument FP32 and INT8 graphs or compare activations with a reader",
    )
    debug_parser.add_argument("float_model")
    debug_parser.add_argument("quantized_model")
    debug_parser.add_argument("--output-dir", required=True)
    debug_parser.add_argument("--sample-limit", type=int, default=8)

    # Baseline commands
    baseline_parser = subparsers.add_parser("baseline", help="Manage baseline registry")
    baseline_subparsers = baseline_parser.add_subparsers(dest="baseline_command", required=True)

    baseline_register = baseline_subparsers.add_parser(
        "register", help="Register an audit report as a baseline"
    )
    baseline_register.add_argument("report", help="Path to audit.json report")
    baseline_register.add_argument("--name", help="Optional name for the baseline")
    baseline_register.add_argument(
        "--registry-dir",
        default="~/.local/share/qca/baselines",
        help="Baseline registry directory",
    )

    baseline_list = baseline_subparsers.add_parser("list", help="List registered baselines")
    baseline_list.add_argument(
        "--registry-dir",
        default="~/.local/share/qca/baselines",
        help="Baseline registry directory",
    )

    baseline_compare = baseline_subparsers.add_parser(
        "compare", help="Compare a candidate report against a baseline"
    )
    baseline_compare.add_argument("candidate", help="Path to candidate audit.json report")
    baseline_compare.add_argument("--baseline", help="Baseline key (omit to auto-match)")
    baseline_compare.add_argument(
        "--registry-dir",
        default="~/.local/share/qca/baselines",
        help="Baseline registry directory",
    )
    baseline_compare.add_argument(
        "--accuracy-threshold-pp",
        type=float,
        default=1.0,
        help="Maximum allowed accuracy drop in percentage points",
    )
    baseline_compare.add_argument(
        "--latency-threshold-pct",
        type=float,
        help="Maximum allowed latency increase in percent",
    )
    baseline_compare.add_argument("--output", help="Output path for CI gate JSON")

    baseline_delete = baseline_subparsers.add_parser("delete", help="Delete a baseline")
    baseline_delete.add_argument("key", help="Baseline key to delete")
    baseline_delete.add_argument(
        "--registry-dir",
        default="~/.local/share/qca/baselines",
        help="Baseline registry directory",
    )

    args = parser.parse_args()
    if args.command == "validate-config":
        config = load_config(args.config)
        print(json.dumps(config.model_dump(mode="json"), indent=2, default=str))
    elif args.command == "validate-dataset":
        result = _validate_dataset(args.manifest, args.dataset_root, args.evaluation_split)
        print(json.dumps(result, indent=2))
    elif args.command == "validate-model":
        config = load_config(args.config)
        if (
            config.model_path is None
            or config.dataset_manifest is None
            or config.dataset_root is None
        ):
            raise SystemExit(
                "validate-model requires model_path, dataset_manifest and dataset_root"
            )
        config_path = Path(args.config).expanduser().resolve(strict=True)
        base = config_path.parent
        model = inspect_onnx_model((base / config.model_path).resolve(strict=True))
        manifest_path = (base / config.dataset_manifest).resolve(strict=True)
        dataset_root = (base / config.dataset_root).resolve(strict=True)
        manifest = load_dataset_manifest(manifest_path)
        dataset_summary = audit_manifest(manifest, dataset_root)
        contract = validate_classifier_contract(
            model,
            manifest,
            ImagePreprocessing.model_validate(config.preprocessing),
            evaluation_split=config.evaluation_split,
        )
        print(json.dumps({**contract, "dataset_integrity": dataset_summary}, indent=2))
    elif args.command == "validate-detection-dataset":
        result = load_coco_detection_dataset(args.annotations, args.image_root)
        result.pop("ground_truth")
        print(json.dumps(result, indent=2))
    elif args.command == "evaluate-detection-pair":
        result = evaluate_yolov8_onnx_pair(
            args.fp32_model, args.int8_model, args.annotations, args.image_root,
            layout=args.layout, category_ids=args.category_ids,
            input_width=args.input_width, input_height=args.input_height,
            input_layout=args.input_layout, color_order=args.color_order, scale=args.scale,
            mean=args.mean, std=args.std, interpolation=args.interpolation,
            resize_mode=args.resize_mode, letterbox_pad_value=args.letterbox_pad_value,
            score_threshold=args.score_threshold, nms_iou_threshold=args.nms_iou_threshold,
            metric_iou_threshold=args.metric_iou_threshold,
            match_policy=args.match_policy,
            max_detections=args.max_detections, warmup_runs=args.warmup_runs,
            repeats=args.repeats, provider=args.provider,
            max_area_map_drop_pp=args.max_area_map_drop_pp,
            max_class_map_drop_pp=args.max_class_map_drop_pp,
            min_detection_slice_ground_truths=args.min_detection_slice_ground_truths,
        )
        rendered = json.dumps(result, indent=2)
        if args.output:
            Path(args.output).expanduser().write_text(rendered + "\\n", encoding="utf-8")
        print(rendered)
    elif args.command == "optimize":
        result = run_optimization_search(
            args.config,
            args.output_dir,
            max_candidates=args.max_candidates,
        )
        print(json.dumps(result, indent=2))
    elif args.command == "audit":
        config = load_config(args.config)
        report_path = run_audit(config, args.config)
        print(json.dumps({"status": "completed", "report": str(report_path)}, indent=2))
    elif args.command == "inspect-model":
        model_manifest = inspect_onnx_model(args.model, run_checker=not args.no_checker)
        print(json.dumps(model_manifest.model_dump(mode="json"), indent=2))
    elif args.command == "preprocess-model":
        result = preprocess_onnx_model(
            args.model,
            args.output_dir,
            provider=args.provider,
        )
        print(json.dumps(result, indent=2))
    elif args.command == "debug-quantization":
        result = debug_quantization_loss(
            args.float_model,
            args.quantized_model,
            args.output_dir,
            sample_limit=args.sample_limit,
        )
        print(json.dumps(result, indent=2))
    elif args.command == "baseline":
        registry = BaselineRegistry(args.registry_dir)
        if args.baseline_command == "register":
            report = _load_report(args.report)
            key = registry.register_baseline(report, args.name)
            print(json.dumps({"key": key, "name": args.name or report.run_id}, indent=2))
        elif args.baseline_command == "list":
            baselines = registry.list_baselines()
            print(json.dumps(baselines, indent=2))
        elif args.baseline_command == "compare":
            candidate = _load_report(args.candidate)
            if args.baseline:
                baseline = registry.get_baseline(args.baseline)
                if baseline is None:
                    raise SystemExit(f"Baseline not found: {args.baseline}")
            else:
                baseline = registry.find_baseline(candidate)
                if baseline is None:
                    raise SystemExit(
                        "No matching baseline found. Register one first or specify --baseline."
                    )
            comparison = compare_reports(
                baseline,
                candidate,
                accuracy_threshold_pp=args.accuracy_threshold_pp,
                latency_threshold_pct=args.latency_threshold_pct,
            )
            if args.output:
                export_ci_gate_results(comparison, args.output)
                print(json.dumps({"status": "completed", "output": args.output}, indent=2))
            else:
                print(json.dumps(comparison, indent=2))
        elif args.baseline_command == "delete":
            deleted = registry.delete_baseline(args.key)
            print(json.dumps({"deleted": deleted}, indent=2))


if __name__ == "__main__":
    main()
