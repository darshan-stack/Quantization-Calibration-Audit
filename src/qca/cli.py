"""Command-line entry point."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from qca.calibration import ImagePreprocessing
from qca.config import load_config
from qca.datasets import audit_manifest
from qca.detection_dataset import load_coco_detection_dataset
from qca.model_validation import validate_classifier_contract
from qca.onnx_intake import inspect_onnx_model
from qca.onnx_preprocessing import preprocess_onnx_model
from qca.pipeline import load_dataset_manifest, run_audit
from qca.quantization_debug import debug_quantization_loss


def main() -> None:
    parser = argparse.ArgumentParser(prog="qca", description="Quantization Calibration Audit")
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate_parser = subparsers.add_parser(
        "validate-config", help="Validate a YAML experiment config"
    )
    validate_parser.add_argument("config")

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

    audit_parser = subparsers.add_parser(
        "audit", help="Run the complete FP32-to-INT8 classification audit"
    )
    audit_parser.add_argument("config", help="Path to YAML audit configuration")

    debug_parser = subparsers.add_parser(
        "debug-quantization",
        help="Instrument FP32 and INT8 graphs or compare activations with a reader",
    )
    debug_parser.add_argument("float_model")
    debug_parser.add_argument("quantized_model")
    debug_parser.add_argument("--output-dir", required=True)
    debug_parser.add_argument("--sample-limit", type=int, default=8)

    args = parser.parse_args()
    if args.command == "validate-config":
        config = load_config(args.config)
        print(json.dumps(config.model_dump(mode="json"), indent=2, default=str))
    elif args.command == "validate-model":
        config = load_config(args.config)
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
    elif args.command == "audit":
        config = load_config(args.config)
        report_path = run_audit(config, args.config)
        print(json.dumps({"status": "completed", "report": str(report_path)}, indent=2))
    elif args.command == "inspect-model":
        manifest = inspect_onnx_model(args.model, run_checker=not args.no_checker)
        print(json.dumps(manifest.model_dump(mode="json"), indent=2))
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


if __name__ == "__main__":
    main()
