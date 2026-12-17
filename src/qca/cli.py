"""Command-line entry point."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from qca.config import load_config
from qca.datasets import DatasetManifest, audit_manifest
from qca.onnx_intake import inspect_onnx_model
from qca.pipeline import run_audit
from qca.quantization_debug import debug_quantization_loss


def _validate_dataset(
    manifest_path: str | Path,
    dataset_root: str | Path,
    evaluation_split: str,
) -> dict[str, Any]:
    """Validate manifest paths, content leakage and classification labels."""
    path = Path(manifest_path)
    with path.open("r", encoding="utf-8") as handle:
        manifest = DatasetManifest.model_validate(json.load(handle))

    summary = audit_manifest(manifest, dataset_root)
    calibration_records = [sample for sample in manifest.samples if sample.split == "calibration"]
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
        "manifest": str(path.resolve()),
        "dataset_root": str(Path(dataset_root).resolve()),
        "summary": summary,
        "checks": {
            "calibration_samples_present": len(calibration_records),
            "evaluation_samples_labelled": len(evaluation_records),
            "cross_split_content_leakage": summary["cross_split_content_duplicates"],
            "duplicate_content_groups": summary["duplicate_content_groups"],
        },
    }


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
        help="Classification split whose labels must be integer class indices (default: validation)",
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
    elif args.command == "validate-dataset":
        result = _validate_dataset(
            args.manifest,
            args.dataset_root,
            args.evaluation_split,
        )
        print(json.dumps(result, indent=2))
    elif args.command == "audit":
        config = load_config(args.config)
        report_path = run_audit(config, args.config)
        print(json.dumps({"status": "completed", "report": str(report_path)}, indent=2))
    elif args.command == "inspect-model":
        manifest = inspect_onnx_model(args.model, run_checker=not args.no_checker)
        print(json.dumps(manifest.model_dump(mode="json"), indent=2))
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
