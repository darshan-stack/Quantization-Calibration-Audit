"""Command-line entry point."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from qca.config import load_config
from qca.onnx_intake import inspect_onnx_model
from qca.pipeline import run_audit


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="qca", description="Quantization Calibration Audit"
    )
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

    audit_parser = subparsers.add_parser(
        "audit", help="Run the complete FP32-to-INT8 classification audit"
    )
    audit_parser.add_argument("config", help="Path to YAML audit configuration")

    debug_parser = subparsers.add_parser(
        "debug-quantization",
        help="Compare FP32 and quantized ONNX intermediate activations",
    )
    debug_parser.add_argument("float_model")
    debug_parser.add_argument("quantized_model")
    debug_parser.add_argument("--output-dir", default="qca-debug")
    debug_parser.add_argument("--limit", type=int, default=8)

    args = parser.parse_args()
    if args.command == "validate-config":
        config = load_config(args.config)
        print(json.dumps(config.model_dump(mode="json"), indent=2, default=str))
    elif args.command == "audit":
        config = load_config(args.config)
        report_path = run_audit(config, args.config)
        print(json.dumps({"status": "completed", "report": str(report_path)}, indent=2))
    elif args.command == "inspect-model":
        manifest = inspect_onnx_model(args.model, run_checker=not args.no_checker)
        print(json.dumps(manifest.model_dump(mode="json"), indent=2))
    elif args.command == "debug-quantization":
        from qca.quantization_debug import debug_quantization_loss

        result = debug_quantization_loss(
            args.float_model,
            args.quantized_model,
            args.output_dir,
            sample_limit=args.limit,
        )
        print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
