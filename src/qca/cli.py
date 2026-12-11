"""Command-line entry point."""
from __future__ import annotations

import argparse
import json\n\nfrom qca.pipeline import run_audit

from qca.config import load_config
from qca.onnx_intake import inspect_onnx_model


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

    audit_parser = subparsers.add_parser(\n        "audit", help="Run the complete FP32-to-INT8 classification audit"\n    )\n    audit_parser.add_argument("config", help="Path to YAML audit configuration")\n\n    args = parser.parse_args()
    if args.command == "validate-config":
        config = load_config(args.config)
        print(json.dumps(config.model_dump(mode="json"), indent=2, default=str))
    elif args.command == "audit":\n        config = load_config(args.config)\n        report_path = run_audit(config, args.config)\n        print(json.dumps({"status": "completed", "report": str(report_path)}, indent=2))\n    elif args.command == "inspect-model":
        manifest = inspect_onnx_model(args.model, run_checker=not args.no_checker)
        print(json.dumps(manifest.model_dump(mode="json"), indent=2))


if __name__ == "__main__":
    main()
