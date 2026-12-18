"""Command-line entry point."""

from __future__ import annotations

import argparse
import json

from qca.baseline import load_baseline_registry, register_baseline
from qca.config import load_config
from qca.onnx_intake import inspect_onnx_model
from qca.pipeline import run_audit
from qca.quantization_debug import debug_quantization_loss


def _load_report(path: str):
    import json as _json
    with open(path, "r", encoding="utf-8") as f:
        return _json.load(f)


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

    baseline_parser = subparsers.add_parser(
        "baseline", help="Manage audit baseline registry for CI regression detection"
    )
    baseline_sub = baseline_parser.add_subparsers(dest="baseline_command", required=True)

    baseline_register = baseline_sub.add_parser("register", help="Register a report as baseline")
    baseline_register.add_argument("report", help="Path to audit.json report")
    baseline_register.add_argument("--label", help="Optional human-readable label")

    baseline_compare = baseline_sub.add_parser("compare", help="Compare a report against baseline")
    baseline_compare.add_argument("report", help="Path to audit.json report")

    baseline_list = baseline_sub.add_parser("list", help="List all registered baselines")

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
        result = debug_quantization_loss(
            args.float_model,
            args.quantized_model,
            args.output_dir,
            sample_limit=args.sample_limit,
        )
        print(json.dumps(result, indent=2))
    elif args.command == "baseline":
        registry = load_baseline_registry()
        if args.baseline_command == "register":
            report = _load_report(args.report)
            from qca.contracts import ExperimentReport
            report_obj = ExperimentReport.model_validate(report)
            key = register_baseline(report_obj, args.label, registry)
            print(json.dumps({"status": "registered", "key": key}, indent=2))
        elif args.baseline_command == "compare":
            report = _load_report(args.report)
            from qca.contracts import ExperimentReport
            report_obj = ExperimentReport.model_validate(report)
            result = registry.compare(report_obj)
            print(json.dumps(result, indent=2))
        elif args.baseline_command == "list":
            baselines = registry.list_baselines()
            print(json.dumps(baselines, indent=2, default=str))


if __name__ == "__main__":
    main()
