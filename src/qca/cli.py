"""Command-line entry point."""
from __future__ import annotations

import argparse
import json

from qca.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(prog="qca", description="Quantization Calibration Audit")
    subparsers = parser.add_subparsers(dest="command", required=True)
    validate_parser = subparsers.add_parser("validate-config", help="Validate a YAML config")
    validate_parser.add_argument("config")
    args = parser.parse_args()

    if args.command == "validate-config":
        config = load_config(args.config)
        print(json.dumps(config.model_dump(mode="json"), indent=2, default=str))


if __name__ == "__main__":
    main()
