#!/usr/bin/env python3
"""Generate a CycloneDX JSON SBOM for the QCA package's installed dependencies.

Produces a standards-compliant software bill of materials listing every
installed distribution with its exact version, license and package URL.
Run inside the project virtualenv so the inventory matches the deployed set.

Usage:
    python scripts/generate_sbom.py [--output sbom.cdx.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

try:
    from importlib import metadata
except ImportError:  # pragma: no cover
    print("Python 3.8+ required", file=sys.stderr)
    raise SystemExit(1) from None


def _license_of(dist: metadata.Distribution) -> str:
    """Best-effort license string from package metadata."""
    lic = (dist.metadata.get("License") or "").strip()
    if lic:
        # Collapse embedded newlines that setuptools writes for long licenses
        return " ".join(lic.split())[:200]
    # Fall back to the first License-Classifier entry
    for classifier in dist.metadata.get_all("Classifier") or []:
        if classifier.startswith("License ::"):
            return classifier.split("::")[-1].strip()
    return "NOASSERTION"


def build_sbom() -> dict:
    """Build a CycloneDX 1.5 JSON SBOM dict of the current environment."""
    components = []
    for dist in metadata.distributions():
        name = dist.metadata.get("Name")
        version = dist.version
        if not name:
            continue
        purl = f"pkg:pypi/{name.lower().replace('_', '-')}@{version}"
        components.append(
            {
                "type": "library",
                "bom-ref": purl,
                "name": name,
                "version": version,
                "purl": purl,
                "licenses": [{"license": {"name": _license_of(dist)}}],
                "scope": "required",
            }
        )

    components.sort(key=lambda c: c["name"].lower())
    return {
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "serialNumber": f"urn:uuid:{__import__('uuid').uuid4()}",
        "version": 1,
        "metadata": {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "component": {
                "type": "application",
                "name": "quantization-calibration-audit",
                "version": metadata.version("quantization-calibration-audit"),
                "licenses": [{"license": {"id": "MIT"}}],
                "purl": "pkg:pypi/quantization-calibration-audit",
            },
            "tools": [
                {
                    "vendor": "QCA",
                    "name": "generate_sbom.py",
                    "version": "1.0",
                }
            ],
        },
        "components": components,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("sbom.cdx.json"),
        help="Output path for the CycloneDX JSON SBOM",
    )
    args = parser.parse_args()

    sbom = build_sbom()
    args.output.write_text(json.dumps(sbom, indent=2) + "\n", encoding="utf-8")
    print(f"SBOM written to {args.output} ({len(sbom['components'])} components)")


if __name__ == "__main__":
    main()