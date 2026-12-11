"""Human-readable HTML report generation."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from qca.contracts import ExperimentReport


def write_html_report(
    report: ExperimentReport, details: dict[str, Any], destination: str | Path
) -> Path:
    """Write a self-contained HTML report with escaped content."""
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    status = html.escape(report.status.upper())
    metric_rows = "".join(
        "<tr><th>{}</th><td>{}</td><td>{}</td></tr>".format(
            html.escape(name),
            html.escape("n/a" if metric.value is None else f"{metric.value:.6g}"),
            html.escape(metric.unit),
        )
        for name, metric in report.metrics.items()
    )
    gate_rows = "".join(
        "<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>".format(
            html.escape(gate.name),
            html.escape("n/a" if gate.observed is None else f"{gate.observed:.6g}"),
            html.escape(f"{gate.comparison} {gate.threshold:g}"),
            "PASS" if gate.passed else "FAIL",
        )
        for gate in report.gates
    )
    slice_rows = "".join(
        "<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>".format(
            html.escape(item.name),
            item.count,
            html.escape(
                f"{item.metrics['fp32_top1_accuracy'].value:.4f}"
                if item.metrics["fp32_top1_accuracy"].value is not None
                else "n/a"
            ),
            html.escape(
                f"{item.metrics['int8_top1_accuracy'].value:.4f}"
                if item.metrics["int8_top1_accuracy"].value is not None
                else "n/a"
            ),
            html.escape(
                f"{item.metrics['accuracy_drop'].value:.3f}"
                if item.metrics["accuracy_drop"].value is not None
                else "n/a"
            ),
        )
        for item in report.slices
    )
    detail_json = html.escape(json.dumps(details, indent=2, sort_keys=True))
    warnings = "".join(f"<li>{html.escape(item)}</li>" for item in report.warnings)
    status_color = "#137547" if report.status == "passed" else "#b42318"
    document = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width">
<title>QCA Audit {html.escape(report.run_id)}</title>
<style>
:root {{
  font-family: Inter, ui-sans-serif, system-ui, sans-serif;
  color: #172033;
  background: #f4f6fa;
}}
body {{ max-width: 1100px; margin: 40px auto; padding: 0 20px; }}
header, .card {{
  background: white;
  border: 1px solid #e1e6ef;
  border-radius: 14px;
  padding: 22px;
  margin: 16px 0;
}}
h1 {{ margin: 0 0 8px; }}
.status {{ font-weight: 700; color: {status_color}; }}
table {{ width: 100%; border-collapse: collapse; }}
td, th {{
  padding: 10px;
  border-bottom: 1px solid #e8ebf1;
  text-align: left;
}}
pre {{
  overflow: auto;
  background: #101828;
  color: #e6edf7;
  padding: 16px;
  border-radius: 10px;
}}
small {{ color: #667085; }}
</style>
</head>
<body>
<header>
<h1>Quantization Calibration Audit</h1>
<div class="status">{status}</div>
<p>Run ID: {html.escape(report.run_id)}</p>
<small>{html.escape(report.created_at.isoformat())}</small>
</header>
<section class="card">
<h2>Quality gates</h2>
<table>
<tr><th>Gate</th><th>Observed</th><th>Policy</th><th>Result</th></tr>
{gate_rows}
</table>
</section>
<section class="card">
<h2>Metrics</h2>
<table>
<tr><th>Metric</th><th>Value</th><th>Unit</th></tr>
{metric_rows}
</table>
</section>
<section class="card">
<h2>Slice-level accuracy</h2>
<table>
<tr><th>Slice</th><th>Samples</th><th>FP32 top-1 accuracy</th>
<th>INT8 top-1 accuracy</th><th>Accuracy drop (pp)</th></tr>
{slice_rows}
</table>
</section>
<section class="card">
<h2>Warnings and interpretation</h2>
<ul>{warnings}</ul>
</section>
<section class="card">
<h2>Detailed measurements</h2>
<pre>{detail_json}</pre>
</section>
</body>
</html>"""
    path.write_text(document, encoding="utf-8")
    return path
