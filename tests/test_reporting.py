import json

from qca.contracts import ExperimentReport, MetricValue, SliceResult
from qca.html_reporting import write_html_report
from qca.reporting import write_json_report


def test_report_is_valid_json_and_round_trips(tmp_path):
    report = ExperimentReport(
        run_id="unit-test-run",
        metrics={"accuracy": MetricValue(value=0.91, unit="fraction", samples=100)},
    )
    output = write_json_report(report, tmp_path / "reports" / "report.json")
    loaded = json.loads(output.read_text(encoding="utf-8"))
    assert loaded["run_id"] == "unit-test-run"
    assert loaded["metrics"]["accuracy"]["value"] == 0.91
    assert loaded["schema_version"] == "1.0"


def test_html_report_renders_slice_accuracy(tmp_path):
    report = ExperimentReport(
        run_id="unit-test-run",
        slices=[
            SliceResult(
                name="lighting=studio",
                count=4,
                metrics={
                    "fp32_top1_accuracy": MetricValue(value=0.9, unit="ratio", samples=4),
                    "int8_top1_accuracy": MetricValue(value=0.8, unit="ratio", samples=4),
                    "accuracy_drop": MetricValue(
                        value=10.0, unit="percentage_points", samples=4
                    ),
                },
            )
        ],
    )
    output = write_html_report(report, {}, tmp_path / "report.html")
    document = output.read_text(encoding="utf-8")

    assert "<h2>Slice-level accuracy</h2>" in document
    assert (
        "<td>lighting=studio</td><td>4</td><td>0.9000</td><td>0.8000</td><td>10.000</td>"
        in document
    )
