import json

from qca.contracts import ExperimentReport, MetricValue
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
