import json

from checks.base import CheckResult, Status
from checks import report


def _result(name, status, category="test"):
    return CheckResult(
        name=name, category=category, status=status, message=f"{name} message", duration_s=0.1, details={}
    )


def test_summarize_counts_each_status():
    results = [_result("a", Status.PASS), _result("b", Status.FAIL), _result("c", Status.SKIP), _result("d", Status.PASS)]
    summary = report.summarize(results)
    assert summary == {"passed": 2, "failed": 1, "skipped": 1}


def test_write_json_report_creates_expected_structure(tmp_path):
    results = [_result("a", Status.PASS)]
    out_path = tmp_path / "nested" / "report.json"

    report.write_json_report(results, {"torch_version": "2.0.0"}, out_path)

    assert out_path.exists()
    payload = json.loads(out_path.read_text())
    assert payload["system"] == {"torch_version": "2.0.0"}
    assert payload["summary"] == {"passed": 1, "failed": 0, "skipped": 0}
    assert payload["results"][0]["name"] == "a"
    assert payload["results"][0]["status"] == "PASS"


def test_print_console_report_does_not_raise(capsys):
    results = [_result("a", Status.PASS), _result("b", Status.FAIL)]
    report.print_console_report(results)
    captured = capsys.readouterr()
    assert "a" in captured.out
    assert "b" in captured.out
