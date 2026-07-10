import os

from checks.base import Check, CheckResult, Status
import dgx_check


def test_parse_args_defaults():
    args = dgx_check.parse_args([])
    assert args.offline is False
    assert args.cache_dir is None
    assert args.only is None
    assert args.lcm_checkpoint is None
    assert args.json_out is None


def test_parse_args_only_flag():
    args = dgx_check.parse_args(["--only", "stack,llm"])
    assert args.only == "stack,llm"


def test_filter_checks_returns_all_when_only_none():
    checks = [
        Check(name="a", category="stack", func=lambda: None),
        Check(name="b", category="llm", func=lambda: None),
    ]
    assert dgx_check.filter_checks(checks, None) == checks


def test_filter_checks_filters_by_category():
    checks = [
        Check(name="a", category="stack", func=lambda: None),
        Check(name="b", category="llm", func=lambda: None),
    ]
    filtered = dgx_check.filter_checks(checks, "llm")
    assert [c.name for c in filtered] == ["b"]


def test_apply_env_sets_offline_vars(monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)
    args = dgx_check.parse_args(["--offline"])
    dgx_check.apply_env(args)
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert os.environ["TRANSFORMERS_OFFLINE"] == "1"


def test_apply_env_sets_lcm_checkpoint(monkeypatch):
    monkeypatch.delenv("LCM_CHECKPOINT_DIR", raising=False)
    args = dgx_check.parse_args(["--lcm-checkpoint", "/tmp/lcm"])
    dgx_check.apply_env(args)
    assert os.environ["LCM_CHECKPOINT_DIR"] == "/tmp/lcm"


def _result(status):
    return CheckResult(name="a", category="test", status=status, message="", duration_s=0.0, details={})


def test_exit_code_for_returns_zero_when_no_failures():
    results = [_result(Status.PASS), _result(Status.SKIP)]
    assert dgx_check.exit_code_for(results) == 0


def test_exit_code_for_returns_one_when_any_failure():
    results = [_result(Status.PASS), _result(Status.FAIL)]
    assert dgx_check.exit_code_for(results) == 1


def test_main_warns_on_stderr_when_only_matches_no_checks(tmp_path, capsys):
    json_out = tmp_path / "report.json"
    exit_code = dgx_check.main(["--only", "nonexistent_category", "--json-out", str(json_out)])
    captured = capsys.readouterr()
    assert "warning: --only 'nonexistent_category' matched no checks" in captured.err
    assert exit_code == 0
    assert json_out.exists()
