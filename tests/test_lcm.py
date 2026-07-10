import sys
import types

from checks import lcm


def test_lcm_skips_when_fairseq2_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "fairseq2", None)
    monkeypatch.delenv("LCM_CHECKPOINT_DIR", raising=False)
    outcome = lcm.lcm_smoke_test()
    assert outcome.status.value == "SKIP"
    assert "fairseq2" in outcome.message


def test_lcm_skips_when_checkpoint_missing(monkeypatch):
    fake_fairseq2 = types.ModuleType("fairseq2")
    monkeypatch.setitem(sys.modules, "fairseq2", fake_fairseq2)
    monkeypatch.delenv("LCM_CHECKPOINT_DIR", raising=False)
    outcome = lcm.lcm_smoke_test()
    assert outcome.status.value == "SKIP"
    assert "checkpoint" in outcome.message.lower()


def test_lcm_skips_with_explanation_when_prerequisites_present(monkeypatch, tmp_path):
    fake_fairseq2 = types.ModuleType("fairseq2")
    monkeypatch.setitem(sys.modules, "fairseq2", fake_fairseq2)
    monkeypatch.setenv("LCM_CHECKPOINT_DIR", str(tmp_path))
    outcome = lcm.lcm_smoke_test()
    assert outcome.status.value == "SKIP"
    assert str(tmp_path) in outcome.message
