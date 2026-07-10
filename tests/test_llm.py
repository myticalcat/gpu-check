import sys

from checks import llm


def test_llm_generation_skips_when_transformers_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "transformers", None)
    outcome = llm.llm_generation()
    assert outcome.status.value == "SKIP"
    assert "transformers" in outcome.message
