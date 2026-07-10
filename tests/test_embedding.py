import sys

from checks import embedding


def test_embedding_encode_skips_when_sentence_transformers_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    outcome = embedding.embedding_encode()
    assert outcome.status.value == "SKIP"
    assert "sentence-transformers" in outcome.message
