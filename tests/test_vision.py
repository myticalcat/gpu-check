import sys

from checks import vision


def test_vision_forward_pass_skips_when_torchvision_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "torchvision", None)
    monkeypatch.setitem(sys.modules, "torchvision.models", None)
    outcome = vision.vision_forward_pass()
    assert outcome.status.value == "SKIP"
    assert "torchvision" in outcome.message
