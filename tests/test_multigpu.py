import torch

from checks import multigpu


def test_multi_gpu_forward_skips_without_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    outcome = multigpu.multi_gpu_forward()
    assert outcome.status.value == "SKIP"


def test_multi_gpu_forward_skips_with_one_gpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    outcome = multigpu.multi_gpu_forward()
    assert outcome.status.value == "SKIP"
