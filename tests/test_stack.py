import torch

from checks import stack


def test_cuda_available_fails_when_no_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    outcome = stack.cuda_available()
    assert outcome.status.value == "FAIL"


def test_cuda_available_passes_when_cuda_present(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    outcome = stack.cuda_available()
    assert outcome.status.value == "PASS"
    assert "2 device" in outcome.message


def test_gpu_enumeration_skips_when_no_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    outcome = stack.gpu_enumeration()
    assert outcome.status.value == "SKIP"


def test_per_gpu_tensor_alloc_skips_when_no_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    outcome = stack.per_gpu_tensor_alloc()
    assert outcome.status.value == "SKIP"


def test_get_system_info_reports_cuda_unavailable(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    info = stack.get_system_info()
    assert info["cuda_available"] is False
    assert info["gpus"] == []


def test_nccl_allreduce_skips_when_no_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    outcome = stack.nccl_allreduce()
    assert outcome.status.value == "SKIP"


def test_nccl_allreduce_skips_with_one_gpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    outcome = stack.nccl_allreduce()
    assert outcome.status.value == "SKIP"
