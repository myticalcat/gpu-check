import platform

import torch

from .base import CheckOutcome, Status, register


@register(name="torch_import", category="stack")
def torch_import() -> CheckOutcome:
    return CheckOutcome(
        status=Status.PASS,
        message=f"torch {torch.__version__} imported",
        details={"torch_version": torch.__version__},
    )


@register(name="cuda_available", category="stack")
def cuda_available() -> CheckOutcome:
    if torch.cuda.is_available():
        return CheckOutcome(
            status=Status.PASS,
            message=f"CUDA available, {torch.cuda.device_count()} device(s) visible",
        )
    return CheckOutcome(
        status=Status.FAIL,
        message="torch.cuda.is_available() returned False - no CUDA visible",
    )


@register(name="gpu_enumeration", category="stack")
def gpu_enumeration() -> CheckOutcome:
    if not torch.cuda.is_available():
        return CheckOutcome(status=Status.SKIP, message="no CUDA available, skipping GPU enumeration")
    gpus = []
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        gpus.append(
            {"index": i, "name": props.name, "total_memory_gb": round(props.total_memory / (1024**3), 2)}
        )
    return CheckOutcome(status=Status.PASS, message=f"found {len(gpus)} GPU(s)", details={"gpus": gpus})


@register(name="per_gpu_tensor_alloc", category="stack")
def per_gpu_tensor_alloc() -> CheckOutcome:
    if not torch.cuda.is_available():
        return CheckOutcome(status=Status.SKIP, message="no CUDA available, skipping tensor allocation")
    checksums = {}
    for i in range(torch.cuda.device_count()):
        device = torch.device(f"cuda:{i}")
        a = torch.randn(512, 512, device=device)
        b = torch.randn(512, 512, device=device)
        c = a @ b
        torch.cuda.synchronize(device)
        checksums[i] = float(c.sum().item())
    return CheckOutcome(
        status=Status.PASS,
        message=f"allocated + matmul on {len(checksums)} GPU(s)",
        details={"checksums": checksums},
    )


def get_system_info() -> dict:
    info = {
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpus": [],
    }
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            info["gpus"].append(
                {"index": i, "name": props.name, "total_memory_gb": round(props.total_memory / (1024**3), 2)}
            )
    return info
