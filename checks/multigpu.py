import time

import torch
import torch.nn as nn

from .base import CheckOutcome, Status, register


@register(name="multi_gpu_forward", category="multigpu")
def multi_gpu_forward() -> CheckOutcome:
    if not torch.cuda.is_available():
        return CheckOutcome(status=Status.SKIP, message="no CUDA available, skipping multi-GPU check")
    device_count = torch.cuda.device_count()
    if device_count < 2:
        return CheckOutcome(
            status=Status.SKIP, message=f"only {device_count} GPU visible, need >=2 for multi-GPU check"
        )

    model = nn.Sequential(nn.Linear(1024, 1024), nn.ReLU(), nn.Linear(1024, 10))
    model = nn.DataParallel(model, device_ids=list(range(device_count))).cuda()
    sample = torch.randn(device_count * 32, 1024, device="cuda")

    start = time.monotonic()
    with torch.no_grad():
        output = model(sample)
    torch.cuda.synchronize()
    duration = time.monotonic() - start

    return CheckOutcome(
        status=Status.PASS,
        message=(
            f"DataParallel forward across {device_count} GPUs in {duration * 1000:.1f}ms, "
            f"output shape {tuple(output.shape)}"
        ),
        details={
            "device_count": device_count,
            "duration_ms": round(duration * 1000, 2),
            "output_shape": list(output.shape),
        },
    )
