import time

from .base import CheckOutcome, Status, register


@register(name="vision_forward_pass", category="vision")
def vision_forward_pass() -> CheckOutcome:
    try:
        import torch
        import torchvision.models as models
    except ImportError as exc:
        return CheckOutcome(
            status=Status.SKIP,
            message=f"torchvision not installed ({exc}); run `pip install torchvision`",
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = models.resnet18(weights=None).to(device)
    model.eval()
    sample = torch.randn(1, 3, 224, 224, device=device)

    start = time.monotonic()
    with torch.no_grad():
        output = model(sample)
    duration = time.monotonic() - start

    message = f"resnet18 forward pass on {device} in {duration * 1000:.1f}ms, output shape {tuple(output.shape)}"
    if device == "cpu":
        message += " [ran on CPU, not testing GPU path]"

    return CheckOutcome(
        status=Status.PASS,
        message=message,
        details={
            "device": device,
            "duration_ms": round(duration * 1000, 2),
            "output_shape": list(output.shape),
        },
    )
