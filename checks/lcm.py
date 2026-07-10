import os
from pathlib import Path

from .base import CheckOutcome, Status, register

_CHECKPOINT_ENV_VAR = "LCM_CHECKPOINT_DIR"


@register(name="lcm_smoke_test", category="model")
def lcm_smoke_test() -> CheckOutcome:
    try:
        import fairseq2  # noqa: F401
    except ImportError as exc:
        return CheckOutcome(
            status=Status.SKIP,
            message=(
                f"fairseq2 not installed ({exc}); LCM needs Meta's fairseq2/LCM stack, "
                "see https://github.com/facebookresearch/large_concept_model"
            ),
        )

    checkpoint_dir = os.environ.get(_CHECKPOINT_ENV_VAR)
    if not checkpoint_dir or not Path(checkpoint_dir).exists():
        return CheckOutcome(
            status=Status.SKIP,
            message=f"no LCM checkpoint found; set {_CHECKPOINT_ENV_VAR} to a valid checkpoint directory",
        )

    return CheckOutcome(
        status=Status.SKIP,
        message=(
            f"fairseq2 installed and checkpoint dir found at {checkpoint_dir}, but this script only "
            "verifies prerequisites - extend lcm_smoke_test() to call your LCM inference pipeline"
        ),
    )
