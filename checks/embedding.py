import time

from .base import CheckOutcome, Status, register

_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@register(name="embedding_encode", category="embedding")
def embedding_encode() -> CheckOutcome:
    try:
        import torch
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        return CheckOutcome(
            status=Status.SKIP,
            message=f"sentence-transformers not installed ({exc}); run `pip install sentence-transformers`",
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        model = SentenceTransformer(_MODEL_NAME, device=device)
    except OSError as exc:
        return CheckOutcome(
            status=Status.SKIP,
            message=f"could not load {_MODEL_NAME} (offline and not cached?): {exc}",
        )

    start = time.monotonic()
    embedding_vector = model.encode("DGX health check sample sentence.")
    duration = time.monotonic() - start

    message = (
        f"encoded sentence on {device} in {duration * 1000:.1f}ms, "
        f"embedding dim {embedding_vector.shape[0]}"
    )
    if device == "cpu":
        message += " [ran on CPU, not testing GPU path]"

    return CheckOutcome(
        status=Status.PASS,
        message=message,
        details={
            "device": device,
            "duration_ms": round(duration * 1000, 2),
            "embedding_dim": int(embedding_vector.shape[0]),
        },
    )
