import time

from .base import CheckOutcome, Status, register

_MODEL_NAME = "sshleifer/tiny-gpt2"


@register(name="llm_generation", category="llm")
def llm_generation() -> CheckOutcome:
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        return CheckOutcome(
            status=Status.SKIP,
            message=f"transformers not installed ({exc}); run `pip install transformers`",
        )

    try:
        tokenizer = AutoTokenizer.from_pretrained(_MODEL_NAME)
        model = AutoModelForCausalLM.from_pretrained(_MODEL_NAME)
    except OSError as exc:
        return CheckOutcome(
            status=Status.SKIP,
            message=f"could not load {_MODEL_NAME} (offline and not cached?): {exc}",
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    inputs = tokenizer("The DGX health check says", return_tensors="pt").to(device)

    start = time.monotonic()
    with torch.no_grad():
        output_ids = model.generate(**inputs, max_new_tokens=8)
    duration = time.monotonic() - start

    text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    n_tokens = output_ids.shape[-1] - inputs["input_ids"].shape[-1]
    tokens_per_sec = n_tokens / duration if duration > 0 else 0.0

    if duration > 0:
        message = f"generated {n_tokens} tokens on {device} ({tokens_per_sec:.1f} tok/s)"
    else:
        message = f"generated {n_tokens} tokens on {device} (duration too short to measure tok/s)"
    if device == "cpu":
        message += " [ran on CPU, not testing GPU path]"

    return CheckOutcome(
        status=Status.PASS,
        message=message,
        details={"device": device, "tokens_per_sec": round(tokens_per_sec, 2), "sample_text": text},
    )
