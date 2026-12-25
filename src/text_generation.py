"""Greedy numeric answers for BANKING77."""

from __future__ import annotations

import re
import time
from typing import Any

import torch

from .banking77 import ANSWER_END, TextPrediction, encode_prompt, option_number_to_label_id


GENERATED_SUFFIX = re.compile(rf"([1-9][0-9]?){re.escape(ANSWER_END)}")


def parse_generated_option(generated: str, option_count: int) -> int | None:
    """Map a generated suffix such as `63]` to its zero-based label ID."""
    match = GENERATED_SUFFIX.fullmatch(generated.strip())
    if match is None:
        return None
    option_number = int(match[1])
    return option_number_to_label_id(option_number, option_count)


def run_text_generation(
    model: Any,
    tokenizer: Any,
    device: torch.device,
    texts: list[str],
    labels: list[str],
    max_new_tokens: int,
) -> list[TextPrediction]:
    predictions: list[TextPrediction] = []
    is_cuda = device.type == "cuda"

    for text in texts:
        if is_cuda:
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        prompt_ids = encode_prompt(tokenizer, text, labels)
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        attention_mask = torch.ones_like(input_ids)

        with torch.inference_mode():
            output_ids = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                num_beams=1,
                stop_strings=[ANSWER_END],
                tokenizer=tokenizer,
                pad_token_id=tokenizer.eos_token_id,
            )
        generated = tokenizer.decode(output_ids[0, input_ids.shape[1]:], skip_special_tokens=True)
        prediction = parse_generated_option(generated, len(labels))
        if is_cuda:
            torch.cuda.synchronize(device)
        latency = time.perf_counter() - start
        predictions.append(
            TextPrediction(
                prediction_id=prediction if prediction is not None else -1,
                latency_seconds=latency,
                generated_text=generated,
            )
        )

    return predictions
