"""Full-vocabulary candidate scoring for structured BANKING77 inference."""

from __future__ import annotations

import copy
import time
from typing import Any

import torch

from .banking77 import StructuredPrediction, encode_prompt, label_id_to_option_number


INSTRUCTION = "Select one option. Answer only with its bracketed numeric identifier."
ANSWER_PREFIX = "Best answer: ["


def candidate_token_sequences(tokenizer: Any, labels: list[str]) -> list[list[int]]:
    # Sequence index is the dataset label ID; displayed option numbers start at 1.
    return [
        tokenizer.encode(f"{label_id_to_option_number(label_id)}]", add_special_tokens=False)
        for label_id in range(len(labels))
    ]


@torch.inference_mode()
def score_candidates(
    model: Any,
    prompt_ids: list[int],
    candidates: list[list[int]],
    device: torch.device,
    batch_size: int,
) -> torch.Tensor:
    prompt = torch.tensor([prompt_ids], device=device)
    prefix = model(prompt, use_cache=True, logits_to_keep=1)
    first_token_scores = prefix.logits[0, -1].float().log_softmax(dim=-1)
    scores = []
    for offset in range(0, len(candidates), batch_size):
        batch = candidates[offset:offset + batch_size]
        lengths = torch.tensor([len(seq) for seq in batch], device=device)
        ids = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(seq) for seq in batch], batch_first=True
        ).to(device)
        totals = first_token_scores[ids[:, 0]]
        if ids.shape[1] > 1:
            # Each branch starts from an independent copy of the prompt KV cache.
            cache = copy.deepcopy(prefix.past_key_values)
            cache.batch_repeat_interleave(len(batch))
            logits = model(ids[:, :-1], past_key_values=cache, use_cache=True).logits
            log_probs = logits.float().log_softmax(dim=-1)
            steps = log_probs.gather(-1, ids[:, 1:, None]).squeeze(-1)
            valid = torch.arange(1, ids.shape[1], device=device) < lengths[:, None]
            totals = totals + steps.masked_fill(~valid, 0).sum(dim=1)
        scores.append(totals)
    return torch.cat(scores)


def run_structured_probability(
    model: Any,
    tokenizer: Any,
    device: torch.device,
    texts: list[str],
    labels: list[str],
    candidate_batch_size: int,
) -> list[StructuredPrediction]:
    candidates = candidate_token_sequences(tokenizer, labels)
    predictions: list[StructuredPrediction] = []
    is_cuda = device.type == "cuda"

    for text in texts:
        if is_cuda:
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        prompt_ids = encode_prompt(tokenizer, text, labels, INSTRUCTION)
        prompt_ids += tokenizer.encode(ANSWER_PREFIX, add_special_tokens=False)
        scores = score_candidates(model, prompt_ids, candidates, device, candidate_batch_size)
        probabilities = torch.softmax(scores.double(), dim=0).tolist()
        prediction = max(range(len(probabilities)), key=probabilities.__getitem__)
        if is_cuda:
            torch.cuda.synchronize(device)
        latency = time.perf_counter() - start
        predictions.append(
            StructuredPrediction(
                prediction_id=prediction,
                latency_seconds=latency,
                probabilities=probabilities,
            )
        )

    return predictions
