"""Answer-only SFT and tree-factorized Listwise objectives."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from .data import TrainingBatch


def answer_logits(model: Any, batch: TrainingBatch, device: torch.device) -> torch.Tensor:
    # Project only sequence positions that predict an answer token.
    result = model(
        input_ids=batch.input_ids.to(device),
        attention_mask=batch.attention_mask.to(device),
        use_cache=False,
        logits_to_keep=batch.logit_positions.to(device),
    )
    return result.logits[batch.answer_rows.to(device), batch.answer_columns.to(device)]


class SFTObjective:
    @staticmethod
    def normalizer(batch: TrainingBatch) -> int:
        return batch.answer_ids.numel()

    def __call__(self, model: Any, batch: TrainingBatch, device: torch.device) -> torch.Tensor:
        logits = answer_logits(model, batch, device)
        return F.cross_entropy(logits.float(), batch.answer_ids.to(device), reduction="sum")


def legal_tokens_by_prefix(candidates: list[list[int]]) -> dict[tuple[int, ...], set[int]]:
    paths = [tuple(candidate) for candidate in candidates]
    if not paths or any(not path for path in paths) or len(set(paths)) != len(paths):
        raise ValueError("Candidate token paths must be nonempty and unique.")
    branches: dict[tuple[int, ...], set[int]] = {}
    for path in paths:
        for depth, token_id in enumerate(path):
            branches.setdefault(path[:depth], set()).add(token_id)
    if any(path in branches for path in paths):
        raise ValueError("Each complete candidate path must end at a leaf.")
    return branches


class ListwiseObjective:
    def __init__(self, candidates: list[list[int]], device: torch.device):
        branches = legal_tokens_by_prefix(candidates)
        width = max(map(len, branches.values()))
        lookup = torch.full((len(candidates), max(map(len, candidates)), width), -1)
        for label_id, path in enumerate(candidates):
            for depth in range(len(path)):
                allowed = sorted(branches[tuple(path[:depth])])
                lookup[label_id, depth, :len(allowed)] = torch.tensor(allowed)
        self.legal_tokens = lookup.to(device)

    @staticmethod
    def normalizer(batch: TrainingBatch) -> int:
        return batch.label_ids.numel()

    def __call__(self, model: Any, batch: TrainingBatch, device: torch.device) -> torch.Tensor:
        logits = answer_logits(model, batch, device)
        gold_labels = batch.label_ids[batch.answer_rows].to(device)
        legal = self.legal_tokens[gold_labels, batch.answer_steps.to(device)]
        sibling_logits = logits.gather(1, legal.clamp_min(0)).float()
        sibling_logits = sibling_logits.masked_fill(legal < 0, -torch.inf)
        target_logits = logits.gather(1, batch.answer_ids.to(device).unsqueeze(1)).float()
        return (sibling_logits.logsumexp(dim=1) - target_logits.squeeze(1)).sum()
