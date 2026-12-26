"""Teacher-forced BANKING77 examples and right-padded training batches."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch.nn.utils.rnn import pad_sequence

from src.banking77 import encode_prompt


@dataclass(frozen=True)
class TrainingExample:
    prompt_ids: list[int]
    answer_ids: list[int]
    label_id: int


def encode_examples(
    tokenizer: Any,
    texts: list[str],
    labels: list[str],
    gold_labels: list[int],
    candidates: list[list[int]],
    max_sequence_length: int,
) -> list[TrainingExample]:
    examples = []
    for row, (text, label_id) in enumerate(zip(texts, gold_labels, strict=True)):
        if not 0 <= label_id < len(candidates):
            raise ValueError(f"Invalid label ID {label_id} at row {row}.")
        prompt = encode_prompt(tokenizer, text, labels)
        answer = candidates[label_id]
        length = len(prompt) + len(answer)
        if length > max_sequence_length:
            raise ValueError(
                f"Row {row} needs {length} tokens. Increase --max-sequence-length "
                f"from {max_sequence_length} to keep the prompt and answer intact."
            )
        examples.append(TrainingExample(prompt, answer, label_id))
    return examples


@dataclass(frozen=True)
class TrainingBatch:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    label_ids: torch.Tensor
    answer_rows: torch.Tensor
    answer_steps: torch.Tensor
    answer_ids: torch.Tensor
    logit_positions: torch.Tensor
    answer_columns: torch.Tensor


def collate_examples(examples: list[TrainingExample], *, pad_token_id: int) -> TrainingBatch:
    sequences = [torch.tensor(example.prompt_ids + example.answer_ids) for example in examples]
    input_ids = pad_sequence(sequences, batch_first=True, padding_value=pad_token_id)
    lengths = torch.tensor([len(sequence) for sequence in sequences])
    attention_mask = (torch.arange(input_ids.size(1)) < lengths[:, None]).long()

    rows, steps, targets, positions = [], [], [], []
    for row, example in enumerate(examples):
        for step, token_id in enumerate(example.answer_ids):
            rows.append(row)
            steps.append(step)
            targets.append(token_id)
            positions.append(len(example.prompt_ids) - 1 + step)
    logit_positions, answer_columns = torch.unique(
        torch.tensor(positions), sorted=True, return_inverse=True
    )
    return TrainingBatch(
        input_ids=input_ids,
        attention_mask=attention_mask,
        label_ids=torch.tensor([example.label_id for example in examples]),
        answer_rows=torch.tensor(rows),
        answer_steps=torch.tensor(steps),
        answer_ids=torch.tensor(targets),
        logit_positions=logit_positions,
        answer_columns=answer_columns,
    )
