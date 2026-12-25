"""BANKING77 data, option numbering, and shared prompt formatting."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq


ANSWER_INSTRUCTION = "Select one option. Answer only with its bracketed numeric identifier."
ANSWER_PREFIX = "Best answer: ["
ANSWER_END = "]"


@dataclass(frozen=True)
class Prediction:
    prediction_id: int
    latency_seconds: float


@dataclass(frozen=True)
class TextPrediction(Prediction):
    generated_text: str


@dataclass(frozen=True)
class StructuredPrediction(Prediction):
    probabilities: list[float]


def load_label_names(parquet_path: Path) -> list[str]:
    metadata = pq.read_schema(parquet_path).metadata or {}
    dataset_metadata = json.loads(metadata[b"huggingface"].decode("utf-8"))
    return dataset_metadata["info"]["features"]["label"]["names"]


def load_examples(path: Path) -> tuple[list[str], list[int]]:
    table = pq.read_table(path, columns=["text", "label"])
    return table["text"].to_pylist(), table["label"].to_pylist()


def label_id_to_option_number(label_id: int) -> int:
    return label_id + 1


def option_number_to_label_id(option_number: int, option_count: int) -> int | None:
    if 1 <= option_number <= option_count:
        return option_number - 1
    return None


def encode_prompt(tokenizer: Any, text: str, labels: list[str]) -> list[int]:
    options = "\n".join(
        f"[{label_id_to_option_number(label_id)}] {label}"
        for label_id, label in enumerate(labels)
    )
    prompt_body = f"State:\n{text}\n\nOptions:\n{options}\n\n{ANSWER_INSTRUCTION}"
    prompt_ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt_body}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_tensors=None,
    )
    return prompt_ids + tokenizer.encode(ANSWER_PREFIX, add_special_tokens=False)
