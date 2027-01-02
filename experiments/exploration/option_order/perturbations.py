"""Deterministic option permutations and official-label alignment helpers."""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.banking77 import StructuredPrediction, TextPrediction


PERMUTATION_SCHEMA_VERSION = 1
IMPLEMENTATION_FILES = (
    "__init__.py",
    "perturbations.py",
    "evaluate_order.py",
    "train_shuffled.py",
)


@dataclass(frozen=True)
class OptionPermutation:
    """Map display positions in a reordered prompt to official label IDs."""

    name: str
    position_to_label_id: tuple[int, ...]
    label_id_to_position: tuple[int, ...]


@dataclass(frozen=True)
class PermutationSet:
    seed: int
    option_count: int
    label_names: tuple[str, ...] | None
    permutations: tuple[OptionPermutation, ...]


def implementation_sha256() -> str:
    """Hash the runtime source files so ZIP-delivered code remains traceable."""
    digest = hashlib.sha256()
    directory = Path(__file__).resolve().parent
    for name in IMPLEMENTATION_FILES:
        content = (directory / name).read_bytes()
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return digest.hexdigest()


def _invert_order(order: Sequence[int]) -> tuple[int, ...]:
    inverse = [-1] * len(order)
    for position, label_id in enumerate(order):
        inverse[label_id] = position
    return tuple(inverse)


def validate_option_order(order: Sequence[int], option_count: int) -> tuple[int, ...]:
    """Validate that an order is a permutation of 0..option_count-1."""
    normalized = tuple(order)
    if len(normalized) != option_count or set(normalized) != set(range(option_count)):
        raise ValueError(
            f"Expected a permutation of 0..{option_count - 1}; "
            f"received {len(normalized)} values."
        )
    return normalized


def make_permutation(name: str, order: Sequence[int]) -> OptionPermutation:
    normalized = validate_option_order(order, len(order))
    return OptionPermutation(name, normalized, _invert_order(normalized))


def generate_permutations(
    option_count: int,
    permutation_count: int,
    seed: int,
) -> PermutationSet:
    """Generate unique, non-identity permutations from one deterministic RNG stream."""
    if option_count < 2:
        raise ValueError("At least two options are required for order perturbation.")
    if permutation_count < 1:
        raise ValueError("Permutation count must be positive.")
    available = math.factorial(option_count) - 1
    if permutation_count > available:
        raise ValueError(
            f"Cannot generate {permutation_count} non-identity permutations "
            f"for {option_count} options."
        )

    rng = random.Random(seed)
    identity = tuple(range(option_count))
    seen = {identity}
    permutations: list[OptionPermutation] = []
    while len(permutations) < permutation_count:
        candidate = list(range(option_count))
        rng.shuffle(candidate)
        normalized = tuple(candidate)
        if normalized in seen:
            continue
        seen.add(normalized)
        permutations.append(
            make_permutation(f"permutation-{len(permutations):03d}", normalized)
        )
    return PermutationSet(seed, option_count, None, tuple(permutations))


def save_permutations(
    path: Path,
    permutation_set: PermutationSet,
    labels: Sequence[str],
) -> str:
    """Atomically save permutations and return the file SHA-256 digest."""
    if len(labels) != permutation_set.option_count:
        raise ValueError("Label count does not match the permutation option count.")
    payload = {
        "schema_version": PERMUTATION_SCHEMA_VERSION,
        "generation": "python-random-shuffle",
        "seed": permutation_set.seed,
        "option_count": permutation_set.option_count,
        "label_names": list(labels),
        "permutations": [
            {
                "name": permutation.name,
                "position_to_label_id": list(permutation.position_to_label_id),
                "label_id_to_position": list(permutation.label_id_to_position),
            }
            for permutation in permutation_set.permutations
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".tmp")
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    pending.write_text(text, encoding="utf-8")
    pending.replace(path)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_permutations(
    path: Path,
    *,
    option_count: int,
    labels: Sequence[str] | None = None,
) -> PermutationSet:
    """Load and validate a previously generated permutation file."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != PERMUTATION_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported permutation schema: {payload.get('schema_version')!r}."
        )
    if payload.get("option_count") != option_count:
        raise ValueError(
            f"Permutation file has {payload.get('option_count')} options; "
            f"expected {option_count}."
        )
    recorded_labels = payload.get("label_names")
    if (
        labels is not None
        and recorded_labels is not None
        and list(labels) != recorded_labels
    ):
        raise ValueError(
            "Permutation file label names do not match the evaluation data."
        )

    rows = payload.get("permutations")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Permutation file contains no permutations.")
    permutations: list[OptionPermutation] = []
    seen: set[tuple[int, ...]] = set()
    for row in rows:
        order = validate_option_order(row["position_to_label_id"], option_count)
        inverse = validate_option_order(row["label_id_to_position"], option_count)
        if inverse != _invert_order(order):
            raise ValueError(
                f"Inverse mapping mismatch for {row.get('name', '<unknown>')}."
            )
        if order == tuple(range(option_count)) or order in seen:
            raise ValueError(
                "Permutation file contains an identity or duplicate order."
            )
        seen.add(order)
        permutations.append(OptionPermutation(str(row["name"]), order, inverse))
    return PermutationSet(
        int(payload["seed"]),
        option_count,
        tuple(recorded_labels) if recorded_labels is not None else None,
        tuple(permutations),
    )


def sample_option_order(
    option_count: int,
    *,
    seed: int,
    epoch: int,
    row: int,
    stream: str = "training",
) -> tuple[int, ...]:
    """Derive a per-sample training order independently on every epoch."""
    if option_count < 2 or epoch < 1 or row < 0:
        raise ValueError(
            "Option count, epoch and row must describe a valid option order."
        )
    material = f"{stream}:{seed}:{epoch}:{row}".encode()
    derived_seed = int.from_bytes(
        hashlib.blake2b(material, digest_size=8).digest(), "big"
    )
    order = list(range(option_count))
    random.Random(derived_seed).shuffle(order)
    return tuple(order)


def labels_in_position_order(
    labels: Sequence[str],
    position_to_label_id: Sequence[int],
) -> list[str]:
    """Return option text in the order displayed by a perturbed prompt."""
    validate_option_order(position_to_label_id, len(labels))
    return [labels[label_id] for label_id in position_to_label_id]


def official_labels_to_positions(
    gold_labels: Sequence[int],
    label_id_to_position: Sequence[int],
    option_count: int,
) -> list[int]:
    """Translate official label IDs into positions in one perturbed prompt."""
    validate_option_order(label_id_to_position, option_count)
    mapped = []
    for row, label_id in enumerate(gold_labels):
        if not 0 <= label_id < option_count:
            raise ValueError(f"Invalid official label ID {label_id} at row {row}.")
        mapped.append(label_id_to_position[label_id])
    return mapped


def remap_text_prediction(
    prediction: TextPrediction,
    position_to_label_id: Sequence[int],
) -> TextPrediction:
    """Map a generated option position back to an official BANKING77 label ID."""
    option_count = len(position_to_label_id)
    validate_option_order(position_to_label_id, option_count)
    label_id = (
        position_to_label_id[prediction.prediction_id]
        if 0 <= prediction.prediction_id < option_count
        else -1
    )
    return TextPrediction(
        prediction_id=label_id,
        latency_seconds=prediction.latency_seconds,
        generated_text=prediction.generated_text,
    )


def remap_structured_prediction(
    prediction: StructuredPrediction,
    position_to_label_id: Sequence[int],
) -> StructuredPrediction:
    """Restore a reordered probability vector to official label-ID order."""
    option_count = len(position_to_label_id)
    validate_option_order(position_to_label_id, option_count)
    if len(prediction.probabilities) != option_count:
        raise ValueError(
            f"Expected {option_count} probabilities, received "
            f"{len(prediction.probabilities)}."
        )
    probabilities = [0.0] * option_count
    for position, label_id in enumerate(position_to_label_id):
        probabilities[label_id] = prediction.probabilities[position]
    prediction_id = (
        position_to_label_id[prediction.prediction_id]
        if 0 <= prediction.prediction_id < option_count
        else -1
    )
    return StructuredPrediction(
        prediction_id=prediction_id,
        latency_seconds=prediction.latency_seconds,
        probabilities=probabilities,
    )


def compare_prediction_sets(
    original_predictions: Sequence[Any],
    reordered_predictions: Sequence[Any],
    gold_labels: Sequence[int],
    option_count: int,
) -> dict[str, int | float | None]:
    """Measure accuracy change and prediction flips after alignment to official IDs."""
    if not (
        len(original_predictions) == len(reordered_predictions) == len(gold_labels)
    ):
        raise ValueError(
            "Original predictions, reordered predictions and labels must align."
        )
    if not gold_labels:
        raise ValueError("At least one sample is required.")

    sample_count = len(gold_labels)
    original_ids = [prediction.prediction_id for prediction in original_predictions]
    reordered_ids = [prediction.prediction_id for prediction in reordered_predictions]
    if any(not 0 <= label_id < option_count for label_id in gold_labels):
        raise ValueError("Gold labels contain an invalid official label ID.")

    original_valid = [
        0 <= prediction_id < option_count for prediction_id in original_ids
    ]
    reordered_valid = [
        0 <= prediction_id < option_count for prediction_id in reordered_ids
    ]
    both_valid = [
        original_ok and reordered_ok
        for original_ok, reordered_ok in zip(
            original_valid, reordered_valid, strict=True
        )
    ]
    both_valid_count = sum(both_valid)
    flip_count = sum(
        original_id != reordered_id
        for original_id, reordered_id, is_valid in zip(
            original_ids, reordered_ids, both_valid, strict=True
        )
        if is_valid
    )
    original_correct = sum(
        prediction_id == gold
        for prediction_id, gold in zip(original_ids, gold_labels, strict=True)
    )
    reordered_correct = sum(
        prediction_id == gold
        for prediction_id, gold in zip(reordered_ids, gold_labels, strict=True)
    )
    original_accuracy = original_correct / sample_count
    reordered_accuracy = reordered_correct / sample_count
    accuracy_change = reordered_accuracy - original_accuracy
    return {
        "sample_count": sample_count,
        "both_valid_count": both_valid_count,
        "coverage": both_valid_count / sample_count,
        "flip_count": flip_count,
        "flip_rate": flip_count / both_valid_count if both_valid_count else 0.0,
        "agreement_rate": 1.0 - flip_count / both_valid_count
        if both_valid_count
        else 0.0,
        "accuracy_original": original_accuracy,
        "accuracy_reordered": reordered_accuracy,
        "accuracy_change": accuracy_change,
        "relative_accuracy_change": (
            accuracy_change / original_accuracy if original_accuracy else None
        ),
        "original_valid_rate": sum(original_valid) / sample_count,
        "reordered_valid_rate": sum(reordered_valid) / sample_count,
        "original_invalid_output_rate": 1.0 - sum(original_valid) / sample_count,
        "reordered_invalid_output_rate": 1.0 - sum(reordered_valid) / sample_count,
    }


def aggregate_comparisons(
    comparisons: Sequence[dict[str, int | float | None]],
) -> dict[str, dict[str, float] | int]:
    """Summarize one method across multiple fixed permutations."""
    if not comparisons:
        return {"permutation_count": 0}
    aggregate: dict[str, dict[str, float] | int] = {
        "permutation_count": len(comparisons)
    }
    keys = comparisons[0].keys()
    for key in keys:
        values = [comparison[key] for comparison in comparisons]
        numeric = [
            float(value)
            for value in values
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        ]
        if numeric:
            aggregate[key] = {
                "mean": sum(numeric) / len(numeric),
                "min": min(numeric),
                "max": max(numeric),
            }
    return aggregate
