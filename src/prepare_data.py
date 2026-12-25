"""Create a reproducible stratified train/validation split for BANKING77."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw" / "banking77" / "data"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
TRAIN_FILE = "train-00000-of-00001.parquet"
TEST_FILE = "test-00000-of-00001.parquet"
VALIDATION_FRACTION = 0.1
RANDOM_SEED = 42


def stratified_indices(
    labels: list[int], validation_fraction: float, seed: int
) -> tuple[list[int], list[int]]:
    """Return source-order train and validation indices with balanced class shares."""
    indices_by_label: dict[int, list[int]] = defaultdict(list)
    for index, label in enumerate(labels):
        indices_by_label[label].append(index)

    target_validation_size = math.ceil(len(labels) * validation_fraction)
    validation_counts = {
        label: math.floor(len(indices) * validation_fraction)
        for label, indices in indices_by_label.items()
    }
    remaining = target_validation_size - sum(validation_counts.values())
    labels_by_remainder = sorted(
        indices_by_label,
        key=lambda label: (
            -(len(indices_by_label[label]) * validation_fraction
              - validation_counts[label]),
            label,
        ),
    )
    for label in labels_by_remainder[:remaining]:
        validation_counts[label] += 1

    rng = random.Random(seed)
    validation_indices: set[int] = set()
    for label, indices in indices_by_label.items():
        validation_indices.update(rng.sample(indices, validation_counts[label]))

    train_indices = [
        index for index in range(len(labels)) if index not in validation_indices
    ]
    return train_indices, sorted(validation_indices)


def main() -> None:
    source_train = pq.read_table(RAW_DATA_DIR / TRAIN_FILE)
    source_test = pq.read_table(RAW_DATA_DIR / TEST_FILE)
    labels = source_train["label"].to_pylist()

    if len(set(labels)) != 77:
        raise ValueError(f"Expected 77 training labels, found {len(set(labels))}.")

    train_indices, validation_indices = stratified_indices(
        labels, VALIDATION_FRACTION, RANDOM_SEED
    )
    train_table = source_train.take(pa.array(train_indices, type=pa.int64()))
    validation_table = source_train.take(
        pa.array(validation_indices, type=pa.int64())
    )

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    pq.write_table(train_table, PROCESSED_DATA_DIR / "train.parquet")
    pq.write_table(validation_table, PROCESSED_DATA_DIR / "validation.parquet")
    pq.write_table(source_test, PROCESSED_DATA_DIR / "test.parquet")

    print(f"Train:      {train_table.num_rows} rows")
    print(f"Validation: {validation_table.num_rows} rows")
    print(f"Test:       {source_test.num_rows} rows")
    print(f"Classes:    {len(set(labels))}")
    print(f"Seed:       {RANDOM_SEED}")


if __name__ == "__main__":
    main()
