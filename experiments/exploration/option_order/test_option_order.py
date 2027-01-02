"""Unit tests for deterministic option-order perturbation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from experiments.training.train import LORA_TARGET_MODULES
from src.banking77 import StructuredPrediction, TextPrediction

from .perturbations import (
    aggregate_comparisons,
    compare_prediction_sets,
    generate_permutations,
    implementation_sha256,
    labels_in_position_order,
    load_permutations,
    make_permutation,
    official_labels_to_positions,
    remap_structured_prediction,
    remap_text_prediction,
    sample_option_order,
    save_permutations,
)
from .train_shuffled import _parse_args, build_shuffled_examples


class FakeTokenizer:
    pad_token_id = 0

    def __init__(self) -> None:
        self.last_prompt_body = ""

    def apply_chat_template(self, messages, **kwargs):
        self.last_prompt_body = messages[0]["content"]
        return [ord(character) for character in self.last_prompt_body]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(character) for character in text]


class PermutationTests(unittest.TestCase):
    def test_generation_is_deterministic_unique_and_non_identity(self) -> None:
        first = generate_permutations(77, 5, 42)
        second = generate_permutations(77, 5, 42)
        self.assertEqual(first, second)
        self.assertEqual(len(first.permutations), 5)
        orders = [row.position_to_label_id for row in first.permutations]
        self.assertEqual(len(set(orders)), 5)
        for row in first.permutations:
            self.assertNotEqual(row.position_to_label_id, tuple(range(77)))
            self.assertEqual(sorted(row.position_to_label_id), list(range(77)))
            self.assertEqual(sorted(row.label_id_to_position), list(range(77)))

    def test_implementation_fingerprint_is_stable(self) -> None:
        first = implementation_sha256()
        second = implementation_sha256()
        self.assertEqual(first, second)
        self.assertEqual(len(first), 64)
        int(first, 16)

    def test_save_load_round_trip_and_label_validation(self) -> None:
        labels = [f"label-{index}" for index in range(5)]
        permutation_set = generate_permutations(5, 3, 17)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "permutations.json"
            save_permutations(path, permutation_set, labels)
            loaded = load_permutations(path, option_count=5, labels=labels)
            self.assertEqual(loaded.seed, permutation_set.seed)
            self.assertEqual(loaded.option_count, permutation_set.option_count)
            self.assertEqual(loaded.label_names, tuple(labels))
            self.assertEqual(loaded.permutations, permutation_set.permutations)
            with self.assertRaisesRegex(ValueError, "label names"):
                load_permutations(
                    path,
                    option_count=5,
                    labels=["different", *labels[1:]],
                )

    def test_mapping_synchronizes_labels_and_gold_positions(self) -> None:
        labels = ["first", "second", "third"]
        permutation = make_permutation("test", [2, 0, 1])
        self.assertEqual(
            labels_in_position_order(labels, permutation.position_to_label_id),
            ["third", "first", "second"],
        )
        self.assertEqual(
            official_labels_to_positions(
                [0, 1, 2], permutation.label_id_to_position, 3
            ),
            [1, 2, 0],
        )

    def test_remapping_restores_official_ids_and_probability_columns(self) -> None:
        order = (2, 0, 1)
        text_prediction = remap_text_prediction(TextPrediction(0, 0.25, "1]"), order)
        self.assertEqual(text_prediction.prediction_id, 2)
        self.assertEqual(text_prediction.generated_text, "1]")

        invalid = remap_text_prediction(TextPrediction(-1, 0.25, "invalid"), order)
        self.assertEqual(invalid.prediction_id, -1)

        structured = remap_structured_prediction(
            StructuredPrediction(0, 0.25, [0.7, 0.2, 0.1]), order
        )
        self.assertEqual(structured.prediction_id, 2)
        self.assertEqual(structured.probabilities, [0.2, 0.1, 0.7])

    def test_comparison_uses_both_valid_denominator_and_reports_coverage(self) -> None:
        original = [SimpleNamespace(prediction_id=value) for value in [0, 1, -1, 2]]
        reordered = [SimpleNamespace(prediction_id=value) for value in [0, 2, -1, -1]]
        metrics = compare_prediction_sets(original, reordered, [0, 1, 0, 2], 3)
        self.assertEqual(metrics["both_valid_count"], 2)
        self.assertEqual(metrics["flip_count"], 1)
        self.assertAlmostEqual(metrics["coverage"], 0.5)
        self.assertAlmostEqual(metrics["flip_rate"], 0.5)
        self.assertAlmostEqual(metrics["accuracy_change"], -0.5)
        self.assertAlmostEqual(metrics["relative_accuracy_change"], -2 / 3)
        self.assertAlmostEqual(metrics["original_invalid_output_rate"], 0.25)
        self.assertAlmostEqual(metrics["reordered_invalid_output_rate"], 0.5)

    def test_aggregation_ignores_nested_metric_dictionaries(self) -> None:
        rows = [
            {
                "sample_count": 4,
                "flip_rate": 0.5,
                "original_metrics": {"accuracy": 0.75},
                "reordered_metrics": {"accuracy": 0.25},
            },
            {
                "sample_count": 4,
                "flip_rate": 1.0,
                "original_metrics": {"accuracy": 0.75},
                "reordered_metrics": {"accuracy": 0.0},
            },
        ]
        summary = aggregate_comparisons(rows)
        self.assertEqual(summary["permutation_count"], 2)
        self.assertEqual(summary["sample_count"]["mean"], 4.0)
        self.assertEqual(summary["flip_rate"], {"mean": 0.75, "min": 0.5, "max": 1.0})
        self.assertNotIn("original_metrics", summary)

    def test_training_order_is_reproducible_by_epoch_and_row(self) -> None:
        first = sample_option_order(77, seed=42, epoch=2, row=100)
        second = sample_option_order(77, seed=42, epoch=2, row=100)
        next_epoch = sample_option_order(77, seed=42, epoch=3, row=100)
        next_row = sample_option_order(77, seed=42, epoch=2, row=101)
        self.assertEqual(first, second)
        self.assertNotEqual(first, next_epoch)
        self.assertNotEqual(first, next_row)
        self.assertEqual(sorted(first), list(range(77)))

    def test_training_example_updates_prompt_and_answer_position_together(self) -> None:
        tokenizer = FakeTokenizer()
        labels = ["alpha", "beta", "gamma"]
        official_gold = 1
        candidates = [[10], [20], [30]]
        order = sample_option_order(3, seed=7, epoch=1, row=0)
        position = order.index(official_gold)

        examples, digest = build_shuffled_examples(
            tokenizer,
            ["problem"],
            labels,
            [official_gold],
            candidates,
            max_sequence_length=10_000,
            seed=7,
            epoch=1,
        )

        self.assertEqual(examples[0].label_id, position)
        self.assertEqual(examples[0].answer_ids, candidates[position])
        self.assertEqual(len(digest), 64)
        displayed = [labels[label_id] for label_id in order]
        self.assertIn(f"[1] {displayed[0]}", tokenizer.last_prompt_body)
        self.assertIn(f"[3] {displayed[2]}", tokenizer.last_prompt_body)

    def test_training_defaults_match_handed_off_listwise_control(self) -> None:
        with patch("sys.argv", ["train_shuffled.py"]):
            args = _parse_args()
        self.assertEqual(args.epochs, 4)
        self.assertEqual(args.batch_size, 4)
        self.assertEqual(args.gradient_accumulation, 8)
        self.assertEqual(args.batch_size * args.gradient_accumulation, 32)
        self.assertEqual(args.learning_rate, 2e-4)
        self.assertEqual(args.lora_rank, 16)
        self.assertEqual(args.lora_alpha, 32)
        self.assertEqual(args.seed, 42)
        self.assertEqual(
            LORA_TARGET_MODULES,
            (
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ),
        )

    def test_resume_only_allows_total_epoch_override(self) -> None:
        with patch(
            "sys.argv",
            ["train_shuffled.py", "--resume-from", "run", "--epochs", "4"],
        ):
            args = _parse_args()
        self.assertEqual(args.epochs, 4)
        with (
            patch(
                "sys.argv",
                ["train_shuffled.py", "--resume-from", "run", "--batch-size", "1"],
            ),
            self.assertRaises(SystemExit),
        ):
            _parse_args()


if __name__ == "__main__":
    unittest.main()
