"""Evaluate BANKING77 predictions and write results by strategy."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .banking77 import (
    Prediction,
    StructuredPrediction,
    TextPrediction,
    label_id_to_option_number,
)


def expected_calibration_error(
    predictions: list[int], labels: list[int], confidences: list[float], bins: int = 15
) -> float:
    if not labels:
        return 0.0

    ece = 0.0
    for bin_index in range(bins):
        lower = bin_index / bins
        upper = (bin_index + 1) / bins
        members = [
            index for index, confidence in enumerate(confidences)
            if lower <= confidence < upper
            or (bin_index == bins - 1 and confidence == 1.0)
        ]
        if members:
            accuracy = sum(predictions[index] == labels[index] for index in members) / len(members)
            confidence = sum(confidences[index] for index in members) / len(members)
            ece += len(members) / len(labels) * abs(accuracy - confidence)
    return ece


def classification_metrics(
    predictions: list[int], labels: list[int], class_count: int
) -> tuple[float, float]:
    if not labels:
        return 0.0, 0.0

    accuracy = sum(prediction == label for prediction, label in zip(predictions, labels)) / len(labels)
    class_f1: list[float] = []
    for class_id in range(class_count):
        true_positive = sum(
            prediction == class_id and label == class_id
            for prediction, label in zip(predictions, labels)
        )
        false_positive = sum(
            prediction == class_id and label != class_id
            for prediction, label in zip(predictions, labels)
        )
        false_negative = sum(
            prediction != class_id and label == class_id
            for prediction, label in zip(predictions, labels)
        )
        denominator = 2 * true_positive + false_positive + false_negative
        class_f1.append(2 * true_positive / denominator if denominator else 0.0)
    return accuracy, sum(class_f1) / class_count


def _common_metrics(
    predictions: Sequence[Prediction], gold_labels: list[int], class_count: int
) -> dict[str, float]:
    if len(predictions) != len(gold_labels):
        raise ValueError("Expected one prediction per gold label.")
    prediction_ids = [prediction.prediction_id for prediction in predictions]
    accuracy, macro_f1 = classification_metrics(prediction_ids, gold_labels, class_count)
    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "mean_latency_seconds": (
            sum(prediction.latency_seconds for prediction in predictions) / len(predictions)
            if predictions else 0.0
        ),
    }


def evaluate_text_generation(
    predictions: list[TextPrediction], gold_labels: list[int], class_count: int
) -> dict[str, float]:
    metrics = _common_metrics(predictions, gold_labels, class_count)
    invalid_count = sum(prediction.prediction_id == -1 for prediction in predictions)
    metrics["invalid_output_rate"] = invalid_count / len(predictions) if predictions else 0.0
    return metrics


def evaluate_structured_probability(
    predictions: list[StructuredPrediction], gold_labels: list[int], class_count: int
) -> dict[str, float]:
    metrics = _common_metrics(predictions, gold_labels, class_count)
    metrics["ece"] = expected_calibration_error(
        [prediction.prediction_id for prediction in predictions],
        gold_labels,
        [prediction.probabilities[prediction.prediction_id] for prediction in predictions],
    )
    return metrics


def save_result(
    method: str,
    metrics: dict[str, float],
    predictions: Sequence[Prediction],
    labels: list[str],
    gold_labels: list[int],
    output_dir: Path,
) -> None:
    """Write metrics and predictions to the strategy's output directory."""
    if len(predictions) != len(gold_labels):
        raise ValueError("Expected one prediction per gold label.")

    strategy_dir = output_dir / method
    strategy_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = strategy_dir / "metrics.json"
    payload = {
        "method": method,
        **metrics,
        "sample_count": len(gold_labels),
        "label_names": labels,
    }
    metrics_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    predictions_path = strategy_dir / "predictions.jsonl"
    with predictions_path.open("w", encoding="utf-8") as file:
        for row_index, (prediction, gold) in enumerate(zip(predictions, gold_labels, strict=True)):
            prediction_id = prediction.prediction_id
            record: dict[str, Any] = {
                "row": row_index,
                "gold_id": gold,
                "gold_label": labels[gold],
                "prediction_id": prediction_id,
                "prediction_option_number": (
                    label_id_to_option_number(prediction_id) if prediction_id >= 0 else None
                ),
                "prediction_label": labels[prediction_id] if prediction_id >= 0 else None,
            }
            if isinstance(prediction, TextPrediction):
                record["generated_text"] = prediction.generated_text
            if isinstance(prediction, StructuredPrediction):
                record["probabilities"] = prediction.probabilities
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
