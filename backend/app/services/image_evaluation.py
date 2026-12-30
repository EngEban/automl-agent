"""Image classification evaluation metrics (Phase 6).

Pure-Python (no torch/sklearn dependency at import) so metric math is
unit-testable anywhere and identical in worker, API, and reports:

- accuracy, per-class precision/recall/F1/support, macro and weighted
  precision/recall/F1, confusion matrix;
- mean cross-entropy (log loss) from predicted probabilities;
- ROC AUC and PR AUC (average precision): binary directly, multiclass
  as macro one-vs-rest; ``None`` when mathematically undefined (a class
  with no positive or no negative examples contributes nothing);
- ROC/PR curve points for binary problems, downsampled to a bounded
  payload;
- training curves extracted from epoch history for results/reports.

Zero-division follows the sklearn ``zero_division=0`` convention.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

from app.schemas.image_classification import (
    ImageCurvePoint,
    ImageEvaluationSummary,
    ImagePerClassMetrics,
)

_MAX_CURVE_POINTS = 100


class ImageEvaluationError(ValueError):
    """Predictions cannot be evaluated (shape/label mismatch)."""


def _validate(
    y_true: Sequence[int], y_prob: Sequence[Sequence[float]], num_classes: int,
    class_names: Sequence[str] = (),
) -> None:
    if class_names and len(set(class_names)) != len(class_names):
        raise ImageEvaluationError("Class names must be unique.")
    if num_classes < 2:
        raise ImageEvaluationError("Evaluation needs at least 2 classes.")
    if len(y_true) != len(y_prob):
        raise ImageEvaluationError("y_true and y_prob length mismatch.")
    if not y_true:
        raise ImageEvaluationError("Cannot evaluate zero predictions.")
    for label, probs in zip(y_true, y_prob, strict=False):
        if not 0 <= int(label) < num_classes:
            raise ImageEvaluationError(f"Label {label} outside class range.")
        if len(probs) != num_classes:
            raise ImageEvaluationError("Probability row width != class count.")
        if any(not math.isfinite(p) or p < 0.0 or p > 1.0 for p in probs):
            raise ImageEvaluationError("Probabilities must be finite in [0, 1].")
        if abs(sum(float(p) for p in probs) - 1.0) > 1e-3:
            raise ImageEvaluationError(
                "Probability rows must sum to 1 (unnormalized scores "
                "would inflate/deflate probability metrics).")


def confusion_matrix(
    y_true: Sequence[int], y_pred: Sequence[int], num_classes: int
) -> list[list[int]]:
    matrix = [[0] * num_classes for _ in range(num_classes)]
    for true_label, pred_label in zip(y_true, y_pred, strict=False):
        matrix[int(true_label)][int(pred_label)] += 1
    return matrix


def _binary_roc_auc(labels: Sequence[int], scores: Sequence[float]) -> float | None:
    """Rank-statistic ROC AUC with tie handling; None if undefined."""
    positives = sum(1 for label in labels if label == 1)
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        return None
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    index = 0
    while index < len(order):
        end = index
        while end + 1 < len(order) and scores[order[end + 1]] == scores[order[index]]:
            end += 1
        average_rank = (index + end) / 2.0 + 1.0  # 1-based
        for position in range(index, end + 1):
            ranks[order[position]] = average_rank
        index = end + 1
    rank_sum = sum(rank for rank, label in zip(ranks, labels, strict=False) if label == 1)
    return (rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)


def _binary_average_precision(
    labels: Sequence[int], scores: Sequence[float]
) -> float | None:
    """Average precision with tied scores grouped at one threshold.

    Matches sklearn: all examples sharing a score enter together, so
    the result never depends on arbitrary ordering within a tie
    (CR3-25).
    """
    positives = sum(1 for label in labels if label == 1)
    if positives == 0:
        return None
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    true_positives = false_positives = 0
    previous_recall = 0.0
    precision_area = 0.0
    index = 0
    while index < len(order):
        end = index
        while end + 1 < len(order) and scores[order[end + 1]] == scores[order[index]]:
            end += 1
        for position in order[index:end + 1]:
            if labels[position] == 1:
                true_positives += 1
            else:
                false_positives += 1
        recall = true_positives / positives
        precision = true_positives / (true_positives + false_positives)
        precision_area += precision * (recall - previous_recall)
        previous_recall = recall
        index = end + 1
    return precision_area


def _downsample(points: list[ImageCurvePoint]) -> list[ImageCurvePoint]:
    if len(points) <= _MAX_CURVE_POINTS:
        return points
    step = (len(points) - 1) / (_MAX_CURVE_POINTS - 1)
    sampled = [points[round(i * step)] for i in range(_MAX_CURVE_POINTS)]
    sampled[-1] = points[-1]
    return sampled


def _binary_curves(
    labels: Sequence[int], scores: Sequence[float]
) -> tuple[list[ImageCurvePoint], list[ImageCurvePoint]]:
    positives = sum(1 for label in labels if label == 1)
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        return [], []
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    roc: list[ImageCurvePoint] = [ImageCurvePoint(x=0.0, y=0.0)]
    pr: list[ImageCurvePoint] = [ImageCurvePoint(x=0.0, y=1.0)]
    true_positives = false_positives = 0
    index = 0
    while index < len(order):
        end = index
        while end + 1 < len(order) and scores[order[end + 1]] == scores[order[index]]:
            end += 1
        for position in order[index:end + 1]:
            if labels[position] == 1:
                true_positives += 1
            else:
                false_positives += 1
        roc.append(ImageCurvePoint(
            x=false_positives / negatives, y=true_positives / positives))
        pr.append(ImageCurvePoint(
            x=true_positives / positives,
            y=true_positives / (true_positives + false_positives)))
        index = end + 1
    return _downsample(roc), _downsample(pr)


def evaluate_predictions(
    y_true: Sequence[int],
    y_prob: Sequence[Sequence[float]],
    *,
    class_names: Sequence[str],
    evaluated_on: str = "test",
    selection_split: str | None = None,
) -> ImageEvaluationSummary:
    """Full evaluation summary for one split's predictions."""
    num_classes = len(class_names)
    _validate(y_true, y_prob, num_classes, class_names)
    if evaluated_on not in ("val", "test"):
        raise ImageEvaluationError(f"Unknown evaluation split {evaluated_on!r}.")
    y_pred = [
        max(range(num_classes), key=lambda i: probs[i]) for probs in y_prob
    ]
    matrix = confusion_matrix(y_true, y_pred, num_classes)
    total = len(y_true)
    accuracy = sum(1 for t, p in zip(y_true, y_pred, strict=False) if t == p) / total

    per_class: dict[str, ImagePerClassMetrics] = {}
    precisions, recalls, f1s, supports = [], [], [], []
    for index, name in enumerate(class_names):
        true_positive = matrix[index][index]
        support = sum(matrix[index])
        predicted = sum(matrix[row][index] for row in range(num_classes))
        precision = true_positive / predicted if predicted else 0.0
        recall = true_positive / support if support else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall > 0
            else 0.0
        )
        per_class[name] = ImagePerClassMetrics(
            precision=precision, recall=recall, f1=f1, support=support
        )
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
        supports.append(support)

    def macro(values: list[float]) -> float:
        return sum(values) / len(values)

    def weighted(values: list[float]) -> float:
        return (
            sum(value * support for value, support in zip(values, supports, strict=False)) / total
        )

    epsilon = 1e-15
    loss = -sum(
        math.log(min(1.0 - epsilon, max(epsilon, probs[int(label)])))
        for label, probs in zip(y_true, y_prob, strict=False)
    ) / total

    roc_aucs: list[float] = []
    pr_aucs: list[float] = []
    undefined_classes: list[str] = []
    for index in range(num_classes):
        labels = [1 if int(label) == index else 0 for label in y_true]
        scores = [float(probs[index]) for probs in y_prob]
        roc = _binary_roc_auc(labels, scores)
        if roc is not None:
            roc_aucs.append(roc)
        pr = _binary_average_precision(labels, scores)
        if pr is not None:
            pr_aucs.append(pr)
        if roc is None or pr is None or supports[index] == 0:
            # Excluded from macro AUC (undefined there); declared in
            # the summary.  Macro precision/recall/F1 and balanced
            # accuracy still count it as 0 over the full class
            # universe, matching the tabular trainer.
            undefined_classes.append(class_names[index])
    roc_curve: list[ImageCurvePoint] = []
    pr_curve: list[ImageCurvePoint] = []
    if num_classes == 2:
        labels = [1 if int(label) == 1 else 0 for label in y_true]
        scores = [float(probs[1]) for probs in y_prob]
        roc_curve, pr_curve = _binary_curves(labels, scores)
        # Binary AUCs are reported for the positive class, not averaged
        # with its mirror image.
        roc_auc = _binary_roc_auc(labels, scores)
        pr_auc = _binary_average_precision(labels, scores)
    else:
        roc_auc = macro(roc_aucs) if roc_aucs else None
        pr_auc = macro(pr_aucs) if pr_aucs else None

    # Parity with the tabular trainer (M4): balanced accuracy is the
    # macro recall over the full class universe, so a class absent
    # from this split scores 0 instead of being silently omitted
    # (which reported 1.0 for a split missing a class entirely and
    # disagreed with macro_recall/macro_f1 above).  Absent classes
    # are still named in undefined_metric_classes.
    balanced_accuracy = macro(recalls)
    # Multiclass MCC and Cohen's kappa from the confusion matrix.
    correct = sum(matrix[i][i] for i in range(num_classes))
    row_totals = [sum(row) for row in matrix]
    col_totals = [sum(matrix[row][i] for row in range(num_classes)) for i in range(num_classes)]
    numerator = correct * total - sum(row * col for row, col in zip(row_totals, col_totals, strict=False))
    denominator = math.sqrt(
        max(0, total * total - sum(col * col for col in col_totals))
        * max(0, total * total - sum(row * row for row in row_totals))
    )
    matthews = numerator / denominator if denominator else 0.0
    expected_agreement = sum(row * col for row, col in zip(row_totals, col_totals, strict=False)) / (total * total)
    kappa = (
        (accuracy - expected_agreement) / (1.0 - expected_agreement)
        if expected_agreement < 1.0 else 0.0
    )
    top_k = min(3, num_classes)
    top_3_accuracy = sum(
        int(label) in sorted(range(num_classes), key=lambda i: -probs[i])[:top_k]
        for label, probs in zip(y_true, y_prob, strict=False)
    ) / total
    # ML-M3: one Brier definition across modalities, matching the
    # tabular trainer: binary is the positive-class Brier score
    # (sklearn brier_score_loss), multiclass is the mean squared
    # error against the one-hot target summed over classes.  The
    # previous image formula summed both classes for binary too,
    # reporting exactly 2x the tabular value for identical probs.
    if num_classes == 2:
        brier = sum(
            (float(probs[1]) - (1.0 if int(label) == 1 else 0.0)) ** 2
            for label, probs in zip(y_true, y_prob, strict=False)
        ) / total
    else:
        brier = sum(
            sum((float(prob) - (1.0 if index == int(label) else 0.0)) ** 2 for index, prob in enumerate(probs))
            for label, probs in zip(y_true, y_prob, strict=False)
        ) / total
    bins: dict[int, list[tuple[float, int]]] = {}
    for label, pred, probs in zip(y_true, y_pred, y_prob, strict=False):
        confidence = float(probs[pred])
        bins.setdefault(min(9, int(confidence * 10)), []).append((confidence, int(pred == int(label))))
    ece = sum(
        len(rows) / total * abs(sum(row[1] for row in rows) / len(rows) - sum(row[0] for row in rows) / len(rows))
        for rows in bins.values()
    )
    calibration_bin_counts = [len(bins.get(i, [])) for i in range(10)]
    return ImageEvaluationSummary(
        evaluated_on=evaluated_on,  # type: ignore[arg-type]
        balanced_accuracy=balanced_accuracy,
        matthews_correlation=max(-1.0, min(1.0, matthews)),
        cohen_kappa=max(-1.0, min(1.0, kappa)),
        top_3_accuracy=top_3_accuracy,
        top_k=top_k,
        undefined_metric_classes=undefined_classes,
        calibration_bin_counts=calibration_bin_counts,
        brier_score=brier,
        expected_calibration_error=ece,
        selection_split=selection_split,  # type: ignore[arg-type]
        evaluation_is_selection_split=bool(selection_split and selection_split == evaluated_on),
        accuracy=accuracy,
        macro_precision=macro(precisions),
        macro_recall=macro(recalls),
        macro_f1=macro(f1s),
        weighted_precision=weighted(precisions),
        weighted_recall=weighted(recalls),
        weighted_f1=weighted(f1s),
        loss=loss,
        sample_count=total,
        roc_auc=roc_auc,
        pr_auc=pr_auc,
        roc_curve=roc_curve,
        pr_curve=pr_curve,
        per_class=per_class,
        confusion_matrix=matrix,
        class_names=list(class_names),
    )


def training_curves(history: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Columnar training/validation curves for results and reports."""
    curves: dict[str, Any] = {
        "epochs": [],
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": [],
        "val_macro_f1": [],
        "best_epoch": None,
    }
    by_epoch: dict[Any, dict[str, Any]] = {}
    unordered: list[dict[str, Any]] = []
    for record in history:
        epoch = record.get("epoch")
        if isinstance(epoch, (int, float)):
            by_epoch[epoch] = record  # resume replays: last wins
        else:
            unordered.append(record)
    ordered_history = [by_epoch[k] for k in sorted(by_epoch)] + unordered
    for record in ordered_history:
        curves["epochs"].append(record.get("epoch"))
        curves["train_loss"].append(record.get("train_loss"))
        curves["train_accuracy"].append(record.get("train_accuracy"))
        curves["val_loss"].append(record.get("val_loss"))
        curves["val_accuracy"].append(record.get("val_accuracy"))
        curves["val_macro_f1"].append(record.get("val_macro_f1"))
        if record.get("is_best"):
            curves["best_epoch"] = record.get("epoch")
    return curves


def evaluation_report_payload(
    *,
    summary: ImageEvaluationSummary,
    history: Sequence[dict[str, Any]],
    run_id: str,
    session_id: str,
    architecture: str,
    model_version_id: str | None = None,
) -> dict[str, Any]:
    """Self-contained evaluation document stored as a run artifact."""
    return {
        "kind": "image_classification_evaluation",
        "schema_version": 1,
        "run_id": run_id,
        "session_id": session_id,
        "architecture": architecture,
        "model_version_id": model_version_id,
        "evaluation": summary.model_dump(mode="json"),
        "training_curves": training_curves(history),
        "history": [dict(record) for record in history],
    }
