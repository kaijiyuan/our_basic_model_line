from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score


def compute_metrics(
    logits: torch.Tensor,
    y: torch.Tensor,
    mask: torch.Tensor,
    threshold: float,
) -> dict[str, float]:
    probs = F.softmax(logits, dim=1)[:, 1]
    return compute_metrics_from_probs(probs, y, mask, threshold=threshold)


def compute_metrics_from_probs(
    probs: torch.Tensor,
    y: torch.Tensor,
    mask: torch.Tensor,
    threshold: float,
) -> dict[str, float]:
    if probs.ndim != 1:
        raise ValueError(f"probs must be 1D positive-class probabilities, got shape {tuple(probs.shape)}")
    if probs.size(0) != y.size(0):
        raise ValueError(f"probs length must equal y length, got {probs.size(0)} and {y.size(0)}")

    probs = probs[mask].detach().cpu()
    y_eval = y[mask].detach().cpu()
    preds = (probs >= threshold).long()

    y_np = y_eval.numpy()
    pred_np = preds.numpy()
    prob_np = probs.numpy()

    auc = float("nan") if len(set(y_np.tolist())) < 2 else roc_auc_score(y_np, prob_np)
    pr_auc = float("nan") if len(set(y_np.tolist())) < 2 else average_precision_score(y_np, prob_np)
    macro_f1 = f1_score(y_np, pred_np, average="macro", zero_division=0)
    fraud_f1 = f1_score(y_np, pred_np, pos_label=1, zero_division=0)
    fraud_precision = precision_score(y_np, pred_np, pos_label=1, zero_division=0)
    fraud_recall = recall_score(y_np, pred_np, pos_label=1, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_np, pred_np, labels=[0, 1]).ravel()
    pred_counts = torch.bincount(preds, minlength=2)

    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    gmean = math.sqrt(sensitivity * specificity)

    return {
        "auc": float(auc),
        "pr_auc": float(pr_auc),
        "threshold": float(threshold),
        "macro_f1": float(macro_f1),
        "fraud_f1": float(fraud_f1),
        "fraud_precision": float(fraud_precision),
        "fraud_recall": float(fraud_recall),
        "gmean": float(gmean),
        "pred_neg": float(pred_counts[0].item()),
        "pred_pos": float(pred_counts[1].item()),
        "prob_pos_min": float(probs.min().item()),
        "prob_pos_max": float(probs.max().item()),
        "prob_pos_mean": float(probs.mean().item()),
    }


def find_best_threshold(
    logits: torch.Tensor,
    y: torch.Tensor,
    mask: torch.Tensor,
    metric: str = "gmean",
    thresholds: list[float] | None = None,
) -> tuple[float, float]:
    """Select the threshold with the best validation metric."""
    if thresholds is None:
        with torch.no_grad():
            logits_eval = logits[mask].detach().cpu()
            probs = F.softmax(logits_eval, dim=1)[:, 1]
            if probs.numel() == 0:
                raise ValueError("Threshold search mask selects no nodes.")
            quantiles = torch.linspace(0.0, 1.0, steps=101)
            adaptive = torch.quantile(probs, quantiles).tolist()
        fixed = [i / 20 for i in range(2, 19)]
        thresholds = sorted({float(t) for t in [*fixed, *adaptive] if 0.0 <= float(t) <= 1.0})

    best_threshold: float | None = None
    best_score = float("-inf")
    for threshold in thresholds:
        metrics = compute_metrics(logits, y, mask, threshold=threshold)
        if metric not in metrics:
            available = ", ".join(sorted(metrics))
            raise ValueError(f"Unknown threshold_metric: {metric}. Available: {available}")
        score = metrics[metric]
        if not math.isfinite(score):
            continue
        if score > best_score:
            best_score = float(score)
            best_threshold = float(threshold)

    if best_threshold is None:
        raise ValueError(
            f"Could not select a threshold: no candidate produced a finite validation {metric!r} score."
        )
    return best_threshold, best_score


def find_best_threshold_from_probs(
    probs: torch.Tensor,
    y: torch.Tensor,
    mask: torch.Tensor,
    metric: str = "gmean",
    thresholds: list[float] | None = None,
) -> tuple[float, float]:
    """Select the threshold with the best validation metric from positive-class probabilities."""
    probs_eval = probs[mask].detach().cpu()
    if thresholds is None:
        if probs_eval.numel() == 0:
            raise ValueError("Threshold search mask selects no nodes.")
        quantiles = torch.linspace(0.0, 1.0, steps=101)
        adaptive = torch.quantile(probs_eval, quantiles).tolist()
        fixed = [i / 20 for i in range(2, 19)]
        thresholds = sorted({float(t) for t in [*fixed, *adaptive] if 0.0 <= float(t) <= 1.0})

    best_threshold: float | None = None
    best_score = float("-inf")
    for threshold in thresholds:
        metrics = compute_metrics_from_probs(probs, y, mask, threshold=threshold)
        if metric not in metrics:
            available = ", ".join(sorted(metrics))
            raise ValueError(f"Unknown threshold_metric: {metric}. Available: {available}")
        score = metrics[metric]
        if not math.isfinite(score):
            continue
        if score > best_score:
            best_score = float(score)
            best_threshold = float(threshold)

    if best_threshold is None:
        raise ValueError(
            f"Could not select a threshold: no candidate produced a finite validation {metric!r} score."
        )
    return best_threshold, best_score
