from __future__ import annotations

import argparse
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from baselines import run_label_propagation, train_node2vec_mlp
from data_utils import DATASET_CHOICES, SplitMasks, load_dataset
from feature_imputation import IMPUTATION_METHOD_CHOICES, impute_missing_features
from feature_missing import MISSING_TYPE_CHOICES, apply_missing_features, summarize_missing
from models import MODEL_CHOICES
from train import train_model


MISSING_RATIO = 0.995
DROPOUT = 0.1
HIDDEN = 32
LR = 0.005


@dataclass
class MaskedDataResult:
    data: Any
    split: SplitMasks
    missing_summary: dict[str, int | float]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(device: str) -> torch.device:
    if device == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Node classification with masked node features.")
    parser.add_argument("--dataset", type=str, default="tolokers", choices=DATASET_CHOICES)
    parser.add_argument("--data_root", type=str, default="data")
    parser.add_argument("--split_id", type=int, default=0)

    parser.add_argument("--missing_type", type=str, default="feature", choices=MISSING_TYPE_CHOICES)
    parser.add_argument("--imputation_method", type=str, default="zero", choices=IMPUTATION_METHOD_CHOICES)
    parser.add_argument("--model", type=str, default="gcn", choices=MODEL_CHOICES)

    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--select_metric", type=str, default="auc")
    parser.add_argument("--threshold_metric", type=str, default="gmean", choices=["fraud_f1", "gmean", "macro_f1"])
    parser.add_argument("--log_every", type=int, default=10)

    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda", choices=["cpu", "cuda"])

    args = parser.parse_args()
    args.missing_ratio = MISSING_RATIO
    args.dropout = DROPOUT
    args.hidden = HIDDEN
    args.lr = LR
    return args


def build_masked_data(
    *,
    dataset: str,
    data_root: str,
    split_id: int,
    device: torch.device,
    missing_type: str,
    missing_ratio: float,
    seed: int,
    imputation_method: str,
) -> MaskedDataResult:
    data, split = load_dataset(
        name=dataset,
        data_root=data_root,
        split_id=split_id,
        device=device,
    )
    data.x, missing_mask = apply_missing_features(
        data.x,
        missing_type=missing_type,
        missing_ratio=missing_ratio,
        seed=seed,
    )
    data.x = impute_missing_features(data.x, method=imputation_method)
    return MaskedDataResult(
        data=data,
        split=split,
        missing_summary=summarize_missing(missing_mask),
    )


def print_config(args: argparse.Namespace, summary: dict[str, int | float]) -> None:
    print(
        f"[Config] {args.dataset} | "
        f"split={args.split_id} | "
        f"{args.missing_type}@{args.missing_ratio * 100:.1f}% | "
        f"actual={summary['actual_missing_ratio'] * 100:.3f}% | "
        f"{args.imputation_method} | "
        f"{args.model} | "
        f"lr={args.lr} | "
        f"dropout={args.dropout} | "
        f"weight_decay={args.weight_decay}"
    )


def print_result(metrics: dict[str, float]) -> None:
    threshold_metric_label = {
        "fraud_f1": "Val-Fraud-F1",
        "gmean": "Val-GMean",
        "macro_f1": "Val-Macro-F1",
    }.get(metrics["threshold_metric"], f"Val-{metrics['threshold_metric']}")
    print(
        f"[Result] "
        f"AUC={metrics['auc'] * 100:.2f} | "
        f"PR-AUC={metrics['pr_auc'] * 100:.2f} | "
        f"Macro-F1={metrics['macro_f1'] * 100:.2f} | "
        f"GMean={metrics['gmean'] * 100:.2f} | "
        f"Threshold={metrics['threshold']:.2f} | "
        f"{threshold_metric_label}={metrics['best_val_threshold_score'] * 100:.2f} | "
        f"Fraud-F1={metrics['fraud_f1'] * 100:.2f} | "
        f"Fraud-Precision={metrics['fraud_precision'] * 100:.2f} | "
        f"Fraud-Recall={metrics['fraud_recall'] * 100:.2f}"
    )


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)
    result = build_masked_data(
        dataset=args.dataset,
        data_root=args.data_root,
        split_id=args.split_id,
        device=device,
        missing_type=args.missing_type,
        missing_ratio=args.missing_ratio,
        seed=args.seed,
        imputation_method=args.imputation_method,
    )
    print_config(args, result.missing_summary)
    if args.model == "lp":
        metrics = run_label_propagation(
            result.data,
            result.split,
            threshold_metric=args.threshold_metric,
        )
    elif args.model == "node2vec":
        metrics = train_node2vec_mlp(
            result.data,
            result.split,
            hidden=args.hidden,
            lr=args.lr,
            epochs=args.epochs,
            dropout=args.dropout,
            weight_decay=args.weight_decay,
            select_metric=args.select_metric,
            threshold_metric=args.threshold_metric,
            log_every=args.log_every,
            verbose=True,
        )
    else:
        metrics = train_model(
            result.data,
            result.split,
            model_name=args.model,
            hidden=args.hidden,
            lr=args.lr,
            epochs=args.epochs,
            dropout=args.dropout,
            weight_decay=args.weight_decay,
            select_metric=args.select_metric,
            threshold_metric=args.threshold_metric,
            log_every=args.log_every,
            verbose=True,
        )
    print_result(metrics)


if __name__ == "__main__":
    main()
