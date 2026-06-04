from __future__ import annotations

from copy import deepcopy

import torch
import torch.nn.functional as F

from data_utils import SplitMasks
from metrics import compute_metrics, compute_metrics_from_probs, find_best_threshold, find_best_threshold_from_probs


NODE2VEC_EMBEDDING_DIM = 128
NODE2VEC_WALK_LENGTH = 80
NODE2VEC_CONTEXT_SIZE = 10
NODE2VEC_WALKS_PER_NODE = 10
NODE2VEC_NEGATIVE_SAMPLES = 5
NODE2VEC_P = 1.0
NODE2VEC_Q = 1.0
NODE2VEC_BATCH_SIZE = 128
NODE2VEC_NUM_WORKERS = 0
NODE2VEC_EPOCHS = 1
LP_NUM_LAYERS = 50
LP_ALPHA = 0.9


class EmbeddingMLP(torch.nn.Module):
    def __init__(self, in_feats: int, hidden: int, out_feats: int, dropout: float) -> None:
        super().__init__()
        self.fc1 = torch.nn.Linear(in_feats, hidden)
        self.fc2 = torch.nn.Linear(hidden, out_feats)
        self.dropout = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.dropout(F.relu(self.fc1(x)), p=self.dropout, training=self.training)
        return self.fc2(x)


def preprocess_structure_baseline_edge_index(edge_index: torch.Tensor) -> torch.Tensor:
    """Use an undirected, self-loop-free graph for structure-only baselines."""
    edge_index = edge_index.long()
    src, dst = edge_index
    edge_index = edge_index[:, src != dst]
    edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)
    return torch.unique(edge_index, dim=1)


def preprocess_node2vec_edge_index(edge_index: torch.Tensor) -> torch.Tensor:
    return preprocess_structure_baseline_edge_index(edge_index)


def run_label_propagation(
    data,
    split: SplitMasks,
    *,
    threshold_metric: str = "gmean",
) -> dict[str, float]:
    """Run a structure-only label propagation baseline."""
    try:
        from torch_geometric.nn.models import LabelPropagation
    except ImportError as exc:
        raise ImportError(
            "Label propagation baseline requires torch-geometric. Install it with `pip install torch-geometric`."
        ) from exc

    lp = LabelPropagation(num_layers=LP_NUM_LAYERS, alpha=LP_ALPHA)
    with torch.no_grad():
        probs = lp(data.y, data.edge_index.long(), mask=split.train_mask)
        probs = probs / probs.sum(dim=1, keepdim=True).clamp_min(1e-12)
        pos_probs = probs[:, 1]
        best_threshold, best_val_threshold_score = find_best_threshold_from_probs(
            pos_probs,
            data.y,
            split.val_mask,
            metric=threshold_metric,
        )
        test_metrics = compute_metrics_from_probs(pos_probs, data.y, split.test_mask, threshold=best_threshold)

    test_metrics["best_epoch"] = 0.0
    test_metrics["best_threshold"] = float(best_threshold)
    test_metrics["threshold_metric"] = threshold_metric
    test_metrics["best_val_threshold_score"] = float(best_val_threshold_score)
    return test_metrics


def train_node2vec_mlp(
    data,
    split: SplitMasks,
    *,
    hidden: int,
    lr: float,
    epochs: int = 200,
    dropout: float = 0.1,
    weight_decay: float = 5e-4,
    select_metric: str = "auc",
    threshold_metric: str = "gmean",
    log_every: int = 10,
    verbose: bool = False,
) -> dict[str, float]:
    """Train a structure-only Node2Vec baseline followed by an MLP classifier."""
    try:
        from torch_geometric.nn import Node2Vec
    except ImportError as exc:
        raise ImportError(
            "Node2Vec baseline requires torch-geometric. Install it with `pip install torch-geometric`."
        ) from exc

    device = data.edge_index.device
    edge_index = preprocess_node2vec_edge_index(data.edge_index)
    node2vec = Node2Vec(
        edge_index,
        embedding_dim=NODE2VEC_EMBEDDING_DIM,
        walk_length=NODE2VEC_WALK_LENGTH,
        context_size=NODE2VEC_CONTEXT_SIZE,
        walks_per_node=NODE2VEC_WALKS_PER_NODE,
        num_negative_samples=NODE2VEC_NEGATIVE_SAMPLES,
        p=NODE2VEC_P,
        q=NODE2VEC_Q,
        num_nodes=data.num_nodes,
        sparse=True,
    ).to(device)
    loader = node2vec.loader(batch_size=NODE2VEC_BATCH_SIZE, shuffle=True, num_workers=NODE2VEC_NUM_WORKERS)
    optimizer = torch.optim.SparseAdam(list(node2vec.parameters()), lr=lr)

    for epoch in range(1, NODE2VEC_EPOCHS + 1):
        node2vec.train()
        total_loss = 0.0
        num_batches = 0
        for pos_rw, neg_rw in loader:
            optimizer.zero_grad()
            loss = node2vec.loss(pos_rw.to(device), neg_rw.to(device))
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
            num_batches += 1

        should_log = verbose and (
            epoch == 1 or epoch == NODE2VEC_EPOCHS or (log_every > 0 and epoch % log_every == 0)
        )
        if should_log:
            mean_loss = total_loss / max(num_batches, 1)
            print(f"Node2Vec Epoch {epoch:03d} | Loss: {mean_loss:.4f}")

    with torch.no_grad():
        embeddings = node2vec.embedding.weight.detach()

    classifier = EmbeddingMLP(
        in_feats=embeddings.size(1),
        hidden=hidden,
        out_feats=int(data.y.max().item()) + 1,
        dropout=dropout,
    ).to(device)
    classifier_optimizer = torch.optim.Adam(classifier.parameters(), lr=lr, weight_decay=weight_decay)
    best_epoch = 0
    best_score = float("-inf")
    best_state = deepcopy(classifier.state_dict())

    for epoch in range(1, epochs + 1):
        classifier.train()
        classifier_optimizer.zero_grad()
        logits = classifier(embeddings)
        loss = F.cross_entropy(logits[split.train_mask], data.y[split.train_mask])
        loss.backward()
        classifier_optimizer.step()

        should_eval = epoch == 1 or epoch == epochs or (log_every > 0 and epoch % log_every == 0)
        if should_eval:
            classifier.eval()
            with torch.no_grad():
                logits_eval = classifier(embeddings)
                val_loss = F.cross_entropy(logits_eval[split.val_mask], data.y[split.val_mask])
                val_metrics = compute_metrics(logits_eval, data.y, split.val_mask, threshold=0.5)
            score = val_metrics.get(select_metric)
            if score is None:
                available = ", ".join(sorted(val_metrics))
                raise ValueError(f"Unknown select_metric: {select_metric}. Available: {available}")
            if score != score:
                raise ValueError(
                    f"Validation metric '{select_metric}' is NaN at epoch {epoch}. "
                    "Choose a metric that is defined for this split or verify that the validation mask contains both classes."
                )
            if score > best_score:
                best_score = score
                best_epoch = epoch
                best_state = deepcopy(classifier.state_dict())
            if verbose:
                print(
                    f"MLP Epoch {epoch:03d} | "
                    f"Train Loss: {loss.item():.4f} | "
                    f"Val Loss: {val_loss.item():.4f} | "
                    f"Val AUC: {val_metrics['auc']:.4f} | "
                    f"Val PR-AUC: {val_metrics['pr_auc']:.4f} | "
                    f"Val Macro-F1: {val_metrics['macro_f1']:.4f} | "
                    f"Val GMean: {val_metrics['gmean']:.4f}"
                )

    classifier.eval()
    classifier.load_state_dict(best_state)
    with torch.no_grad():
        logits = classifier(embeddings)
        best_threshold, best_val_threshold_score = find_best_threshold(
            logits,
            data.y,
            split.val_mask,
            metric=threshold_metric,
        )
        test_metrics = compute_metrics(logits, data.y, split.test_mask, threshold=best_threshold)

    test_metrics["best_epoch"] = float(best_epoch)
    test_metrics["best_threshold"] = float(best_threshold)
    test_metrics["threshold_metric"] = threshold_metric
    test_metrics["best_val_threshold_score"] = float(best_val_threshold_score)
    return test_metrics
