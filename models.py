from __future__ import annotations

import torch
import torch.nn.functional as F


SUPERVISED_MODEL_CHOICES = ("gat", "gcn", "graphsage", "mlp")
BASELINE_MODEL_CHOICES = ("node2vec", "lp")
MODEL_CHOICES = (*SUPERVISED_MODEL_CHOICES, *BASELINE_MODEL_CHOICES)


class MLP(torch.nn.Module):
    def __init__(self, in_feats: int, hidden: int, out_feats: int, dropout: float) -> None:
        super().__init__()
        self.fc1 = torch.nn.Linear(in_feats, hidden)
        self.fc2 = torch.nn.Linear(hidden, out_feats)
        self.dropout = dropout
        self.reset_parameters()

    def reset_parameters(self) -> None:
        self.fc1.reset_parameters()
        self.fc2.reset_parameters()

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        del edge_index
        x = F.dropout(F.relu(self.fc1(x)), p=self.dropout, training=self.training)
        return self.fc2(x)


class GCN(torch.nn.Module):
    def __init__(self, in_feats: int, hidden: int, out_feats: int, dropout: float) -> None:
        super().__init__()
        self.conv1 = GCNLayer(in_feats, hidden)
        self.conv2 = GCNLayer(hidden, out_feats)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = F.dropout(F.relu(self.conv1(x, edge_index)), p=self.dropout, training=self.training)
        return self.conv2(x, edge_index)


class GraphSAGE(torch.nn.Module):
    def __init__(self, in_feats: int, hidden: int, out_feats: int, dropout: float) -> None:
        super().__init__()
        self.conv1 = SAGEConvLayer(in_feats, hidden)
        self.conv2 = SAGEConvLayer(hidden, out_feats)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = F.dropout(F.relu(self.conv1(x, edge_index)), p=self.dropout, training=self.training)
        return self.conv2(x, edge_index)


class GAT(torch.nn.Module):
    def __init__(self, in_feats: int, hidden: int, out_feats: int, dropout: float) -> None:
        super().__init__()
        self.conv1 = GATLayer(in_feats, hidden, dropout)
        self.conv2 = GATLayer(hidden, out_feats, dropout)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = F.dropout(F.elu(self.conv1(x, edge_index)), p=self.dropout, training=self.training)
        return self.conv2(x, edge_index)


class GCNLayer(torch.nn.Module):
    def __init__(self, in_feats: int, out_feats: int) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(in_feats, out_feats, bias=False)
        self.bias = torch.nn.Parameter(torch.zeros(out_feats))

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        src, dst = _with_self_loops(edge_index, x.size(0))
        degree = x.new_zeros(x.size(0))
        degree.index_add_(0, dst, x.new_ones(dst.numel()))
        norm = degree[src].clamp_min(1.0).rsqrt() * degree[dst].clamp_min(1.0).rsqrt()
        messages = self.linear(x)[src] * norm.unsqueeze(1)
        out = x.new_zeros(x.size(0), messages.size(1))
        out.index_add_(0, dst, messages)
        return out + self.bias


class SAGEConvLayer(torch.nn.Module):
    def __init__(self, in_feats: int, out_feats: int) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(in_feats * 2, out_feats)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        src, dst = edge_index.long()
        neighbor_sum = x.new_zeros(x.shape)
        neighbor_sum.index_add_(0, dst, x[src])
        degree = x.new_zeros(x.size(0), 1)
        degree.index_add_(0, dst, x.new_ones(dst.numel(), 1))
        neighbor_mean = neighbor_sum / degree.clamp_min(1.0)
        return self.linear(torch.cat([x, neighbor_mean], dim=1))


class GATLayer(torch.nn.Module):
    def __init__(self, in_feats: int, out_feats: int, dropout: float) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(in_feats, out_feats, bias=False)
        self.attention_src = torch.nn.Parameter(torch.empty(out_feats))
        self.attention_dst = torch.nn.Parameter(torch.empty(out_feats))
        self.bias = torch.nn.Parameter(torch.zeros(out_feats))
        self.dropout = dropout
        self.reset_parameters()

    def reset_parameters(self) -> None:
        self.linear.reset_parameters()
        torch.nn.init.xavier_uniform_(self.attention_src.unsqueeze(0))
        torch.nn.init.xavier_uniform_(self.attention_dst.unsqueeze(0))
        torch.nn.init.zeros_(self.bias)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        src, dst = _with_self_loops(edge_index, x.size(0))
        h = self.linear(x)
        scores = F.leaky_relu(
            (h[src] * self.attention_src).sum(dim=1) + (h[dst] * self.attention_dst).sum(dim=1),
            negative_slope=0.2,
        )
        alpha = _segment_softmax(scores, dst, x.size(0))
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)
        out = x.new_zeros(x.size(0), h.size(1))
        out.index_add_(0, dst, h[src] * alpha.unsqueeze(1))
        return out + self.bias


def build_model(
    model_name: str,
    in_feats: int,
    hidden: int,
    out_feats: int,
    dropout: float,
) -> torch.nn.Module:
    model_name = model_name.lower()
    builders = {
        "gat": GAT,
        "gcn": GCN,
        "graphsage": GraphSAGE,
        "mlp": MLP,
    }
    try:
        return builders[model_name](in_feats, hidden, out_feats, dropout)
    except KeyError as exc:
        choices = ", ".join(SUPERVISED_MODEL_CHOICES)
        raise ValueError(f"Unknown model {model_name!r}. Available: {choices}") from exc


def _with_self_loops(edge_index: torch.Tensor, num_nodes: int) -> tuple[torch.Tensor, torch.Tensor]:
    src, dst = edge_index.long()
    nodes = torch.arange(num_nodes, device=edge_index.device)
    return torch.cat([src, nodes]), torch.cat([dst, nodes])


def _segment_softmax(scores: torch.Tensor, index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    maximum = scores.new_full((num_nodes,), float("-inf"))
    maximum.scatter_reduce_(0, index, scores, reduce="amax", include_self=True)
    exp_scores = torch.exp(scores - maximum[index])
    denominator = scores.new_zeros(num_nodes)
    denominator.index_add_(0, index, exp_scores)
    return exp_scores / denominator[index].clamp_min(1e-12)
