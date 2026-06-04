from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from dgl.data.utils import load_graphs


@dataclass(frozen=True)
class SplitMasks:
    train_mask: torch.Tensor
    val_mask: torch.Tensor
    test_mask: torch.Tensor


@dataclass
class GraphData:
    x: torch.Tensor
    edge_index: torch.Tensor
    y: torch.Tensor
    num_nodes: int
    train_masks: torch.Tensor | None = None
    val_masks: torch.Tensor | None = None
    test_masks: torch.Tensor | None = None
    edge_count: torch.Tensor | None = None

    def to(self, device: str | torch.device) -> GraphData:
        for name, value in vars(self).items():
            if isinstance(value, torch.Tensor):
                setattr(self, name, value.to(device))
        return self


REQUIRED_NODE_FIELDS = (
    "feature",
    "label",
    "train_masks",
    "val_masks",
    "test_masks",
)

DATASET_CHOICES = ("tolokers", "reddit", "weibo", "questions", "yelp")


def get_dataset_path(name: str, data_root: str | Path = "data") -> Path:
    """Return the raw DGL graph file path for a supported dataset name."""
    name = name.lower()
    data_root = Path(data_root)

    if name not in DATASET_CHOICES:
        supported = ", ".join(DATASET_CHOICES)
        raise ValueError(f"Unsupported dataset: {name}. Supported: {supported}")
    path = data_root / name

    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    return path


def load_dgl_graph(path: str | Path):
    """Load one graph from a DGL binary graph file."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"DGL graph file not found: {path}")

    graphs, meta = load_graphs(str(path))
    if len(graphs) != 1:
        raise ValueError(f"Expected 1 graph in {path}, got {len(graphs)}.")

    return graphs[0]


def dgl_to_graph_data(g) -> GraphData:
    """Convert a DGLGraph to the lightweight graph data container."""
    for key in REQUIRED_NODE_FIELDS:
        if key not in g.ndata:
            raise KeyError(f"Missing required node field: g.ndata['{key}']")

    src, dst = g.edges()
    edge_index = torch.stack([src.long(), dst.long()], dim=0)

    data = GraphData(
        x=g.ndata["feature"].float(),
        edge_index=edge_index,
        y=g.ndata["label"].long().view(-1),
        num_nodes=g.num_nodes(),
        train_masks=g.ndata["train_masks"].bool(),
        val_masks=g.ndata["val_masks"].bool(),
        test_masks=g.ndata["test_masks"].bool(),
    )

    if "count" in g.edata:
        data.edge_count = g.edata["count"].float().view(-1)

    validate_graph_data(data)
    return data


def load_dgl_as_graph_data(path: str | Path, device: str | torch.device = "cpu") -> GraphData:
    """Load a DGL graph file and return graph data on the target device."""
    data = dgl_to_graph_data(load_dgl_graph(path))
    return data.to(device)


def _require_split_mask_fields(data: GraphData) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    train_masks = data.train_masks
    val_masks = data.val_masks
    test_masks = data.test_masks
    if train_masks is None:
        raise ValueError("data.train_masks is not set")
    if val_masks is None:
        raise ValueError("data.val_masks is not set")
    if test_masks is None:
        raise ValueError("data.test_masks is not set")
    return train_masks, val_masks, test_masks


def get_split_masks(data: GraphData, split_id: int = 0) -> SplitMasks:
    """Return train/val/test masks for one split from [num_nodes, num_splits] masks."""
    train_masks, val_masks, test_masks = _require_split_mask_fields(data)

    mask_shapes = {tuple(mask.shape) for mask in (train_masks, val_masks, test_masks)}
    if len(mask_shapes) != 1:
        raise ValueError(f"train/val/test masks have inconsistent shapes: {sorted(mask_shapes)}")

    if train_masks.ndim != 2:
        raise ValueError(f"Expected masks to be 2D, got shape {tuple(train_masks.shape)}")

    num_splits = train_masks.size(1)
    if split_id < 0 or split_id >= num_splits:
        raise ValueError(f"split_id must be in [0, {num_splits - 1}], got {split_id}")

    split = SplitMasks(
        train_mask=train_masks[:, split_id].bool(),
        val_mask=val_masks[:, split_id].bool(),
        test_mask=test_masks[:, split_id].bool(),
    )

    if (split.train_mask & split.val_mask).any():
        raise ValueError(f"Split {split_id}: train and val masks overlap.")
    if (split.train_mask & split.test_mask).any():
        raise ValueError(f"Split {split_id}: train and test masks overlap.")
    if (split.val_mask & split.test_mask).any():
        raise ValueError(f"Split {split_id}: val and test masks overlap.")

    covered = split.train_mask | split.val_mask | split.test_mask
    if int(covered.sum()) != data.num_nodes:
        raise ValueError(
            f"Split {split_id}: masks cover {int(covered.sum())} nodes, "
            f"but data has {data.num_nodes} nodes."
        )

    return split


def load_dataset(
    name: str,
    data_root: str | Path = "data",
    split_id: int = 0,
    device: str | torch.device = "cpu",
) -> tuple[GraphData, SplitMasks]:
    """Load a supported dataset plus one split's masks."""
    path = get_dataset_path(name=name, data_root=data_root)
    data = dgl_to_graph_data(load_dgl_graph(path))
    split = get_split_masks(data, split_id=split_id)

    data = data.to(device)
    split = SplitMasks(
        train_mask=split.train_mask.to(device),
        val_mask=split.val_mask.to(device),
        test_mask=split.test_mask.to(device),
    )

    return data, split


def validate_graph_data(data: GraphData) -> None:
    """Raise an exception if converted graph data violates expected invariants."""
    if data.x.ndim != 2:
        raise ValueError(f"data.x should be 2D, got {data.x.ndim}D")
    if data.x.size(0) != data.num_nodes:
        raise ValueError(f"data.x rows should equal num_nodes, got {data.x.size(0)}")
    if data.edge_index.ndim != 2 or data.edge_index.size(0) != 2:
        raise ValueError(f"data.edge_index should have shape [2, E], got {tuple(data.edge_index.shape)}")
    if data.edge_index.dtype != torch.long:
        raise TypeError(f"data.edge_index should be torch.long, got {data.edge_index.dtype}")
    if data.y.ndim != 1 or data.y.size(0) != data.num_nodes:
        raise ValueError(f"data.y should have shape [num_nodes], got {tuple(data.y.shape)}")

    labels = set(torch.unique(data.y.cpu()).tolist())
    if labels != {0, 1}:
        raise ValueError(f"Expected binary labels {{0, 1}}, got {sorted(labels)}")

    if torch.isnan(data.x).any() or torch.isinf(data.x).any():
        raise ValueError("data.x contains NaN or Inf")

    num_nodes = data.num_nodes
    masks = _require_split_mask_fields(data)
    for key, mask in zip(("train_masks", "val_masks", "test_masks"), masks):
        if mask.ndim != 2:
            raise ValueError(f"data.{key} should be 2D, got {mask.ndim}D")
        if mask.size(0) != num_nodes:
            raise ValueError(f"data.{key} first dimension should equal num_nodes")
        if mask.dtype != torch.bool:
            raise TypeError(f"data.{key} should be torch.bool, got {mask.dtype}")

    if data.edge_count is not None and data.edge_count.size(0) != data.edge_index.size(1):
        raise ValueError("data.edge_count length should equal number of edges")
