from __future__ import annotations

import torch


MISSING_TYPE_CHOICES = ("feature", "node")


def apply_missing_features(
    x: torch.Tensor,
    missing_type: str,
    missing_ratio: float,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mask features across the full dataset and mark masked entries as NaN."""
    missing_type = missing_type.lower()
    if missing_type not in MISSING_TYPE_CHOICES:
        choices = ", ".join(MISSING_TYPE_CHOICES)
        raise ValueError(f"missing_type must be one of {{{choices}}}, got {missing_type!r}")
    if not 0.0 <= missing_ratio <= 1.0:
        raise ValueError(f"missing_ratio must be in [0, 1], got {missing_ratio}")
    if x.ndim != 2:
        raise ValueError(f"x must be 2D, got shape {tuple(x.shape)}")
    if not torch.is_floating_point(x):
        raise TypeError("x must be floating point")

    num_nodes, num_features = x.shape
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)

    if missing_type == "feature":
        missing_mask = torch.rand(
            num_nodes,
            num_features,
            generator=generator,
            device="cpu",
        ) < missing_ratio
        missing_mask = missing_mask.to(device=x.device)
    else:
        num_missing_nodes = int(round(num_nodes * missing_ratio))
        missing_mask = torch.zeros_like(x, dtype=torch.bool)
        if num_missing_nodes > 0:
            selected_nodes = torch.randperm(
                num_nodes,
                generator=generator,
                device="cpu",
            )[:num_missing_nodes].to(device=x.device)
            missing_mask[selected_nodes, :] = True

    x_masked = x.clone()
    x_masked[missing_mask] = float("nan")
    return x_masked, missing_mask


def summarize_missing(missing_mask: torch.Tensor) -> dict[str, int | float]:
    """Return compact whole-dataset missingness statistics."""
    if missing_mask.ndim != 2:
        raise ValueError(f"missing_mask must be 2D, got shape {tuple(missing_mask.shape)}")
    if missing_mask.dtype != torch.bool:
        raise TypeError(f"missing_mask must be torch.bool, got {missing_mask.dtype}")

    num_nodes, num_features = missing_mask.shape
    num_entries = missing_mask.numel()
    num_missing_entries = int(missing_mask.sum().item())
    num_fully_masked_nodes = int(missing_mask.all(dim=1).sum().item())
    return {
        "num_nodes": num_nodes,
        "num_features": num_features,
        "num_entries": num_entries,
        "num_missing_entries": num_missing_entries,
        "num_fully_masked_nodes": num_fully_masked_nodes,
        "actual_missing_ratio": num_missing_entries / num_entries if num_entries > 0 else 0.0,
    }
