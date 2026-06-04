from __future__ import annotations

import torch


IMPUTATION_METHOD_CHOICES = ("zero",)


def impute_missing_features(x: torch.Tensor, method: str) -> torch.Tensor:
    """Fill NaN feature entries using the selected imputation method."""
    method = method.lower()
    if method not in IMPUTATION_METHOD_CHOICES:
        choices = ", ".join(IMPUTATION_METHOD_CHOICES)
        raise ValueError(f"method must be one of {{{choices}}}, got {method!r}")

    if method == "zero":
        return fill_missing_with_zero(x)

    raise AssertionError(f"Unhandled imputation method: {method}")


def fill_missing_with_zero(x: torch.Tensor) -> torch.Tensor:
    """Fill NaN feature entries with zero."""
    if not torch.is_floating_point(x):
        raise TypeError("x must be floating point")

    x_filled = x.clone()
    x_filled[torch.isnan(x_filled)] = 0.0
    return x_filled
