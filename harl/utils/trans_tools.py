"""Tensor conversion utilities."""
import numpy as np
import torch


def _t2n(value: torch.Tensor) -> np.ndarray:
    """Convert torch.Tensor to numpy.ndarray."""
    return value.detach().cpu().numpy()
