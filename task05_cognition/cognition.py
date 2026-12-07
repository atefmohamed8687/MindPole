"""Post-hoc measures only. Confidence is a margin proxy, never a calibrated probability."""

import numpy as np
import torch


def analyze_attention(net, state):
    s = torch.tensor(state, dtype=torch.float32, requires_grad=True)
    left, right = net(s).unbind()
    gap = right - left
    gradient = torch.autograd.grad(gap, s)[0].abs().numpy()
    # Scale by fixed, interpretable perturbations in each feature's own units.
    effect = gradient * np.array([0.1, 0.1, 0.01, 0.1])
    return effect / max(effect.sum(), 1e-12), float(gap.detach())


def estimate_uncertainty(gap):
    return float(np.exp(-abs(gap)))
