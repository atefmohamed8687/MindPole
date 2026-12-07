"""Value learning on CPU. The target network is frozen between hard copies."""

import torch
from torch import nn
import numpy as np


class DQN(nn.Sequential):
    def __init__(self, widths=(128, 128)):
        layers = []
        last = 4
        for size in widths:
            layers.extend([nn.Linear(last, size), nn.ReLU()])
            last = size
        super().__init__(*layers, nn.Linear(last, 2))

    @torch.no_grad()
    def select_action(self, state, epsilon=0, rng=None):
        if epsilon and rng.random() < epsilon:
            return int(rng.integers(2))
        return int(self(torch.as_tensor(state, dtype=torch.float32)).argmax())


def bellman(target, ns, reward, terminal, gamma=0.99):
    with torch.no_grad():
        return reward + gamma * (1 - terminal) * target(ns).amax(1)


def update(net, target, opt, batch, weights):
    s, a, r, ns, end = batch
    q = net(s).gather(1, a.long()[:, None]).flatten()
    y = bellman(target, ns, r, end)
    td = y - q
    loss = (weights * nn.functional.smooth_l1_loss(q, y, reduction="none")).mean()
    opt.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()
    return loss.item(), td.detach().numpy()


def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    net = DQN(ck["widths"])
    net.load_state_dict(ck["weights"])
    return net.eval()
