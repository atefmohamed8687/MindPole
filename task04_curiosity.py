"""Forward dynamics model. Predict the change in state given state and action."""

import torch
from torch import nn


class Curiosity(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(nn.Linear(5, 64), nn.ReLU(), nn.Linear(64, 4))
        self.opt = torch.optim.Adam(self.parameters(), lr=0.001)

    def forward(self, s, a):
        return s + self.model(torch.cat([s, 2 * a[:, None] - 1], dim=1))

    @torch.no_grad()
    def compute_intrinsic_reward(self, s, a, ns):
        prediction = self(torch.tensor(s)[None], torch.tensor([float(a)]))
        error = (prediction[0] - torch.tensor(ns)).square().mean().item()
        return error, min(1.0, 100 * error)

    def learn(self, batch):
        s, a, _, ns, _ = batch
        loss = (self(s, a) - ns).square().mean()
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
