"""Circular replay. New records receive the largest observed priority."""

import numpy as np
import torch


class ReplayBuffer:
    def __init__(self, size, per, seed):
        self.x = np.zeros((size, 11), np.float32)
        self.priority = np.ones(size)
        self.error = np.full(size, np.nan)
        self.rng = np.random.default_rng(seed)
        self.per = per
        self.pos = self.n = 0
        self.maximum = 1.0

    def __len__(self):
        return self.n

    def store(self, s, a, r, ns, terminal):
        i = self.pos
        self.x[i, :4], self.x[i, 4], self.x[i, 5], self.x[i, 6:10], self.x[i, 10] = (
            s,
            a,
            r,
            ns,
            terminal,
        )
        self.priority[i] = self.maximum if self.per else 1.0
        self.error[i] = np.nan
        self.pos = (i + 1) % len(self.x)
        self.n = min(self.n + 1, len(self.x))

    def sample(self, count, beta):
        if self.per:
            p = self.priority[: self.n] ** 0.6
            p /= p.sum()
            idx = self.rng.choice(self.n, count, p=p)
            w = (self.n * p[idx]) ** (-beta)
            w /= w.max()
        else:
            idx = self.rng.choice(self.n, count, replace=False)
            w = np.ones(count)
        x = torch.from_numpy(self.x[idx])
        return (
            idx,
            (x[:, :4], x[:, 4], x[:, 5], x[:, 6:10], x[:, 10]),
            torch.tensor(w, dtype=torch.float32),
        )

    def refresh(self, idx, td):
        self.error[idx] = td
        if self.per:
            self.priority[idx] = np.abs(td) + 1e-5
            self.maximum = max(self.maximum, float(self.priority[idx].max()))

    def snapshot(self):
        seen = np.flatnonzero(np.isfinite(self.error[: self.n]))
        ids = seen[np.argsort(-self.priority[seen], kind="stable")[:30]]
        return np.column_stack([ids, self.x[ids], self.error[ids], self.priority[ids]])
