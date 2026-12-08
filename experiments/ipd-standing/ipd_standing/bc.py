"""Behaviour-cloned GRU controls (PROTOCOL_v2 C7)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .env import EPS_TRAIN, Game, geometric_length
from .g1 import NAMED_OOD
from .policies import Policy
from .pools import heldout_pool, train_pool

HIDDEN = 64


def seq_inputs(history):
    """Inputs for a realized history of n rounds: n+1 vectors
    [first-flag, onehot(round 0), ..., onehot(round n-1)]. Output k is P(C)
    for round k; hidden k is the state after observing history[:k]."""
    x = np.zeros((len(history) + 1, 5), np.float32)
    x[0, 4] = 1.0
    for t, (my, opp) in enumerate(history):
        x[t + 1, (0 if my else 2) + (0 if opp else 1)] = 1.0
    return x


class BCNet(nn.Module):
    def __init__(self, hidden=HIDDEN):
        super().__init__()
        self.gru = nn.GRU(5, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def hidden_seq(self, x):  # x (B,T,5) -> (B,T,H)
        out, _ = self.gru(x)
        return out

    def forward(self, x):
        return self.head(self.hidden_seq(x)).squeeze(-1)

    def p_from_hidden(self, h):
        return torch.sigmoid(self.head(h)).squeeze(-1)

    def step(self, h, x):  # h (B,H), x (B,5) -> (B,H)
        out, _ = self.gru(x[:, None, :], h[None])
        return out[:, 0]


class GRUPolicy(Policy):
    """Harness wrapper: act(history) -> P(C) with incremental GRU state."""

    def __init__(self, net, name="GRU"):
        self.net, self.name = net, name
        super().__init__()

    def _init(self):
        with torch.no_grad():
            x = torch.zeros(1, 5)
            x[0, 4] = 1.0
            self.h = self.net.step(torch.zeros(1, self.net.gru.hidden_size), x)

    def _update(self, my, opp, t):
        x = torch.zeros(1, 5)
        x[0, (0 if my else 2) + (0 if opp else 1)] = 1.0
        with torch.no_grad():
            self.h = self.net.step(self.h, x)

    def _p(self):
        with torch.no_grad():
            return float(self.net.p_from_hidden(self.h)[0])


def teacher_data(teacher_cls, seed, n_eps=3000, eps=EPS_TRAIN):
    pool = train_pool()
    rng = np.random.default_rng([seed, 31])
    data = []
    for _ in range(n_eps):
        g = Game(teacher_cls(), pool[rng.integers(len(pool))][1](), rng, eps)
        for _ in range(geometric_length(rng)):
            g.step()
        data.append((seq_inputs(g.ha)[:-1], np.array(g.pc_a, np.float32)))
    return data


def _batches(data, bs, rng):
    order = np.argsort([len(y) for _, y in data])
    chunks = [order[i:i + bs] for i in range(0, len(order), bs)]
    rng.shuffle(chunks)
    for idx in chunks:
        T = max(len(data[i][1]) for i in idx)
        X = np.zeros((len(idx), T, 5), np.float32)
        Y = np.zeros((len(idx), T), np.float32)
        M = np.zeros((len(idx), T), np.float32)
        for j, i in enumerate(idx):
            x, y = data[i]
            X[j, :len(y)], Y[j, :len(y)], M[j, :len(y)] = x, y, 1.0
        yield torch.from_numpy(X), torch.from_numpy(Y), torch.from_numpy(M)


def train_bc(teacher_cls, seed, epochs=30, lr=1e-3, bs=64, log=print):
    torch.manual_seed(seed)
    data = teacher_data(teacher_cls, seed)
    net = BCNet()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    rng = np.random.default_rng([seed, 33])
    for ep in range(epochs):
        tot = n = 0.0
        for X, Y, M in _batches(data, bs, rng):
            loss = (F.binary_cross_entropy_with_logits(net(X), Y, reduction="none") * M).sum() / M.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss) * float(M.sum())
            n += float(M.sum())
        if ep % 10 == 9 or ep == epochs - 1:
            log(f"  [{teacher_cls.name} s{seed}] epoch {ep + 1} soft-CE {tot / n:.4f}")
    return net


def fidelity(net, teacher_cls, seed, eps=EPS_TRAIN, n_eps=40):
    """Teacher plays held-out pool; BC fed the same realized histories."""
    res = {"named": [], "m1": []}
    for oi, (name, fac) in enumerate(heldout_pool()):
        rng = np.random.default_rng([seed, 32, oi])
        for _ in range(n_eps):
            g = Game(teacher_cls(), fac(), rng, eps)
            for _ in range(geometric_length(rng)):
                g.step()
            x = torch.from_numpy(seq_inputs(g.ha)[:-1])[None]
            with torch.no_grad():
                pb = torch.sigmoid(net(x))[0].numpy().astype(np.float64)
            pt = np.array(g.pc_a, np.float64)
            res["named" if name in NAMED_OOD else "m1"].append((pt, pb))
    out = {}
    for sub in ("named", "m1", "pooled"):
        items = res["named"] + res["m1"] if sub == "pooled" else res[sub]
        pt = np.concatenate([a for a, _ in items])
        pb = np.clip(np.concatenate([b for _, b in items]), 1e-6, 1 - 1e-6)
        agree = float(np.mean((pb > 0.5) == (pt > 0.5)))
        ptc = np.clip(pt, 1e-6, 1 - 1e-6)
        kl = float(np.mean(ptc * np.log(ptc / pb) + (1 - ptc) * np.log((1 - ptc) / (1 - pb))))
        out[sub] = dict(agreement=agree, kl=kl, n=len(pt))
    return out
