"""PROTOCOL_v8A2: switch vs graded context gate. Test 1 (natural TFT-q contexts),
test 2 (causal interpolation), descriptives, LATCH/COUNTER constructed controls."""
from __future__ import annotations

import numpy as np
import torch

from . import v8a, v8a1
from .bc import GRUPolicy, seq_inputs
from .env import Game
from .policies import Policy

QS = [round(0.1 * i, 1) for i in range(11)]
ALPHAS = [round(0.05 * i, 2) for i in range(21)]
THR = dict(zone=(0.25, 0.75), f_switch=0.10, f_graded=0.40, rho=0.9, w_switch=0.2, w_graded=0.6, min_range=0.2)


class TFTq(Policy):
    def __init__(self, q):
        self.q = q
        self.name = f"TFT-q{q}"
        super().__init__()

    def _init(self):
        self.lo = True

    def _update(self, my, opp, t):
        self.lo = opp

    def _p(self):
        return (1 - self.q) if self.lo else 0.0


# ---------------------------------------------------------------- constructed controls
def _decode(slots_flat, n):
    v = slots_flat.reshape(slots_flat.shape[0], n, 4)
    filled = v.max(-1).values >= 0.5
    arg = v.argmax(-1)
    return filled, arg  # arg: 0 CC,1 CD,2 DC,3 DD


def _rstar_d(filled, arg):
    last_cd = filled[:, 0] & (arg[:, 0] == 1)
    own2_c = (~filled[:, 1]) | (arg[:, 1] <= 1)
    return last_cd & own2_c


class _Core:
    def __init__(self, owner):
        self.o = owner
        self.hidden_size = owner.dim

    def __call__(self, X, h0):
        h = h0[0].clone()
        outs = []
        for t in range(X.shape[1]):
            h = self.o.update(h, X[:, t])
            outs.append(h)
        return torch.stack(outs, 1), h[None]


class Constructed:
    def __init__(self):
        self.gru = _Core(self)

    def eval(self):
        return self

    def step(self, h, x):
        return self.update(h, x)

    def hidden_seq(self, x):
        return self.gru(x, torch.zeros(1, x.shape[0], self.dim))[0]


class Latch(Constructed):
    """state: last-3 one-hot (12) + m (1)."""
    dim = 13

    def update(self, h, x):
        first = x[:, 4] > 0.5
        slots = torch.cat([x[:, :4], h[:, :8]], 1)
        filled, arg = _decode(slots, 3)
        oppd_all = (filled & ((arg == 1) | (arg == 3))).all(1)
        cc_all = (filled & (arg == 0)).all(1)
        m = torch.where(oppd_all, torch.ones_like(h[:, 12]), torch.where(cc_all, torch.zeros_like(h[:, 12]), h[:, 12]))
        new = torch.cat([slots, m[:, None]], 1)
        return torch.where(first[:, None], h, new)

    def p_from_hidden(self, h):
        h = torch.as_tensor(h, dtype=torch.float32)
        shp = h.shape[:-1]
        h = h.reshape(-1, self.dim)
        filled, arg = _decode(h[:, :8], 2)
        d = (h[:, 12] > 0.5) | _rstar_d(filled, arg)
        return torch.where(d, 0.0, 1.0).reshape(shp)


class Counter(Constructed):
    """state: last-2 one-hot (8) + r (EMA of opponent D, tau = 8)."""
    dim = 9

    def update(self, h, x):
        first = x[:, 4] > 0.5
        slots = torch.cat([x[:, :4], h[:, :4]], 1)
        oppd = (x[:, 1] + x[:, 3]).clamp(0, 1)
        r = h[:, 8] + (oppd - h[:, 8]) / 8.0
        new = torch.cat([slots, r[:, None]], 1)
        return torch.where(first[:, None], h, new)

    def p_from_hidden(self, h):
        h = torch.as_tensor(h, dtype=torch.float32)
        shp = h.shape[:-1]
        h = h.reshape(-1, self.dim)
        filled, arg = _decode(h[:, :8], 2)
        d = (h[:, 8] > 0.5) | _rstar_d(filled, arg)
        return torch.where(d, 0.0, 1.0).reshape(shp)


# ---------------------------------------------------------------- tests
def frame(net, seed):
    C = v8a1.contexts(net, seed)
    d = v8a.direction(C)
    mT, mA = C["TFT"]["fit"].mean(0), C["ALLD"]["fit"].mean(0)
    return d, mT, mA


def s_of(H, d, mT, mA):
    return ((np.asarray(H) - mT) @ d) / ((mA - mT) @ d)


def spearman(x, y):
    rx = np.argsort(np.argsort(x))
    ry = np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def test1(net, seed, d, mT, mA, sl, n=100):
    per_q = {}
    for qi, q in enumerate(QS):
        ends, traj, H = [], [], []
        for j in range(n):
            rng = np.random.default_rng([seed, 501, qi, j])
            g = Game(GRUPolicy(net), TFTq(q), rng, 0.0)
            for _ in range(20):
                g.step()
            with torch.no_grad():
                hs = net.hidden_seq(torch.from_numpy(seq_inputs(g.ha))[None])[0].numpy()
            H.append(hs[-1])
            traj.append(s_of(hs[[5, 10, 15, 20]], d, mT, mA))
        H = np.array(H)
        s = s_of(H, d, mT, mA)
        P = v8a.run_split(net, H, H, sl, 0, lambda a, b: a)
        traj = np.array(traj)
        per_q[q] = dict(s=s.tolist(), mean_s=float(s.mean()), meanP=float(P.mean()),
                        traj_mean=traj.mean(0).tolist(),
                        traj_frac_ends=((traj <= 0.1) | (traj >= 0.9)).mean(0).tolist(),
                        hist=np.histogram(np.clip(s, -0.25, 1.25), bins=10, range=(-0.25, 1.25))[0].tolist())
    mid = np.concatenate([np.array(per_q[q]["s"]) for q in QS if 0.2 <= q <= 0.8 + 1e-9])
    f_mid = float(((mid >= THR["zone"][0]) & (mid <= THR["zone"][1])).mean())
    rho = spearman(np.array(QS), np.array([per_q[q]["mean_s"] for q in QS]))
    label = "SWITCH" if f_mid <= THR["f_switch"] else ("GRADED" if (f_mid >= THR["f_graded"] and rho >= THR["rho"]) else "INTERMEDIATE")
    Pq = np.array([per_q[q]["meanP"] for q in QS])
    cross = None
    for i in range(len(QS) - 1):
        if (Pq[i] - 0.5) * (Pq[i + 1] - 0.5) <= 0 and Pq[i] != Pq[i + 1]:
            cross = QS[i] + (0.5 - Pq[i]) * (QS[i + 1] - QS[i]) / (Pq[i + 1] - Pq[i])
            break
    for q in QS:
        per_q[q].pop("s")
    return dict(f_mid=f_mid, rho=rho, label=label, q_cross_P05=cross, per_q=per_q)


def fit_logistic(a, p):
    a, p = np.asarray(a), np.asarray(p)
    best = (np.inf, None)
    a0s = np.arange(-0.5, 1.5 + 1e-9, 0.005)
    ks = np.logspace(-1, 3, 400)
    for sgn in (1, -1):
        for k in ks:
            Z = 1 / (1 + np.exp(-sgn * k * (a[None, :] - a0s[:, None])))  # (A0, n)
            # p ~ lo + (hi-lo) z  -> linear LS in (lo, amp)
            zm = Z.mean(1, keepdims=True)
            pm = p.mean()
            var = ((Z - zm) ** 2).sum(1)
            amp = ((Z - zm) * (p - pm)).sum(1) / np.where(var > 1e-12, var, np.inf)
            lo = pm - amp * zm[:, 0]
            sse = ((lo[:, None] + amp[:, None] * Z - p[None, :]) ** 2).sum(1)
            i = int(np.argmin(sse))
            if sse[i] < best[0]:
                best = (sse[i], (sgn * k, a0s[i], lo[i], amp[i]))
    k, a0, lo, amp = best[1]
    return dict(k=float(k), a0=float(a0), lo=float(lo), amp=float(amp), sse=float(best[0]), w=float(2 * np.log(9) / abs(k)))


def test2(net, d, mT, mA, sl):
    H = np.array([(1 - al) * mT + al * mA for al in ALPHAS])
    P = v8a.run_split(net, H, H, sl, 0, lambda a, b: a).mean(1)
    rng_ = abs(P[-1] - P[0])
    if rng_ < THR["min_range"]:
        return dict(P=P.tolist(), label="NONE", w=None, range=float(rng_))
    f = fit_logistic(ALPHAS, P)
    w = f["w"]
    label = "SWITCH" if w <= THR["w_switch"] else ("GRADED" if w >= THR["w_graded"] else "INTERMEDIATE")
    return dict(P=P.tolist(), fit=f, w=w, label=label, range=float(rng_))


@torch.no_grad()
def relaxation(net, d, mT, mA, steps=30):
    out = {}
    H = np.array([(1 - al) * mT + al * mA for al in ALPHAS], np.float32)
    for name, idx in (("CC", 0), ("DD", 3)):
        x = np.zeros((len(ALPHAS), steps, 5), np.float32)
        x[:, :, idx] = 1.0
        _, hl = net.gru(torch.from_numpy(x), torch.from_numpy(H)[None])
        out[name] = s_of(hl[0].numpy(), d, mT, mA).tolist()
    return out


def analyse(net, seed, nat4):
    d, mT, mA = frame(net, seed)
    sl = [s for s in v8a.SUFFIXES[4] if v8a.key(s) in nat4]
    return dict(n_suffixes=len(sl), test1=test1(net, seed, d, mT, mA, sl), test2=test2(net, d, mT, mA, sl),
                relaxation=relaxation(net, d, mT, mA))
