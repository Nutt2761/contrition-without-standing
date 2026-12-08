"""PROTOCOL_v8A21: open-loop contexts (test 1), per-suffix transition width
(test 2), recent-history-projected s (descriptive), LATCH2/COUNTER/COUNTER-SOFT."""
from __future__ import annotations

import numpy as np
import torch

from . import v8a, v8a1, v8a2
from .bc import GRUPolicy, seq_inputs
from .env import Game
from .policies import Policy

RS = [round(0.1 * i, 1) for i in range(11)]
ALPHAS = v8a2.ALPHAS
THR = dict(zone=(0.25, 0.75), f_switch=0.10, f_graded=0.40, rho=0.9, w_switch=0.2, w_graded=0.6, min_range=0.2, min_suffixes=5)


class OpenLoop(Policy):
    def __init__(self, seq):
        self.seq = seq
        self.name = "openloop"
        super().__init__()

    def _p(self):
        return 1.0 if self.seq[min(self._n, len(self.seq) - 1)] else 0.0


def opp_sequence(ri, j):
    r = RS[ri]
    k = int(round(r * 18))
    rng = np.random.default_rng([601, ri, j])
    seq = np.ones(18, bool)
    seq[rng.choice(18, size=k, replace=False)] = False
    return seq


def context(net, seed, ri, j):
    g = Game(GRUPolicy(net), OpenLoop(opp_sequence(ri, j)), np.random.default_rng([seed, 602, ri, j]), 0.0)
    for _ in range(18):
        g.step()
    for _ in range(2):
        g.step(force_a=True, force_o=True)
    with torch.no_grad():
        h = net.hidden_seq(torch.from_numpy(seq_inputs(g.ha))[None])[0, -1].numpy()
    return h, list(g.ha)


# ---------------------------------------------------------------- controls
class Latch2(v8a2.Constructed):
    """last-2 one-hot (8) + m + u (opp-D run /3) + v (CC run /3)."""
    dim = 11

    def update(self, h, x):
        first = x[:, 4] > 0.5
        slots = torch.cat([x[:, :4], h[:, :4]], 1)
        oppd = (x[:, 1] + x[:, 3]).clamp(0, 1) > 0.5
        cc = x[:, 0] > 0.5
        u = torch.where(oppd, (h[:, 9] + 1 / 3).clamp(max=1.0), torch.zeros_like(h[:, 9]))
        v = torch.where(cc, (h[:, 10] + 1 / 3).clamp(max=1.0), torch.zeros_like(h[:, 10]))
        m = torch.where(u >= 1 - 1e-6, torch.ones_like(u), torch.where(v >= 1 - 1e-6, torch.zeros_like(u), h[:, 8]))
        new = torch.cat([slots, m[:, None], u[:, None], v[:, None]], 1)
        return torch.where(first[:, None], h, new)

    def p_from_hidden(self, h):
        h = torch.as_tensor(h, dtype=torch.float32)
        shp = h.shape[:-1]
        h = h.reshape(-1, self.dim)
        filled, arg = v8a2._decode(h[:, :8], 2)
        d = (h[:, 8] > 0.5) | v8a2._rstar_d(filled, arg)
        return torch.where(d, 0.0, 1.0).reshape(shp)


class CounterSoft(v8a2.Counter):
    def p_from_hidden(self, h):
        h = torch.as_tensor(h, dtype=torch.float32)
        shp = h.shape[:-1]
        h = h.reshape(-1, self.dim)
        filled, arg = v8a2._decode(h[:, :8], 2)
        rs = torch.where(v8a2._rstar_d(filled, arg), 0.0, 1.0)
        return (rs * (1 - h[:, 8].clamp(0, 1))).reshape(shp)


# ---------------------------------------------------------------- tests
def collect(net, seed, n=100):
    H = {ri: [] for ri in range(len(RS))}
    hist = {ri: [] for ri in range(len(RS))}
    for ri in range(len(RS)):
        for j in range(n):
            h, ha = context(net, seed, ri, j)
            H[ri].append(h)
            hist[ri].append(ha)
    return {ri: np.array(v) for ri, v in H.items()}, hist


def frame_for(net, seed, H, is_agent):
    if is_agent:
        return v8a2.frame(net, seed)
    mT, mA = H[0][:50].mean(0), H[len(RS) - 1][:50].mean(0)
    d = mA - mT
    return d / np.linalg.norm(d), mT, mA


def h_b1(s_by_r):
    mid = np.concatenate([s_by_r[ri] for ri in range(len(RS)) if 0.2 - 1e-9 <= RS[ri] <= 0.8 + 1e-9])
    f_mid = float(((mid >= THR["zone"][0]) & (mid <= THR["zone"][1])).mean())
    rho = v8a2.spearman(np.array(RS), np.array([s_by_r[ri].mean() for ri in range(len(RS))]))
    lab = "SWITCH" if f_mid <= THR["f_switch"] else ("GRADED" if (f_mid >= THR["f_graded"] and rho >= THR["rho"]) else "INTERMEDIATE")
    return dict(f_mid=f_mid, rho=rho, label=lab)


def test2(net, d, mT, mA, sl):
    H = np.array([(1 - a) * mT + a * mA for a in ALPHAS])
    P = v8a.run_split(net, H, H, sl, 0, lambda a, b: a)  # (alpha, suffix)
    ws = []
    for j in range(P.shape[1]):
        if abs(P[-1, j] - P[0, j]) >= THR["min_range"]:
            ws.append(v8a2.fit_logistic(ALPHAS, P[:, j])["w"])
    if len(ws) < THR["min_suffixes"]:
        return dict(n=len(ws), label="NONE", median_w=None)
    ws = np.array(ws)
    med = float(np.median(ws))
    lab = "SWITCH" if med <= THR["w_switch"] else ("GRADED" if med >= THR["w_graded"] else "INTERMEDIATE")
    return dict(n=len(ws), median_w=med, iqr=[float(np.percentile(ws, 25)), float(np.percentile(ws, 75))], label=lab,
                meanP_by_alpha=P.mean(1).tolist())


def projected_s(H, hist, d, mT, mA):
    """B3 descriptive: project out span of recent-history (rounds 17-18) regression coefficients (r = 0.5)."""
    ri5 = RS.index(0.5)
    X = H[ri5]
    J = np.array([4 * (2 * (not h[16][0]) + (not h[16][1])) + (2 * (not h[17][0]) + (not h[17][1])) for h in hist[ri5]])
    Z = np.zeros((len(J), 16))
    Z[np.arange(len(J)), J] = 1.0
    Zc = Z - Z.mean(0)
    Xc = X - X.mean(0)
    coef, *_ = np.linalg.lstsq(Zc, Xc, rcond=None)  # (16, H)
    U, S, _ = np.linalg.svd(coef.T, full_matrices=False)
    B = U[:, S > 1e-8 * max(S.max(), 1e-12)] if S.size else np.zeros((len(d), 0))
    Pp = np.eye(len(d)) - B @ B.T
    dp = Pp @ d
    nd = np.linalg.norm(dp)
    if nd < 1e-9:
        return dict(rank_B=int(B.shape[1]), degenerate=True)
    dp /= nd
    den = (Pp @ (mA - mT)) @ dp
    s = {ri: ((H[ri] - mT) @ Pp.T @ dp) / den for ri in H}
    out = h_b1(s)
    out.update(rank_B=int(B.shape[1]), degenerate=False)
    return out


def analyse(net, seed, nat4, is_agent):
    H, hist = collect(net, seed)
    d, mT, mA = frame_for(net, seed, H, is_agent)
    s = {ri: v8a2.s_of(H[ri], d, mT, mA) for ri in H}
    sl = [x for x in v8a.SUFFIXES[4] if v8a.key(x) in nat4]
    t1 = h_b1(s)
    meanP = {RS[ri]: float(v8a.run_split(net, H[ri], H[ri], sl, 0, lambda a, b: a).mean()) for ri in H}
    Pr = np.array([meanP[r] for r in RS])
    cross = None
    for i in range(len(RS) - 1):
        if (Pr[i] - 0.5) * (Pr[i + 1] - 0.5) <= 0 and Pr[i] != Pr[i + 1]:
            cross = RS[i] + (0.5 - Pr[i]) * (RS[i + 1] - RS[i]) / (Pr[i + 1] - Pr[i])
            break
    t1.update(mean_s_by_r={RS[ri]: float(s[ri].mean()) for ri in s}, meanP_by_r=meanP, r_cross_P05=cross,
              hist_by_r={RS[ri]: np.histogram(np.clip(s[ri], -0.25, 1.25), bins=10, range=(-0.25, 1.25))[0].tolist() for ri in s})
    return dict(n_suffixes=len(sl), test1=t1, test2=test2(net, d, mT, mA, sl), projected=projected_s(H, hist, d, mT, mA),
                relaxation=v8a2.relaxation(net, d, mT, mA))
