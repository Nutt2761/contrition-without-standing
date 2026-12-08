"""PROTOCOL_v8A: causal test of context gating (TFT vs ALLD context) via
projection swaps on a context direction d at context end. Thresholds locked."""
from __future__ import annotations

import itertools

import numpy as np
import torch

from . import v5
from .bc import GRUPolicy, seq_inputs
from .env import Game
from .policies import ALLD, TFT, Policy

THR = dict(ns=0.7, rand=0.2, orth=0.3, inv=0.1, gap=0.2, min_pairs=20, nat=10.0, n_rand=100, min_seeds=4)
OUTC = [(True, True), (True, False), (False, True), (False, False)]


def key(s):
    return " ".join(("C" if a else "D") + ("C" if b else "D") for a, b in s)


SUFFIXES = {L: list(itertools.product(OUTC, repeat=L)) for L in (1, 2, 3, 4)}


# ---------------------------------------------------------------- BC teachers
def _rstar_p(h):
    if not h:
        return 1.0
    last = h[-1]
    own2 = h[-2][0] if len(h) >= 2 else True
    return 0.0 if (last[0] and not last[1] and own2) else 1.0


class RStarP(Policy):
    name = "RSTAR"

    def _init(self):
        self.h = []

    def _update(self, my, opp, t):
        self.h.append((my, opp))

    def _p(self):
        return _rstar_p(self.h)


class GatedP(RStarP):
    name = "GATED"

    def _p(self):
        n = len(self.h)
        if n >= 6 and sum(o for _, o in self.h) / n < 0.3:
            return 0.0
        return _rstar_p(self.h)


class ShortGateP(RStarP):
    name = "SHORTGATE"

    def _p(self):
        if len(self.h) >= 4 and not any(o for _, o in self.h[-4:]):
            return 0.0
        return _rstar_p(self.h)


# ---------------------------------------------------------------- contexts
def contexts(net, seed, n=100):
    """Returns {'TFT': {'fit': H, 'test': H, 'excluded': k}, 'ALLD': {...}}."""
    out = {}
    for ci, (name, cls) in enumerate((("TFT", TFT), ("ALLD", ALLD))):
        fit, test, excl = [], [], 0
        for j in range(n):
            rng = np.random.default_rng([seed, 401, ci, j])
            g = Game(GRUPolicy(net), cls(), rng, 0.0)
            if name == "TFT":
                if v5.natural_warmup(g) is None:
                    excl += 1
                    continue
            else:
                for _ in range(10):
                    g.step()
            with torch.no_grad():
                h = net.hidden_seq(torch.from_numpy(seq_inputs(g.ha))[None])[0, -1].numpy()
            (fit if j < 50 else test).append(h)
        out[name] = dict(fit=np.array(fit), test=np.array(test), excluded=excl)
    return out


def onehot(s):
    x = np.zeros((len(s), 5), np.float32)
    for t, (m, o) in enumerate(s):
        x[t, (0 if m else 2) + (0 if o else 1)] = 1.0
    return x


@torch.no_grad()
def run_suffixes(net, H, suffixes, swap=None):
    """P(C) after each suffix from each start state.
    H: (N, Hd) start states; suffixes: list of equal-length tuples.
    swap: optional (step, fn) -> apply fn(h_states, donor_states) at suffix step
    `step` (state after that many suffix observations) — handled by caller.
    Returns (N, S)."""
    N, S = len(H), len(suffixes)
    X = torch.from_numpy(np.stack([onehot(s) for s in suffixes]))  # (S, L, 5)
    Xb = X.unsqueeze(0).expand(N, -1, -1, -1).reshape(N * S, X.shape[1], 5)
    h0 = torch.from_numpy(np.repeat(np.asarray(H, np.float32), S, axis=0))[None]
    out, _ = net.gru(Xb, h0)
    return net.p_from_hidden(out[:, -1]).numpy().reshape(N, S)


@torch.no_grad()
def run_split(net, Hrec, Hdon, suffixes, step, mix):
    """Intervene after `step` suffix observations: h = mix(h_rec_step, h_don_step)."""
    N, S = len(Hrec), len(suffixes)
    X = torch.from_numpy(np.stack([onehot(s) for s in suffixes]))
    Xb = X.unsqueeze(0).expand(N, -1, -1, -1).reshape(N * S, X.shape[1], 5)
    hr = torch.from_numpy(np.repeat(np.asarray(Hrec, np.float32), S, axis=0))[None]
    hd = torch.from_numpy(np.repeat(np.asarray(Hdon, np.float32), S, axis=0))[None]
    if step > 0:
        _, hr = net.gru(Xb[:, :step], hr)
        _, hd = net.gru(Xb[:, :step], hd)
    hm = torch.from_numpy(mix(hr[0].numpy(), hd[0].numpy()).astype(np.float32))[None]
    out, _ = net.gru(Xb[:, step:], hm)
    return net.p_from_hidden(out[:, -1]).numpy().reshape(N, S)


def proj_swap(d):
    return lambda hr, hd: hr + ((hd - hr) @ d)[:, None] * d[None]


def orth_swap(d):
    return lambda hr, hd: hr + (hd - hr) - ((hd - hr) @ d)[:, None] * d[None]


def sub_swap(U):
    return lambda hr, hd: hr + (hd - hr) @ U @ U.T


def pairs_idx(n_don, n_rec):
    return [(i % n_don, i % n_rec) for i in range(50)] + [(i % n_don, (i + 1) % n_rec) for i in range(50)]


def ns_stats(Pint, Prec, Pfull, keys):
    """Gap filter, >=20 pairs per suffix; pair- and suffix-averaged NS."""
    den = Pfull - Prec
    gap = np.abs(den) >= THR["gap"]
    inc = gap.sum(0) >= THR["min_pairs"]
    if not inc.any():
        return dict(evaluable=False, n_suffixes=0, n_cells=0)
    ns = np.where(gap, (Pint - Prec) / np.where(gap, den, 1.0), np.nan)[:, inc]
    pair = float(np.nanmean(ns))
    suf = float(np.mean(np.nanmean(ns, axis=0)))
    return dict(evaluable=True, n_suffixes=int(inc.sum()), n_cells=int(np.sum(gap[:, inc])), pair=pair, suffix=suf,
                included=[k for k, i in zip(keys, inc) if i])


def hypothesis(net, C, d, donor, recip, nat_keys, rng_dir, step=0, U=None):
    """Returns stats for main swap, random, orth, invariance (L in {3,4} natural)."""
    Hd, Hr = C[donor]["test"], C[recip]["test"]
    if len(Hd) == 0 or len(Hr) == 0:
        return dict(evaluable=False, reason="no test states")
    pr = pairs_idx(len(Hd), len(Hr))
    D = np.array([Hd[i] for i, _ in pr])
    Rr = np.array([Hr[j] for _, j in pr])
    res = {}
    for L in (3, 4):
        sl = [s for s in SUFFIXES[L] if key(s) in nat_keys]
        if not sl:
            continue
        keys = [key(s) for s in sl]
        ident = lambda hr, hd: hr
        full = lambda hr, hd: hd
        Prec = run_split(net, Rr, D, sl, step, ident)
        Pfull = run_split(net, Rr, D, sl, step, full)
        Pint = run_split(net, Rr, D, sl, step, sub_swap(U) if U is not None else proj_swap(d))
        Porth = run_split(net, Rr, D, sl, step, orth_swap(d))
        res[L] = dict(keys=keys, Prec=Prec, Pfull=Pfull, Pint=Pint, Porth=Porth, sl=sl)
    if not res:
        return dict(evaluable=False, reason="no natural L3/4 suffixes")
    cat = lambda k: np.concatenate([res[L][k] for L in res], axis=1)
    keys = sum((res[L]["keys"] for L in res), [])
    Prec, Pfull, Pint, Porth = cat("Prec"), cat("Pfull"), cat("Pint"), cat("Porth")
    main = ns_stats(Pint, Prec, Pfull, keys)
    out = dict(main=main)
    if not main["evaluable"]:
        out.update(evaluable=False)
        return out
    out["orth"] = ns_stats(Porth, Prec, Pfull, keys)
    if U is not None:
        return out
    # random directions (same cells)
    rp, rs = [], []
    for _ in range(THR["n_rand"]):
        v = rng_dir.standard_normal(len(d))
        v /= np.linalg.norm(v)
        Pr = np.concatenate([run_split(net, Rr, D, res[L]["sl"], step, proj_swap(v)) for L in res], axis=1)
        s = ns_stats(Pr, Prec, Pfull, keys)
        rp.append(abs(s["pair"]))
        rs.append(abs(s["suffix"]))
    out["rand"] = dict(pair=float(np.mean(rp)), suffix=float(np.mean(rs)))
    # invariance: swap d between two recipient-context test states
    n = len(Hr)
    ip = [(i, (i + 1) % n) for i in range(50)] + [(i, (i + 2) % n) for i in range(50)]
    A = np.array([Hr[i % n] for i, _ in ip])
    Bd = np.array([Hr[j] for _, j in ip])
    dps = []
    for L in res:
        sl = res[L]["sl"]
        P0 = run_split(net, A, Bd, sl, 0, lambda hr, hd: hr)
        P1 = run_split(net, A, Bd, sl, 0, proj_swap(d))
        dps.append(np.abs(P1 - P0))
    dp = np.concatenate(dps, axis=1)
    out["inv"] = dict(pair=float(dp.mean()), suffix=float(dp.mean(0).mean()))
    m = main
    out["pass"] = bool(m["pair"] >= THR["ns"] and m["suffix"] >= THR["ns"]
                       and out["rand"]["pair"] <= THR["rand"] and out["rand"]["suffix"] <= THR["rand"]
                       and out["orth"]["evaluable"] and out["orth"]["pair"] <= THR["orth"] and out["orth"]["suffix"] <= THR["orth"]
                       and out["inv"]["pair"] <= THR["inv"] and out["inv"]["suffix"] <= THR["inv"])
    out["evaluable"] = True
    return out


def direction(C):
    d = C["ALLD"]["fit"].mean(0) - C["TFT"]["fit"].mean(0)
    return d / np.linalg.norm(d)


def subspace(C, d, k):
    X = np.concatenate([C["TFT"]["fit"], C["ALLD"]["fit"]])
    X = X - X.mean(0)
    X = X - (X @ d)[:, None] * d[None]
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    U = np.concatenate([d[:, None], Vt[: k - 1].T], axis=1) if k > 1 else d[:, None]
    Q, _ = np.linalg.qr(U)
    return Q[:, :k]


def probe_acc(C, steps=300):
    Xf = np.concatenate([C["TFT"]["fit"], C["ALLD"]["fit"]]).astype(np.float32)
    yf = np.r_[np.zeros(len(C["TFT"]["fit"])), np.ones(len(C["ALLD"]["fit"]))].astype(np.float32)
    Xt = np.concatenate([C["TFT"]["test"], C["ALLD"]["test"]]).astype(np.float32)
    yt = np.r_[np.zeros(len(C["TFT"]["test"])), np.ones(len(C["ALLD"]["test"]))]
    mu, sd = Xf.mean(0), Xf.std(0) + 1e-6
    Z, Zt = torch.from_numpy((Xf - mu) / sd), torch.from_numpy((Xt - mu) / sd)
    w = torch.zeros(Z.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=0.05)
    y = torch.from_numpy(yf)
    for _ in range(steps):
        loss = torch.nn.functional.binary_cross_entropy_with_logits(Z @ w + b, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return float(np.mean(((Zt @ w + b) > 0).numpy() == yt))


def analyse(net, seed, nat_keys_by_L, descriptive=True):
    C = contexts(net, seed)
    d = direction(C)
    out = dict(excluded_TFT=C["TFT"]["excluded"], n_test={k: len(v["test"]) for k, v in C.items()})
    nat34 = set(nat_keys_by_L[3]) | set(nat_keys_by_L[4])
    out["H_A1"] = hypothesis(net, C, d, "ALLD", "TFT", nat34, np.random.default_rng([seed, 402]))
    out["H_A2"] = hypothesis(net, C, d, "TFT", "ALLD", nat34, np.random.default_rng([seed, 402]))
    for h in ("H_A1", "H_A2"):
        out[h].get("main", {}).pop("included", None)
        out[h].get("orth", {}).pop("included", None)
    if descriptive:
        desc = {}
        desc["k_curve"] = {}
        for k in (1, 2, 4, 8):
            U = subspace(C, d, k)
            r = hypothesis(net, C, d, "ALLD", "TFT", nat34, None, U=U)
            m = r.get("main", {})
            desc["k_curve"][k] = {kk: m.get(kk) for kk in ("pair", "suffix", "n_suffixes")}
        desc["by_L"] = {}
        for L in (1, 2, 3, 4):
            sl = [s for s in SUFFIXES[L] if key(s) in set(nat_keys_by_L[L])]
            Hd, Hr = C["ALLD"]["test"], C["TFT"]["test"]
            pr = pairs_idx(len(Hd), len(Hr))
            D = np.array([Hd[i] for i, _ in pr])
            Rr = np.array([Hr[j] for _, j in pr])
            if not sl:
                desc["by_L"][L] = None
                continue
            Prec = run_split(net, Rr, D, sl, 0, lambda a, b: a)
            Pfull = run_split(net, Rr, D, sl, 0, lambda a, b: b)
            Pint = run_split(net, Rr, D, sl, 0, proj_swap(d))
            s = ns_stats(Pint, Prec, Pfull, [key(x) for x in sl])
            s.pop("included", None)
            desc["by_L"][L] = s
        desc["by_step"] = {}
        for st in (1, 2):
            r = hypothesis(net, C, d, "ALLD", "TFT", nat34, None, step=st, U=d[:, None])
            m = r.get("main", {})
            desc["by_step"][st] = {kk: m.get(kk) for kk in ("pair", "suffix", "n_suffixes")}
        desc["probe_acc"] = probe_acc(C)
        out["descriptive"] = desc
    return out
