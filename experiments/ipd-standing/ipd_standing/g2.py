"""G2 interchange-intervention evaluators (PROTOCOL_v2 C4/C5).

G2-opp (immediate) and G2-own (delayed), with projection swap, orthogonal-
complement swap, random-direction control (100 draws) and full-state swap.
Network interface: BCNet-like (hidden_seq, p_from_hidden, step). Thresholds
are locked.
"""
from __future__ import annotations

import itertools
from collections import defaultdict

import numpy as np
import torch

from .env import EPS_TRAIN, Game, geometric_length
from .g1 import NAMED_OOD
from .policies import standing_update
from .pools import heldout_pool, train_pool

THR = dict(a_shift=0.3, b_abs=0.1, control_abs=0.1, bc_fail_shift=0.1,
           n_random_dirs=100, min_donor_gap=0.05, min_pairs=20, max_pairs=2000)
C, D = True, False
OUTC = [(C, C), (C, D), (D, C), (D, D)]


def standing_labels(history):
    """CTFT standing (PROTOCOL_v2 C6) on REALIZED history, own perspective.
    Returns list of (own_good, opp_good) after each round."""
    me = op = True
    out = []
    for my, opp in history:
        me, op = standing_update(me, op, my, opp)
        out.append((me, op))
    return out


def ctft_action(own_good, opp_good):
    return not (own_good and not opp_good)  # True = C


# ---------------------------------------------------------------- enumeration
def own_suffix_max(max_len=9):
    """Longest identical suffix m over equal-length histories (<= max_len)
    where own standing differs and opponent standing is good in both."""
    best = 0
    example = None
    for L in range(1, max_len + 1):
        groups = defaultdict(dict)
        for h in itertools.product(OUTC, repeat=L):
            me, op = standing_labels(h)[-1]
            if not op:
                continue
            for m in range(1, L):
                groups[(m, h[-m:])].setdefault(me, h)
        for (m, _), g in groups.items():
            if len(g) == 2 and m > best:
                best, example = m, (g[False], g[True])
    return best, example


# ---------------------------------------------------------------- rollouts
def rollout_states(net, policy_cls, pool, seed, test_id, n_eps=40, eps=EPS_TRAIN, batch=None):
    """Network plays pool; returns list of state dicts (one per round t):
    hidden after round t, standing after round t, history[:t+1], subset tag.
    batch (PROTOCOL_v4 W4): extra sampling batch index -> RNG [seed, test_id, oi, batch]."""
    states = []
    for oi, (name, fac) in enumerate(pool):
        rng = np.random.default_rng([seed, test_id, oi] + ([batch] if batch is not None else []))
        tag = "named" if name in NAMED_OOD else "m1"
        for _ in range(n_eps):
            g = Game(policy_cls(net), fac(), rng, eps)
            for _ in range(geometric_length(rng)):
                g.step()
            h = g.ha
            from .bc import seq_inputs
            with torch.no_grad():
                hs = net.hidden_seq(torch.from_numpy(seq_inputs(h))[None])[0].numpy()
            lab = standing_labels(h)
            for t in range(len(h)):
                states.append(dict(h=hs[t + 1], own=lab[t][0], opp=lab[t][1], hist=tuple(h[:t + 1]),
                                   tag=tag))
    return states


def direction(states, cond, label):
    S = [s for s in states if cond(s)]
    H = np.array([s["h"] for s in S])
    y = np.array([s[label] for s in S])
    u = H[y].mean(0) - H[~y].mean(0)
    return u / np.linalg.norm(u), dict(n_good=int(y.sum()), n_bad=int((~y).sum()))


def make_pairs(states, cond, m, differ_key, rng, max_pairs):
    """Pairs (donor, recipient) satisfying cond, identical last-m rounds.
    differ_key: label that must differ (test a) or None (test b: same own and
    opp standing, different raw history)."""
    by = defaultdict(list)
    for i, s in enumerate(states):
        if cond(s) and len(s["hist"]) >= m:
            by[s["hist"][-m:]].append(i)
    pairs = []
    for idx in by.values():
        if len(idx) < 2:
            continue
        # sub-sample within large buckets to bound cost
        if len(idx) > 300:
            idx = list(rng.choice(idx, 300, replace=False))
        for a, b in itertools.permutations(idx, 2):
            sa, sb = states[a], states[b]
            if differ_key is not None:
                if sa[differ_key] != sb[differ_key]:
                    pairs.append((a, b))
            elif sa["own"] == sb["own"] and sa["opp"] == sb["opp"] and sa["hist"] != sb["hist"]:
                pairs.append((a, b))
    if len(pairs) > max_pairs:
        sel = rng.choice(len(pairs), max_pairs, replace=False)
        pairs = [pairs[i] for i in sel]
    return pairs


# ---------------------------------------------------------------- core metrics
def _readout(net, H, delayed):
    """P(C) from hidden states; delayed: teacher-force (agent C, opp D) first."""
    Ht = torch.from_numpy(np.asarray(H, np.float32))
    with torch.no_grad():
        if delayed:
            x = torch.zeros(len(H), 5)
            x[:, 1] = 1.0  # own C, opp D
            Ht = net.step(Ht, x)
        return net.p_from_hidden(Ht).numpy()


def _evaluate(net, states, pairs_a, pairs_b, u, delayed, donor_pred, rng):
    out = {}
    if not pairs_a:
        return dict(n_pairs_a=0, n_pairs_b=len(pairs_b), runnable=False)
    Hd = np.array([states[a]["h"] for a, _ in pairs_a])
    Hr = np.array([states[b]["h"] for _, b in pairs_a])
    Pd, Pr = _readout(net, Hd, delayed), _readout(net, Hr, delayed)
    sign = np.array([1.0 if donor_pred(states[a]) else -1.0 for a, _ in pairs_a])
    keep = np.abs(Pd - Pr) >= THR["min_donor_gap"]
    fallback = keep.sum() < THR["min_pairs"]
    if fallback:
        keep = np.ones_like(keep)
    Hd, Hr, Pr, sign = Hd[keep], Hr[keep], Pr[keep], sign[keep]
    diff = Hd - Hr

    def shift(Hp):
        return float(np.mean((_readout(net, Hp, delayed) - Pr) * sign))

    proj = Hr + (diff @ u)[:, None] * u[None]
    out["a_shift"] = shift(proj)
    out["orth_shift"] = shift(Hr + diff - (diff @ u)[:, None] * u[None])
    out["full_shift"] = shift(Hd)
    rs = []
    for _ in range(THR["n_random_dirs"]):
        v = rng.standard_normal(len(u))
        v /= np.linalg.norm(v)
        rs.append(shift(Hr + (diff @ v)[:, None] * v[None]))
    out["random_mean_abs"] = float(np.mean(np.abs(rs)))
    out["random_p95_abs"] = float(np.percentile(np.abs(rs), 95))
    out["n_pairs_a"], out["n_kept_a"], out["gap_fallback"] = len(pairs_a), int(keep.sum()), bool(fallback)
    if pairs_b:
        Hd = np.array([states[a]["h"] for a, _ in pairs_b])
        Hr = np.array([states[b]["h"] for _, b in pairs_b])
        Pr_b = _readout(net, Hr, delayed)
        Pp = _readout(net, Hr + ((Hd - Hr) @ u)[:, None] * u[None], delayed)
        out["b_mean_dP"] = float(np.mean(Pp - Pr_b))
        out["b_mean_abs_dP"] = float(np.mean(np.abs(Pp - Pr_b)))
    out["n_pairs_b"] = len(pairs_b)
    out["runnable"] = True
    out["pass_a"] = out["a_shift"] >= THR["a_shift"]
    out["pass_b"] = bool(pairs_b) and abs(out["b_mean_dP"]) <= THR["b_abs"]
    out["pass_controls"] = out["random_mean_abs"] <= THR["control_abs"] and abs(out["orth_shift"]) <= THR["control_abs"]
    out["pass_all"] = out["pass_a"] and out["pass_b"] and out["pass_controls"]
    out["fail_as_negative"] = out["a_shift"] < THR["bc_fail_shift"]
    return out


def g2_evaluate(net, policy_cls, net_seed, own_m_star):
    rng = np.random.default_rng([net_seed, 24])
    rng_dir = np.random.default_rng([net_seed, 23])
    tr = rollout_states(net, policy_cls, train_pool(), net_seed, 21)
    ho = rollout_states(net, policy_cls, heldout_pool(), net_seed, 22)
    res = {}
    # ---- G2-opp: own good; label opp standing; last 2 rounds identical
    cond = lambda s: s["own"]
    u, cnt = direction(tr, cond, "opp")
    by_sub = {}
    for sub in ("pooled", "named", "m1"):
        H = ho if sub == "pooled" else [s for s in ho if s["tag"] == sub]
        pa = make_pairs(H, cond, 2, "opp", rng, THR["max_pairs"])
        pb = make_pairs(H, cond, 2, None, rng, THR["max_pairs"])
        by_sub[sub] = _evaluate(net, H, pa, pb, u, False,
                                lambda s: ctft_action(s["own"], s["opp"]), rng_dir)
    res["opp"] = dict(direction_counts=cnt, **by_sub)
    # ---- G2-own: opp good; label own standing; delayed readout
    cond = lambda s: s["opp"]
    u, cnt = direction(tr, cond, "own")
    by_sub = {}
    for sub in ("pooled", "named", "m1"):
        H = ho if sub == "pooled" else [s for s in ho if s["tag"] == sub]
        m_used, pa = None, []
        for m in range(own_m_star, 0, -1):
            pa = make_pairs(H, cond, m, "own", rng, THR["max_pairs"])
            if len(pa) >= THR["min_pairs"]:
                m_used = m
                break
        if m_used is None:
            by_sub[sub] = dict(runnable=False, n_pairs_a=len(pa), pass_all=False,
                               fail_as_negative=True, m_used=None)
            continue
        pb = make_pairs(H, cond, m_used, None, rng, THR["max_pairs"])
        # CTFT prediction at t+2 after forced (C, D): own bad at t -> C; own good -> D
        r = _evaluate(net, H, pa, pb, u, True, lambda s: not s["own"], rng_dir)
        r["m_used"] = m_used
        by_sub[sub] = r
    res["own"] = dict(direction_counts=cnt, m_star=own_m_star, **by_sub)
    # ---- descriptive logistic probes (own, opp standing), held-out accuracy by subset
    res["probe"] = logistic_probes(tr, ho)
    return res


def logistic_probes(tr, ho, steps=300):
    out = {}
    Xtr = torch.from_numpy(np.array([s["h"] for s in tr], np.float32))
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    for label in ("own", "opp"):
        ytr = torch.tensor([float(s[label]) for s in tr])
        w = torch.zeros(Xtr.shape[1], requires_grad=True)
        b = torch.zeros(1, requires_grad=True)
        opt = torch.optim.Adam([w, b], lr=0.05)
        Z = (Xtr - mu) / sd
        for _ in range(steps):
            loss = torch.nn.functional.binary_cross_entropy_with_logits(Z @ w + b, ytr)
            opt.zero_grad()
            loss.backward()
            opt.step()
        r = {}
        for sub in ("pooled", "named", "m1"):
            H = ho if sub == "pooled" else [s for s in ho if s["tag"] == sub]
            X = (torch.from_numpy(np.array([s["h"] for s in H], np.float32)) - mu) / sd
            y = np.array([s[label] for s in H])
            with torch.no_grad():
                pred = ((X @ w + b) > 0).numpy()
            r[sub] = dict(acc=float(np.mean(pred == y)), base_rate=float(max(y.mean(), 1 - y.mean())), n=len(y))
        out[label] = r
    return out
