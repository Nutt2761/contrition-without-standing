"""PROTOCOL_v8A1: L = 4 primary suffixes, breadth criterion, SHIFT-4 control,
fidelity / teacher-context-dependence checks. Reuses v8a helpers unchanged."""
from __future__ import annotations

import numpy as np
import torch

from . import v5, v8a
from .bc import GRUPolicy, seq_inputs
from .env import Game
from .policies import ALLD, TFT

THR = dict(v8a.THR, breadth=0.5)
JOINT = [(True, True), (True, False), (False, True), (False, False)]


# ---------------------------------------------------------------- SHIFT-4 [constructed]
class _ShiftCore:
    hidden_size = 16

    def __call__(self, X, h0):
        """X (B,T,5), h0 (1,B,16) -> (out (B,T,16), h_last (1,B,16))."""
        h = h0[0].clone()
        outs = []
        for t in range(X.shape[1]):
            x = X[:, t]
            first = x[:, 4] > 0.5
            new = torch.cat([x[:, :4], h[:, :12]], dim=1)
            h = torch.where(first[:, None], h, new)
            outs.append(h)
        out = torch.stack(outs, 1)
        return out, h[None]


class Shift4:
    """Hidden state = one-hot of last 4 joint actions; readout = SHORTGATE rule."""

    def __init__(self):
        self.gru = _ShiftCore()

    def eval(self):
        return self

    def step(self, h, x):
        return self.gru(x[:, None, :], h[None])[1][0]

    def hidden_seq(self, x):
        h0 = torch.zeros(1, x.shape[0], 16)
        return self.gru(x, h0)[0]

    @staticmethod
    def _decode(h):
        h = np.asarray(h, np.float64).reshape(-1, 4, 4)
        slots = []
        for k in range(4):
            v = h[:, k]
            filled = v.max(1) >= 0.5
            arg = v.argmax(1)
            slots.append((filled, arg))
        return slots

    def p_from_hidden(self, h):
        hn = h.detach().numpy() if isinstance(h, torch.Tensor) else np.asarray(h)
        shape = hn.shape[:-1]
        slots = self._decode(hn)
        opp_d = lambda k: slots[k][0] & np.isin(slots[k][1], [1, 3])  # CD or DD -> opp D
        gate = np.all([slots[k][0] for k in range(4)], axis=0) & np.all([opp_d(k) for k in range(4)], axis=0)
        last_cd = slots[0][0] & (slots[0][1] == 1)
        own2_c = (~slots[1][0]) | np.isin(slots[1][1], [0, 1])  # empty counts as C
        rstar_d = last_cd & own2_c
        p = np.where(gate | rstar_d, 0.0, 1.0)
        return torch.from_numpy(p.reshape(shape).astype(np.float32))


# ---------------------------------------------------------------- contexts with histories
def contexts(net, seed, n=100):
    out = {}
    for ci, (name, cls) in enumerate((("TFT", TFT), ("ALLD", ALLD))):
        fit, test, hist_test, excl = [], [], [], 0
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
            if j < 50:
                fit.append(h)
            else:
                test.append(h)
                hist_test.append(list(g.ha))
        out[name] = dict(fit=np.array(fit), test=np.array(test), hist=hist_test, excluded=excl)
    return out


def hypothesis(net, C, d, donor, recip, nat4, rng_dir, step=0, U=None, rand=True):
    Hd, Hr = C[donor]["test"], C[recip]["test"]
    sl = [s for s in v8a.SUFFIXES[4] if v8a.key(s) in nat4]
    out = dict(n_analysed=len(sl))
    if not sl or len(Hd) == 0 or len(Hr) == 0:
        out.update(evaluable=False, breadth=0.0, **{"pass": False})
        return out
    pr = v8a.pairs_idx(len(Hd), len(Hr))
    D = np.array([Hd[i] for i, _ in pr])
    Rr = np.array([Hr[j] for _, j in pr])
    keys = [v8a.key(s) for s in sl]
    Prec = v8a.run_split(net, Rr, D, sl, step, lambda a, b: a)
    Pfull = v8a.run_split(net, Rr, D, sl, step, lambda a, b: b)
    Pint = v8a.run_split(net, Rr, D, sl, step, v8a.sub_swap(U) if U is not None else v8a.proj_swap(d))
    main = v8a.ns_stats(Pint, Prec, Pfull, keys)
    main.pop("included", None)
    out["main"] = main
    out["breadth"] = main.get("n_suffixes", 0) / len(sl)
    if not main["evaluable"]:
        out.update(evaluable=False, **{"pass": False})
        return out
    Porth = v8a.run_split(net, Rr, D, sl, step, v8a.orth_swap(d))
    o = v8a.ns_stats(Porth, Prec, Pfull, keys)
    o.pop("included", None)
    out["orth"] = o
    if U is not None or not rand:
        out["evaluable"] = True
        return out
    rp, rs = [], []
    for _ in range(THR["n_rand"]):
        v = rng_dir.standard_normal(len(d))
        v /= np.linalg.norm(v)
        s = v8a.ns_stats(v8a.run_split(net, Rr, D, sl, step, v8a.proj_swap(v)), Prec, Pfull, keys)
        rp.append(abs(s["pair"]))
        rs.append(abs(s["suffix"]))
    out["rand"] = dict(pair=float(np.mean(rp)), suffix=float(np.mean(rs)))
    n = len(Hr)
    ip = [(i % n, (i + 1) % n) for i in range(50)] + [(i % n, (i + 2) % n) for i in range(50)]
    A = np.array([Hr[i] for i, _ in ip])
    Bd = np.array([Hr[j] for _, j in ip])
    dp = np.abs(v8a.run_split(net, A, Bd, sl, 0, v8a.proj_swap(d)) - v8a.run_split(net, A, Bd, sl, 0, lambda a, b: a))
    out["inv"] = dict(pair=float(dp.mean()), suffix=float(dp.mean(0).mean()))
    m = main
    out["pass"] = bool(out["breadth"] >= THR["breadth"]
                       and m["pair"] >= THR["ns"] and m["suffix"] >= THR["ns"]
                       and out["rand"]["pair"] <= THR["rand"] and out["rand"]["suffix"] <= THR["rand"]
                       and o["evaluable"] and o["pair"] <= THR["orth"] and o["suffix"] <= THR["orth"]
                       and out["inv"]["pair"] <= THR["inv"] and out["inv"]["suffix"] <= THR["inv"])
    out["evaluable"] = True
    return out


def teacher_checks(net, C, nat4, teacher_cls):
    """Fidelity of net to teacher on analysed cells, and teacher context dependence on H_A1 pairs."""
    sl = [s for s in v8a.SUFFIXES[4] if v8a.key(s) in nat4]
    agree = tot = 0
    for ctx in ("TFT", "ALLD"):
        H, hist = C[ctx]["test"], C[ctx]["hist"]
        P = v8a.run_split(net, H, H, sl, 0, lambda a, b: a)
        for i, h in enumerate(hist):
            for j, s in enumerate(sl):
                t = teacher_cls()
                agree += (P[i, j] > 0.5) == (t.act(h + list(s)) > 0.5)
                tot += 1
    pr = v8a.pairs_idx(len(C["ALLD"]["hist"]), len(C["TFT"]["hist"]))
    dep = cells = 0
    for di, ri in pr:
        hd, hr = C["ALLD"]["hist"][di], C["TFT"]["hist"][ri]
        for s in sl:
            cells += 1
            dep += (teacher_cls().act(hd + list(s)) > 0.5) != (teacher_cls().act(hr + list(s)) > 0.5)
    return dict(fidelity_analysed_cells=agree / tot if tot else float("nan"), n_fid_cells=tot,
                teacher_ctx_dependent_cells=dep, n_pair_cells=cells)


def analyse(net, seed, nat_by_L, teacher_cls=None):
    C = contexts(net, seed)
    d = v8a.direction(C)
    nat4 = set(nat_by_L[4])
    out = dict(excluded_TFT=C["TFT"]["excluded"], n_test={k: len(v["test"]) for k, v in C.items()})
    out["H_A1"] = hypothesis(net, C, d, "ALLD", "TFT", nat4, np.random.default_rng([seed, 402]))
    out["H_A2"] = hypothesis(net, C, d, "TFT", "ALLD", nat4, np.random.default_rng([seed, 402]))
    desc = dict(k_curve={}, by_step={})
    for k in (1, 2, 4, 8):
        r = hypothesis(net, C, d, "ALLD", "TFT", nat4, None, U=v8a.subspace(C, d, k))
        desc["k_curve"][k] = dict(pair=r.get("main", {}).get("pair"), suffix=r.get("main", {}).get("suffix"), breadth=r["breadth"])
    for st in (1, 2):
        r = hypothesis(net, C, d, "ALLD", "TFT", nat4, None, step=st, rand=False)
        desc["by_step"][st] = dict(pair=r.get("main", {}).get("pair"), suffix=r.get("main", {}).get("suffix"), breadth=r["breadth"])
    desc["by_L"] = {}
    Hd, Hr = C["ALLD"]["test"], C["TFT"]["test"]
    pr = v8a.pairs_idx(len(Hd), len(Hr))
    D = np.array([Hd[i] for i, _ in pr])
    Rr = np.array([Hr[j] for _, j in pr])
    for L in (1, 2, 3, 4):
        sl = [s for s in v8a.SUFFIXES[L] if v8a.key(s) in set(nat_by_L[L])]
        if not sl:
            desc["by_L"][L] = None
            continue
        s = v8a.ns_stats(v8a.run_split(net, Rr, D, sl, 0, v8a.proj_swap(d)), v8a.run_split(net, Rr, D, sl, 0, lambda a, b: a),
                         v8a.run_split(net, Rr, D, sl, 0, lambda a, b: b), [v8a.key(x) for x in sl])
        s.pop("included", None)
        s["breadth"] = s.get("n_suffixes", 0) / len(sl)
        desc["by_L"][L] = s
    desc["probe_acc"] = v8a.probe_acc(C)
    out["descriptive"] = desc
    if teacher_cls is not None:
        out["teacher_checks"] = teacher_checks(net, C, nat4, teacher_cls)
    return out
