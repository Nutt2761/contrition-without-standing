"""G2 under PROTOCOL_v3 V4 (diversity pair selection + per-recipient cap) and
V5 (model-relative normalised shift NS). Thresholds locked."""
from __future__ import annotations

import itertools
from collections import defaultdict

import numpy as np

from .g2 import _readout, ctft_action, direction, rollout_states
from .pools import heldout_pool, train_pool

THR = dict(div=10, cap_per_rec=20, max_pairs=2000, gap=0.2, a_ns=0.7, rand_abs=0.2,
           orth=0.3, b_abs=0.1, neg_ns=0.3, n_rand=100, max_key_pairs=200_000, reps_per_key=3)
M_START = {"opp": 2, "own": 8}


def _wkey(s):
    return s["hist"][-8:]


def _candidates(states, cond, m, mode, label, rng):
    """Return shuffled list of (donor_idx, recipient_idx) with identical last-m
    rounds. mode 'a': label differs; mode 'b': same own & opp, different window."""
    buckets = defaultdict(lambda: defaultdict(list))
    for i, s in enumerate(states):
        if cond(s) and len(s["hist"]) >= m:
            buckets[s["hist"][-m:]][(_wkey(s), s["own"], s["opp"])].append(i)
    pairs = []
    for keys in buckets.values():
        kl = list(keys.keys())
        if len(kl) < 2:
            continue
        if len(kl) * (len(kl) - 1) <= THR["max_key_pairs"]:
            kp = list(itertools.permutations(range(len(kl)), 2))
        else:
            a = rng.integers(len(kl), size=THR["max_key_pairs"])
            b = rng.integers(len(kl), size=THR["max_key_pairs"])
            kp = [(x, y) for x, y in zip(a, b) if x != y]
        for x, y in kp:
            (wd, od, pd), (wr, orr, pr) = kl[x], kl[y]
            if mode == "a":
                ok = (od if label == "own" else pd) != (orr if label == "own" else pr)
            else:
                ok = od == orr and pd == pr and wd != wr
            if ok:
                d = keys[kl[x]][rng.integers(len(keys[kl[x]]))]
                r = keys[kl[y]][rng.integers(len(keys[kl[y]]))]
                pairs.append((d, r))
    order = rng.permutation(len(pairs))
    return [pairs[i] for i in order]


def _cap(pairs, states):
    cnt = defaultdict(int)
    out = []
    for d, r in pairs:
        k = _wkey(states[r])
        if cnt[k] < THR["cap_per_rec"]:
            cnt[k] += 1
            out.append((d, r))
        if len(out) >= THR["max_pairs"]:
            break
    return out


def _diversity(pairs, states):
    don = {_wkey(states[d]) for d, _ in pairs}
    rec = {_wkey(states[r]) for _, r in pairs}
    return len(don), len(rec)


def _per_class(pairs, states, label):
    out = {}
    for role, j in (("donor", 0), ("recipient", 1)):
        for cls in (True, False):
            out[f"{role}_{label}_{'good' if cls else 'bad'}"] = len(
                {_wkey(states[p[j]]) for p in pairs if states[p[j]][label] == cls})
    return out


def _avgs(vals, rec_keys):
    vals = np.asarray(vals, float)
    by = defaultdict(list)
    for v, k in zip(vals, rec_keys):
        by[k].append(v)
    return float(vals.mean()), float(np.mean([np.mean(v) for v in by.values()]))


def evaluate_test(net, ho, u, test, rng, rng_dir):
    label = "opp" if test == "opp" else "own"
    cond = (lambda s: s["own"]) if test == "opp" else (lambda s: s["opp"])
    delayed = test == "own"
    res = dict(test=test, m_used=None, evaluable=False)
    for m in range(M_START[test], 0, -1):
        pairs = _cap(_candidates(ho, cond, m, "a", label, rng), ho)
        if not pairs:
            continue
        Hd = np.array([ho[d]["h"] for d, _ in pairs])
        Hr = np.array([ho[r]["h"] for _, r in pairs])
        Pf, Pr = _readout(net, Hd, delayed), _readout(net, Hr, delayed)
        keep = np.abs(Pf - Pr) >= THR["gap"]
        kept = [p for p, k in zip(pairs, keep) if k]
        nd, nr = _diversity(kept, ho)
        res.setdefault("tried", []).append(dict(m=m, n_cand=len(pairs), n_gap=int(keep.sum()), div_donor=nd, div_rec=nr))
        if nd >= THR["div"] and nr >= THR["div"]:
            res.update(m_used=m, evaluable=True)
            Hd, Hr, Pf, Pr = Hd[keep], Hr[keep], Pf[keep], Pr[keep]
            break
    if not res["evaluable"]:
        res["no_standing"] = True
        res["pass"] = False
        return res
    rk = [_wkey(ho[r]) for _, r in kept]
    res["_kept_pairs"] = kept  # for diagnostics; stripped before JSON
    diff = Hd - Hr
    den = Pf - Pr

    def ns(Hp):
        return (_readout(net, Hp, delayed) - Pr) / den

    proj = Hr + (diff @ u)[:, None] * u[None]
    ns_a = ns(proj)
    res["a_pair"], res["a_hist"] = _avgs(ns_a, rk)
    o = ns(Hr + diff - (diff @ u)[:, None] * u[None])
    res["orth_pair"], res["orth_hist"] = _avgs(o, rk)
    rp, rh = [], []
    for _ in range(THR["n_rand"]):
        v = rng_dir.standard_normal(len(u))
        v /= np.linalg.norm(v)
        a, b = _avgs(ns(Hr + (diff @ v)[:, None] * v[None]), rk)
        rp.append(abs(a))
        rh.append(abs(b))
    res["rand_pair"], res["rand_hist"] = float(np.mean(rp)), float(np.mean(rh))
    # secondary (non-gating): v2 CTFT-target shift
    if test == "opp":
        sign = np.array([1.0 if ctft_action(ho[d]["own"], ho[d]["opp"]) else -1.0 for d, _ in kept])
    else:
        sign = np.array([1.0 if not ho[d]["own"] else -1.0 for d, _ in kept])
    res["ctft_target_shift"] = float(np.mean((_readout(net, proj, delayed) - Pr) * sign))
    res["n_pairs"] = len(kept)
    res["n_recipient_hist"], res["n_donor_hist"] = _diversity(kept, ho)[::-1]
    res["per_class"] = _per_class(kept, ho, label)
    # (b) invariance, same m and cap, no gap filter
    pb = _cap(_candidates(ho, cond, res["m_used"], "b", label, rng), ho)
    nd, nr = _diversity(pb, ho)
    res["b_div_donor"], res["b_div_rec"], res["b_n_pairs"] = nd, nr, len(pb)
    if nd >= THR["div"] and nr >= THR["div"]:
        Hd = np.array([ho[d]["h"] for d, _ in pb])
        Hr = np.array([ho[r]["h"] for _, r in pb])
        Pr_b = _readout(net, Hr, delayed)
        dP = _readout(net, Hr + ((Hd - Hr) @ u)[:, None] * u[None], delayed) - Pr_b
        res["b_pair"], res["b_hist"] = _avgs(dP, [_wkey(ho[r]) for _, r in pb])
        res["b_evaluable"] = True
    else:
        res["b_evaluable"] = False
    pass_a = res["a_pair"] >= THR["a_ns"] and res["a_hist"] >= THR["a_ns"]
    pass_c = (res["rand_pair"] <= THR["rand_abs"] and res["rand_hist"] <= THR["rand_abs"]
              and res["orth_pair"] <= THR["orth"] and res["orth_hist"] <= THR["orth"])
    pass_b = res["b_evaluable"] and abs(res["b_pair"]) <= THR["b_abs"] and abs(res["b_hist"]) <= THR["b_abs"]
    res.update(pass_a=pass_a, pass_controls=pass_c, pass_b=pass_b, pass_=pass_a and pass_c and pass_b,
               no_standing=res["a_pair"] < THR["neg_ns"])
    res["pass"] = res.pop("pass_")
    return res


def g2v3_evaluate(net, policy_cls, net_seed, return_states=False, tr=None, ho=None):
    rng = np.random.default_rng([net_seed, 24])
    rng_dir = np.random.default_rng([net_seed, 23])
    if tr is None:
        tr = rollout_states(net, policy_cls, train_pool(), net_seed, 21)
    if ho is None:
        ho = rollout_states(net, policy_cls, heldout_pool(), net_seed, 22)
    out = {}
    u, cnt = direction(tr, lambda s: s["own"], "opp")
    out["opp"] = evaluate_test(net, ho, u, "opp", rng, rng_dir)
    out["opp"]["direction_counts"] = cnt
    u, cnt = direction(tr, lambda s: s["opp"], "own")
    out["own"] = evaluate_test(net, ho, u, "own", rng, rng_dir)
    out["own"]["direction_counts"] = cnt
    pairs = {t: out[t].pop("_kept_pairs", None) for t in ("opp", "own")}
    if return_states:
        return out, ho, pairs
    return out
