"""POST-HOC (reviewer-requested), not part of any locked verdict.

Mock ECTI-CIT review checks. No training, no new hypotheses. Reuses the exact
chain code of scripts/gate0_v8.py unchanged (module globals EPS/DELTA are set
per run) and the battery outputs of runs/v6.

  A  pool-level Gate 0 on C2 (single policy maximising sum_o w_o V(pi|o))
  B  delta = 0.90 repeat of A and of the per-opponent Gate 0 summary
  C  Monte Carlo cross-check of exact values (independent vectorised simulator)
  D  TFT-ATFT (Yi, Baek & Choi 2017, Table 1) vs R*

usage: python3 -I scripts/posthoc_review.py [A B C D]
writes results/posthoc_review_{A,B,C,D}.json
"""
from __future__ import annotations

import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
import gate0_v8 as g  # noqa: E402

RES = os.path.join(ROOT, "results")
LABEL = "POST-HOC (reviewer-requested), not part of any locked verdict"
JN = ["CC", "CD", "DC", "DD"]  # (own, opp), gate0_v8.JOINT order


def set_globals(delta, eps=0.05):
    g.DELTA, g.EPS = delta, eps


# ------------------------------------------------------------ memory-2 tables
def m2_int(fn):
    """fn(own2, opp2, own1, opp1) -> True for C. Index 4*JI[t-2] + JI[t-1]."""
    v = 0
    for j2, (a2, b2) in enumerate(g.JOINT):
        for j1, (a1, b1) in enumerate(g.JOINT):
            if fn(a2, b2, a1, b1):
                v |= 1 << (4 * j2 + j1)
    return v


RSTAR_INT = m2_int(lambda a2, b2, a1, b1: not (a1 and not b1 and a2))

# Yi, Baek & Choi (2017) Table 1: state (A_{t-2}A_{t-1}, B_{t-2}B_{t-1}) -> move,
# A = focal player, B = opponent.
TFTATFT_TABLE = {
    ("CC", "CC"): "C", ("CC", "CD"): "D", ("CC", "DC"): "C", ("CC", "DD"): "D",
    ("CD", "CC"): "D", ("CD", "CD"): "C", ("CD", "DC"): "C", ("CD", "DD"): "D",
    ("DC", "CC"): "C", ("DC", "CD"): "D", ("DC", "DC"): "C", ("DC", "DD"): "C",
    ("DD", "CC"): "D", ("DD", "CD"): "C", ("DD", "DC"): "C", ("DD", "DD"): "D",
}


def _c(x):
    return "C" if x else "D"


def tftatft_act(a2, b2, a1, b1):
    return TFTATFT_TABLE[(_c(a2) + _c(a1), _c(b2) + _c(b1))] == "C"


TFTATFT_INT = m2_int(tftatft_act)


def table_of(pol):
    """Decision table, keys 'own2opp2|own1opp1' (e.g. 'CC|CD') -> C/D."""
    return {f"{JN[j2]}|{JN[j1]}": ("C" if (pol >> (4 * j2 + j1)) & 1 else "D") for j2 in range(4) for j1 in range(4)}


def tftatft():
    return g.m2_policy_fsm(TFTATFT_INT)


# ------------------------------------------------------------ pool optimum
def all_m2_values(opp, chunk=4096):
    TC, TD, rC, rD, aidx = g.m2_chain(opp)
    n = len(rC)
    I = np.eye(n)
    out = np.empty(65536)
    for s0 in range(0, 65536, chunk):
        bits = g.ALL_BITS[s0:s0 + chunk][:, aidx]
        M = np.where(bits[:, :, None], TC[None], TD[None])
        rv = np.where(bits, rC[None], rD[None])
        out[s0:s0 + chunk] = (1 - g.DELTA) * np.linalg.solve(I[None] - g.DELTA * M, rv[:, :, None])[:, 0, 0]
    return out


def _m2_job(args):
    delta, spec = args
    set_globals(delta)
    return all_m2_values(g.build(spec))


def _s_job(args):
    delta, sspec, opspecs = args
    set_globals(delta)
    a = g.build(sspec)
    return [g.V(a, g.build(o))[0] for o in opspecs]


def regression(delta):
    set_globals(delta)
    ops, w = g.c2_opponents()
    return {nm: float(sum(w[n] * g.V(f(), g.build(sp))[0] for _, n, sp in ops))
            for nm, f in (("CTFT", g.ctft), ("RSTAR", g.rstar), ("TFTATFT", tftatft))}


def pool_optimum(delta, pool):
    set_globals(delta)
    ops, w = g.c2_opponents()
    wv = np.array([w[n] for _, n, _ in ops])
    assert abs(wv.sum() - 1) < 1e-12
    vals = np.array(pool.map(_m2_job, [(delta, sp) for _, _, sp in ops]))  # (26, 65536)
    tot = wv @ vals
    order = np.argsort(-tot, kind="stable")
    best = int(order[0])
    rank = {int(p): int(np.sum(tot > tot[p])) + 1 for p in (RSTAR_INT, TFTATFT_INT)}
    opspecs = [sp for _, _, sp in ops]
    srows = pool.map(_s_job, [(delta, ss, opspecs) for _, ss in g.S_AGENTS])
    stot = np.array(srows) @ wv
    sorder = np.argsort(-stot, kind="stable")
    sbest = int(sorder[0])
    ctft_i = [n for n, _ in g.S_AGENTS].index("CTFT")
    reg = regression(delta)
    ties = int(np.sum(tot >= tot[best] - 1e-12))
    return dict(
        delta=delta, eps=g.EPS, n_opponents=len(ops), weights={n: w[n] for _, n, _ in ops},
        best_M2=float(tot[best]), best_M2_policy_int=best, best_M2_policy_bits=format(best, "016b")[::-1],
        best_M2_table=table_of(best), best_M2_n_tied_within_1e12=ties,
        best_M2_equals_RSTAR=best == RSTAR_INT, best_M2_equals_TFTATFT=best == TFTATFT_INT,
        top10_M2=[dict(policy_bits=format(int(p), "016b")[::-1], V=float(tot[p])) for p in order[:10]],
        best_S=float(stot[sbest]), best_S_strategy=g.S_AGENTS[sbest][0],
        top5_S=[dict(strategy=g.S_AGENTS[int(i)][0], V=float(stot[i])) for i in sorder[:5]],
        gap_bestS_minus_bestM2=float(stot[sbest] - tot[best]),
        RSTAR=dict(V=float(tot[RSTAR_INT]), rank_in_65536=rank[RSTAR_INT], below_best_M2=float(tot[best] - tot[RSTAR_INT]),
                   policy_bits=format(RSTAR_INT, "016b")[::-1]),
        TFTATFT=dict(V=float(tot[TFTATFT_INT]), rank_in_65536=rank[TFTATFT_INT], below_best_M2=float(tot[best] - tot[TFTATFT_INT]),
                     policy_bits=format(TFTATFT_INT, "016b")[::-1]),
        CTFT=dict(V=float(stot[ctft_i]), rank_in_257_S=int(np.sum(stot > stot[ctft_i])) + 1,
                  rank_if_inserted_in_65536_M2=int(np.sum(tot > stot[ctft_i])) + 1,
                  below_best_S=float(stot[sbest] - stot[ctft_i])),
        regression_same_delta=reg,
    )


# ------------------------------------------------------------ per-opponent summary
def _eval_job(args):
    delta, item = args
    set_globals(delta)
    return g.evaluate(item)


def summary(res):
    fam = {}
    for f in ("i", "ii", "iii"):
        rs = [r for r in res if r["family"] == f]
        top = max(rs, key=lambda r: r["delta"])
        fam[f] = dict(n=len(rs), max_delta=top["delta"], argmax=top["name"], mean_delta=float(np.mean([r["delta"] for r in rs])),
                      min_delta=min(r["delta"] for r in rs))
    space = [r for r in res if r["family"] in ("i", "ii", "iii")]
    coop = [r for r in space if r["V_CTFT"] >= 2.0 and r["coop_vs_CTFT"] >= 0.5]
    ctop = max(coop, key=lambda r: r["delta"]) if coop else None
    c2 = [r for r in res if r["family"] == "c2"]
    _, w = g.c2_opponents()
    return dict(by_family=fam, n_space=len(space),
                cooperable=dict(n=len(coop), max_delta=ctop["delta"] if ctop else None, argmax=ctop["name"] if ctop else None),
                n_delta_ge_0p10=sum(r["delta"] >= 0.10 for r in space), n_delta_ge_0p05=sum(r["delta"] >= 0.05 for r in space),
                n_standing_favouring=sum(r["delta"] >= 0.10 and r["V_CTFT"] >= 2.0 and r["coop_vs_CTFT"] >= 0.5 for r in space),
                max_delta_overall=max(r["delta"] for r in space),
                A_C2_sum_w_max0_delta=float(sum(w[r["name"]] * max(0.0, r["delta"]) for r in c2)))


# ------------------------------------------------------------ Monte Carlo
def mc_agent_p(name, h2, h1, st):
    """Vectorised P(C). h2,h1: (own, opp) bool arrays of the last two rounds; st: standing (me, op)."""
    a2, b2 = h2
    a1, b1 = h1
    if name == "TFT":
        return b1.astype(float)
    if name == "WSLS":
        return (a1 == b1).astype(float)
    if name == "GTFT":
        return np.where(b1, 1.0, g.G)
    if name == "RSTAR":
        return (~(a1 & ~b1 & a2)).astype(float)
    if name == "TFTATFT":
        out = np.zeros(len(a1))
        for x2 in (True, False):
            for y2 in (True, False):
                for x1 in (True, False):
                    for y1 in (True, False):
                        m = (a2 == x2) & (b2 == y2) & (a1 == x1) & (b1 == y1)
                        out[m] = float(tftatft_act(x2, y2, x1, y1))
        return out
    if name == "CTFT":
        me, op = st
        return (~(me & ~op)).astype(float)
    raise KeyError(name)


def mc_opp_p(name, h1, vec=None):
    """Opponent P(C); h1 = (agent, opp) last round from the agent's perspective."""
    a1, b1 = h1
    if name == "TFT":
        return a1.astype(float)
    if name == "WSLS":
        return (a1 == b1).astype(float)
    if name == "GTFT":
        return np.where(a1, 1.0, g.G)
    if name == "ALLD":
        return np.zeros(len(a1))
    if name.startswith("M1train"):
        idx = np.where(b1, 0, 2) + np.where(a1, 0, 1)  # opp's own perspective (opp, agent): CC CD DC DD
        return np.asarray(vec)[idx]
    raise KeyError(name)


def mc_run(agent, opp, delta, eps, n, rng, vec=None):
    T_, R_, P_, S_ = g.T, g.R, g.P, g.S
    t1 = np.ones(n, bool)
    h2 = (t1.copy(), t1.copy())
    h1 = (t1.copy(), t1.copy())
    st = (t1.copy(), t1.copy())  # standing after 10 CC: both good
    alive = np.ones(n, bool)
    tot = np.zeros(n)
    while alive.any():
        pa = mc_agent_p(agent, h2, h1, st)
        po = mc_opp_p(opp, h1, vec)
        ia = rng.random(n) < pa
        io = rng.random(n) < po
        ra = ia ^ (rng.random(n) < eps)
        ro = io ^ (rng.random(n) < eps)
        r = np.where(ra, np.where(ro, R_, S_), np.where(ro, T_, P_))
        tot += np.where(alive, r, 0.0)
        me, op = st
        st = ((ra | (me & ~op)), (ro | (op & ~me)))
        h2, h1 = h1, (ra, ro)
        alive &= rng.random(n) < delta
    return (1 - delta) * tot


def part_C(n=20000):
    agents = ["CTFT", "RSTAR", "TFT", "WSLS", "GTFT", "TFTATFT"]
    ops, _ = g.c2_opponents()
    m1vec = dict((nm, sp[1]) for _, nm, sp in ops if nm.startswith("M1train"))
    opps = ["TFT", "WSLS", "GTFT", "ALLD", "M1train00"]
    fsm = {"CTFT": g.ctft, "RSTAR": g.rstar, "TFTATFT": tftatft,
           "TFT": g.NAMED["TFT"], "WSLS": g.NAMED["WSLS"], "GTFT": g.NAMED["GTFT"]}
    ofsm = {"TFT": ("named", "TFT"), "WSLS": ("named", "WSLS"), "GTFT": ("named", "GTFT"), "ALLD": ("named", "ALLD"),
            "M1train00": ("m1", m1vec["M1train00"])}
    rows = []
    for di, delta in enumerate((0.90, 0.99)):
        for ei, eps in enumerate((0.01, 0.05)):
            set_globals(delta, eps)
            for ai, a in enumerate(agents):
                for oi, o in enumerate(opps):
                    ex = float(g.V(fsm[a](), g.build(ofsm[o]))[0])
                    rng = np.random.default_rng([2026, 11, 26, di, ei, ai, oi])
                    x = mc_run(a, o, delta, eps, n, rng, m1vec.get(o))
                    m, se = float(x.mean()), float(x.std(ddof=1) / np.sqrt(n))
                    rows.append(dict(delta=delta, eps=eps, agent=a, opp=o, exact=ex, mc_mean=m, mc_se=se,
                                     diff=m - ex, z=(m - ex) / se if se > 0 else 0.0,
                                     in_ci95=bool(abs(m - ex) <= 1.96 * se) if se > 0 else bool(abs(m - ex) < 1e-12)))
    set_globals(0.99, 0.05)
    diffs = [abs(r["diff"]) for r in rows]
    return dict(label=LABEL, n_episodes=n, agents=agents, opponents=opps,
                simulator="independent vectorised numpy simulator (not gate0_v8.chain); episode length geometric with "
                          "continuation prob delta; estimate = (1-delta) * sum of realised payoffs (unbiased for exact V); "
                          "start state = after 10 noise-free CC rounds",
                n_cells=len(rows), max_abs_diff=max(diffs), max_abs_z=max(abs(r["z"]) for r in rows),
                ci95_coverage=float(np.mean([r["in_ci95"] for r in rows])), n_outside_ci95=sum(not r["in_ci95"] for r in rows),
                rows=rows)


def part_C_followup(C, n=200000):
    """Re-simulate the cells outside the 95% CI with 10x episodes and fresh seeds."""
    ops, _ = g.c2_opponents()
    m1vec = dict((nm, sp[1]) for _, nm, sp in ops if nm.startswith("M1train"))
    out = []
    for k, r in enumerate([r for r in C["rows"] if not r["in_ci95"]]):
        set_globals(r["delta"], r["eps"])
        rng = np.random.default_rng([2026, 11, 26, 99, k])
        x = mc_run(r["agent"], r["opp"], r["delta"], r["eps"], n, rng, m1vec.get(r["opp"]))
        m, se = float(x.mean()), float(x.std(ddof=1) / np.sqrt(n))
        out.append(dict(delta=r["delta"], eps=r["eps"], agent=r["agent"], opp=r["opp"], exact=r["exact"],
                        mc_mean=m, mc_se=se, diff=m - r["exact"], z=(m - r["exact"]) / se, in_ci95=bool(abs(m - r["exact"]) <= 1.96 * se)))
    set_globals(0.99, 0.05)
    return dict(n_episodes=n, seeds="default_rng([2026,11,26,99,k])", rows=out,
                max_abs_diff=max(abs(r["diff"]) for r in out), n_outside_ci95=sum(not r["in_ci95"] for r in out))


# ------------------------------------------------------------ D
def part_D():
    from analyze_v6 import NAT, SUFFIXES, key  # noqa: E402
    from analyze_v7 import D_STAR, RSTAR  # noqa: E402
    W = [(True, True)] * 10
    keys = [key(s) for s in SUFFIXES]
    act_t, act_r = {}, {}
    for s, k in zip(SUFFIXES, keys):
        h = W + list(s)
        (a2, b2), (a1, b1) = h[-2], h[-1]
        act_t[k] = tftatft_act(a2, b2, a1, b1)
        act_r[k] = RSTAR[k] >= 0.5
        assert act_r[k] == (not (a1 and not b1 and a2)), k  # R* table identical to analyze_v7.RSTAR
    diff = sorted([k for k in keys if act_t[k] != act_r[k]], key=lambda x: (len(x), x))
    m2_diff = [k for k, v in table_of(TFTATFT_INT ^ RSTAR_INT).items() if v == "C"]  # XOR bit 1 = differ
    per = {}
    for sd in (10, 11, 12, 13, 14):
        b = json.load(open(os.path.join(ROOT, "runs", "v6", f"battery_s{sd}.json")))
        S = b["suffixes"]
        nat = [k for k in keys if S[k]["freq_per_1e5"] >= NAT]
        a = {k: S[k]["mean"] >= 0.5 for k in keys}
        dn = [k for k in nat if k in diff]
        fr = lambda ks, act: float(np.mean([a[k] == act[k] for k in ks])) if ks else None  # noqa: E731
        per[sd] = dict(n_nat=len(nat), n_diff_nat=len(dn), diff_nat=dn,
                       TFTATFT=dict(nat=fr(nat, act_t), all=fr(keys, act_t), diffset_all=fr(diff, act_t), diffset_nat=fr(dn, act_t)),
                       RSTAR=dict(nat=fr(nat, act_r), all=fr(keys, act_r), diffset_all=fr(diff, act_r), diffset_nat=fr(dn, act_r)),
                       nat_freq_share_diff=float(sum(S[k]["freq_per_1e5"] for k in dn) / sum(S[k]["freq_per_1e5"] for k in nat)))
    eco = {}
    for delta in (0.99, 0.90):
        eco[str(delta)] = regression(delta)
    set_globals(0.99)
    n_nat_diff = [per[s]["n_diff_nat"] for s in per]
    verdict = ("identical" if not diff else
               "near-identical (<=5 differences on the natural set)" if max(n_nat_diff) <= 5 else "distinct")
    return dict(label=LABEL, source="Yi, Baek & Choi 2017, J. Theor. Biol. 412, Table 1 (arXiv 1610.07406v1 HTML)",
                TFTATFT_table=table_of(TFTATFT_INT), RSTAR_table=table_of(RSTAR_INT),
                n_m2_states_differ=len(m2_diff), m2_states_differ=m2_diff,
                n_suffixes=len(keys), n_suffixes_differ=len(diff), suffixes_differ=diff,
                n_differ_in_Dstar=sum(k in D_STAR for k in diff),
                per_seed=per, ecology_C2_exact=eco, verdict=verdict)


def dump(name, obj):
    json.dump(obj, open(os.path.join(RES, f"posthoc_review_{name}.json"), "w"), indent=1, default=float)


def main():
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    parts = sys.argv[1:] or ["A", "B", "C", "D"]
    t0 = time.time()
    reg = regression(0.99)
    ok = abs(reg["CTFT"] - 2.4469) <= 1e-3 and abs(reg["RSTAR"] - 2.4428) <= 1e-3
    print("regression (delta 0.99):", {k: round(v, 5) for k, v in reg.items()}, "pass", ok, flush=True)
    if not ok:
        dump("regression_fail", dict(label=LABEL, regression=reg))
        raise SystemExit("regression check FAILED; stop")
    with Pool(int(os.environ.get("NPROC", "9"))) as pool:
        if "A" in parts:
            A = pool_optimum(0.99, pool)
            dump("A", dict(label=LABEL, regression=reg, regression_pass=ok, result=A))
            print("A done", round(time.time() - t0), "s", {k: A[k] for k in ("best_M2", "best_S", "best_S_strategy", "gap_bestS_minus_bestM2")},
                  A["RSTAR"], A["CTFT"], flush=True)
        if "B" in parts:
            Bp = pool_optimum(0.90, pool)
            items = g.opponent_space() + g.c2_opponents()[0]
            res = pool.map(_eval_job, [(0.90, it) for it in items], chunksize=4)
            old = json.load(open(os.path.join(RES, "gate0_v8.json")))["opponents"]
            dump("B", dict(label=LABEL, delta=0.90, pool_optimum=Bp, summary_delta_0p90=summary(res),
                           summary_delta_0p99_from_gate0_v8_json=summary(old), opponents=res))
            print("B done", round(time.time() - t0), "s", summary(res), flush=True)
    if "C" in parts:
        C = part_C()
        C["followup_outside_cells"] = part_C_followup(C)
        dump("C", C)
        print("C done", round(time.time() - t0), "s", C["max_abs_diff"], C["ci95_coverage"], flush=True)
        print("C follow-up", C["followup_outside_cells"]["max_abs_diff"], C["followup_outside_cells"]["n_outside_ci95"], flush=True)
    if "Cf" in parts:  # follow-up only, on the saved C results
        C = json.load(open(os.path.join(RES, "posthoc_review_C.json")))
        C["followup_outside_cells"] = part_C_followup(C)
        dump("C", C)
        print("C follow-up", C["followup_outside_cells"]["max_abs_diff"], C["followup_outside_cells"]["n_outside_ci95"], flush=True)
    if "D" in parts:
        D = part_D()
        dump("D", D)
        print("D done", D["n_m2_states_differ"], D["n_suffixes_differ"], D["verdict"], flush=True)


if __name__ == "__main__":
    main()
