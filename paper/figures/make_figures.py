"""Regenerate paper figures F1-F8 (SVG) and tables T1-T3 (Markdown) from saved results.

Dependency-free (standard library only), so it runs with any Python >= 3.9:

    python3 -I paper/figures/make_figures.py

Inputs (read-only):
  experiments/ipd-standing/runs/pipeline_v5_confirmatory.json   (F3, G0 seeds 5-9)
  experiments/ipd-standing/results/v7_confirmatory.json         (F4, F5; seeds 10-14)
  experiments/ipd-standing/results/v7_ecology.json              (F6, analytic)
  paper/posthoc/boerlijst_compare.json                          (F4 post-hoc bars)
  experiments/ipd-standing/results/v8a1_confirmatory.json       (F7, v8-A.1 seeds 10-14)
  experiments/ipd-standing/runs/v8a21_agents/agent_s1[0-4].json (F8, v8-A2.1 seeds 10-14)
  experiments/ipd-standing/runs/v8a21_tool/{LATCH,COUNTER}_s0.json (F8 control curves)
F1 is computed from the rule definitions (deterministic, noise-free illustration).
F2 is drawn from the protocol history in research-records/g0_protocol_2026-11-22/LOCK.txt.
"""
from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
EXP = os.path.join(ROOT, "experiments", "ipd-standing")

# Reference palette (light mode; print figures).  Fixed slot order.
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#ffffff"
FONT = "font-family='Helvetica, Arial, sans-serif'"


def load(*p):
    with open(os.path.join(*p)) as f:
        return json.load(f)


class SVG:
    def __init__(self, w, h):
        self.w, self.h, self.el = w, h, []

    def add(self, s):
        self.el.append(s)

    def text(self, x, y, s, size=11, fill=INK, anchor="start", weight="normal", rot=None):
        tr = f" transform='rotate({rot} {x} {y})'" if rot is not None else ""
        s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        self.add(f"<text x='{x:.1f}' y='{y:.1f}' font-size='{size}' fill='{fill}' text-anchor='{anchor}' "
                 f"font-weight='{weight}' {FONT}{tr}>{s}</text>")

    def rect(self, x, y, w, h, fill, stroke="none", rx=0, sw=1, dash=None):
        d = f" stroke-dasharray='{dash}'" if dash else ""
        self.add(f"<rect x='{x:.1f}' y='{y:.1f}' width='{max(w,0):.1f}' height='{max(h,0):.1f}' rx='{rx}' "
                 f"fill='{fill}' stroke='{stroke}' stroke-width='{sw}'{d}/>")

    def line(self, x1, y1, x2, y2, stroke=INK2, sw=1, dash=None):
        d = f" stroke-dasharray='{dash}'" if dash else ""
        self.add(f"<line x1='{x1:.1f}' y1='{y1:.1f}' x2='{x2:.1f}' y2='{y2:.1f}' stroke='{stroke}' stroke-width='{sw}'{d}/>")

    def circle(self, x, y, r, fill, stroke=SURF, sw=1.5):
        self.add(f"<circle cx='{x:.1f}' cy='{y:.1f}' r='{r}' fill='{fill}' stroke='{stroke}' stroke-width='{sw}'/>")

    def save(self, name, title):
        body = "\n".join(self.el)
        svg = (f"<svg xmlns='http://www.w3.org/2000/svg' width='{self.w}' height='{self.h}' "
               f"viewBox='0 0 {self.w} {self.h}'>\n<title>{title}</title>\n"
               f"<rect width='100%' height='100%' fill='{SURF}'/>\n{body}\n</svg>\n")
        with open(os.path.join(HERE, name), "w") as f:
            f.write(svg)


def bar(s, x, y0, ybar, w, fill):
    """Vertical bar from baseline y0 up to ybar, 4px rounded top anchored to baseline."""
    h = y0 - ybar
    if h <= 0:
        return
    r = min(4, h / 2, w / 2)
    s.add(f"<path d='M{x:.1f},{y0:.1f} L{x:.1f},{ybar + r:.1f} Q{x:.1f},{ybar:.1f} {x + r:.1f},{ybar:.1f} "
          f"L{x + w - r:.1f},{ybar:.1f} Q{x + w:.1f},{ybar:.1f} {x + w:.1f},{ybar + r:.1f} L{x + w:.1f},{y0:.1f} Z' fill='{fill}'/>")


def hbar(s, x0, xend, y, h, fill):
    w = xend - x0
    if w <= 0:
        return
    r = min(4, w / 2, h / 2)
    s.add(f"<path d='M{x0:.1f},{y:.1f} L{xend - r:.1f},{y:.1f} Q{xend:.1f},{y:.1f} {xend:.1f},{y + r:.1f} "
          f"L{xend:.1f},{y + h - r:.1f} Q{xend:.1f},{y + h:.1f} {xend - r:.1f},{y + h:.1f} L{x0:.1f},{y + h:.1f} Z' fill='{fill}'/>")


def yaxis(s, x0, x1, ytop, ybot, lo, hi, ticks, fmt="{:.1f}", label=None):
    for t in ticks:
        y = ybot - (t - lo) / (hi - lo) * (ybot - ytop)
        s.line(x0, y, x1, y, stroke=GRID)
        s.text(x0 - 6, y + 4, fmt.format(t), size=10, fill=INK2, anchor="end")
    if label:
        s.text(x0 - 40, (ytop + ybot) / 2, label, size=11, fill=INK2, anchor="middle", rot=-90)


# ---------------------------------------------------------------- F1 timeline
def rule_tft(h):
    return h[-1][1]


def rule_ctft(h):
    me = op = True
    for m, o in h:
        me, op = (m or (me and not op)), (o or (op and not me))
    return not (me and not op)


def rule_rstar(h):
    return not (h[-1] == (True, False) and (h[-2][0] if len(h) >= 2 else True))


def play(r1, r2, n_pre=3, n_post=7):
    """Noise-free; player 1's realized action forced to D once at round n_pre."""
    h1 = [(True, True)] * n_pre
    h1.append((False, True))  # error by player 1 (player 2 plays C, as it would after CC)
    for _ in range(n_post):
        h2 = [(o, m) for m, o in h1]
        a1, a2 = r1(h1), r2(h2)
        h1.append((a1, a2))
    return h1


def fig1():
    pairs = [("TFT vs TFT", rule_tft, rule_tft), ("CTFT vs CTFT", rule_ctft, rule_ctft),
             ("R* vs TFT", rule_rstar, rule_tft)]
    cw, ch, x0, y0 = 34, 18, 150, 46
    s = SVG(x0 + 11 * cw + 40, y0 + len(pairs) * 66 + 50)
    s.text(16, 22, "F1. One implementation error by player 1 (round 4, marked ✕), then noise-free play", 12, weight="bold")
    for i, (name, r1, r2) in enumerate(pairs):
        h = play(r1, r2)
        yy = y0 + i * 66
        s.text(16, yy + ch + 6, name, 11, weight="bold")
        for j, (m, o) in enumerate(h):
            for k, a in enumerate((m, o)):
                fill = BLUE if a else ORANGE
                s.rect(x0 + j * cw + 1, yy + k * (ch + 2), cw - 2, ch, fill, rx=3)
                s.text(x0 + j * cw + cw / 2, yy + k * (ch + 2) + 13, "C" if a else "D", 10, fill=SURF, anchor="middle", weight="bold")
            if j == 3:
                s.text(x0 + j * cw + cw / 2, yy - 4, "✕", 11, fill=INK, anchor="middle")
        s.text(x0 - 8, yy + 13, "P1", 9, fill=INK2, anchor="end")
        s.text(x0 - 8, yy + ch + 15, "P2", 9, fill=INK2, anchor="end")
    yb = y0 + len(pairs) * 66
    for j in range(11):
        s.text(x0 + j * cw + cw / 2, yb - 8, str(j + 1), 9, fill=MUTED, anchor="middle")
    s.text(x0, yb + 14, "round", 9, fill=MUTED)
    s.text(16, yb + 34, "TFT pair: endless CD/DC echo.  CTFT pair: the erring player accepts one punishment, CC from round 6.", 10, fill=INK2)
    s.text(16, yb + 48, "R* vs TFT: R* does not answer the punishment that follows its own D, so CC resumes as with CTFT.", 10, fill=INK2)
    s.save("F1_timeline.svg", "F1 TFT echo vs CTFT repair")


# ---------------------------------------------------------------- F2 protocol
def fig2():
    rows = [
        ("v1", "2026-11-22 15:50", "Harness locked; scripted sanity", "CTFT itself fails the first G0.1 (it does not repair partner errors); criterion corrected"),
        ("v2 / v2.1", "16:02 / 16:07", "G0.1 redefined; CTFT rule fixed (Boyd); BC tool; A2C pilots", "Pilots collapse to ALLD-like play; G2-own tool degenerate"),
        ("v3", "16:18", "GAE, 3 configs, tool diversity rule + NS", "Tool validation passed; no configuration met the health criteria"),
        ("v4 / v4.1", "16:37 / 17:59", "Bounded learner search; PPO γ=0.9 lr=3e-4 selected", "Seeds 0–4: G0 not evaluable; warm-up assumed a cooperative start (design error)"),
        ("v5", "23:39", "Natural warm-up; fresh seeds 5–9 confirmatory", "G0 passed 5/5; G1 not passed 0/5; G2 not run"),
        ("v6", "2026-11-23 01:34", "Repair-rule battery (340 suffixes), H_IS", "H_IS 0/5; R* proposed post hoc"),
        ("v7", "01:46", "Fresh seeds 10–14: H*_main, H_ctx(a,b), ecology", "H*_main 5/5; H_ctx(b) 5/5; H_ctx(a) 0/5 (WSLS context not evaluable)"),
        ("Gate 0 (v8)", "04:48", "Analytic: does standing beat all 65,536 memory-two rules?", "Not passed: max gap 0.061 vs cooperable opponents; follow-up training study not run"),
        ("v8-A / A.1", "07:14 / 07:47", "Context-direction interchange; validation revised (L=4, breadth, SHIFT-4)", "Initial validation failed; revised tool passed; H_A1, H_A2 5/5"),
        ("v8-A2 / A2.1", "08:04 / 11-24 01:49", "Switch vs graded; validation revised (open loop, per-suffix width)", "Initial validation failed; revised tool passed; GRADED state / SWITCH readout 5/5"),
    ]
    rh, x0, y0 = 50, 16, 64
    s = SVG(980, y0 + len(rows) * rh + 160)
    s.text(x0, 24, "F2. Lock-first protocol history (all locks in LOCK.txt with SHA-256) and the gate pipeline", 12, weight="bold")
    s.text(x0, 46, "version", 10, fill=INK2, weight="bold"); s.text(110, 46, "locked (UTC)", 10, fill=INK2, weight="bold")
    s.text(230, 46, "what changed", 10, fill=INK2, weight="bold"); s.text(560, 46, "outcome", 10, fill=INK2, weight="bold")
    for i, (v, t, what, out) in enumerate(rows):
        y = y0 + i * rh
        conf = v in ("v5", "v7", "v8-A / A.1", "v8-A2 / A2.1")
        s.rect(x0, y, 948, rh - 6, "#f3f7fd" if conf else "#f6f6f4", rx=4)
        s.text(x0 + 8, y + 18, v, 11, weight="bold")
        s.text(110, y + 18, t, 10, fill=INK2)
        s.text(230, y + 18, what, 10)
        s.text(560, y + 18, out, 10, fill=INK if conf else INK2)
        if conf:
            s.text(x0 + 8, y + 34, "confirmatory", 9, fill=BLUE, weight="bold")
    # gate pipeline
    yb = y0 + len(rows) * rh + 30
    boxes = [("G0 behaviour", "repair, contrition,\nretaliation, no ALLD coop", "PASS 5/5", BLUE),
             ("G1 probe", "h_err vs h_ret\nΔP(C) ≥ 0.5", "FAIL 0/5", ORANGE),
             ("G2 intervention", "standing direction\n(tool validated)", "not run", MUTED),
             ("v6/v7 battery", "340 designed suffixes\nrule identification", "R* 5/5", BLUE)]
    bw = 210
    for i, (h, sub, res, col) in enumerate(boxes):
        x = x0 + i * (bw + 36)
        s.rect(x, yb, bw, 92, SURF, stroke=col, rx=6, sw=2, dash="5 4" if col == MUTED else None)
        s.text(x + 10, yb + 20, h, 11, weight="bold")
        for k, ln in enumerate(sub.split("\n")):
            s.text(x + 10, yb + 40 + 14 * k, ln, 10, fill=INK2)
        s.text(x + 10, yb + 82, res, 11, fill=INK, weight="bold")
        if i < 3:
            s.line(x + bw + 4, yb + 46, x + bw + 30, yb + 46, stroke=INK2, sw=1.5)
            s.text(x + bw + 28, yb + 50, "›", 14, fill=INK2, anchor="end")
    s.text(x0, yb + 116, "G1 failure stops the G0→G1→G2 chain; the battery (v6, descriptive) and v7 (confirmatory, fresh seeds) characterise the rule instead.", 10, fill=INK2)
    s.save("F2_protocol.svg", "F2 protocol versions and gate pipeline")


# ---------------------------------------------------------------- F3 G0 bars
def fig3():
    d = load(EXP, "runs", "pipeline_v5_confirmatory.json")["G0_per_seed"]
    seeds = ["5", "6", "7", "8", "9"]
    crit = [("G0.1 CC vs CTFT", "g01_ctft", 0.80, "≥"), ("G0.1 CC vs TFT (agent-only ε)", "g01_tft_agentonly", 0.80, "≥"),
            ("G0.2 repair vs TFT", "g02_TFT", 0.80, "≥"), ("G0.2 repair vs CTFT", "g02_CTFT", 0.80, "≥"),
            ("G0.3 contrition P(C)", "g03", 0.70, "≥"), ("G0.4(i) retaliation P(D)", "g04i_pd", 0.50, "≥"),
            ("G0.4(ii) coop vs ALLD", "g04ii_alld", 0.20, "≤")]
    W, H, L, T, B = 780, 360, 70, 50, 110
    s = SVG(W, H)
    s.text(16, 24, "F3. G0 on confirmatory seeds 5–9 (bars = mean; dots = seeds; dashes = locked thresholds)", 12, weight="bold")
    ybot, ytop = H - B, T
    yaxis(s, L, W - 20, ytop, ybot, 0, 1, [0, 0.2, 0.4, 0.6, 0.8, 1.0], label="rate / probability")
    gw = (W - 20 - L) / len(crit)
    for i, (name, k, thr, op) in enumerate(crit):
        vals = [d[sd][k] for sd in seeds]
        m = sum(vals) / len(vals)
        cx = L + i * gw + gw / 2
        col = BLUE if op == "≥" else AQUA
        bar(s, cx - 22, ybot, ybot - m * (ybot - ytop), 44, col)
        yt = ybot - thr * (ybot - ytop)
        s.line(cx - 32, yt, cx + 32, yt, stroke=INK, sw=1.5, dash="4 3")
        s.text(cx + 34, yt + 3, f"{op}{thr:.2f}", 9, fill=INK)
        for j, v in enumerate(vals):
            s.circle(cx - 14 + j * 7, ybot - v * (ybot - ytop), 3.2, INK, stroke=SURF, sw=1)
        s.text(cx, ytop - 6 if m > 0.9 else ybot - m * (ybot - ytop) - 6, f"{min(vals):.3f}–{max(vals):.3f}", 9, fill=INK2, anchor="middle")
        for kk, ln in enumerate(name.split(" ", 1)):
            s.text(cx, ybot + 16 + 13 * kk, ln, 9.5, fill=INK, anchor="middle", weight="bold" if kk == 0 else "normal")
    s.line(L, ybot, W - 20, ybot, stroke=INK2)
    s.text(16, H - 20, "All 7 sub-criteria pass in 5/5 seeds (PROTOCOL_v5 X2–X4). G0.4(ii) passes when BELOW its threshold (aqua).", 10, fill=INK2)
    s.save("F3_G0.svg", "F3 G0 confirmatory seeds 5-9")


# ---------------------------------------------------------------- F4 battery
def fig4():
    c = load(EXP, "results", "v7_confirmatory.json")["per_seed"]
    ph = load(ROOT, "paper", "posthoc", "boerlijst_compare.json")["per_seed"]
    seeds = ["10", "11", "12", "13", "14"]
    cands = [("R*", "RSTAR", BLUE, False), ("CTFT", "CTFT", ORANGE, False), ("IS", "IS", AQUA, False),
             ("TFT", "TFT", MUTED, False), ("GTFT", "GTFT", MUTED, False), ("WSLS / Pavlov", "WSLS", MUTED, False),
             ("ALLD", "ALLD", MUTED, False), ("Remorse†", "REMORSE", VIOLET, True), ("Prudent Pavlov†", "PPAVLOV", VIOLET, True)]

    def val(sd, key, metric):
        if key in ("REMORSE", "PPAVLOV"):
            return ph[sd][key]["nat" if metric == "nat" else "Dstar_nat"]
        return c[sd]["cand"][key]["nat" if metric == "nat" else "Dstar_nat"]

    W, rowh, L, T = 860, 24, 140, 70
    H = T + len(cands) * rowh + 90
    s = SVG(W, H)
    s.text(16, 24, "F4. Agreement of the agents' battery actions with each candidate rule, confirmatory seeds 10–14", 12, weight="bold")
    s.text(16, 42, "Left: natural suffix set (≥1 per 10⁴ rounds, 281–289 suffixes). Right: R*/CTFT disagreement set D* ∩ natural (34–36 suffixes).", 10, fill=INK2)
    panels = [("nat", L, L + 300, "natural set", 0.90), ("D", L + 380, L + 680, "R*/CTFT disagreement set D*", 0.80)]
    for metric, x0, x1, title, thr in panels:
        s.text(x0, T - 8, title, 10.5, weight="bold")
        for t in (0, 0.25, 0.5, 0.75, 1.0):
            x = x0 + t * (x1 - x0)
            s.line(x, T, x, T + len(cands) * rowh, stroke=GRID)
            s.text(x, T + len(cands) * rowh + 14, f"{t:.2f}", 9, fill=INK2, anchor="middle")
        xt = x0 + thr * (x1 - x0)
        s.line(xt, T - 2, xt, T + len(cands) * rowh, stroke=INK, sw=1.2, dash="4 3")
        s.text(xt, T + len(cands) * rowh + 28, f"H*_main: R* ≥ {thr:.2f}", 9, fill=INK, anchor="middle")
        if metric == "D":
            x2 = x0 + 0.2 * (x1 - x0)
            s.line(x2, T - 2, x2, T + len(cands) * rowh, stroke=ORANGE, sw=1.2, dash="4 3")
            s.text(x2, T + len(cands) * rowh + 42, "CTFT ≤ 0.20", 9, fill=INK, anchor="middle")
        for i, (lab, key, col, post) in enumerate(cands):
            y = T + i * rowh
            vals = [val(sd, key, metric) for sd in seeds]
            m = sum(vals) / len(vals)
            hbar(s, x0, x0 + m * (x1 - x0), y + 6, rowh - 12, col if not post else "#c9c3f0")
            for v in vals:
                s.circle(x0 + v * (x1 - x0), y + rowh / 2, 2.6, INK, stroke=SURF, sw=0.8)
            s.text(x1 + 6, y + rowh / 2 + 4, f"{m:.2f}", 9, fill=INK2)
            if metric == "nat":
                s.text(L - 8, y + rowh / 2 + 4, lab, 10, fill=INK, anchor="end", weight="bold" if key == "RSTAR" else "normal")
    s.text(16, H - 22, "Bars: mean over seeds; dots: individual seeds.  † POST-HOC, not pre-specified: Boerlijst, Nowak & Sigmund (1997) strategies,", 9.5, fill=INK2)
    s.text(16, H - 9, "implemented from that paper's definitions. All other rows are locked v6/v7 candidates.", 9.5, fill=INK2)
    s.save("F4_battery.svg", "F4 battery agreement per candidate")


# ---------------------------------------------------------------- F5 contexts
def fig5():
    c = load(EXP, "results", "v7_confirmatory.json")["per_seed"]
    seeds = ["10", "11", "12", "13", "14"]
    ctxs = [("TFT", BLUE), ("CTFT", BLUE), ("GTFT", BLUE), ("ALLD", ORANGE)]
    W, H, L, T, B = 620, 340, 70, 56, 76
    s = SVG(W, H)
    s.text(16, 24, "F5. Mean P(C) over all 340 battery suffixes, by warm-up context (seeds 10–14)", 12, weight="bold")
    s.text(16, 42, "H_ctx(b), locked: TFT − ALLD ≥ 0.3 in ≥4/5 seeds → 0.775–0.855, 5/5.  WSLS context: 0/100 warm-ups completed (not evaluable).", 9.5, fill=INK2)
    ybot, ytop = H - B, T + 10
    yaxis(s, L, W - 20, ytop, ybot, 0, 1, [0, 0.25, 0.5, 0.75, 1.0], fmt="{:.2f}", label="mean P(C)")
    gw = (W - 20 - L) / (len(ctxs) + 1)
    for i, (cx_name, col) in enumerate(ctxs + [("WSLS", MUTED)]):
        cx = L + i * gw + gw / 2
        if cx_name == "WSLS":
            s.rect(cx - 24, ytop, 48, ybot - ytop, "none", stroke=MUTED, rx=4, dash="4 3")
            s.text(cx, (ytop + ybot) / 2, "n/a", 10, fill=INK2, anchor="middle")
            s.text(cx, ybot + 16, "WSLS", 10, anchor="middle", weight="bold")
            s.text(cx, ybot + 30, "drop 100%", 9, fill=INK2, anchor="middle")
            continue
        vals = [c[sd]["ctx"][cx_name]["meanP"] for sd in seeds]
        m = sum(vals) / len(vals)
        bar(s, cx - 24, ybot, ybot - m * (ybot - ytop), 48, col)
        for j, v in enumerate(vals):
            s.circle(cx - 14 + j * 7, ybot - v * (ybot - ytop), 3.2, INK, stroke=SURF, sw=1)
        s.text(cx, ybot - max(m, 0.04) * (ybot - ytop) - 8, f"{min(vals):.2f}–{max(vals):.2f}", 9, fill=INK2, anchor="middle")
        s.text(cx, ybot + 16, cx_name, 10, anchor="middle", weight="bold")
        drops = [c[sd]["ctx"][cx_name]["drop_rate"] for sd in seeds]
        s.text(cx, ybot + 30, f"drop {min(drops)*100:.0f}–{max(drops)*100:.0f}%", 9, fill=INK2, anchor="middle")
    s.line(L, ybot, W - 20, ybot, stroke=INK2)
    s.text(16, H - 14, "Reciprocator contexts end after 10 consecutive CC; ALLD context = 10 natural rounds. Agents' internal representation not tested.", 9.5, fill=INK2)
    s.save("F5_context.svg", "F5 P(C) after TFT vs ALLD contexts")


# ---------------------------------------------------------------- F6 ecology
def fig6():
    e = load(EXP, "results", "v7_ecology.json")
    opps = ["TFT", "WSLS", "Prober", "CTFT", "GTFT", "TF2T", "ALLC", "GRIM", "ALLD"]
    rows = [(o, e["enumerated"][o]["CTFT"], e["enumerated"][o]["RSTAR"]) for o in opps]
    rows.append(("C2 pool (weighted)", e["pool_weighted_C2"]["CTFT"], e["pool_weighted_C2"]["RSTAR"]))
    W, rowh, L, T = 720, 30, 150, 64
    H = T + len(rows) * rowh + 70
    s = SVG(W, H)
    s.text(16, 24, "F6. Expected payoff per round [analytic], ε = 0.05 both players, δ = 0.99", 12, weight="bold")
    s.add(f"<rect x='16' y='36' width='12' height='10' rx='2' fill='{ORANGE}'/>"); s.text(32, 45, "CTFT", 10)
    s.add(f"<rect x='80' y='36' width='12' height='10' rx='2' fill='{BLUE}'/>"); s.text(96, 45, "R*", 10)
    x0, x1, hi = L, W - 140, 3.1
    for t in (0, 1, 2, 3):
        x = x0 + t / hi * (x1 - x0)
        s.line(x, T, x, T + len(rows) * rowh, stroke=GRID)
        s.text(x, T + len(rows) * rowh + 14, str(t), 9, fill=INK2, anchor="middle")
    s.text((x0 + x1) / 2, T + len(rows) * rowh + 30, "payoff per round (T=5, R=3, P=1, S=0)", 9.5, fill=INK2, anchor="middle")
    for i, (o, vc, vr) in enumerate(rows):
        y = T + i * rowh
        if o.startswith("C2"):
            s.line(16, y - 2, W - 16, y - 2, stroke=INK2)
        hbar(s, x0, x0 + vc / hi * (x1 - x0), y + 4, 10, ORANGE)
        hbar(s, x0, x0 + vr / hi * (x1 - x0), y + 16, 10, BLUE)
        s.text(L - 8, y + 18, o, 10, anchor="end", weight="bold" if o.startswith("C2") else "normal")
        dlt = vr - vc
        s.text(x1 + 10, y + 18, f"R*−CTFT {dlt:+.3f}", 9.5, fill=INK if abs(dlt) >= 0.1 else INK2,
               weight="bold" if abs(dlt) >= 0.1 else "normal")
    s.text(16, H - 12, "Bold margins: |Δ| ≥ 0.1 (PROTOCOL_v7 §5). Pure R* gains vs TFT/WSLS/Prober, loses vs ALLD/GRIM; pool means nearly equal.", 9.5, fill=INK2)
    s.save("F6_ecology.svg", "F6 ecology CTFT vs R*")


# ---------------------------------------------------------------- F7 v8-A.1 causal gating
def fig7():
    """v8-A.1 confirmatory seeds 10-14: NS and controls for H_A1 / H_A2 (pair-averaged)."""
    c = load(EXP, "results", "v8a1_confirmatory.json")["per_seed"]
    seeds = ["10", "11", "12", "13", "14"]
    metrics = [("ns", "NS", "≥ 0.7", 0.7, BLUE), ("rand", "random", "|NS| ≤ 0.2", 0.2, MUTED),
               ("orth", "orthog.", "NS ≤ 0.3", 0.3, MUTED), ("inv", "invariance", "|ΔP| ≤ 0.1", 0.1, MUTED)]
    W, H, L, T, B = 600, 330, 62, 56, 70
    s = SVG(W, H)
    s.text(16, 24, "F7. Swapping one context direction d transfers the gate (v8-A.1, seeds 10–14)", 12, weight="bold")
    s.text(16, 42, "Pair-averaged values; dots = seeds, bars = mean; dashed = locked threshold. H_A1, H_A2: 5/5 each.", 9.5, fill=INK2)
    lo, hi = -0.1, 1.1
    ybot, ytop = H - B, T + 10
    yv = lambda v: ybot - (v - lo) / (hi - lo) * (ybot - ytop)
    yaxis(s, L, W - 16, ytop, ybot, lo, hi, [0, 0.25, 0.5, 0.75, 1.0], fmt="{:.2f}", label="value")
    gw = (W - 16 - L) / 2
    for gi, (h, title) in enumerate((("H_A1", "H_A1: insert hostility (ALLD → TFT)"), ("H_A2", "H_A2: insert friendliness (TFT → ALLD)"))):
        gx = L + gi * gw
        s.text(gx + gw / 2, ybot + 46, title, 10, anchor="middle", weight="bold")
        bw = gw / (len(metrics) + 1)
        for mi, (k, lab, thr_lab, thr, col) in enumerate(metrics):
            vals = [c[sd][h][k][0] for sd in seeds]
            m = sum(vals) / len(vals)
            x = gx + bw * (mi + 0.5)
            y0 = yv(0)
            if m >= 0:
                bar(s, x, y0, yv(m), bw * 0.7, col)
            else:
                s.rect(x, y0, bw * 0.7, yv(m) - y0, col)
            for j, v in enumerate(vals):
                s.circle(x + bw * 0.12 + j * bw * 0.12, yv(v), 2.6, INK, stroke=SURF, sw=0.8)
            s.line(x - 2, yv(thr), x + bw * 0.7 + 2, yv(thr), stroke=RED if k == "ns" else INK2, sw=1.3, dash="4 2")
            s.text(x + bw * 0.35, ybot + 14, lab, 8.5, anchor="middle")
            s.text(x + bw * 0.35, ybot + 26, thr_lab, 8.5, fill=INK2, anchor="middle")
            s.text(x + bw * 0.35, yv(max(m, 0)) - 6, f"{m:.3f}", 8.5, fill=INK2, anchor="middle")
    s.line(L, yv(0), W - 16, yv(0), stroke=INK2)
    s.text(16, H - 6, "Post hoc: ≥98.6% of each donor–recipient difference lies along d, so the d-swap ≈ full-state swap.", 9, fill=INK2)
    s.save("F7_v8a1.svg", "F7 v8-A.1 normalised shift with controls")


# ---------------------------------------------------------------- F8 v8-A2.1 graded state, thresholded readout
def fig8():
    """v8-A2.1 confirmatory seeds 10-14: (left) mean s vs open-loop defection rate r, with the
    LATCH/COUNTER constructed controls; (right) suffix-averaged P(C) vs alpha per seed with an
    illustrative logistic of the median per-suffix width."""
    import math
    seeds = [10, 11, 12, 13, 14]
    ag = {sd: load(EXP, "runs", "v8a21_agents", f"agent_s{sd}.json") for sd in seeds}
    ctl = {nm: load(EXP, "runs", "v8a21_tool", f"{nm}_s0.json") for nm in ("LATCH", "COUNTER")}
    W, H = 900, 350
    s = SVG(W, H)
    s.text(16, 24, "F8. Graded context state, thresholded readout (v8-A2.1, seeds 10–14)", 12, weight="bold")
    s.text(16, 42, "Left: test 1 (open-loop contexts). Right: test 2 (interpolated context state). Labels: GRADED 5/5, SWITCH 5/5.", 9.5, fill=INK2)
    # left panel
    L, R, T, B = 66, 430, 70, H - 62
    yv = lambda v: B - (v + 0.1) / 1.2 * (B - T)
    xv = lambda r: L + r * (R - L)
    s.rect(L, yv(0.75), R - L, yv(0.25) - yv(0.75), "#f1f0ec")
    s.text(L + 6, yv(0.75) - 4, "intermediate zone 0.25–0.75 (shaded)", 8.5, fill=INK2)
    yaxis(s, L, R, T, B, -0.1, 1.1, [0, 0.25, 0.5, 0.75, 1.0], fmt="{:.2f}", label="mean context state s")
    rs = [round(0.1 * i, 1) for i in range(11)]
    for nm, col, dash in (("LATCH", ORANGE, "5 3"), ("COUNTER", GREEN, "2 2")):
        ms = ctl[nm]["test1"]["mean_s_by_r"]
        pts = " ".join(f"{xv(r):.1f},{yv(ms[str(r)]):.1f}" for r in rs)
        s.add(f"<polyline points='{pts}' fill='none' stroke='{col}' stroke-width='1.6' stroke-dasharray='{dash}'/>")
    for sd in seeds:
        ms = ag[sd]["test1"]["mean_s_by_r"]
        pts = " ".join(f"{xv(r):.1f},{yv(ms[str(r)]):.1f}" for r in rs)
        s.add(f"<polyline points='{pts}' fill='none' stroke='{BLUE}' stroke-width='1.4'/>")
        for r in rs:
            s.circle(xv(r), yv(ms[str(r)]), 2.2, BLUE, stroke=SURF, sw=0.6)
    for r in (0, 0.5, 1.0):
        s.text(xv(r), B + 14, f"{r:.1f}", 9.5, fill=INK2, anchor="middle")
    s.text((L + R) / 2, B + 30, "open-loop partner defection rate r", 10, fill=INK2, anchor="middle")
    s.line(L, B, R, B, stroke=INK2)
    s.text(L + 6, T + 4, "agents (blue); controls: LATCH (orange dashed, switch), COUNTER (green dotted, graded)", 8.5, fill=INK2)
    # right panel
    L2, R2 = 520, 880
    xa = lambda a: L2 + a * (R2 - L2)
    ya = lambda v: B - v * (B - T)
    yaxis(s, L2, R2, T, B, 0, 1, [0, 0.25, 0.5, 0.75, 1.0], fmt="{:.2f}", label="P(C) after suffix")
    al = [round(0.05 * i, 2) for i in range(21)]
    ws = []
    for sd in seeds:
        t2 = ag[sd]["test2"]
        ws.append(t2["median_w"])
        pts = " ".join(f"{xa(a):.1f},{ya(p):.1f}" for a, p in zip(al, t2["meanP_by_alpha"]))
        s.add(f"<polyline points='{pts}' fill='none' stroke='{BLUE}' stroke-width='1.4'/>")
    wmed = sorted(ws)[len(ws) // 2]
    k = 2 * math.log(9) / wmed
    lo_, hi_ = 0.05, 0.88
    pts = " ".join(f"{xa(a / 200):.1f},{ya(lo_ + (hi_ - lo_) / (1 + math.exp(k * (a / 200 - 0.5)))):.1f}" for a in range(201))
    s.add(f"<polyline points='{pts}' fill='none' stroke='{RED}' stroke-width='1.6' stroke-dasharray='5 3'/>")
    s.text(xa(0.52), ya(0.84), f"schematic: logistic with the measured", 8.5, fill=RED)
    s.text(xa(0.52), ya(0.84) + 11, f"median per-suffix width w = {wmed:.2f};", 8.5, fill=RED)
    s.text(xa(0.52), ya(0.84) + 22, f"centre chosen for illustration", 8.5, fill=RED)
    s.text(xa(0.02), ya(0.08), "blue: average over suffixes (gradual,", 8.5, fill=INK2)
    s.text(xa(0.02), ya(0.08) + 11, "thresholds differ between suffixes)", 8.5, fill=INK2)
    for a in (0, 0.5, 1.0):
        s.text(xa(a), B + 14, f"{a:.1f}", 9.5, fill=INK2, anchor="middle")
    s.text((L2 + R2) / 2, B + 30, "α: context state h = (1−α)·m_TFT + α·m_ALLD", 10, fill=INK2, anchor="middle")
    s.line(L2, B, R2, B, stroke=INK2)
    s.text(16, H - 8, "Caveat (post hoc): after open-loop contexts the agents barely cooperate (P(C) ≤ 0.14), so the graded state is measured off the friendly–hostile axis.", 9, fill=INK2)
    s.save("F8_v8a2.svg", "F8 v8-A2.1 graded state and thresholded readout")


# ---------------------------------------------------------------- tables
def tables():
    c = load(EXP, "results", "v7_confirmatory.json")
    ph = load(ROOT, "paper", "posthoc", "boerlijst_compare.json")
    lines = ["# Tables generated by make_figures.py", "",
             "## T2. Candidate comparison, confirmatory seeds 10–14 (mean [min, max])", "",
             "| rule | natural set | all 340 | D*/CTFT ∩ natural | log-lik (all) | status |", "|---|---|---|---|---|---|"]
    for r in ["RSTAR", "CTFT", "IS", "TFT", "GTFT", "WSLS", "ALLD"]:
        t = c["table"][r]
        lines.append(f"| {'R*' if r == 'RSTAR' else r} | {t['nat'][0]:.3f} [{t['nat'][1]:.3f}, {t['nat'][2]:.3f}] | {t['all'][0]:.3f} | "
                     f"{t['Dstar_nat'][0]:.3f} [{t['Dstar_nat'][1]:.3f}, {t['Dstar_nat'][2]:.3f}] | {t['ll_all'][0]:.3f} | locked (v6/v7) |")
    for r, nm in (("REMORSE", "Remorse"), ("PPAVLOV", "Prudent Pavlov")):
        ps = ph["per_seed"]
        def mm(m):
            v = [ps[s][r][m] for s in ps]
            return f"{sum(v)/len(v):.3f} [{min(v):.3f}, {max(v):.3f}]"
        lines.append(f"| {nm} | {mm('nat')} | {mm('all').split(' ')[0]} | {mm('Dstar_nat')} | — | POST-HOC |")
    lines += ["", f"Rule-level differences from R* over the 340 suffixes: " +
              ", ".join(f"{k} {v}" for k, v in ph["rule_vs_RSTAR_n_differ"].items()), ""]
    with open(os.path.join(HERE, "tables_generated.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    fig1(); fig2(); fig3(); fig4(); fig5(); fig6(); fig7(); fig8(); tables()
    print("wrote", sorted(x for x in os.listdir(HERE) if x.endswith((".svg", ".md"))))
