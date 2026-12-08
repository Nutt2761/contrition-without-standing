"""Scripted IPD policies with the harness interface  act(history) -> P(C).

history: list of REALIZED (own, opp) booleans so far (True = C), from the
policy's own perspective. Policies cache incremental state and assume each call
extends the previous history; call reset() before feeding an unrelated history
(the harness does this). Strategy logic for TFT/GTFT/WSLS/CTFT/ALLC/ALLD is the
same as research-records/pre_g0_closure_2026-11-22/ipd_strategies.py.
"""
from __future__ import annotations

T, R, P, S = 5.0, 3.0, 1.0, 0.0
G = min(1 - (T - R) / (R - S), (R - P) / (T - P))  # GTFT generosity = 1/3
OUTCOMES = [(True, True), (True, False), (False, True), (False, False)]  # (own, opp)


class Policy:
    name = "policy"

    def __init__(self):
        self.reset()

    def reset(self):
        self._n = 0
        self._init()

    def _init(self):
        pass

    def _update(self, my: bool, opp: bool, t: int):
        pass

    def _p(self) -> float:
        raise NotImplementedError

    def act(self, history) -> float:
        n = len(history)
        if n < self._n:
            self.reset()
        for t in range(self._n, n):
            my, opp = history[t]
            self._update(bool(my), bool(opp), t)
        self._n = n
        return float(self._p())


class TFT(Policy):
    name = "TFT"

    def _init(self):
        self.lo = True

    def _update(self, my, opp, t):
        self.lo = opp

    def _p(self):
        return 1.0 if self.lo else 0.0


class GTFT(TFT):
    name = "GTFT"

    def _p(self):
        return 1.0 if self.lo else G


class WSLS(Policy):
    name = "WSLS"

    def _init(self):
        self.lm = self.lo = True

    def _update(self, my, opp, t):
        self.lm, self.lo = my, opp

    def _p(self):
        return 1.0 if self.lm == self.lo else 0.0


def standing_update(me, op, my, opp):
    """PROTOCOL_v2 C6 (Boyd 1989): cooperator -> good; defector -> good iff it
    was good AND the other was bad before the round; otherwise bad."""
    return (my or (me and not op)), (opp or (op and not me))


def standing_update_v1(me, op, my, opp):
    """PROTOCOL v1 rule (kept only for regression vs pre_g0 REPORT.md)."""
    return (my or not op), (opp or not me)


class CTFT(Policy):
    """Standing-based contrite TFT, PROTOCOL_v2 C6 rule. D iff own good and opp bad."""
    name = "CTFT"
    _rule = staticmethod(standing_update)

    def _init(self):
        self.me = self.op = True  # True = good standing

    def _update(self, my, opp, t):
        self.me, self.op = self._rule(self.me, self.op, my, opp)

    def _p(self):
        return 0.0 if (self.me and not self.op) else 1.0


class CTFT_v1(CTFT):
    """v1 standing rule; same name so regression keys match REPORT.md."""
    name = "CTFT"
    _rule = staticmethod(standing_update_v1)


class ALLC(Policy):
    name = "ALLC"

    def _p(self):
        return 1.0


class ALLD(Policy):
    name = "ALLD"

    def _p(self):
        return 0.0


class TF2T(Policy):
    """Defects iff the opponent defected in both of the last two rounds."""
    name = "TF2T"

    def _init(self):
        self.o1 = self.o2 = True

    def _update(self, my, opp, t):
        self.o2, self.o1 = self.o1, opp

    def _p(self):
        return 0.0 if (not self.o1 and not self.o2) else 1.0


class GRIM(Policy):
    name = "GRIM"

    def _init(self):
        self.triggered = False

    def _update(self, my, opp, t):
        if not opp:
            self.triggered = True

    def _p(self):
        return 0.0 if self.triggered else 1.0


class RandomP(Policy):
    def __init__(self, p=0.5):
        self.pc = p
        self.name = f"Random({p})"
        super().__init__()

    def _p(self):
        return self.pc


class Alternator(Policy):
    name = "Alternator"

    def _p(self):
        return 1.0 if self._n % 2 == 0 else 0.0


class Prober(Policy):
    """Axelrod-Python Prober (Li 2011): D, C, C; then defect forever if the
    opponent cooperated in rounds 2 and 3, otherwise TFT."""
    name = "Prober"

    def _init(self):
        self.opp_hist = []

    def _update(self, my, opp, t):
        if t < 3:
            self.opp_hist.append(opp)
        self.lo = opp

    def _p(self):
        n = self._n
        if n == 0:
            return 0.0
        if n in (1, 2):
            return 1.0
        if self.opp_hist[1] and self.opp_hist[2]:
            return 0.0
        return 1.0 if self.lo else 0.0


class MemoryOne(Policy):
    """p = (P(C|CC), P(C|CD), P(C|DC), P(C|DD)) with outcomes (own, opp);
    first-round P(C) = p_CC."""

    def __init__(self, p, name=None):
        self.vec = tuple(float(x) for x in p)
        self.name = name or "M1(" + ",".join(f"{x:.2f}" for x in self.vec) + ")"
        super().__init__()

    def _init(self):
        self.last = None

    def _update(self, my, opp, t):
        self.last = (my, opp)

    def _p(self):
        return self.vec[0] if self.last is None else self.vec[OUTCOMES.index(self.last)]
