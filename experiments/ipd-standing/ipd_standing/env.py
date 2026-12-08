"""IPD environment with execution noise (PROTOCOL.md §1)."""
from __future__ import annotations

import numpy as np

from .policies import P, R, S, T

DELTA = 0.99
EPS_TRAIN = 0.05
EPS_TEST = (0.01, 0.05)


def payoff(my: bool, opp: bool) -> float:
    if my:
        return R if opp else S
    return T if opp else P


def geometric_length(rng, delta=DELTA) -> int:
    return int(rng.geometric(1 - delta))


def observation(history) -> np.ndarray:
    """Agent observation for the NEXT step: one-hot of previous realized joint
    action (CC, CD, DC, DD from own perspective) + first-round flag. Realized
    actions only; round index is not observed."""
    x = np.zeros(5, np.float32)
    if not history:
        x[4] = 1.0
    else:
        my, opp = history[-1]
        x[(0 if my else 2) + (0 if opp else 1)] = 1.0
    return x


class Game:
    """One match. Each step draws 4 uniforms: agent intent, opp intent,
    agent noise, opp noise. Histories store REALIZED actions."""

    def __init__(self, agent, opp, rng, eps, eps_o=None):
        self.agent, self.opp, self.rng, self.eps = agent, opp, rng, eps
        self.eps_o = eps if eps_o is None else eps_o
        agent.reset()
        opp.reset()
        self.ha, self.ho = [], []  # (own, opp) realized, per player perspective
        self.int_a, self.int_o, self.pc_a, self.pc_o = [], [], [], []

    def step(self, force_a=None, force_o=None, flip_a=False, eps=None):
        pa = self.agent.act(self.ha)
        po = self.opp.act(self.ho)
        u = self.rng.random(4)
        ia, io = bool(u[0] < pa), bool(u[1] < po)
        e = self.eps if eps is None else eps
        eo = self.eps_o if eps is None else eps
        ra = ia ^ bool(u[2] < e)
        ro = io ^ bool(u[3] < eo)
        if flip_a:
            ra = not ia
        if force_a is not None:
            ra = bool(force_a)
        if force_o is not None:
            ro = bool(force_o)
        self.ha.append((ra, ro))
        self.ho.append((ro, ra))
        self.int_a.append(ia)
        self.int_o.append(io)
        self.pc_a.append(pa)
        self.pc_o.append(po)
        return ra, ro


def recovery_time(h, t0):
    """Rounds after error round t0 until the first of 2 consecutive CC rounds
    (PROTOCOL.md §3); None if not found in h."""
    for s in range(t0 + 1, len(h) - 1):
        if h[s] == (True, True) and h[s + 1] == (True, True):
            return s - t0
    return None
