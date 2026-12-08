"""A2C per PROTOCOL_v2 C8, with PROTOCOL_v3 V1 (GAE) and V2 (weighted pools,
final-checkpoint health). Logs ONLY training-health quantities: reward per
opponent, policy entropy, value loss, critic explained variance, grad norm."""
from __future__ import annotations

import json
import os
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .env import Game, geometric_length, payoff
from .pools import train_pool

GAMMA, LAMBDA, CAP, BATCH, EPS = 0.99, 0.95, 300, 64, 0.05
ENT0, ENT1, VCOEF, CLIP = 0.01, 0.001, 0.5, 0.5
BUDGET, CKPT_EVERY, DELTA = 10_000_000, 1_000_000, 0.99


class AgentNet(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.gru = nn.GRUCell(5, hidden)
        self.pi = nn.Linear(hidden, 1)
        self.v = nn.Linear(hidden, 1)

    # --- harness / G2 interface (same as BCNet) ---
    def step(self, h, x):
        return self.gru(x, h)

    def p_from_hidden(self, h):
        return torch.sigmoid(self.pi(h)).squeeze(-1)

    def hidden_seq(self, x):  # x (1,T,5) -> (1,T,H)
        h = torch.zeros(x.shape[0], self.gru.hidden_size)
        out = []
        for t in range(x.shape[1]):
            h = self.gru(x[:, t], h)
            out.append(h)
        return torch.stack(out, 1)


def _onehot(ra, ro):
    x = np.zeros((len(ra), 5), np.float32)
    x[np.arange(len(ra)), np.where(ra, 0, 2) + np.where(ro, 0, 1)] = 1.0
    return x


def rollout(net, pool, weights, rng):
    raw_len = rng.geometric(1 - DELTA, size=BATCH)
    L = np.minimum(raw_len, CAP)
    trunc = raw_len > CAP
    oi = rng.choice(len(pool), size=BATCH, p=weights)
    opps = [pool[i][1]() for i in oi]
    for o in opps:
        o.reset()
    ho = [[] for _ in range(BATCH)]
    T = int(L.max())
    h = torch.zeros(BATCH, net.gru.hidden_size)
    x = np.zeros((BATCH, 5), np.float32)
    x[:, 4] = 1.0
    logps, ents, vals = [], [], []
    rews = np.zeros((T, BATCH), np.float32)
    for t in range(T + 1):
        h = net.gru(torch.from_numpy(x), h)
        logit = net.pi(h).squeeze(-1)
        val = net.v(h).squeeze(-1)
        if t == T:
            boot = val.detach().numpy().copy()
            break
        p = torch.sigmoid(logit).detach().numpy()
        ia = rng.random(BATCH) < p
        active = t < L
        po = np.array([opps[i].act(ho[i]) if active[i] else 1.0 for i in range(BATCH)])
        io = rng.random(BATCH) < po
        ra = ia ^ (rng.random(BATCH) < EPS)
        ro = io ^ (rng.random(BATCH) < EPS)
        a = torch.from_numpy(ia.astype(np.float32))
        logps.append(a * F.logsigmoid(logit) + (1 - a) * F.logsigmoid(-logit))
        pt = torch.sigmoid(logit)
        ents.append(-(pt * F.logsigmoid(logit) + (1 - pt) * F.logsigmoid(-logit)))
        vals.append(val)
        for i in range(BATCH):
            if active[i]:
                ho[i].append((bool(ro[i]), bool(ra[i])))
                rews[t, i] = payoff(bool(ra[i]), bool(ro[i]))
        x = _onehot(ra, ro)
    # Truncated envs have L == CAP == T, so V at step T is their bootstrap.
    return dict(L=L, trunc=trunc, oi=oi, logps=torch.stack(logps), ents=torch.stack(ents),
                vals=torch.stack(vals), rews=rews, T=T, boot=boot)


def targets_mc(rews, vd, L, trunc, boot):
    """v2: discounted MC returns (bootstrap only at truncation)."""
    T, B = rews.shape
    R = np.zeros((T, B), np.float32)
    for i in range(B):
        g = boot[i] if trunc[i] else 0.0
        for t in range(L[i] - 1, -1, -1):
            g = rews[t, i] / 5.0 + GAMMA * g
            R[t, i] = g
    return R


def targets_gae(rews, vd, L, trunc, boot):
    """v3 V1: GAE(lambda) advantages; value target = A + V."""
    T, B = rews.shape
    A = np.zeros((T, B), np.float32)
    for i in range(B):
        a = 0.0
        for t in range(L[i] - 1, -1, -1):
            if t == L[i] - 1:
                v_next = boot[i] if trunc[i] else 0.0
            else:
                v_next = vd[t + 1, i]
            d = rews[t, i] / 5.0 + GAMMA * v_next - vd[t, i]
            a = d + GAMMA * LAMBDA * a
            A[t, i] = a
    return A + vd


def train(seed, lr, out_dir, pool=None, weights=None, budget=BUDGET, estimator="gae"):
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    rng = np.random.default_rng([seed, 41])
    pool = pool or train_pool()
    weights = np.full(len(pool), 1 / len(pool)) if weights is None else np.asarray(weights, float)
    names = [n for n, _ in pool]
    net = AgentNet()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    tfun = targets_gae if estimator == "gae" else targets_mc
    steps, upd, next_ckpt = 0, 0, CKPT_EVERY
    log, t_start, t_last, ckpt_times = [], time.time(), time.time(), []
    while steps < budget:
        beta = ENT0 + (ENT1 - ENT0) * min(steps / budget, 1.0)
        ro = rollout(net, pool, weights, rng)
        T, L = ro["T"], ro["L"]
        maskn = (np.arange(T)[:, None] < L[None, :])
        mask = torch.from_numpy(maskn.astype(np.float32))
        vals = ro["vals"]
        vd = vals.detach().numpy()
        tgt_np = tfun(ro["rews"], vd, L, ro["trunc"], ro["boot"])
        tgt = torch.from_numpy(tgt_np)
        adv = (tgt - vals).detach()
        n = mask.sum()
        m = (adv * mask).sum() / n
        sd = torch.sqrt((((adv - m) * mask) ** 2).sum() / n) + 1e-8
        adv = (adv - m) / sd
        pg = -(ro["logps"] * adv * mask).sum() / n
        vloss = (((tgt - vals) ** 2) * mask).sum() / n
        ent = (ro["ents"] * mask).sum() / n
        loss = pg + VCOEF * vloss - beta * ent
        opt.zero_grad()
        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(net.parameters(), CLIP))
        opt.step()
        tv, vv = tgt_np[maskn], vd[maskn]
        ev = float(1 - np.var(tv - vv) / (np.var(tv) + 1e-12))
        steps += int(L.sum())
        upd += 1
        per = defaultdict(lambda: [0.0, 0])
        for i in range(BATCH):
            per[names[ro["oi"][i]]][0] += float(ro["rews"][: L[i], i].sum())
            per[names[ro["oi"][i]]][1] += int(L[i])
        log.append(dict(update=upd, steps=steps, entropy=ent.item(), value_loss=vloss.item(),
                        explained_var=ev, grad_norm=gnorm, beta=beta, per_opp=dict(per)))
        if steps >= next_ckpt or steps >= budget:
            torch.save(net.state_dict(), os.path.join(out_dir, f"ckpt_{min(next_ckpt, budget) // 1_000_000:02d}M.pt"))
            now = time.time()
            ckpt_times.append(dict(steps=steps, wall_s=now - t_start, interval_s=now - t_last))
            t_last = now
            next_ckpt += CKPT_EVERY
            print(f"[seed {seed}] steps {steps} wall {now - t_start:.0f}s ent {ent.item():.3f} ev {ev:.3f}", flush=True)
    torch.save(net.state_dict(), os.path.join(out_dir, "final.pt"))
    json.dump(dict(seed=seed, lr=lr, estimator=estimator, log=log, ckpt_times=ckpt_times),
              open(os.path.join(out_dir, "train_log.json"), "w"))
    return net, log, ckpt_times


def eval_reward(net, opp_cls, seed, k, n_eps=1000, eps=EPS):
    """V2 [added]: final-checkpoint reward per round, stochastic policy."""
    from .bc import GRUPolicy
    rng = np.random.default_rng([seed, 51, k])
    tot = rounds = 0.0
    pol = GRUPolicy(net)
    for _ in range(n_eps):
        g = Game(pol, opp_cls(), rng, eps)
        for _ in range(geometric_length(rng)):
            ra, ro = g.step()
            tot += payoff(ra, ro)
            rounds += 1
    return tot / rounds
