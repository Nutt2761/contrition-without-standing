"""PROTOCOL_v4 W1 learner: A2C or PPO on a GRU-64, GAE, value-target
normalisation, reward/5. Logs health quantities only."""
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

LAMBDA, CAP, BATCH, EPS, DELTA = 0.95, 300, 64, 0.05, 0.99
ENT0, ENT1, VCOEF, CLIP = 0.01, 0.001, 0.5, 0.5
PPO_CLIP, PPO_EPOCHS, PPO_MB = 0.2, 4, 4
CKPT_EVERY = 1_000_000


class NetV4(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.gru = nn.GRU(5, hidden, batch_first=True)
        self.pi = nn.Linear(hidden, 1)
        self.v = nn.Linear(hidden, 1)

    def hidden_seq(self, x):
        out, _ = self.gru(x)
        return out

    def step(self, h, x):
        out, _ = self.gru(x[:, None, :], h[None])
        return out[:, 0]

    def p_from_hidden(self, h):
        return torch.sigmoid(self.pi(h)).squeeze(-1)


class RunningNorm:
    def __init__(self):
        self.n, self.mean, self.m2 = 0, 0.0, 0.0

    def update(self, x):
        x = np.asarray(x, np.float64)
        nb, mb, vb = len(x), x.mean(), x.var()
        if nb == 0:
            return
        n = self.n + nb
        d = mb - self.mean
        self.mean += d * nb / n
        self.m2 += vb * nb + d * d * self.n * nb / n
        self.n = n

    @property
    def std(self):
        return max(np.sqrt(self.m2 / self.n), 1e-4) if self.n > 0 else 1.0


def _onehot(ra, ro):
    x = np.zeros((len(ra), 5), np.float32)
    x[np.arange(len(ra)), np.where(ra, 0, 2) + np.where(ro, 0, 1)] = 1.0
    return x


@torch.no_grad()
def rollout(net, pool, weights, rng, norm):
    raw = rng.geometric(1 - DELTA, size=BATCH)
    L = np.minimum(raw, CAP)
    trunc = raw > CAP
    oi = rng.choice(len(pool), size=BATCH, p=weights)
    opps = [pool[i][1]() for i in oi]
    for o in opps:
        o.reset()
    ho = [[] for _ in range(BATCH)]
    T = int(L.max())
    X = np.zeros((T + 1, BATCH, 5), np.float32)
    X[0, :, 4] = 1.0
    A = np.zeros((T, BATCH), np.float32)
    LP = np.zeros((T, BATCH), np.float32)
    V = np.zeros((T + 1, BATCH), np.float32)
    rews = np.zeros((T, BATCH), np.float32)
    h = torch.zeros(1, BATCH, net.gru.hidden_size)
    for t in range(T + 1):
        out, h = net.gru(torch.from_numpy(X[t])[:, None, :], h)
        o = out[:, 0]
        V[t] = net.v(o).squeeze(-1).numpy() * norm.std + norm.mean
        if t == T:
            break
        logit = net.pi(o).squeeze(-1)
        p = torch.sigmoid(logit).numpy()
        ia = rng.random(BATCH) < p
        active = t < L
        po = np.array([opps[i].act(ho[i]) if active[i] else 1.0 for i in range(BATCH)])
        io = rng.random(BATCH) < po
        ra = ia ^ (rng.random(BATCH) < EPS)
        ro = io ^ (rng.random(BATCH) < EPS)
        A[t] = ia
        LP[t] = np.where(ia, F.logsigmoid(logit).numpy(), F.logsigmoid(-logit).numpy())
        for i in range(BATCH):
            if active[i]:
                ho[i].append((bool(ro[i]), bool(ra[i])))
                rews[t, i] = payoff(bool(ra[i]), bool(ro[i]))
        X[t + 1] = _onehot(ra, ro)
    return dict(L=L, trunc=trunc, oi=oi, X=X[:T], A=A, LP=LP, V=V, rews=rews, T=T)


def gae(rews, V, L, trunc, gamma):
    T, B = rews.shape
    adv = np.zeros((T, B), np.float32)
    for i in range(B):
        a = 0.0
        for t in range(L[i] - 1, -1, -1):
            v_next = (V[t + 1, i] if trunc[i] else 0.0) if t == L[i] - 1 else V[t + 1, i]
            d = rews[t, i] / 5.0 + gamma * v_next - V[t, i]
            a = d + gamma * LAMBDA * a
            adv[t, i] = a
    return adv, adv + V[:T]


def _losses(net, X, A, LPold, adv, tgt_n, mask, beta, ppo):
    out = net.hidden_seq(X)  # (B,T,H)
    logit = net.pi(out).squeeze(-1)
    vhat = net.v(out).squeeze(-1)
    lp = A * F.logsigmoid(logit) + (1 - A) * F.logsigmoid(-logit)
    p = torch.sigmoid(logit)
    ent = -(p * F.logsigmoid(logit) + (1 - p) * F.logsigmoid(-logit))
    n = mask.sum()
    if ppo:
        ratio = torch.exp(lp - LPold)
        s = torch.min(ratio * adv, torch.clamp(ratio, 1 - PPO_CLIP, 1 + PPO_CLIP) * adv)
        pg = -(s * mask).sum() / n
    else:
        pg = -(lp * adv * mask).sum() / n
    vl = 0.5 * (((vhat - tgt_n) ** 2) * mask).sum() / n
    e = (ent * mask).sum() / n
    return pg + VCOEF * vl - beta * e, vl.item(), e.item()


def train(seed, alg, gamma, lr, out_dir, pool, weights, budget):
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    rng = np.random.default_rng([seed, 41])
    names = [n for n, _ in pool]
    weights = np.asarray(weights, float)
    net = NetV4()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    norm = RunningNorm()
    steps, next_ckpt, log, t0, tl, times = 0, CKPT_EVERY, [], time.time(), time.time(), []
    ppo = alg == "PPO"
    while steps < budget:
        beta = ENT0 + (ENT1 - ENT0) * min(steps / budget, 1.0)
        ro = rollout(net, pool, weights, rng, norm)
        T, L = ro["T"], ro["L"]
        maskn = (np.arange(T)[:, None] < L[None, :])
        adv, tgt = gae(ro["rews"], ro["V"], L, ro["trunc"], gamma)
        ev = float(1 - np.var(tgt[maskn] - ro["V"][:T][maskn]) / (np.var(tgt[maskn]) + 1e-12))
        norm.update(tgt[maskn])
        tgt_n = (tgt - norm.mean) / norm.std
        m, s = adv[maskn].mean(), adv[maskn].std() + 1e-8
        advn = (adv - m) / s
        tb = lambda a: torch.from_numpy(np.ascontiguousarray(a.T))  # (B,T)
        X = torch.from_numpy(np.ascontiguousarray(ro["X"].transpose(1, 0, 2)))
        Ab, LPb, ADVb, TGb, Mb = tb(ro["A"]), tb(ro["LP"]), tb(advn), tb(tgt_n.astype(np.float32)), tb(maskn.astype(np.float32))
        vls, ents = [], []
        if ppo:
            for _ in range(PPO_EPOCHS):
                perm = rng.permutation(BATCH)
                for mb in np.array_split(perm, PPO_MB):
                    idx = torch.from_numpy(mb)
                    loss, vl, e = _losses(net, X[idx], Ab[idx], LPb[idx], ADVb[idx], TGb[idx], Mb[idx], beta, True)
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), CLIP)
                    opt.step()
                    vls.append(vl)
                    ents.append(e)
        else:
            loss, vl, e = _losses(net, X, Ab, LPb, ADVb, TGb, Mb, beta, False)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), CLIP)
            opt.step()
            vls.append(vl)
            ents.append(e)
        steps += int(L.sum())
        per = defaultdict(lambda: [0.0, 0])
        for i in range(BATCH):
            per[names[ro["oi"][i]]][0] += float(ro["rews"][: L[i], i].sum())
            per[names[ro["oi"][i]]][1] += int(L[i])
        log.append(dict(steps=steps, entropy=float(np.mean(ents)), value_loss=float(np.mean(vls)),
                        explained_var=ev, beta=beta, per_opp=dict(per)))
        if steps >= next_ckpt or steps >= budget:
            torch.save(net.state_dict(), os.path.join(out_dir, f"ckpt_{min(next_ckpt, budget) // 1_000_000:02d}M.pt"))
            now = time.time()
            times.append(dict(steps=steps, wall_s=now - t0, interval_s=now - tl))
            tl = now
            next_ckpt += CKPT_EVERY
            print(f"[{alg} g{gamma} lr{lr} s{seed}] steps {steps} wall {now - t0:.0f}s ent {np.mean(ents):.3f} ev {ev:.3f}", flush=True)
    torch.save(net.state_dict(), os.path.join(out_dir, "final.pt"))
    json.dump(dict(seed=seed, alg=alg, gamma=gamma, lr=lr, log=log, times=times,
                   norm=dict(n=norm.n, mean=norm.mean, std=norm.std)),
              open(os.path.join(out_dir, "train_log.json"), "w"))
    return net, log, times


def health_v4(net, pool, weights, seed, n_eps=1000):
    """W2: final-checkpoint eval per opponent; returns per-opp reward, entropy."""
    from .bc import GRUPolicy
    res = {}
    for k, (name, fac) in enumerate(pool):
        rng = np.random.default_rng([seed, 71, k])
        pol = GRUPolicy(net)
        tot = rounds = 0.0
        ent = 0.0
        for _ in range(n_eps):
            g = Game(pol, fac(), rng, EPS)
            for _ in range(geometric_length(rng)):
                ra, ro = g.step()
                tot += payoff(ra, ro)
                rounds += 1
            pc = np.clip(np.array(g.pc_a), 1e-12, 1 - 1e-12)
            ent += float(np.sum(-(pc * np.log(pc) + (1 - pc) * np.log(1 - pc))))
        res[name] = dict(reward=tot / rounds, entropy=ent / rounds)
    w = dict(zip([n for n, _ in pool], weights))
    return dict(per_opp=res, Ha=sum(w[n] * r["reward"] for n, r in res.items()),
                Hb=res["ALLD"]["reward"], Hc=res["TFT"]["reward"],
                Hd=sum(w[n] * r["entropy"] for n, r in res.items()))
