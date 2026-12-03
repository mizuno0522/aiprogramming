# -*- coding: utf-8 -*-
"""模倣学習（BC）・DAgger・強化学習（PPO）。どれも nn.MLP（7→32→32→2）を使う。"""
import math
import time
from dataclasses import dataclass, asdict, field

import numpy as np

import env as E
import nn
import track as T

HIDDEN = (32, 32)


def new_policy(seed=0):
    return nn.MLP((7,) + HIDDEN + (2,), seed=seed)


# ---------------------------------------------------------------- データ集め
def collect(policy=None, n=8, steps=400, cond=None, seed=0, beta=0.0, act_noise=0.0):
    """方策を走らせて訪れた状態を集め、そこに手本の操作をラベルとして付ける。
    policy=None なら手本自身が運転する（普通の模倣学習のデータ）。
    beta は手本が運転する割合（DAgger の混ぜ方）。"""
    env = E.Env(n, cond or E.Cond(), seed=seed, crash_ends=False, horizon=steps)
    rng = np.random.default_rng(seed + 100)
    X, Y = [], []
    for _ in range(steps):
        o = env.obs()
        a_exp = E.expert_action(env)
        X.append(o)
        Y.append(a_exp)
        if policy is None:
            a = a_exp.copy()
        else:
            a = policy(o)
            if beta > 0:
                use = rng.random(n) < beta
                a[use] = a_exp[use]
        if act_noise:
            a = a + rng.normal(0, act_noise, a.shape)
        env.step(a)
    return np.vstack(X), np.vstack(Y)


def fit_bc(X, Y, seed=0, epochs=40, net=None):
    net = net or new_policy(seed)
    net.fit_scaler(X)
    return nn.fit_regression(net, X, Y, epochs=epochs, seed=seed, weights=(4.0, 1.0))


def offline_error_deg(net, X, Y):
    return float(np.degrees(np.abs(net(X)[:, 0] - Y[:, 0]).mean() * T.DELTA_MAX))


# ---------------------------------------------------------------- 走らせて記録（評価・トレース用）
def rollout(policy, cond=None, steps=500, seed=0, n=1, crash_ends=False, record=True):
    """方策（policy(obs)->行動、None なら手本）を走らせ、1 台ずつの記録（行のリスト）を返す。"""
    env = E.Env(n, cond or E.Cond(), seed=seed, crash_ends=False, horizon=steps)
    logs = [[] for _ in range(n)]
    alive = np.ones(n, bool)
    stuck = np.zeros(n)
    for k in range(steps):
        o = env.obs()
        t0 = time.perf_counter()
        if policy is None:
            a = E.expert_action(env)
        elif hasattr(policy, "act"):
            a = policy.act(env)
        else:
            a = policy(o)
        lat_ms = (time.perf_counter() - t0) * 1000 / n
        a_exp = E.expert_action(env)
        info, _ = env.step(a)
        stuck = np.where(env.v < 0.1, stuck + E.DT * E.SUB, 0.0)
        for j in range(n):
            if not alive[j]:
                continue
            logs[j].append(dict(
                k=k, t=round(k * E.DT * E.SUB, 3), x=float(env.x[j]), y=float(env.y[j]), yaw=float(env.yaw[j]),
                v=float(env.v[j]), obs=o[j].tolist(), act=a[j].tolist(), expert=a_exp[j].tolist(),
                steer_cmd=float(info["steer_cmd"][j]), v_cmd=float(info["v_cmd"][j]),
                lat=float(info["lat"][j]), herr=float(info["herr"][j]), ds=float(info["ds"][j]),
                prog=float(env.prog[j]), touch=bool(info["touch_start"][j]), contact=bool(info["crash"][j]),
                slip=bool(info["slip"][j]), line_e=bool(info["line_e"][j]), line_w=bool(info["line_w"][j]),
                laps=int(env.laps[j]), near=int(env.near[j]), infer_ms=lat_ms))
            if crash_ends and info["crash"][j]:
                alive[j] = False
            if stuck[j] > 3.0:
                alive[j] = False
        if not alive.any():
            break
    return logs


def lap_times(log):
    """スタートラインを東向きに通過した時刻の差 = ラップタイム（本当に 1 周進んだものだけ）。"""
    t_cross, p_cross = [], []
    for r in log:
        if r["line_e"]:
            if not p_cross or r["prog"] - p_cross[-1] > 0.9 * T.REF_LEN:
                t_cross.append(r["t"]); p_cross.append(r["prog"])
    return [round(b - a, 2) for a, b in zip(t_cross[:-1], t_cross[1:])]


def summarize(log, name=""):
    laps = lap_times(log)
    return dict(name=name, lap_times=laps, best_lap=min(laps) if laps else None,
                laps_done=len(laps), contacts=int(sum(r["touch"] for r in log)),
                contact_s=round(sum(r["contact"] for r in log) * E.DT * E.SUB, 2),
                cte_rms_cm=round(float(np.sqrt(np.mean([r["lat"] ** 2 for r in log]))) * 100, 1),
                infer_ms=round(float(np.median([r["infer_ms"] for r in log])), 2),
                dist=round(log[-1]["prog"], 1))


# ---------------------------------------------------------------- DAgger
def dagger(X0, Y0, iters=3, n=8, steps=400, seed=0, cond=None, on_iter=None):
    """Ross ほか (2011)。クローン自身が走って迷い込んだ状態に、手本が正解を付け直して足していく。"""
    X, Y = X0, Y0
    net = fit_bc(X, Y, seed=seed)
    hist = [net]
    for it in range(iters):
        beta = 0.5 ** (it + 1)
        Xn, Yn = collect(net, n=n, steps=steps, cond=cond, seed=seed + 10 + it, beta=beta)
        X, Y = np.vstack([X, Xn]), np.vstack([Y, Yn])
        net = fit_bc(X, Y, seed=seed)
        hist.append(net)
        if on_iter:
            on_iter(it + 1, net, len(X))
    return hist, (X, Y)


# ---------------------------------------------------------------- 報酬
@dataclass
class Reward:
    """1 判断（0.06 s）ごとの報酬 = 各項の重み付き和。"""
    progress: float = 1.0        # 参照線に沿って進んだ距離 [m] あたり
    speed: float = 0.02          # 車速 [m/s] あたり（速く走るほど +）
    lap_bonus: float = 2.0       # スタートラインを東向きに通過したら +
    center: float = 0.5          # 横ずれ [m] あたりの罰（|横ずれ|）
    smooth: float = 0.02         # 舵指令の急変 [rad] あたりの罰
    slip: float = 0.02           # 横滑り（タイヤの限界超え）1 回あたりの罰
    wall: float = 1.0            # 壁に「当たった瞬間」1 回あたりの罰
    wall_every_step: bool = False   # True: 触れている間ずっと罰（抜け道をふさぐ）
    lap_needs_progress: bool = False  # True: 周回ボーナスは本当に 1 周進んだときだけ（抜け道をふさぐ）

    def terms(self, info, prev_steer, prog_since_lap):
        r = {}
        r["進捗"] = self.progress * info["ds"]
        r["速度"] = self.speed * info["v"]
        if self.lap_needs_progress:
            ok = info["line_e"] & (prog_since_lap > 0.9 * T.REF_LEN)
        else:
            ok = info["line_e"]
        r["周回"] = self.lap_bonus * ok
        r["横ずれ"] = -self.center * np.abs(info["lat"]) * E.DT * E.SUB / 0.06
        r["舵の急変"] = -self.smooth * np.abs(info["steer_cmd"] - prev_steer)
        r["横滑り"] = -self.slip * info["slip"]
        hit = info["crash"] if self.wall_every_step else info["touch_start"]
        r["壁"] = -self.wall * hit
        return r, ok


PRESETS = {
    "A. よくある合成報酬（穴あり）": Reward(),
    "B. 壁は触れている間ずっと罰": Reward(wall_every_step=True),
    "C. B ＋ 周回ボーナスは 1 周進んだときだけ": Reward(wall_every_step=True, lap_needs_progress=True),
}


# ---------------------------------------------------------------- PPO
@dataclass
class PPOConfig:
    n_envs: int = 32
    n_steps: int = 128
    iters: int = 40
    epochs: int = 6
    minibatch: int = 1024
    lr: float = 3e-4
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    ent: float = 0.0
    log_std0: float = -1.6
    critic_warmup: int = 3
    horizon: int = 400
    seed: int = 0


def _logp(mean, log_std, a):
    z = (a - mean) / np.exp(log_std)
    return -0.5 * (z ** 2).sum(1) - log_std.sum() - mean.shape[1] * 0.5 * math.log(2 * math.pi)


def ppo(init: nn.MLP, reward: Reward, cfg: PPOConfig = PPOConfig(), cond=None, on_iter=None):
    """模倣で作った方策を初期値に、PPO（Schulman ほか 2017）でファインチューンする。"""
    rng = np.random.default_rng(cfg.seed)
    pi = init.copy()
    vf = nn.MLP((7, 64, 64, 1), seed=cfg.seed + 1, out_scale=0.1)
    vf.mu, vf.sd = pi.mu.copy(), pi.sd.copy()
    log_std = np.full(2, cfg.log_std0)
    opt_pi = nn.Adam(pi.params() + [log_std], lr=cfg.lr)
    opt_vf = nn.Adam(vf.params(), lr=1e-3)
    env = E.Env(cfg.n_envs, cond or E.Cond(random_start=True), seed=cfg.seed, crash_ends=False, horizon=cfg.horizon)
    # 学習中は乱数で始点をばらす（ただし時刻 0 からではなく、途中から）
    env.steps[:] = rng.integers(0, cfg.horizon, cfg.n_envs)
    prev_steer = np.zeros(cfg.n_envs)
    since_lap = np.zeros(cfg.n_envs)
    ep_ret, ep_terms = np.zeros(cfg.n_envs), {}
    hist = []
    for it in range(cfg.iters):
        N, S = cfg.n_envs, cfg.n_steps
        O = np.zeros((S, N, 7)); A = np.zeros((S, N, 2)); LP = np.zeros((S, N)); R = np.zeros((S, N))
        D = np.zeros((S, N)); V = np.zeros((S + 1, N)); TR = np.zeros((S, N))
        term_sum = {}
        stats = dict(touch=0, line_e=0, true_laps=0, prog=0.0, slip=0, contact_steps=0, line_w=0)
        for t in range(S):
            o = env.obs()
            mean = pi(o)
            a = mean + np.exp(log_std) * rng.standard_normal(mean.shape)
            O[t], A[t], LP[t], V[t] = o, a, _logp(mean, log_std, a), vf(o)[:, 0]
            info, done = env.step(a)
            since_lap += info["ds"]
            terms, ok = reward.terms(info, prev_steer, since_lap)
            since_lap = np.where(info["line_e"] & (since_lap > 0.9 * T.REF_LEN), 0.0, since_lap)
            prev_steer = info["steer_cmd"]
            r = sum(terms.values())
            for k_, v_ in terms.items():
                term_sum[k_] = term_sum.get(k_, 0.0) + float(np.sum(v_))
            R[t], D[t] = r, done
            TR[t] = info["truncated"]
            stats["touch"] += int(info["touch_start"].sum()); stats["line_e"] += int(info["line_e"].sum())
            stats["line_w"] += int(info["line_w"].sum()); stats["prog"] += float(info["ds"].sum())
            stats["slip"] += int(info["slip"].sum()); stats["contact_steps"] += int(info["crash"].sum())
            if done.any():
                # 時間切れで終わった回は、続きの価値を足しておく（打ち切りの補正）
                R[t] += cfg.gamma * vf(env.obs())[:, 0] * info["truncated"]
                env.reset_done(done)
                prev_steer[done] = 0.0
                since_lap[done] = 0.0
        V[S] = vf(env.obs())[:, 0]
        # GAE
        adv = np.zeros((S, N)); last = 0.0
        for t in range(S - 1, -1, -1):
            nonterm = 1.0 - D[t]
            delta = R[t] + cfg.gamma * V[t + 1] * nonterm - V[t]
            last = delta + cfg.gamma * cfg.lam * nonterm * last
            adv[t] = last
        ret = adv + V[:S]
        O, A, LP, adv, ret = O.reshape(-1, 7), A.reshape(-1, 2), LP.reshape(-1), adv.reshape(-1), ret.reshape(-1)
        adv_n = (adv - adv.mean()) / (adv.std() + 1e-8)
        update_pi = it >= cfg.critic_warmup
        kl_sum, clipfrac = 0.0, 0.0
        for ep in range(cfg.epochs):
            idx = rng.permutation(len(O))
            for k in range(0, len(O), cfg.minibatch):
                j = idx[k:k + cfg.minibatch]
                # 価値
                vo, vc = vf.forward(O[j], keep=True)
                opt_vf.step(vf.backward(vc, (vo[:, 0] - ret[j])[:, None] * 2 / len(j)))
                if not update_pi:
                    continue
                mean, cache = pi.forward(O[j], keep=True)
                std = np.exp(log_std)
                lp = _logp(mean, log_std, A[j])
                ratio = np.exp(lp - LP[j])
                un = ratio * adv_n[j]
                cl = np.clip(ratio, 1 - cfg.clip, 1 + cfg.clip) * adv_n[j]
                use = (un <= cl).astype(float)  # min を取った側だけ勾配が流れる
                dL_dlp = -(use * ratio * adv_n[j]) / len(j)
                z = (A[j] - mean) / std
                g_mean = dL_dlp[:, None] * (z / std)
                g_logstd = (dL_dlp[:, None] * (z ** 2 - 1)).sum(0) - cfg.ent
                opt_pi.step(pi.backward(cache, g_mean) + [g_logstd])
                kl_sum += float(np.mean(LP[j] - lp)); clipfrac += float(np.mean(np.abs(ratio - 1) > cfg.clip))
        n_steps = S * N
        h = dict(iter=it + 1, reward_per_step=float(R.mean()),
                 terms={k_: v_ / n_steps for k_, v_ in term_sum.items()},
                 speed=float(stats["prog"] / (n_steps * E.DT * E.SUB)),
                 touch_per_min=stats["touch"] / (n_steps * E.DT * E.SUB / 60),
                 contact_pct=100 * stats["contact_steps"] / n_steps,
                 line_e_per_min=stats["line_e"] / (n_steps * E.DT * E.SUB / 60),
                 line_w_per_min=stats["line_w"] / (n_steps * E.DT * E.SUB / 60),
                 slip_pct=100 * stats["slip"] / n_steps, std=np.exp(log_std).tolist(), policy_updated=update_pi)
        hist.append(h)
        if on_iter:
            on_iter(it + 1, cfg.iters, h)
    return pi, hist
