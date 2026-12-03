# -*- coding: utf-8 -*-
"""学習しない（ルールベース・モデルベース）の比較相手：MPC と MPPI。

どちらも「車のモデル（= sim と同じ式、ただし標準の車を想定）」で先読みして、毎回いちばん良い操作を選ぶ。
学習はしない。条件が変わっても、毎回いまの状態から計算し直すので崩れにくい（= フィードバック）。

MPC  : 舵を 15 通り試し（0.9 s 先まで同じ舵を保つと仮定）、横ずれ・向き・壁の点数が一番良い舵を選ぶ。
       速度は「タイヤの限界（横 G 4.2）から計算した速度計画」に従う。シンプルなルールベース寄り。
MPPI : 舵と速度の時系列をランダムに 128 本作って 1.2 s 先まで走らせ、点数（進捗・壁・横ずれ）で重み付き平均を取る
       （Williams ほか 2016）。速度も自分で決める。
"""
import math

import numpy as np

import env as E
import track as T


_PLANS = {}


def _speed_plan(a_lat, v_max, brake):
    key = (E.COURSE, a_lat, v_max, brake)
    if key not in _PLANS:
        _PLANS[key] = _speed_plan_raw(a_lat, v_max, brake)
    return _PLANS[key]


def _speed_plan_raw(a_lat, v_max, brake):
    v = np.minimum(v_max, np.sqrt(a_lat / np.maximum(np.abs(T.REF_K), 1e-3)))
    ds = E.SEG
    for _ in range(2):
        for i in range(len(v) - 1, -1, -1):
            j = (i + 1) % len(v)
            v[i] = min(v[i], math.sqrt(v[j] ** 2 + 2 * brake * ds[i]))
    return v


class _Model:
    """先読み用の内部モデル。Env を「標準の車」として複製して使う。"""

    def __init__(self, k):
        self.sim = E.Env(k, E.Cond(course=E.COURSE), crash_ends=False, horizon=10 ** 9)

    def load(self, env: E.Env, j):
        s = self.sim
        for name in ("x", "y", "yaw", "v", "delta"):
            getattr(s, name)[:] = getattr(env, name)[j]
        s.near[:] = env.near[j]
        s.in_contact[:] = False
        s.steps[:] = 0
        s.prog[:] = 0.0


class MPC:
    """線形 MPC：横ずれ・向きの誤差と舵の遅れを線形モデルで 0.9 s 先まで予測し、
    「誤差² + 舵の変化²」が最小になる舵の列を最小二乗で解く（制約は最後に切るだけのシンプル版）。
    速度はタイヤの限界から計算した速度計画に従う（ルールベース）。"""
    name = "MPC"

    def __init__(self, horizon=15, a_lat=4.0, v_max=3.0, brake=4.0, q_y=30.0, q_psi=3.0, r_du=0.3, r_u=0.02):
        self.N = horizon
        self.plan_args = (a_lat, v_max, brake)
        self.q = np.array([q_y, q_psi, 0.0])
        self.r_du, self.r_u = r_du, r_u
        self.prev = None

    def _predict(self, z0, u, v, kap):
        """線形化した誤差モデルで N 判断ぶん先まで予測（z = [横ずれ, 向き, 実舵角]）。"""
        a = min(1.0, E.DT / 0.08)
        z = np.array(z0, float)
        out = []
        for k in range(self.N):
            for _ in range(E.SUB):
                ey, ep, d = z
                z = np.array([ey + v * ep * E.DT,
                              ep + v * (d / T.WHEELBASE - kap[k]) * E.DT,
                              d + a * (u[k] - d)])
            out.append(z)
        return np.array(out)

    def act(self, env: E.Env):
        s, lat, herr = env.frenet()
        out = np.zeros((env.n, 2))
        if self.prev is None or len(self.prev) != env.n:
            self.prev = np.zeros(env.n)
        for j in range(env.n):
            v = max(float(env.v[j]), 0.5)
            ss = s[j] + v * E.DT * E.SUB * (np.arange(self.N) + 1)
            kap = T.REF_K[E.idx_at(ss)]
            u_ff = np.arctan(T.WHEELBASE * kap)               # 参照線の曲率どおりに切る舵（先読み）
            z0 = [lat[j], herr[j], env.delta[j]]
            base = self._predict(z0, u_ff, v, kap)
            G = np.stack([(self._predict(z0, u_ff + np.eye(self.N)[k] * 0.01, v, kap) - base) / 0.01
                          for k in range(self.N)], -1)        # (N, 3, N): 舵を少し変えたときの効き
            sq = np.sqrt(self.q)[None, :, None]
            Aq = (G * sq).reshape(-1, self.N)
            bq = -(base * np.sqrt(self.q)[None]).reshape(-1)
            D = np.eye(self.N) - np.eye(self.N, k=-1)
            u_prev = np.zeros(self.N); u_prev[0] = self.prev[j]
            Ad = math.sqrt(self.r_du) * D
            bd = math.sqrt(self.r_du) * (u_prev - D @ u_ff)
            Au = math.sqrt(self.r_u) * np.eye(self.N)
            bu = -math.sqrt(self.r_u) * u_ff * 0
            du = np.linalg.lstsq(np.vstack([Aq, Ad, Au]), np.concatenate([bq, bd, bu]), rcond=None)[0]
            steer = float(np.clip(u_ff[0] + du[0], -T.DELTA_MAX, T.DELTA_MAX))
            self.prev[j] = steer
            look = E.idx_at(s[j] + 0.25 + 0.25 * env.v[j])
            out[j] = [steer / T.DELTA_MAX, (_speed_plan(*self.plan_args)[look] - E.V0) / E.VS]
        return out


class MPPI:
    """MPPI（Williams ほか 2016）。舵の時系列をランダムに K 本作って同じ車のモデルで 1.5 s 先まで走らせ、
    点数（進捗・横ずれ・壁・横滑り）が良いものほど重く平均する。速度は「速度計画 × 倍率」で、倍率も 1 本ずつ試す。"""
    name = "MPPI"

    def __init__(self, k=128, horizon=25, lam=0.02, sigma=0.3, a_lat=4.2, scale_sigma=0.0, margin=0.05, w_lat=20.0, w_margin=100.0, seed=0):
        self.w_lat, self.w_margin = w_lat, w_margin
        self.margin = margin
        self.K, self.H, self.lam, self.sigma, self.scale_sigma = k, horizon, lam, sigma, scale_sigma
        self.rng = np.random.default_rng(seed)
        self.model = _Model(k)
        self.plan_args = (a_lat, 3.0, 4.5)
        self.U = None
        self.scale = None

    def act(self, env: E.Env):
        if self.U is None or len(self.U) != env.n:
            self.U = np.zeros((env.n, self.H))
            self.scale = np.ones(env.n)
        s0, _, _ = env.frenet()
        out = np.zeros((env.n, 2))
        self.vplan = _speed_plan(*self.plan_args)
        for j in range(env.n):
            m = self.model
            m.load(env, j)
            white = self.rng.standard_normal((self.K, self.H)) * self.sigma
            noise = np.zeros_like(white)                 # なめらかな揺らぎ
            noise[:, 0] = white[:, 0]
            for h in range(1, self.H):
                noise[:, h] = 0.8 * noise[:, h - 1] + 0.6 * white[:, h]
            noise[0] = 0.0                               # 1 本は「前回の計画そのまま」
            steer = np.clip(self.U[j][None] + noise, -1, 1)
            v = max(float(env.v[j]), 0.5)
            ss = s0[j] + v * E.DT * E.SUB * (np.arange(self.H) + 1)
            steer[1] = np.clip(np.arctan(T.WHEELBASE * T.REF_K[E.idx_at(ss)]) / T.DELTA_MAX, -1, 1)  # 曲率どおり
            scale = np.clip(self.scale[j] + self.rng.normal(0, self.scale_sigma, self.K), 0.6, 1.2)
            scale[0] = self.scale[j]
            cost = np.zeros(self.K)
            for h in range(self.H):
                vt = self.vplan[E.idx_at(m.sim.frenet()[0] + 0.25 + 0.25 * m.sim.v)] * scale
                a = np.stack([steer[:, h], (vt - E.V0) / E.VS], 1)
                info, _ = m.sim.step(a)
                cost += (-info["ds"] * 10 + info["lat"] ** 2 * self.w_lat + 30 * info["crash"] + 100 * (np.abs(info["lat"]) > 0.5) + 0.5 * info["slip"]
                         + self.w_margin * np.maximum(0, self.margin - info["clear"]))
            c = cost - cost.min()
            w = np.exp(-c / (self.lam * (c.std() + 1e-6) * 10))
            w /= w.sum()
            U = (w[:, None] * steer).sum(0)
            self.scale[j] = float((w * scale).sum())
            vt0 = self.vplan[E.idx_at(s0[j] + 0.25 + 0.25 * env.v[j])] * self.scale[j]
            out[j] = [U[0], (vt0 - E.V0) / E.VS]
            self.U[j] = np.concatenate([U[1:], U[-1:]])
        return out
