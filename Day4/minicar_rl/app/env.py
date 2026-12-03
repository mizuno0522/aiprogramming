# -*- coding: utf-8 -*-
"""ミニカーの簡易 sim を「N 台同時」に走らせる版（強化学習用）と、手本（Pure Pursuit）。

第 2 回の policy.drive と同じ車のモデル（運動学 + 舵の一次遅れ 80 ms + 横 G の上限 + 壁）を
numpy の配列でまとめて計算する。方策は 0.06 s（= 0.02 s × 3）ごとに 1 回判断する（約 17 Hz）。

観測（7 次元、第 2 回と同じ）: 横ずれ・方位誤差・車速・参照線の 0.3/0.6/1.0/1.5 m 先の曲率
行動（2 次元、正規化）    : a0 = 舵角 / 27°、a1 = (目標速度 − 1.5) / 1.0
"""
import math
from dataclasses import dataclass

import numpy as np

import track as T

AHEAD = (0.3, 0.6, 1.0, 1.5)
FEATURES = ["横ずれ", "方位誤差", "車速"] + [f"曲率+{a}m" for a in AHEAD]
DT, SUB = 0.02, 3
V0, VS = 1.5, 1.0
_EXPERT = T.Params()
_REF0 = T.REF.copy()
COURSES = {"M-05（学習したコース）": False, "M-05 を逆回り（初めてのコース）": True}
COURSE = "M-05（学習したコース）"
START_DIR = 1


def set_course(name):
    """走るコースを切り替える。逆回りは参照線の向きを逆にするだけ（壁は同じ）。
    左カーブと右カーブが入れ替わるので、学習した方策にとっては「初めて見る観測」が増える。"""
    global NREF, SEG, START_S, VPLAN, COURSE, START_DIR
    rev = COURSES[name]
    T.REF = _REF0[::-1].copy() if rev else _REF0.copy()
    T.REF_S, T.REF_LEN, T.REF_HD, T.REF_K = T._ref_geometry(T.REF)
    START_DIR = -1 if rev else 1
    NREF = len(T.REF)
    SEG = np.diff(np.concatenate([T.REF_S, [T.REF_LEN]]))
    START_S = float(T.REF_S[int(np.argmin(np.abs(T.REF[:, 0] - (T.START["x"] - 0.35 * START_DIR)) + 10 * (T.REF[:, 1] > 2.0)))])
    VPLAN = T._speed_plan(_EXPERT)
    COURSE = name


set_course(COURSE)


@dataclass
class Cond:
    """走らせる条件。学習時は既定値。「条件を変えて確かめる」で動かす。"""
    name: str = "学習時と同じ"
    steer_realization: float = 1.0   # 指令した舵のうち実際に出る割合
    a_lat: float = T.A_LAT_PHYS      # タイヤの横 G の上限（小さいと滑りやすい路面）
    obs_noise_cm: float = 0.0        # 横ずれセンサの雑音
    random_start: bool = False       # スタート位置をコース上のどこかにする
    start_offset_m: float = 0.0      # スタートで横にずらす量
    delay_steps: int = 0             # 指令が車に届くまでの遅れ（判断の回数、1 回 = 0.06 s）
    course: str = "M-05（学習したコース）"


CONDITIONS = [
    Cond(),
    Cond("スタート位置がばらばら", random_start=True),
    Cond("横ずれセンサに雑音（±3 cm）", obs_noise_cm=3.0),
    Cond("逆回り（初めて見るコース）", course="M-05 を逆回り（初めてのコース）"),
    Cond("舵が効かない車（舵 75%）", steer_realization=0.75),
    Cond("滑りやすい路面（横G 3.0）", a_lat=3.0),
    Cond("もっと舵が効かない（舵 60%）", steer_realization=0.6),
    Cond("もっと滑る（横G 2.5）", a_lat=2.5),
    Cond("指令が 0.12 s 遅れて届く", delay_steps=2),
]


def _crosses(px, py, qx, qy):
    """線分 p→q がどれかの壁と交差するか（台数ぶんの bool）。"""
    ax, ay, bx, by = (T.WALLS[None, :, i] for i in range(4))
    px, py, qx, qy = (v[:, None] for v in (px, py, qx, qy))
    def orient(ux, uy, vx, vy, wx, wy):
        return (vx - ux) * (wy - uy) - (vy - uy) * (wx - ux)
    d1 = orient(ax, ay, bx, by, px, py)
    d2 = orient(ax, ay, bx, by, qx, qy)
    d3 = orient(px, py, qx, qy, ax, ay)
    d4 = orient(px, py, qx, qy, bx, by)
    return ((d1 * d2 < 0) & (d3 * d4 < 0)).any(1)


def idx_at(s):
    return np.searchsorted(T.REF_S, np.mod(s, T.REF_LEN), side="right") - 1


class Env:
    def __init__(self, n=1, cond: Cond = None, seed=0, crash_ends=True, horizon=300):
        self.n, self.cond, self.crash_ends, self.horizon = n, cond or Cond(), crash_ends, horizon
        if COURSE != self.cond.course:
            set_course(self.cond.course)
        self.rng = np.random.default_rng(seed)
        self.reset()

    # ------------------------------------------------------------ 初期化
    def _spawn(self, k):
        c = self.cond
        if c.random_start:
            s0 = self.rng.uniform(0, T.REF_LEN, len(k))
        else:
            s0 = np.full(len(k), START_S)
        i = idx_at(s0)
        hd = T.REF_HD[i]
        off = c.start_offset_m + (self.rng.normal(0, 0.03, len(k)) if c.random_start else 0.0)
        self.x[k] = T.REF[i, 0] - np.sin(hd) * off
        self.y[k] = T.REF[i, 1] + np.cos(hd) * off
        self.yaw[k] = hd
        self.v[k] = 0.0 if not c.random_start else self.rng.uniform(0.5, 1.5, len(k))
        self.delta[k] = 0.0
        self.near[k] = i
        self.prog[k] = 0.0
        self.steps[k] = 0
        self.contacts[k] = 0
        self.in_contact[k] = False
        self.laps[k] = 0

    def reset(self):
        n = self.n
        self.x, self.y, self.yaw, self.v, self.delta = (np.zeros(n) for _ in range(5))
        self.near = np.zeros(n, int)
        self.prog = np.zeros(n)
        self.steps = np.zeros(n, int)
        self.contacts = np.zeros(n, int)
        self.in_contact = np.zeros(n, bool)
        self.laps = np.zeros(n, int)
        self._queue = [np.tile([0.0, -V0 / VS], (n, 1)) for _ in range(self.cond.delay_steps)]
        self._spawn(np.arange(n))
        return self.obs()

    # ------------------------------------------------------------ 参照線との関係
    def _update_near(self):
        cand = (self.near[:, None] + np.arange(-8, 40)[None, :]) % NREF
        d = np.hypot(T.REF[cand, 0] - self.x[:, None], T.REF[cand, 1] - self.y[:, None])
        self.near = cand[np.arange(self.n), d.argmin(1)]

    def frenet(self):
        i = self.near
        hd = T.REF_HD[i]
        rx, ry = self.x - T.REF[i, 0], self.y - T.REF[i, 1]
        along = rx * np.cos(hd) + ry * np.sin(hd)
        lat = np.cos(hd) * ry - np.sin(hd) * rx
        herr = np.angle(np.exp(1j * (self.yaw - hd)))
        return T.REF_S[i] + along, lat, herr

    def obs(self):
        s, lat, herr = self.frenet()
        if self.cond.obs_noise_cm:
            lat = lat + self.rng.normal(0, self.cond.obs_noise_cm / 100, self.n)
        cols = [lat, herr, self.v] + [T.REF_K[idx_at(s + a)] for a in AHEAD]
        return np.stack(cols, 1)

    # ------------------------------------------------------------ 1 判断ぶん進める
    def step(self, act):
        c = self.cond
        if c.delay_steps:
            self._queue.append(np.array(act, float))
            act = self._queue.pop(0)
        steer_cmd = np.clip(act[:, 0], -1, 1) * T.DELTA_MAX
        v_cmd = np.clip(V0 + VS * act[:, 1], 0.0, 3.0)
        s_before, _, _ = self.frenet()
        x_before, y_before = self.x.copy(), self.y.copy()
        crash = np.zeros(self.n, bool)      # この判断の間に壁に触れた
        touch_start = np.zeros(self.n, bool)  # 触れ「始めた」（前の瞬間は触れていなかった）
        slip = np.zeros(self.n, bool)
        for _ in range(SUB):
            target = np.clip(c.steer_realization * steer_cmd, -T.DELTA_MAX, T.DELTA_MAX)
            self.delta += (target - self.delta) * min(1.0, DT / 0.08)
            acc = np.clip((v_cmd - self.v) / 0.2, -6.0, 3.0)
            self.v = np.maximum(0.0, self.v + acc * DT)
            k_cmd = np.tan(self.delta) / T.WHEELBASE
            k_max = c.a_lat / np.maximum(self.v ** 2, 1e-3)
            slip |= np.abs(k_cmd) > k_max
            self.yaw += self.v * np.clip(k_cmd, -k_max, k_max) * DT
            px, py = self.x.copy(), self.y.copy()
            self.x += self.v * np.cos(self.yaw) * DT
            self.y += self.v * np.sin(self.yaw) * DT
            # 薄い壁のすり抜け防止：動いた線分が壁と交差したら元の位置に戻して止める
            thru = _crosses(px, py, self.x, self.y)
            if thru.any():
                self.x[thru], self.y[thru] = px[thru], py[thru]
                self.v[thru] *= 0.3
            clr, q = T.wall_clearance(np.stack([self.x, self.y], 1))
            hit = clr < 0
            touch_start |= hit & ~self.in_contact
            self.in_contact = hit
            if hit.any():
                nx, ny = self.x[hit] - q[hit, 0], self.y[hit] - q[hit, 1]
                nn = np.maximum(np.hypot(nx, ny), 1e-6)
                self.x[hit] -= nx / nn * clr[hit]
                self.y[hit] -= ny / nn * clr[hit]
                self.v[hit] *= 0.92
                crash |= hit
        self.contacts += touch_start
        self.yaw = np.angle(np.exp(1j * self.yaw))
        self._update_near()
        s_after, lat, herr = self.frenet()
        ds = (s_after - s_before + T.REF_LEN / 2) % T.REF_LEN - T.REF_LEN / 2
        self.prog += ds
        self.steps += 1
        # 周回の数え方は第 2 回の policy.drive と同じ「スタートラインを東向きに通過したら +1」
        inside = (self.y >= T.START["y0"]) & (self.y <= T.START["y1"])
        east = (x_before < T.START["x"]) & (self.x >= T.START["x"]) & inside
        west = (x_before >= T.START["x"]) & (self.x < T.START["x"]) & inside
        line_e, line_w = (east, west) if START_DIR > 0 else (west, east)   # line_e = 進行方向にライン通過
        self.laps += line_e
        info = dict(clear=clr, ds=ds, lat=lat, touch_start=touch_start, line_e=line_e, line_w=line_w, herr=herr, v=self.v.copy(), crash=crash, slip=slip,
                    steer=self.delta.copy(), steer_cmd=steer_cmd, v_cmd=v_cmd)
        done = (crash & self.crash_ends) | (self.steps >= self.horizon)
        info["truncated"] = (self.steps >= self.horizon) & ~(crash & self.crash_ends)
        return info, done

    def reset_done(self, done):
        k = np.where(done)[0]
        if len(k):
            self._spawn(k)


# ---------------------------------------------------------------- 手本（Pure Pursuit + 速度計画）
def expert_action(env: Env, lookahead=_EXPERT.lookahead_m):
    """今の状態で手本ならどう操作するか（正規化した行動）。DAgger のラベル付けにも使う。"""
    s, _, _ = env.frenet()
    j = idx_at(s + lookahead)
    alpha = np.arctan2(T.REF[j, 1] - env.y, T.REF[j, 0] - env.x) - env.yaw
    kap = 2 * np.sin(alpha) / lookahead
    steer = np.clip(np.arctan(T.WHEELBASE * kap), -T.DELTA_MAX, T.DELTA_MAX)
    vref = np.where(env.v > 1.5, VPLAN[j], VPLAN[env.near])
    return np.stack([steer / T.DELTA_MAX, (vref - V0) / VS], 1)


def to_physical(a):
    return np.clip(a[:, 0], -1, 1) * T.DELTA_MAX, np.clip(V0 + VS * a[:, 1], 0, 3)
