# -*- coding: utf-8 -*-
"""走行ログから小さな方策 (舵と目標速度) を模倣学習し、簡易 sim で閉ループに走らせる。

観測 (ログからも sim からも同じ式で作る):
  横ずれ cte・方位誤差・車速・参照線の先 0.3/0.6/1.0/1.5 m の曲率
行動:
  舵角 steer_rad・0.3 s 先の速度 (= 目標速度)
"""
import math
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import track as T

AHEAD = (0.3, 0.6, 1.0, 1.5)
FEATURES = ["横ずれ", "方位誤差", "車速"] + [f"曲率+{a}m" for a in AHEAD]
HZ = 20.0

MODELS = {
    "線形回帰": lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
    "MLP（小さなNN）": lambda: make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 64), max_iter=800,
                                                                      early_stopping=True, random_state=0)),
    "勾配ブースティング": lambda: MultiOutputRegressor(HistGradientBoostingRegressor(max_iter=200, random_state=0)),
}


def _k_at(s):
    i = np.searchsorted(T.REF_S, s % T.REF_LEN) % len(T.REF_K)
    return T.REF_K[i]


def observe(x, y, yaw, v):
    """位置の配列から観測を作る (N, 7)。"""
    xy = np.stack([np.atleast_1d(x), np.atleast_1d(y)], 1)
    s, lat, i = T.project(xy)
    herr = np.angle(np.exp(1j * (np.atleast_1d(yaw) - T.REF_HD[i])))
    cols = [lat, herr, np.atleast_1d(v)] + [_k_at(s + a) for a in AHEAD]
    return np.stack(cols, 1)


def expert_steer(df):
    """手本の舵角。ログに無ければヨーレートと車速から逆算する (δ = atan(L·ω / v))。"""
    if "steer_rad" in df and df["steer_rad"].abs().max() > 1e-6:
        return df["steer_rad"].to_numpy(), "ログの舵角 (steer_rad)"
    yaw = np.unwrap(df["yaw"].to_numpy())
    yr = np.gradient(yaw) * HZ
    steer = np.arctan(T.WHEELBASE * yr / np.maximum(df["v"].to_numpy(), 0.3))
    return np.convolve(steer, np.ones(3) / 3, "same"), "ヨーレートから逆算した舵角"


def dataset(df):
    """解析済みの表 (track.analyze の 20 Hz) から (X, Y, 周回番号)。"""
    d = df[df["v"] > 0.3].copy()
    steer, src = expert_steer(df)
    v_next = np.roll(df["v"].to_numpy(), -int(0.3 * HZ))
    idx = d.index.to_numpy()
    idx = idx[idx < len(df) - int(0.3 * HZ)]
    X = observe(df["x"].to_numpy()[idx], df["y"].to_numpy()[idx], df["yaw"].to_numpy()[idx], df["v"].to_numpy()[idx])
    Y = np.stack([np.clip(steer[idx], -T.DELTA_MAX, T.DELTA_MAX), v_next[idx]], 1)
    lap = df["lap"].to_numpy()[idx]
    return X, Y, lap, src


def augment(X, Y, shifts=(-0.12, -0.06, 0.06, 0.12), heads_deg=(-8, 8)):
    """横ずらし拡張 (NVIDIA PilotNet の左右カメラと同じ考え方)。
    「もし横に Δ ずれていたら / 向きが Δψ ずれていたら」の観測を作り、戻る向きに舵を足したラベルを付ける。
    戻し量は注視距離 0.6 m の Pure Pursuit を線形化した値: Δδ ≈ -1.43·Δy - 0.86·Δψ。"""
    Xs, Ys = [X], [Y]
    for dy in shifts:
        Xa, Ya = X.copy(), Y.copy()
        Xa[:, 0] += dy
        Ya[:, 0] = np.clip(Ya[:, 0] - 1.43 * dy, -T.DELTA_MAX, T.DELTA_MAX)
        Xs.append(Xa); Ys.append(Ya)
    for dh in heads_deg:
        h = math.radians(dh)
        Xa, Ya = X.copy(), Y.copy()
        Xa[:, 1] += h
        Ya[:, 0] = np.clip(Ya[:, 0] - 0.86 * h, -T.DELTA_MAX, T.DELTA_MAX)
        Xs.append(Xa); Ys.append(Ya)
    return np.vstack(Xs), np.vstack(Ys)


def train(df, model_names, holdout_last_lap=True, augment_data=False):
    X, Y, lap, src = dataset(df)
    laps = sorted(set(lap))
    if holdout_last_lap and len([l for l in laps if l >= 1]) >= 2:
        val_lap = max(l for l in laps if l >= 1 and (lap == l).sum() > 50)
        tr, va = lap != val_lap, lap == val_lap
        split = f"周回 {val_lap} を検証用に取り分け"
    else:
        rng = np.random.default_rng(0)
        va = rng.random(len(X)) < 0.2
        tr = ~va
        split = "ランダムに 20% を検証用に取り分け"
    Xtr, Ytr = (augment(X[tr], Y[tr]) if augment_data else (X[tr], Y[tr]))
    out = []
    for name in model_names:
        m = MODELS[name]()
        t0 = time.time()
        m.fit(Xtr, Ytr)
        dt = time.time() - t0
        pred = m.predict(X[va])
        out.append(dict(name=name, model=m, train_s=dt,
                        steer_mae_deg=float(np.degrees(np.abs(pred[:, 0] - Y[va, 0]).mean())),
                        speed_mae=float(np.abs(pred[:, 1] - Y[va, 1]).mean())))
    info = dict(n_train=int(len(Xtr)), n_val=int(va.sum()), split=split, steer_source=src)
    return out, info, (X, Y)


def drive(model, laps=3, dt=0.02, t_max=90.0, seed=0, steer_noise_deg=0.0):
    """学習した方策を簡易 sim で走らせる (車は理想的なアクチュエータ: 舵の実現率 1.0)。"""
    rng = np.random.default_rng(seed)
    i0 = int(np.argmin(np.abs(T.REF[:, 0] - (T.START["x"] - 0.35)) + 10 * (T.REF[:, 1] > 2.0)))
    x, y = T.REF[i0]
    yaw, v, delta = T.REF_HD[i0], 0.0, 0.0
    rows, lap, t, stuck, k = [], 0, 0.0, 0.0, 0
    steer_cmd, v_cmd = 0.0, 0.5
    while t < t_max and lap <= laps:
        if k % 3 == 0:  # 方策は 1/(3·dt) ≈ 17 Hz で回す
            a = model.predict(observe(x, y, yaw, v))[0]
            steer_cmd = float(np.clip(a[0] + math.radians(rng.normal(0, steer_noise_deg)), -T.DELTA_MAX, T.DELTA_MAX))
            v_cmd = float(np.clip(a[1], 0.4, 3.0))
        delta += (steer_cmd - delta) * min(1.0, dt / 0.08)
        acc = np.clip((v_cmd - v) / 0.2, -6.0, 3.0)
        v = max(0.0, v + acc * dt)
        k_cmd = math.tan(delta) / T.WHEELBASE
        k_max = T.A_LAT_PHYS / max(v * v, 1e-3)
        yaw += v * float(np.clip(k_cmd, -k_max, k_max)) * dt
        x += v * math.cos(yaw) * dt
        y += v * math.sin(yaw) * dt
        clr, q = T.wall_clearance(np.array([[x, y]]))
        contact = bool(clr[0] < 0)
        if contact:
            n = np.array([x, y]) - q[0]
            n /= max(np.linalg.norm(n), 1e-6)
            x, y = np.array([x, y]) - n * clr[0]
            v *= 0.92
        if rows and rows[-1]["x"] < T.START["x"] <= x and T.START["y0"] <= y <= T.START["y1"]:
            lap += 1
        stuck = stuck + dt if v < 0.1 else 0.0
        rows.append(dict(t=t, x=x, y=y, yaw=math.atan2(math.sin(yaw), math.cos(yaw)), v=v, steer_rad=delta,
                         steer_cmd=steer_cmd, collision=contact, lap=lap))
        if stuck > 3.0:
            break
        t += dt; k += 1
    import pandas as pd
    return pd.DataFrame(rows)
