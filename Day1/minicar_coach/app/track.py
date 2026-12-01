# -*- coding: utf-8 -*-
"""コース・簡易シミュレータ・走行ログの解析。

コースは jetracer_sim の unity/course.json (M-05 コース) から壁・参照線・スタートラインだけを抜き出したもの。
シミュレータは「参照線を Pure Pursuit で追う運動学モデル + 摩擦円の簡易版 + 壁で押し戻す」だけの軽いもの。
本物の sim (Unity + ROS) の代わりではなく、コーチの提案を試すための「評価器」として使う。
"""
import json
import math
from dataclasses import dataclass, asdict, field
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
COURSE = json.load(open(HERE / "data" / "course_m05.json", encoding="utf-8"))

WALLS = np.array([[w["x0"], w["y0"], w["x1"], w["y1"]] for w in COURSE["walls"]], float)
REF = np.array(COURSE["reference_line"], float).reshape(-1, 2)
VEH = COURSE["vehicle"]
WHEELBASE = VEH["wheelbase_m"]
A_LAT_PHYS = VEH["a_lat_max_mps2"]       # タイヤが出せる横加速度の上限 (sim の値)
CAR_R = 0.11                              # 車体を円で近似した半径 (jetracer_sim の剛体壁と同じ)
DELTA_MAX = math.radians(27.0)
START = COURSE["start_lines"][2]          # start3 (x=6.16)。ゴーストの記録もライン 3 から
CX, CY = 5.15, 3.05                       # コースの中心 (方角の名前付け用)

AREA_JA = {"MU_HIGH": "高μ路", "MU_LOW": "低μ路", "ROUGH": "荒れた路面", "SLOPE": "坂道",
           "TUNNEL": "トンネル", "LIGHT": "照明ゾーン"}


# ---------------------------------------------------------------- 参照線
def _ref_geometry(ref):
    seg = np.diff(np.vstack([ref, ref[:1]]), axis=0)
    ds = np.linalg.norm(seg, axis=1)
    s = np.concatenate([[0], np.cumsum(ds)[:-1]])
    L = ds.sum()
    hd = np.arctan2(seg[:, 1], seg[:, 0])
    dh = np.angle(np.exp(1j * (np.roll(hd, -1) - hd)))
    kappa = dh / np.maximum(ds, 1e-6)
    k = np.convolve(np.concatenate([kappa[-4:], kappa, kappa[:4]]), np.ones(9) / 9, "valid")
    return s, L, hd, k


REF_S, REF_LEN, REF_HD, REF_K = _ref_geometry(REF)


def compass(x, y):
    a = math.degrees(math.atan2(y - CY, (x - CX) * 0.6))  # 横長のコースなので x を縮めて判定
    names = ["東", "北東", "北", "北西", "西", "南西", "南", "南東"]
    return names[int(((a + 22.5) % 360) // 45)]


def area_at(x, y):
    for a in COURSE["areas"]:
        if a["x0"] <= x <= a["x1"] and a["y0"] <= y <= a["y1"]:
            return AREA_JA.get(a["name"], a["name"])
    return ""


def _find_corners():
    """参照線の曲率から「コーナー」を切り出して名前を付ける。"""
    on = np.abs(REF_K) > 0.45
    idx = np.where(on)[0]
    if len(idx) == 0:
        return []
    groups, cur = [], [idx[0]]
    for i in idx[1:]:
        if i - cur[-1] <= 6:
            cur.append(i)
        else:
            groups.append(cur)
            cur = [i]
    groups.append(cur)
    if len(groups) > 1 and groups[0][0] == 0 and groups[-1][-1] == len(REF) - 1:
        groups[0] = groups.pop() + groups[0]
    corners = []
    for g in groups:
        if len(g) < 4:
            continue
        mid = g[len(g) // 2]
        x, y = REF[mid]
        turn = float(np.sum(REF_K[g] * np.diff(np.concatenate([REF_S, [REF_LEN]]))[g]))
        corners.append(dict(i0=g[0], i1=g[-1], mid=mid, s0=float(REF_S[g[0]]), s1=float(REF_S[g[-1]]),
                            x=float(x), y=float(y), dir="左" if turn > 0 else "右",
                            angle_deg=abs(math.degrees(turn)), r_min=float(1 / np.abs(REF_K[g]).max())))
    corners.sort(key=lambda c: c["s0"])
    for n, c in enumerate(corners, 1):
        area = area_at(c["x"], c["y"])
        c["id"] = f"C{n}"
        c["name"] = f"{compass(c['x'], c['y'])}の{c['dir']}{'ヘアピン' if c['angle_deg'] > 140 else 'コーナー'}" + \
                    (f"（{area}）" if area else "")
    return corners


CORNERS = _find_corners()


def project(xy):
    """各点を参照線に射影: (弧長 s, 横偏差 左正, 最近点の番号)。"""
    d = np.linalg.norm(xy[:, None, :] - REF[None, :, :], axis=2)
    i = d.argmin(axis=1)
    p = REF[i]
    t = np.stack([np.cos(REF_HD[i]), np.sin(REF_HD[i])], 1)
    rel = xy - p
    along = (rel * t).sum(1)
    lat = t[:, 0] * rel[:, 1] - t[:, 1] * rel[:, 0]
    return (REF_S[i] + along) % REF_LEN, lat, i


def wall_clearance(xy):
    """車体中心から一番近い壁までの距離 − 車体半径 (負なら接触)。"""
    a = WALLS[None, :, :2]
    b = WALLS[None, :, 2:]
    p = xy[:, None, :]
    ab = b - a
    t = np.clip(((p - a) * ab).sum(2) / np.maximum((ab * ab).sum(2), 1e-9), 0, 1)
    q = a + t[..., None] * ab
    dist = np.linalg.norm(p - q, axis=2)
    j = dist.argmin(1)
    k = np.arange(len(xy))
    return dist[k, j] - CAR_R, q[k, j]


# ---------------------------------------------------------------- 簡易シミュレータ
@dataclass
class Params:
    steer_realization: float = 1.0   # 指令した舵角のうち実際に出る割合 (<1 で舵が効かない = 膨らむ)
    lookahead_m: float = 0.45        # Pure Pursuit の注視距離
    v_max: float = 2.5               # 直線の上限速度 [m/s]
    a_lat_target: float = 3.5        # コーナーで狙う横加速度 [m/s^2] (大きいほど突っ込む)
    brake_decel: float = 3.0         # 速度計画で使う減速度 [m/s^2] (大きいほどブレーキを遅らせる)

    @staticmethod
    def ranges():
        return dict(steer_realization=(0.5, 1.3, 0.05), lookahead_m=(0.25, 1.0, 0.05), v_max=(1.0, 3.0, 0.1),
                    a_lat_target=(1.5, 7.0, 0.1), brake_decel=(1.5, 6.0, 0.1))

    def clipped(self):
        out = {}
        for k, (lo, hi, _) in self.ranges().items():
            out[k] = float(min(hi, max(lo, getattr(self, k))))
        return Params(**out)


PARAM_DOC = {
    "steer_realization": "指令舵角のうち実際に出る割合。1 未満だとコーナーで外に膨らむ。実機ではリンケージの遊び・サーボの遅れに相当",
    "lookahead_m": "Pure Pursuit の注視距離 [m]。短いと切り遅れが減るがふらつく、長いとインを削る",
    "v_max": "直線の上限速度 [m/s]",
    "a_lat_target": "コーナーで狙う横加速度 [m/s^2]。タイヤの限界 (約 4.4) を超えると滑って膨らむ",
    "brake_decel": "速度計画の減速度 [m/s^2]。大きいほどコーナー手前のブレーキが遅い (突っ込む)",
}


def _speed_plan(p: Params):
    v = np.minimum(p.v_max, np.sqrt(p.a_lat_target / np.maximum(np.abs(REF_K), 1e-3)))
    ds = np.diff(np.concatenate([REF_S, [REF_LEN]]))
    for _ in range(2):  # 一周を 2 回なめて周回の継ぎ目もつなぐ
        for i in range(len(v) - 1, -1, -1):
            j = (i + 1) % len(v)
            v[i] = min(v[i], math.sqrt(v[j] ** 2 + 2 * p.brake_decel * ds[i]))
    return v


def simulate(p: Params, laps=3, dt=0.02, t_max=120.0, seed=0):
    """パラメータ p で走らせ、/sim/ground_truth 相当の列を持つ DataFrame を返す。"""
    p = p.clipped()
    rng = np.random.default_rng(seed)
    vplan = _speed_plan(p)
    i0 = int(np.argmin(np.abs(REF[:, 0] - (START["x"] - 0.35)) + 10 * (REF[:, 1] > 2.0)))
    x, y = REF[i0]
    yaw, v, delta = REF_HD[i0], 0.0, 0.0
    near = i0
    rows, lap, contact_prev = [], 0, False
    t = 0.0
    while t < t_max and lap <= laps:
        # 最近点を前方だけ探す (周回を逆戻りしない)
        cand = (near + np.arange(-5, 40)) % len(REF)
        near = int(cand[np.argmin(np.hypot(REF[cand, 0] - x, REF[cand, 1] - y))])
        # 注視点
        j, acc = near, 0.0
        while acc < p.lookahead_m:
            k = (j + 1) % len(REF)
            acc += math.hypot(*(REF[k] - REF[j]))
            j = k
        tx, ty = REF[j]
        alpha = math.atan2(ty - y, tx - x) - yaw
        kap = 2 * math.sin(alpha) / max(p.lookahead_m, 1e-3)
        d_cmd = float(np.clip(math.atan(WHEELBASE * kap), -DELTA_MAX, DELTA_MAX))
        # アクチュエータ: 実現率 × 一次遅れ (80 ms)
        d_target = float(np.clip(p.steer_realization * d_cmd, -DELTA_MAX, DELTA_MAX))
        delta += (d_target - delta) * min(1.0, dt / 0.08)
        # 速度
        v_ref = vplan[j if v > 1.5 else near]
        a = np.clip((v_ref - v) / 0.2, -6.0, 3.0)
        v = max(0.0, v + a * dt)
        # 横の限界: 超えたぶんだけ曲がらない (アンダーステア)
        k_cmd = math.tan(delta) / WHEELBASE
        k_max = A_LAT_PHYS / max(v * v, 1e-3)
        k_act = float(np.clip(k_cmd, -k_max, k_max))
        slip = abs(k_cmd) > k_max
        yaw += v * k_act * dt + rng.normal(0, 0.002)
        x += v * math.cos(yaw) * dt
        y += v * math.sin(yaw) * dt
        # 壁: 押し戻して減速
        clr, q = wall_clearance(np.array([[x, y]]))
        contact = bool(clr[0] < 0)
        if contact:
            n = np.array([x, y]) - q[0]
            n /= max(np.linalg.norm(n), 1e-6)
            x, y = np.array([x, y]) - n * clr[0]
            v *= 0.92
        # 周回 (start3 を東向きに通過)
        if rows and rows[-1]["x"] < START["x"] <= x and START["y0"] <= y <= START["y1"]:
            lap += 1
        rows.append(dict(t=t, x=x, y=y, yaw=math.atan2(math.sin(yaw), math.cos(yaw)), v=v,
                         steer_cmd=d_cmd, steer_rad=delta, slip=slip, collision=contact, lap=lap))
        contact_prev = contact
        t += dt
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 解析
def _resample(df, hz=20.0):
    t = df["t"].to_numpy(float)
    t = t - t[0]
    grid = np.arange(0, t[-1], 1 / hz)
    out = {"t": grid}
    for c in df.columns:
        if c == "t" or not np.issubdtype(df[c].dtype, np.number) and df[c].dtype != bool:
            continue
        col = df[c].to_numpy(float)
        if c == "yaw":
            col = np.unwrap(col)
        out[c] = np.interp(grid, t, col)
    return pd.DataFrame(out)


def detect_laps(df):
    x, y = df["x"].to_numpy(), df["y"].to_numpy()
    cross = np.where((x[:-1] < START["x"]) & (x[1:] >= START["x"]) &
                     (y[1:] >= START["y0"]) & (y[1:] <= START["y1"]))[0] + 1
    return cross


def analyze(df_raw, label="走行"):
    """t,x,y (+v, steer_rad) を持つ表から、コーチに渡す指標をまとめる。"""
    df = df_raw.copy()
    df = df[np.isfinite(df["x"]) & np.isfinite(df["y"])].reset_index(drop=True)
    if "v" not in df or df["v"].isna().all():
        dt = np.gradient(df["t"].to_numpy(float))
        df["v"] = np.hypot(np.gradient(df["x"].to_numpy()), np.gradient(df["y"].to_numpy())) / np.maximum(dt, 1e-3)
    df = _resample(df)
    xy = df[["x", "y"]].to_numpy()
    s, lat, _ = project(xy)
    clr, _ = wall_clearance(xy)
    df["s"], df["lat"], df["clear"] = s, lat, clr
    moving = df["v"].to_numpy() > 0.2

    cross = detect_laps(df)
    lap_times = list(np.diff(df["t"].to_numpy()[cross])) if len(cross) > 1 else []
    lap_id = np.zeros(len(df), int)
    for n, c in enumerate(cross, 1):
        lap_id[c:] = n
    df["lap"] = lap_id
    in_lap = (lap_id >= 1) & (lap_id < len(cross)) if len(cross) > 1 else moving
    if not in_lap.any():
        in_lap = moving

    contacts = np.where(np.diff((clr < 0).astype(int)) == 1)[0] + 1
    corners = []
    for c in CORNERS:
        m = in_lap & _s_in(s, c["s0"] - 0.6, c["s1"] + 0.3)
        if m.sum() < 3:
            continue
        k_sign = 1 if c["dir"] == "左" else -1
        outward = -k_sign * lat[m]        # 正 = コーナーの外側へ膨らんだ
        entry = in_lap & _s_in(s, c["s0"] - 0.6, c["s0"])
        cm = in_lap & _s_in(s, c["s0"], c["s1"])
        corners.append(dict(
            id=c["id"], name=c["name"], x=c["x"], y=c["y"], r_min_m=round(c["r_min"], 2),
            angle_deg=round(c["angle_deg"]),
            entry_speed=round(float(df["v"][entry].mean()), 2) if entry.any() else None,
            min_speed=round(float(df["v"][cm].min()), 2) if cm.any() else None,
            ideal_speed=round(math.sqrt(A_LAT_PHYS * c["r_min"]), 2),
            max_wide_m=round(float(outward.max()), 3),
            mean_wide_m=round(float(outward.mean()), 3),
            min_clear_m=round(float(clr[m].min()), 3) + 0.0,
            contacts=int(sum(1 for i in contacts if m[i])),
            time_s=round(float(cm.sum() / 20.0 / max(1, len(lap_times) or 1)), 2),
        ))
    worst = sorted(corners, key=lambda c: (-c["contacts"], c["min_clear_m"]))
    summary = dict(
        label=label,
        duration_s=round(float(df["t"].iloc[-1]), 1),
        laps=len(lap_times),
        lap_times_s=[round(float(x), 2) for x in lap_times],
        best_lap_s=round(float(min(lap_times)), 2) if lap_times else None,
        mean_speed=round(float(df["v"][moving].mean()), 2) if moving.any() else 0.0,
        max_speed=round(float(df["v"].max()), 2),
        wall_contacts=int(len(contacts)),
        min_wall_clear_m=round(float(clr[in_lap].min()), 3) + 0.0,
        cte_rms_m=round(float(np.sqrt(np.mean(lat[in_lap] ** 2))), 3),
        corners=corners,
        worst_corners=[c["id"] for c in worst[:3]],
    )
    if "steer_rad" in df and df["steer_rad"].abs().max() > 1e-6:
        st = np.abs(df["steer_rad"].to_numpy()[in_lap])
        summary["steer_saturation_pct"] = round(float(np.mean(st > DELTA_MAX * 0.95) * 100), 1)
    df["contact_start"] = False
    df.loc[contacts, "contact_start"] = True
    return summary, df


def _s_in(s, a, b):
    a, b = a % REF_LEN, b % REF_LEN
    return (s >= a) & (s <= b) if a <= b else (s >= a) | (s <= b)


def run_and_analyze(p: Params, label):
    df = simulate(p)
    summary, dfa = analyze(df, label)
    summary["params"] = asdict(p.clipped())
    return summary, dfa
