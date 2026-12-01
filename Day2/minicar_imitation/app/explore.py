# -*- coding: utf-8 -*-
"""第 2 回「モデルを探索する」用：同じタスクを、大きさの違うモデルで解いて並べる (Whisper の tiny〜large と同じ見方)。

  rows, info = compare_sizes(edf)          # 学習 → sim で 3 周 → 成績・大きさ・速さを 1 表に
"""
import io
import time
import warnings

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import policy as P
import track as T


def _mlp(h):
    return lambda: make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=h, max_iter=800, early_stopping=True,
                                                                random_state=0))


# 同じタスク (観測 7 → 行動 2) の「ファミリー」。slug は Hub のリポジトリ名に使う。
FAMILY = {
    "線形回帰": dict(slug="linear", kind="線形モデル（Ridge 回帰）", arch="観測 7 個の重み付き和 + 定数（出力ごと）",
                 make=lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0))),
    "MLP-tiny": dict(slug="mlp-tiny", kind="ニューラルネット（MLP）", arch="隠れ層 8", make=_mlp((8,))),
    "MLP-small": dict(slug="mlp-small", kind="ニューラルネット（MLP）", arch="隠れ層 16-16", make=_mlp((16, 16))),
    "MLP-base": dict(slug="mlp-base", kind="ニューラルネット（MLP）", arch="隠れ層 64-64（アプリの「小さな NN」と同じ）",
                     make=_mlp((64, 64))),
    "MLP-large": dict(slug="mlp-large", kind="ニューラルネット（MLP）", arch="隠れ層 256-256-256", make=_mlp((256, 256, 256))),
    "勾配ブースティング": dict(slug="gbm", kind="決定木のアンサンブル（HistGradientBoosting）",
                      arch="木 最大 200 本 × 出力 2 つ（舵・速度で別々）",
                      make=lambda: MultiOutputRegressor(HistGradientBoostingRegressor(max_iter=200, random_state=0))),
}
POLICY_HZ = 1.0 / (3 * 0.02)  # policy.drive で方策を回す周期 (約 17 Hz)


def n_params(model):
    """学習で決まった数の個数。NN・線形は重み、木はノード数 (標準化の平均・分散は数えない)。"""
    est = model.steps[-1][1] if hasattr(model, "steps") else model
    if isinstance(est, MLPRegressor):
        return int(sum(w.size for w in est.coefs_) + sum(b.size for b in est.intercepts_)), "重み"
    if isinstance(est, Ridge):
        return int(est.coef_.size + np.size(est.intercept_)), "重み"
    if isinstance(est, MultiOutputRegressor):
        n = sum(len(t.nodes) for e in est.estimators_ for it in e._predictors for t in it)
        return int(n), "木のノード"
    return 0, "?"


def latency_ms(model, n=200):
    """1 回の判断 (観測 1 行 → 行動) にかかる時間。sim と同じく 1 行ずつ predict する。"""
    x = P.observe(1.0, 1.0, 0.0, 1.5)
    model.predict(x)
    t0 = time.perf_counter()
    for _ in range(n):
        model.predict(x)
    return (time.perf_counter() - t0) / n * 1000


def slim(model):
    """保存用のコピー。予測に要らない学習途中の状態 (Adam の内部状態・損失の履歴など) を外す。"""
    import copy
    m = copy.deepcopy(model)
    est = m.steps[-1][1] if hasattr(m, "steps") else m
    if isinstance(est, MLPRegressor):
        for k in ("_optimizer", "_best_coefs", "_best_intercepts", "loss_curve_", "validation_scores_"):
            if hasattr(est, k):
                delattr(est, k)
    return m


def file_kb(model):
    """skops 形式で保存したときの大きさ (Hub に置くファイルの大きさ)。"""
    import skops.io as sio
    return len(sio.dumps(slim(model))) / 1024


def train_family(edf, names, augment_data):
    """FAMILY のモデルを同じデータ・同じ分け方で学習する。policy.train の大きさ違い版。"""
    saved = dict(P.MODELS)
    try:
        P.MODELS.clear()
        P.MODELS.update({k: FAMILY[k]["make"] for k in names})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            return P.train(edf, names, augment_data=augment_data)
    finally:
        P.MODELS.clear()
        P.MODELS.update(saved)


def compare_sizes(edf, names=None, aug_modes=(True, False), progress=None):
    """学習 → 大きさ・速さを測る → sim で走らせる、をファミリー全部で。行ごとに 1 モデル。"""
    names = names or list(FAMILY)
    rows, infos, runs = [], {}, {}
    total = len(names) * len(aug_modes)
    for aug in aug_modes:
        res, info, _ = train_family(edf, names, aug)
        infos[aug] = info
        for r in res:
            if progress:
                progress(len(rows) / total, desc=f"sim で走らせる: {r['name']}{'＋拡張' if aug else ''}")
            s, dfa = T.analyze(P.drive(r["model"]), r["name"])
            npar, unit = n_params(r["model"])
            label = r["name"] + ("＋拡張" if aug else "")
            row = dict(label=label, name=r["name"], slug=FAMILY[r["name"]]["slug"] + ("-aug" if aug else ""), aug=aug,
                       params=npar, params_unit=unit, file_kb=file_kb(r["model"]), train_s=r["train_s"],
                       latency_ms=latency_ms(r["model"]), steer_mae_deg=r["steer_mae_deg"], speed_mae=r["speed_mae"],
                       best_lap_s=s["best_lap_s"], laps=s["laps"], wall_contacts=s["wall_contacts"],
                       cte_rms_m=s["cte_rms_m"], model=r["model"])
            rows.append(row)
            runs[label] = (label, dfa, s)
    return rows, infos, runs


def table(rows, expert=None):
    """Whisper のサイズ表と同じ向きで並べた表 (pandas)。"""
    import pandas as pd
    t = []
    if expert:
        t.append({"モデル": "🧑 手本", "大きさ": "—", "ファイル [KB]": "—", "学習 [s]": "—", "1 回の判断 [ms]": "—",
                  "舵の誤差 [deg]（オフライン）": "—", "ベストラップ [s]（sim）": expert["best_lap_s"],
                  "壁接触": expert["wall_contacts"]})
    for r in rows:
        t.append({"モデル": r["label"], "大きさ": f"{r['params']:,} {r['params_unit']}", "ファイル [KB]": round(r["file_kb"], 1),
                  "学習 [s]": round(r["train_s"], 2), "1 回の判断 [ms]": round(r["latency_ms"], 2),
                  "舵の誤差 [deg]（オフライン）": round(r["steer_mae_deg"], 2),
                  "ベストラップ [s]（sim）": r["best_lap_s"] or "周回できず", "壁接触": r["wall_contacts"]})
    return pd.DataFrame(t)


def pick(rows):
    """走らせて一番 (周回できたもののうち、接触が少ない → 速い) と、オフラインで一番。"""
    ok = [r for r in rows if r["laps"] >= 1]
    best_run = min(ok, key=lambda r: (r["wall_contacts"], r["best_lap_s"])) if ok else None
    best_off = min(rows, key=lambda r: r["steer_mae_deg"])
    return best_run, best_off


def summary_md(rows, expert):
    best_run, best_off = pick(rows)
    big = max(rows, key=lambda r: r["params"])
    lines = []
    if best_run:
        lines.append(f"**走らせて一番**: {best_run['label']}（{best_run['params']:,} {best_run['params_unit']}・"
                     f"ベスト {best_run['best_lap_s']:.2f} s・接触 {best_run['wall_contacts']} 回）")
    lines.append(f"**オフラインで一番**: {best_off['label']}（舵の誤差 {best_off['steer_mae_deg']:.2f}°）")
    lines.append(f"**一番大きい**: {big['label']}（{big['params']:,} {big['params_unit']}・"
                 f"{'ベスト ' + format(big['best_lap_s'], '.2f') + ' s' if big['best_lap_s'] else '周回できず'}・"
                 f"接触 {big['wall_contacts']} 回）")
    budget = 1000 / POLICY_HZ
    slow = [r["label"] for r in rows if r["latency_ms"] > budget * 0.2]
    lines.append(f"**速さ**: 方策は約 {POLICY_HZ:.0f} Hz（1 回 {budget:.0f} ms 以内）で回す。"
                 + (f"判断に 2 割以上かかるもの: {', '.join(slow)}" if slow else "どれも余裕で間に合う（この PC の CPU で）。"))
    return "\n\n".join(lines)
