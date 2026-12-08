# -*- coding: utf-8 -*-
"""AI サロゲートモデル：台上試験のデータから、燃費と制約値（ノック・筒内圧・排気温度・燃焼変動）を予測する。

流れ
  1. 台上試験データを作る（版を付けて固定）: data/bench_v1.csv（ランダムに 240 点）、bench_v2.csv（v1 ＋ 運転点まわりを 160 点追加）
     評価用データ data/test.csv は版によらず固定（同じテストデータで比べる）
  2. サロゲートモデルを学習（scikit-learn）: モデルの種類・特徴量・学習データの版・seed のどれか一つだけ変えて比べる
  3. 評価: 燃費の誤差、制約の当たり外れ（特に境界付近）
  4. サロゲートモデルで点火時期 × EGR 率の最適値を探し、最後は台上（シミュレータ）で確かめる
"""
from __future__ import annotations

import hashlib
import math
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

import engine as E
import physics as PH

warnings.filterwarnings("ignore", module="sklearn")
DATA = Path(__file__).parent / "data"
TARGETS = {"bsfc": "燃費 BSFC [g/kWh]", "knock_index": "ノック指標（1 超でノック）", "pmax_bar": "筒内最高圧 [bar]",
           "exhaust_c": "排気温度 [℃]", "cov_pct": "燃焼変動 COV [%]"}
LIMITS = {"knock_index": 1.0, "pmax_bar": E.LIMITS["pmax_bar"], "exhaust_c": E.LIMITS["exhaust_c"], "cov_pct": E.LIMITS["cov_pct"]}
def _gp(seed, nf):
    return make_pipeline(StandardScaler(), GaussianProcessRegressor(
        kernel=ConstantKernel(1.0) * RBF([1.0] * nf) + WhiteKernel(1e-2), normalize_y=True, random_state=seed,
        n_restarts_optimizer=1))


def _lgbm(seed, nf):
    import lightgbm as lgb
    return lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=15, min_child_samples=5,
                             subsample=0.8, subsample_freq=1, colsample_bytree=0.9, random_state=seed, verbose=-1)


def _catboost(seed, nf):
    from catboost import CatBoostRegressor
    return CatBoostRegressor(iterations=600, depth=4, learning_rate=0.05, random_seed=seed, verbose=0, allow_writing_files=False)


class TabPFNModel:
    """TabPFN（表データ用の基盤モデル）。学習せずに「文脈」として学習データを渡して予測する。分位点から不確かさも出せる。
    CPU では重いので推定器の数を減らす（GPU 推奨）。重みのダウンロードに Prior Labs のトークン TABPFN_TOKEN と、
    事前に platform.priorlabs.ai の Licenses で使う版（v3.5）のライセンス同意が要る（https://docs.priorlabs.ai/how-to-access-gated-models）。"""

    def __init__(self, seed=0):
        self.seed = seed

    def fit(self, X, y):
        import torch
        os.environ.setdefault("TABPFN_NO_BROWSER", "1")   # Colab ではブラウザでのログインができないので切る（公式の手順）
        from tabpfn import TabPFNRegressor
        gpu = torch.cuda.is_available()
        # 既定の版（tabpfn 7 以降は v3.5）はローカルで動く。最新の TabPFN-4 は API 専用なのでここでは使わない
        self.m = TabPFNRegressor(n_estimators=4 if gpu else 1, random_state=self.seed, device="cuda" if gpu else "cpu")
        self.m.fit(X, y)
        return self

    def predict(self, X):
        return np.asarray(self.m.predict(X))

    def predict_std(self, X):
        q = self.m.predict(X, output_type="quantiles", quantiles=[0.159, 0.841])
        return (np.asarray(q[1]) - np.asarray(q[0])) / 2


class AverageEnsemble:
    """アンサンブル（平均）。メンバーの予測を平均し、不確かさは「メンバーどうしのばらつき」と「GP の不確かさ」を合わせる。"""

    def __init__(self, members, seed, nf):
        self.names = members
        self.members = [MODELS[n](seed, nf) for n in members]

    def fit(self, X, y):
        for m in self.members:
            m.fit(X, y)
        return self

    def predict(self, X):
        return np.mean([m.predict(X) for m in self.members], axis=0)

    def predict_std(self, X):
        P = np.array([m.predict(X) for m in self.members])
        var = P.var(axis=0)                                           # メンバーどうしの意見の割れ
        for n, m in zip(self.names, self.members):
            if n.startswith("ガウス"):                                  # GP 自身の不確かさも足す
                var = var + m[-1].predict(m[:-1].transform(X), return_std=True)[1] ** 2 / len(self.members)
        return np.sqrt(var)


def _stacking(seed, nf, members):
    from sklearn.ensemble import StackingRegressor
    from sklearn.linear_model import RidgeCV
    return StackingRegressor([(f"m{i}", MODELS[n](seed, nf)) for i, n in enumerate(members)], final_estimator=RidgeCV(), cv=5)


ENSEMBLE_MEMBERS = ["ランダムフォレスト", "LightGBM", "CatBoost", "ガウス過程（不確かさ付き）"]
TOP2_MEMBERS = ["ガウス過程（不確かさ付き）", "CatBoost"]
MODELS = {
    # 比べる基準（従来）
    "線形回帰（2 次の多項式）": lambda seed, nf: make_pipeline(StandardScaler(), PolynomialFeatures(2), Ridge(alpha=1.0)),
    "ランダムフォレスト": lambda seed, nf: RandomForestRegressor(n_estimators=200, min_samples_leaf=2, random_state=seed, n_jobs=-1),
    "勾配ブースティング": lambda seed, nf: GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, random_state=seed),
    "ニューラルネット（MLP）": lambda seed, nf: make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 64), max_iter=3000,
                                                                                         learning_rate_init=3e-3, alpha=1e-3,
                                                                                         random_state=seed)),
    "ガウス過程（不確かさ付き）": _gp,
    # 新しいライブラリ
    "LightGBM": _lgbm,
    "CatBoost": _catboost,
    "TabPFN（表データの基盤モデル・不確かさ付き）": lambda seed, nf: TabPFNModel(seed),
    # アンサンブル
    "アンサンブル（平均：RF＋LightGBM＋CatBoost＋GP・不確かさ付き）": lambda seed, nf: AverageEnsemble(ENSEMBLE_MEMBERS, seed, nf),
    "アンサンブル（平均：GP＋CatBoost＝上位 2 つ・不確かさ付き）": lambda seed, nf: AverageEnsemble(TOP2_MEMBERS, seed, nf),
    "アンサンブル（スタッキング：RF＋LightGBM＋CatBoost＋GP → Ridge）": lambda seed, nf: _stacking(seed, nf, ENSEMBLE_MEMBERS),
    # 物理＋ML（グレーボックス）: physics.py の式で大筋を出し、ML は台上とのずれ（残差）だけを学ぶ
    "物理式だけ（ML なし）": lambda seed, nf: PH.Zero(),
    "物理＋ML（ずれを GP で学習・不確かさ付き）": _gp,
    "物理＋ML（ずれを CatBoost で学習）": _catboost,
}
GRAYBOX = [k for k in MODELS if k.startswith("物理")]
NEW_MODELS = ["LightGBM", "CatBoost", "TabPFN（表データの基盤モデル・不確かさ付き）"]
ENSEMBLES = [k for k in MODELS if k.startswith("アンサンブル")]
UNCERTAINTY = ("ガウス", "TabPFN", "アンサンブル（平均", "物理＋ML（ずれを GP")
BOARD_DEFAULT = ["ランダムフォレスト", "ガウス過程（不確かさ付き）", "LightGBM", "CatBoost", "TabPFN（表データの基盤モデル・不確かさ付き）",
                 "アンサンブル（平均：RF＋LightGBM＋CatBoost＋GP・不確かさ付き）", "アンサンブル（平均：GP＋CatBoost＝上位 2 つ・不確かさ付き）",
                 "物理式だけ（ML なし）", "物理＋ML（ずれを GP で学習・不確かさ付き）", "物理＋ML（ずれを CatBoost で学習）"]


def model_available(name):
    """(使えるか, 理由)。入っていないライブラリやトークンが無いモデルは飛ばす。"""
    import importlib.util
    need = {"LightGBM": ["lightgbm"], "CatBoost": ["catboost"], "TabPFN": ["tabpfn", "torch"]}
    libs = []
    for key, mods in need.items():
        if key in name or (name.startswith("アンサンブル") and key in ("LightGBM", "CatBoost")):
            libs += mods
    miss = [m for m in libs if importlib.util.find_spec(m) is None]
    if miss:
        return False, f"{', '.join(miss)} が入っていない（pip install {' '.join(miss)}）"
    if name.startswith("TabPFN"):
        if not os.environ.get("TABPFN_TOKEN"):
            return False, "TABPFN_TOKEN が無い（Prior Labs のトークンをシークレットに登録。GPU ランタイム推奨）"
        if not _has_gpu() and os.environ.get("TABPFN_ALLOW_CPU") != "1":
            return False, ("GPU が無い（CPU だと 1 回の学習・予測に数十分かかり止まって見えるので飛ばします。"
                           "ランタイム → ランタイムのタイプを変更 → T4 GPU。どうしても CPU で試すなら TABPFN_ALLOW_CPU=1）")
    return True, ""


def tabpfn_preflight(limit_s=90):
    """TabPFN を本番で回す前に、小さなデータで 1 回試して速さを見る（重みの読み込み・GPU の確認も兼ねる）。
    遅すぎる・失敗するなら飛ばす。止まって見える時間を作らないため。"""
    t = time.time()
    try:
        rng = np.random.default_rng(0)
        X, y = rng.uniform(size=(100, 5)), rng.uniform(size=100)
        m = TabPFNModel(0).fit(X, y)
        m.predict(rng.uniform(size=(300, 5)))
    except Exception as ex:
        return False, f"試しに動かしたら失敗（{str(ex).splitlines()[0][:160]}）。ライセンス同意と TABPFN_TOKEN を確かめてください"
    sec = time.time() - t
    if sec > limit_s:
        return False, f"試しの小さな学習だけで {sec:.0f} 秒かかった（本番はこの数十倍）。GPU ランタイムで試してください"
    print(f"TabPFN の試運転 OK（{sec:.0f} 秒、{'GPU' if _has_gpu() else 'CPU'}）", flush=True)
    return True, ""


def _has_gpu():
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def available_models():
    return [m for m in MODELS if model_available(m)[0]]


FEATURES = {
    "基本（回転数・負荷・点火時期・EGR 率）": ["rpm", "load", "spark", "egr"],
    "基本 ＋ 物理の特徴量（推定燃焼重心）": ["rpm", "load", "spark", "egr", "ca50_est"],
}
DATA_VERSIONS = ["v1", "v2"]


# ------------------------------------------------------------------ 1. データ
def _bench_rows(points, rng):
    rows = []
    for rpm, load, spark, egr in points:
        op = dict(rpm=float(rpm), load=float(load), weight=1.0)
        r = E.evaluate(E.SPEC_8C, float(spark), float(egr), op, rng=rng)
        f = rng.normal(0, 0.02)                      # 制約値の計測も少しばらつく
        rows.append(dict(rpm=round(rpm), load=round(load, 3), spark=round(spark, 1), egr=round(egr, 1),
                         bsfc=round(r.bsfc_meas, 2), knock_index=round(r.knock_index * (1 + f), 3),
                         pmax_bar=round(r.pmax_bar * (1 + f / 2), 1), exhaust_c=round(r.exhaust_c + rng.normal(0, 5), 1),
                         cov_pct=round(max(0.5, r.cov_imep_pct * (1 + 4 * f)), 2), bsfc_true=round(r.bsfc, 2)))
    return pd.DataFrame(rows)


def make_data():
    """data/ の 3 ファイルを作り直す（開発用。普段は同梱のファイルを使う＝版を固定）。"""
    DATA.mkdir(exist_ok=True)
    rng = np.random.default_rng(20261208)
    n1 = 240
    u = rng.uniform(size=(n1, 4))
    pts1 = np.c_[2000 + 3000 * u[:, 0], 0.3 + 0.65 * u[:, 1], 5 + 45 * u[:, 2], 30 * u[:, 3]]
    v1 = _bench_rows(pts1, rng)
    # v2: 実際に使う 3 つの運転点のまわりを、使いそうな点火時期・EGR 率で 160 点追加
    add = []
    for name, p in E.OPERATING_POINTS.items():
        for _ in range(53 if not name.startswith("高") else 54):
            add.append([p["rpm"] * rng.uniform(0.95, 1.05), p["load"] * rng.uniform(0.95, 1.05),
                        rng.uniform(12, 45), rng.uniform(0, 28)])
    v2 = pd.concat([v1, _bench_rows(np.array(add), rng)], ignore_index=True)
    # テスト: 3 つの運転点で、点火時期 × EGR 率の格子（版によらず固定）
    grid = [[p["rpm"], p["load"], s, e] for p in E.OPERATING_POINTS.values()
            for s in np.arange(8, 48.1, 4) for e in np.arange(0, 28.1, 4)]
    test = _bench_rows(np.array(grid, dtype=float), np.random.default_rng(777))
    v1.to_csv(DATA / "bench_v1.csv", index=False)
    v2.to_csv(DATA / "bench_v2.csv", index=False)
    test.to_csv(DATA / "test.csv", index=False)


def data_revision(name: str) -> str:
    return hashlib.sha1((DATA / f"{name}.csv").read_bytes()).hexdigest()[:7]


def load(name: str) -> pd.DataFrame:
    return add_features(pd.read_csv(DATA / f"{name}.csv"))


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """物理の特徴量: 推定燃焼重心 = −点火時期 ＋ 着火遅れ ＋ 燃焼期間の半分。
    「EGR 率が高いほど着火遅れが長い」（特開2023-078856）という知識を、式の形でモデルに渡す。係数は大まかな値。"""
    df = df.copy()
    e = df["egr"] / 100
    delay = 14 * (1 + 2.6 * e) * (df["rpm"] / 3500) ** 0.35
    burn = 40 * (1 + 1.4 * e) * (df["rpm"] / 3500) ** 0.25
    df["ca50_est"] = -df["spark"] + delay + 0.5 * burn
    return df


# ------------------------------------------------------------------ 2. 学習
class Surrogate:
    """目的ごとに 1 つずつモデルを持つ（燃費・ノック指標・筒内圧・排気温度・COV）。"""

    def __init__(self, model: str, features: str, data_version: str, seed: int = 0, train: pd.DataFrame | None = None):
        self.model_name, self.features_name, self.data_version, self.seed = model, features, data_version, seed
        self.cols = FEATURES[features]
        self.models = {}
        self.graybox = model in GRAYBOX
        self.train = train                            # シナリオ（少データ・外挿）用に学習データを差し替えるとき

    def fit(self):
        ok, why = model_available(self.model_name)
        if not ok:
            raise RuntimeError(f"{self.model_name} は使えません：{why}")
        df = self.train if self.train is not None else load(f"bench_{self.data_version}")
        X = df[self.cols].to_numpy()
        phys = PH.predict(df) if self.graybox else None
        t = time.time()
        for k in TARGETS:
            y = df[k].to_numpy()
            if self.graybox:
                y = PH.to_residual(k, y, phys[k].to_numpy())   # 物理式とのずれだけを学ぶ
            elif k == "bsfc":
                y = np.log(y)                         # 燃費は極端な値があるので対数で学習
            m = MODELS[self.model_name](self.seed, len(self.cols))
            m.fit(X, y)
            self.models[k] = m
        self.fit_seconds = time.time() - t
        self.n_train = len(df)
        return self

    def predict(self, df: pd.DataFrame, return_std=False):
        df = add_features(df) if "ca50_est" not in df else df
        X = df[self.cols].to_numpy()
        out = {}
        phys = PH.predict(df) if self.graybox else None
        for k, m in self.models.items():
            p = m.predict(X)
            if self.graybox:
                out[k] = PH.from_residual(k, p, phys[k].to_numpy())
            else:
                out[k] = np.exp(p) if k == "bsfc" else p
        out = pd.DataFrame(out, index=df.index)
        if return_std and self.model_name.startswith(UNCERTAINTY):
            m = self.models["bsfc"]
            if self.model_name.startswith(("ガウス", "物理")):
                mu, sd = m[-1].predict(m[:-1].transform(X), return_std=True)
            else:
                mu, sd = m.predict(X), m.predict_std(X)
            if self.graybox:
                mu = np.log(out["bsfc"].to_numpy())
            out["bsfc_sd"] = np.exp(mu) * sd                     # 対数で学習したので、元の単位に戻す（近似）
        return out


def violates(pred: pd.DataFrame, margin: float = 0.0) -> pd.Series:
    """予測値で制約を判定。margin=0.05 なら上限の 95% を超えたら違反とみなす（安全側に余裕）。"""
    bad = pd.Series(False, index=pred.index)
    for k, lim in LIMITS.items():
        bad |= pred[k] > lim * (1 - margin)
    return bad


def true_violates(df: pd.DataFrame) -> pd.Series:
    bad = pd.Series(False, index=df.index)
    for k, lim in LIMITS.items():
        bad |= df[k] > lim
    return bad


def boundary_margin(df: pd.DataFrame) -> pd.Series:
    """一番きつい制約まで、あと何 % 余裕があるか（負なら違反）。"""
    return pd.concat([(1 - df[k] / lim) * 100 for k, lim in LIMITS.items()], axis=1).min(axis=1)


# ------------------------------------------------------------------ 3. 評価
def evaluate(s: Surrogate, margin: float = 0.0, test: pd.DataFrame | None = None):
    test = load("test") if test is None else test
    pred = s.predict(test)
    ok = test["bsfc"] < 400                          # 評価は現実に使う範囲（極端な点を除く）
    err = (pred["bsfc"] - test["bsfc"])[ok]
    rmse = float(np.sqrt((err ** 2).mean()))
    mape = float((err.abs() / test["bsfc"][ok]).mean() * 100)
    tv, pv = true_violates(test), violates(pred, margin)
    mb = boundary_margin(test).abs()
    near = mb < 10                                    # 境界から ±10% 以内
    acc_all = float((tv == pv).mean() * 100)
    acc_near = float((tv[near] == pv[near]).mean() * 100) if near.any() else float("nan")
    missed = int((tv & ~pv).sum())                    # 本当は違反なのに OK と予測（危ない外れ）
    false_alarm = int((~tv & pv).sum())
    detail = test.assign(pred_bsfc=pred["bsfc"], pred_violate=pv, true_violate=tv, near=near, margin_pct=boundary_margin(test))
    return dict(rmse_bsfc=rmse, mape_bsfc=mape, acc_all=acc_all, acc_near=acc_near, missed=missed, false_alarm=false_alarm,
                n_near=int(near.sum()), noise_floor=float(np.sqrt(((test["bsfc"] - test["bsfc_true"])[ok] ** 2).mean()))), detail


# ------------------------------------------------------------------ 4. 最適化 → 台上で確かめる
def optimize(s: Surrogate, margin: float = 0.05):
    """3 つの運転点それぞれで、サロゲートモデルの予測が制約を守る範囲で燃費が最小の点火時期 × EGR 率を探す。
    そのあと台上（シミュレータの真値）で確かめ、本当の最適と比べる。"""
    rows = []
    for name, p in E.OPERATING_POINTS.items():
        S, G = np.meshgrid(np.arange(0, 55.01, 0.5), np.arange(0, 30.01, 1.0))
        cand = pd.DataFrame(dict(rpm=p["rpm"], load=p["load"], spark=S.ravel(), egr=G.ravel()))
        pred = s.predict(cand)
        okp = ~violates(pred, margin)
        # ルールで決まっている制約（低負荷での EGR 上限）は AI に学習させず、そのまま守る
        if p["load"] < 0.5:
            okp &= cand["egr"] <= E.LIMITS["egr_deposit_pct"]
        if not okp.any():
            rows.append({"運転点": name.split(" (")[0], "結果": "制約を守る点が見つからない"})
            continue
        i = pred["bsfc"][okp].idxmin()
        sp, eg = cand.loc[i, "spark"], cand.loc[i, "egr"]
        bench = E.evaluate(E.SPEC_8C, sp, eg, name)
        best = E.best_setting(E.SPEC_8C, name)
        rows.append({"運転点": name.split(" (")[0], "サロゲートモデルの提案 点火/EGR": f"{sp:.1f}° / {eg:.0f}%",
                     "予測 BSFC": round(float(pred.loc[i, "bsfc"]), 1), "台上で確かめた BSFC": round(bench.bsfc, 1),
                     "台上の制約": "OK" if bench.ok else " / ".join(bench.violations),
                     "本当の最適 点火/EGR": f"{best.spark_btdc:.1f}° / {best.egr_pct:.0f}%", "本当の最適 BSFC": round(best.bsfc, 1),
                     "最適との差 %": round((bench.bsfc / best.bsfc - 1) * 100, 2), "_ok": bench.ok, "_w": p["weight"],
                     "_gap": (bench.bsfc / best.bsfc - 1) * 100})
    df = pd.DataFrame(rows)
    summary = dict(all_ok=bool(df["_ok"].all()) if "_ok" in df else False,
                   gap=float((df["_gap"] * df["_w"]).sum() / df["_w"].sum()) if "_gap" in df else float("nan"))
    return df.drop(columns=[c for c in df.columns if c.startswith("_")]), summary


def map_grid(s: Surrogate, op: str):
    """等高線用: 点火時期 × EGR 率でのサロゲートモデルの燃費予測と制約境界、真の値。"""
    p = E.OPERATING_POINTS[op]
    sp, eg = np.arange(0, 55.01, 1.0), np.arange(0, 30.01, 1.0)
    S, G = np.meshgrid(sp, eg)
    cand = pd.DataFrame(dict(rpm=p["rpm"], load=p["load"], spark=S.ravel(), egr=G.ravel()))
    pred = s.predict(cand)
    true = [E.evaluate(E.SPEC_8C, a, b, op) for a, b in zip(cand["spark"], cand["egr"])]
    tb = np.array([r.bsfc for r in true]).reshape(S.shape)
    tv = np.array([not r.ok for r in true]).reshape(S.shape)
    return sp, eg, pred["bsfc"].to_numpy().reshape(S.shape), violates(pred).to_numpy().reshape(S.shape), tb, tv


# ------------------------------------------------------------------ 5. 記録と、seed を変えた比較
def run(model, features, data_version, seed=0, margin=0.05, session="", log=True):
    s = Surrogate(model, features, data_version, seed).fit()
    m, detail = evaluate(s, 0.0)
    opt, summ = optimize(s, margin)
    row = {"モデル": model, "特徴量": "＋物理" if "物理" in features else "基本", "データ版": data_version,
           "データrev": data_revision(f"bench_{data_version}"), "テストrev": data_revision("test"), "seed": seed,
           "学習点数": s.n_train, "燃費 RMSE": round(m["rmse_bsfc"], 2), "燃費 誤差%": round(m["mape_bsfc"], 2),
           "制約の正解率%": round(m["acc_all"], 1), "境界付近の正解率%": round(m["acc_near"], 1),
           "見逃し（危ない外れ）": m["missed"], "最適化→台上で制約OK": "OK" if summ["all_ok"] else "違反あり",
           "最適との差%": round(summ["gap"], 2), "学習秒": round(s.fit_seconds, 1)}
    if log:
        mlflow_log(row, session)
    return s, row, m, detail, opt


def mlflow_log(row: dict, session=""):
    import experiments as X
    if not X.MLFLOW:
        return
    import mlflow
    try:
        mlflow.set_experiment("rotary_surrogate")
        with mlflow.start_run(run_name=f"{row['モデル']}・{row['特徴量']}・{row['データ版']}・seed{row['seed']}"):
            mlflow.log_params({"model": row["モデル"], "features": row["特徴量"], "data_version": row["データ版"],
                               "data_revision": row["データrev"], "test_revision": row["テストrev"], "seed": row["seed"],
                               "n_train": row["学習点数"]})
            mlflow.log_metrics({"rmse_bsfc": row["燃費 RMSE"], "mape_bsfc": row["燃費 誤差%"], "acc_constraint": row["制約の正解率%"],
                                "acc_near_boundary": row["境界付近の正解率%"] if not math.isnan(row["境界付近の正解率%"]) else -1,
                                "missed_violations": row["見逃し（危ない外れ）"], "opt_gap_pct": row["最適との差%"],
                                "fit_seconds": row["学習秒"]})
            mlflow.set_tags({"session": session, "opt_bench_ok": row["最適化→台上で制約OK"], "code_version": X.CODE_VERSION})
    except Exception as ex:
        X.disable_mlflow(ex)
    finally:
        try:
            mlflow.set_experiment("rotary_bench_lab")
        except Exception:
            pass


def seed_compare(model_a, model_b, features, data_version, seeds=(0, 1, 2, 3, 4), session=""):
    """2 つのモデルを seed を変えて何回か学習し、精度の差が seed の揺れより大きいかを見る。"""
    rows = []
    for mdl in (model_a, model_b):
        for sd in seeds:
            _, row, *_ = run(mdl, features, data_version, sd, session=session)
            rows.append(row)
    df = pd.DataFrame(rows)
    a = df[df["モデル"] == model_a]["燃費 RMSE"].to_numpy()
    b = df[df["モデル"] == model_b]["燃費 RMSE"].to_numpy()
    d = a - b
    n = len(d)
    se = d.std(ddof=1) / math.sqrt(n) if n > 1 else float("nan")
    import experiments as X
    t = X._t95(n - 1)
    return df, dict(mean=float(d.mean()), lo=float(d.mean() - t * se), hi=float(d.mean() + t * se),
                    sd_a=float(a.std(ddof=1)), sd_b=float(b.std(ddof=1)), n=n)


MODEL_BUDGET_S = 240     # 1 つのモデルにかける時間の上限（超えたら残りの seed を飛ばして、ほかのモデルの結果を出す）


def leaderboard(models, features, data_version, seeds=(0, 1, 2), session="", progress=None, verbose=False, budget_s=MODEL_BUDGET_S):
    """単体とアンサンブルを、同じデータ・同じ特徴量で seed を変えて学習し直し、平均と 95% 信頼区間で並べる（MLflow にも記録）。
    基準（baseline）との差が seed の揺れより大きいか（区間が 0 をまたがないか）も出す。"""
    import experiments as X
    rows = []
    models = [m for m in models if model_available(m)[0]]
    t_all = time.time()
    for i, mdl in enumerate(models):
        if mdl.startswith("TabPFN"):
            ok, why = tabpfn_preflight()
            if not ok:
                print(f"⏭️  {mdl} を飛ばしました：{why}", flush=True)
                continue
        t_m = time.time()
        for j, sd in enumerate(seeds):
            if progress:
                progress((i * len(seeds) + j) / (len(models) * len(seeds)), desc=f"{mdl[:20]}・seed {sd}")
            if verbose:
                print(f"[{i + 1}/{len(models)}] {mdl} ・ seed {sd}　（全体の経過 {time.time() - t_all:4.0f} 秒）", flush=True)
            try:
                _, row, *_ = run(mdl, features, data_version, sd, session=session)
            except Exception as ex:                    # 例: TabPFN のライセンス未同意・重みが取れない → そのモデルだけ飛ばす
                print(f"⏭️  {mdl} を飛ばしました：{str(ex).splitlines()[0][:200]}")
                break
            rows.append(row)
            used = time.time() - t_m
            if j + 1 < len(seeds) and used / (j + 1) * (j + 2) > budget_s:
                print(f"⏱️  {mdl} は 1 回 {used / (j + 1):.0f} 秒かかるので、時間の上限（{budget_s} 秒）を超えないよう残りの seed を飛ばします"
                      f"（seed {j + 1} 個だけの結果）", flush=True)
                break
    runs = pd.DataFrame(rows)
    models = [m for m in models if (runs["モデル"] == m).any()]
    base = models[0]
    b = runs[runs["モデル"] == base].set_index("seed")["燃費 RMSE"]
    out = []
    for mdl in models:
        d = runs[runs["モデル"] == mdl]
        a = d.set_index("seed")["燃費 RMSE"]
        diff = (a - b).dropna().to_numpy()
        n = len(diff)
        se = diff.std(ddof=1) / math.sqrt(n) if n > 1 else float("nan")
        t = X._t95(n - 1) if n > 1 else float("nan")
        lo, hi = diff.mean() - t * se, diff.mean() + t * se
        real = "（基準）" if mdl == base else ("本物の差（良い）" if hi < 0 else "本物の差（悪い）" if lo > 0 else "seed の揺れの範囲")
        out.append({"モデル": mdl, "種類": "アンサンブル" if mdl.startswith("アンサンブル") else "物理＋ML" if mdl in GRAYBOX else "新しいライブラリ" if mdl in NEW_MODELS else "基準・従来",
                    "燃費 RMSE 平均": round(a.mean(), 2), "seed の揺れ（sd）": round(a.std(ddof=1), 2) if len(a) > 1 else 0.0,
                    f"{base[:10]} との差": round(diff.mean(), 2), "差の 95% 区間": f"{lo:+.2f}〜{hi:+.2f}" if n > 1 else "—",
                    "判定": real, "見逃し 平均": round(d["見逃し（危ない外れ）"].mean(), 1),
                    "最適化→台上で制約OK": f"{(d['最適化→台上で制約OK'] == 'OK').sum()}/{len(d)}", "学習秒 平均": round(d["学習秒"].mean(), 1)})
    return pd.DataFrame(out), runs


# ------------------------------------------------------------------ 6. 物理＋ML の見せ場：少データ・学習範囲外（外挿）
SCENARIOS = {
    "通常（v2 から 360 点）": "v2（400 点）から seed ごとに 9 割を選び直して学習し、固定のテストデータ全体で評価",
    "少データ（v1 から 40 点）": "v1 から seed ごとに 40 点だけ選んで学習（台上試験を少ししか回せないとき）",
    "外挿（高出力を学習していない）": "負荷 75% 以下・4200 rpm 以下だけ（から seed ごとに 9 割）で学習し、高出力 (4700 rpm・負荷 90%) のテストで評価",
}
# 高速モード：時間の大半は「通常」（360 点）の GP の学習。通常は seed 3 つ、差が出にくい少データ・外挿は 5 つのまま
SEEDS_FAST = {"通常": (0, 1, 2), "少データ": (0, 1, 2, 3, 4), "外挿": (0, 1, 2, 3, 4)}
SCENARIO_DEFAULT = ["ガウス過程（不確かさ付き）", "CatBoost", "物理式だけ（ML なし）",
                    "物理＋ML（ずれを GP で学習・不確かさ付き）", "物理＋ML（ずれを CatBoost で学習）"]
FEATURES_DEFAULT = "基本 ＋ 物理の特徴量（推定燃焼重心）"


def scenario_data(name, seed):
    """(学習データ, テストデータ)"""
    test = load("test")
    if name.startswith("少データ"):
        return load("bench_v1").sample(40, random_state=seed).reset_index(drop=True), test
    if name.startswith("外挿"):
        tr = load("bench_v2")
        tr = tr[(tr["load"] <= 0.75) & (tr["rpm"] <= 4200)]
        return tr.sample(frac=0.9, random_state=seed).reset_index(drop=True), test[test["load"] > 0.8].reset_index(drop=True)
    # 同じデータだと seed を変えても結果がほぼ同じになり、差の区間が見かけ上ゼロ幅になる。毎回 9 割を選び直して「データの運」も入れる
    return load("bench_v2").sample(frac=0.9, random_state=seed).reset_index(drop=True), test


def scenario_board(models=None, features=FEATURES_DEFAULT, seeds=(0, 1, 2, 3, 4), scenarios=None, session="", progress=None,
                   verbose=False):
    """モデル × シナリオ（通常・少データ・外挿）で燃費 RMSE と危ない見逃しを比べる。先頭のモデルを基準に、
    seed を変えた差の 95% 区間が 0 をまたがないかで「本物の差」を判定する。MLflow（rotary_surrogate）にも記録。"""
    import experiments as X
    models = [m for m in (models or SCENARIO_DEFAULT) if model_available(m)[0]]
    scenarios = list(scenarios or SCENARIOS)
    # seeds は全場面共通のタプル、または {場面の先頭の文字: タプル}（例: 重い「通常」だけ seed を減らす高速モード）
    seeds_of = (lambda sc: next((v for k, v in seeds.items() if sc.startswith(k)), (0, 1, 2))) if isinstance(seeds, dict) else (lambda sc: seeds)
    runs, total, i = [], len(models) * sum(len(seeds_of(sc)) for sc in scenarios), 0
    t0 = time.time()
    for sc in scenarios:
        for sd in seeds_of(sc):
            if verbose:   # ノートブックでは進み具合を出す（止まって見えないように）
                done = i / total
                eta = (time.time() - t0) / done * (1 - done) if done > 0 else float("nan")
                print(f"[{i:>3}/{total}] {sc} ・ seed {sd}　経過 {time.time() - t0:5.0f} 秒"
                      + (f"・残り およそ {eta:4.0f} 秒" if done > 0 else ""), flush=True)
            tr, te = scenario_data(sc, sd)
            for mdl in models:
                if progress:
                    progress(i / total, desc=f"{sc[:6]}・{mdl[:14]}・seed {sd}")
                i += 1
                s = Surrogate(mdl, features, "v2", sd, train=tr).fit()
                m, _ = evaluate(s, 0.0, te)
                runs.append({"シナリオ": sc, "モデル": mdl, "seed": sd, "学習点数": len(tr), "燃費 RMSE": round(m["rmse_bsfc"], 2),
                             "見逃し（危ない外れ）": m["missed"], "台上ばらつき": round(m["noise_floor"], 2), "学習秒": round(s.fit_seconds, 1)})
                _scenario_mlflow(runs[-1], features, session)
    runs = pd.DataFrame(runs)
    if verbose:
        print(f"[{total}/{total}] 終わりました（{time.time() - t0:.0f} 秒）", flush=True)
    base = models[0]
    out = []
    for sc in scenarios:
        r = runs[runs["シナリオ"] == sc]
        b = r[r["モデル"] == base].set_index("seed")["燃費 RMSE"]
        for mdl in models:
            d = r[r["モデル"] == mdl]
            a = d.set_index("seed")["燃費 RMSE"]
            diff = (a - b).dropna().to_numpy()
            n = len(diff)
            if mdl == base or n < 2:
                verdict, ci = "（基準）" if mdl == base else "—", "—"
            else:
                se, t = diff.std(ddof=1) / math.sqrt(n), X._t95(n - 1)
                lo, hi = diff.mean() - t * se, diff.mean() + t * se
                verdict = "本物の差（良い）" if hi < 0 else "本物の差（悪い）" if lo > 0 else "seed の揺れの範囲"
                ci = f"{lo:+.2f}〜{hi:+.2f}"
            out.append({"シナリオ": sc, "モデル": mdl, "燃費 RMSE 平均": round(a.mean(), 2),
                        "seed の揺れ（sd）": round(a.std(ddof=1), 2) if len(a) > 1 else 0.0,
                        f"{base[:8]} との差の 95% 区間": ci, "判定": verdict, "見逃し 平均": round(d["見逃し（危ない外れ）"].mean(), 1),
                        "精度の天井（台上ばらつき）": d["台上ばらつき"].iloc[0], "学習点数": int(d["学習点数"].iloc[0])})
    return pd.DataFrame(out), runs


def _scenario_mlflow(row, features, session):
    import experiments as X
    if not X.MLFLOW:
        return
    import mlflow
    try:
        mlflow.set_experiment("rotary_surrogate")
        with mlflow.start_run(run_name=f"{row['シナリオ'][:6]}・{row['モデル']}・seed{row['seed']}"):
            mlflow.log_params({"model": row["モデル"], "scenario": row["シナリオ"], "features": features, "seed": row["seed"],
                               "n_train": row["学習点数"], "graybox": row["モデル"] in GRAYBOX})
            mlflow.log_metrics({"rmse_bsfc": row["燃費 RMSE"], "missed_violations": row["見逃し（危ない外れ）"],
                                "noise_floor": row["台上ばらつき"], "fit_seconds": row["学習秒"]})
            mlflow.set_tags({"session": session, "kind": "scenario", "code_version": X.CODE_VERSION})
    except Exception as ex:
        X.disable_mlflow(ex)
    finally:
        try:
            mlflow.set_experiment("rotary_bench_lab")
        except Exception:
            pass


if __name__ == "__main__":
    make_data()
    for v in ("bench_v1", "bench_v2", "test"):
        print(v, len(load(v)), data_revision(v))
    for mdl in MODELS:
        for ft in FEATURES:
            for dv in DATA_VERSIONS:
                t = time.time()
                _, row, *_ = run(mdl, ft, dv, 0, log=False)
                print({k: row[k] for k in ("モデル", "特徴量", "データ版", "燃費 RMSE", "制約の正解率%", "境界付近の正解率%",
                                           "見逃し（危ない外れ）", "最適化→台上で制約OK", "最適との差%")}, round(time.time() - t, 1))
