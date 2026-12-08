# -*- coding: utf-8 -*-
"""物理＋ML（グレーボックス）サロゲートモデルの「物理」の部分。

教科書レベルの 0 次元の式で、燃費と 4 つの制約値の「大筋」を出す。係数は文献の目安やざっくりした値で、
台上データに合わせ込んではいない（合わせ込みは ML の仕事）。ML はこの式と台上の結果の「ずれ（残差）」だけを学ぶ。

  燃焼重心   CA50 ≈ −点火時期 ＋ 着火遅れ ＋ 燃焼期間の半分（EGR で着火遅れ・燃焼期間が延びる：特開2023-078856）
  図示効率   オットーサイクル効率 1 − ε^(1−γ) × (1 − 燃焼位相の損失) − 冷却損失
  正味効率   図示効率 − ポンプ損失（低負荷ほど大きい、EGR で減る）− 機械損失（回転で増え、負荷で薄まる）
  BSFC       3.6e6 / (正味効率 × 低位発熱量)
  ノック     負荷が高く燃焼重心が早いほど起きやすい（指数で近似）、冷却 EGR で起きにくい
  筒内最高圧 負荷 × 圧縮比 × 燃焼重心が早いほど高い
  排気温度   燃焼が遅い・負荷が高いほど高い、EGR で下がる
  COV        EGR が多すぎる・燃焼が遅すぎると増える

注意（デモの限界）: 台上の代わりのシミュレータ（engine.py）も単純な物理モデルなので、この式とは形が似ている。
実機では物理式の当たりはもっと悪く、物理＋ML の効き目はこのデモより小さくなる可能性がある（docs/ADR に記録）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LHV = 43_000.0          # ガソリンの低位発熱量 [kJ/kg]
COMPRESSION = 11.9      # 8C 相当の圧縮比（諸元）
GAMMA = 1.30            # 比熱比（EGR による変化は無視）
CA50_MBT = 15.0         # 効率が最大になる燃焼重心の目安 [deg ATDC]


def ca50(df: pd.DataFrame) -> np.ndarray:
    e = df["egr"].to_numpy() / 100
    r = df["rpm"].to_numpy() / 3500
    delay = 14 * (1 + 2.6 * e) * r ** 0.35
    burn = 40 * (1 + 1.4 * e) * r ** 0.25
    return -df["spark"].to_numpy() + delay + 0.5 * burn


def predict(df: pd.DataFrame) -> pd.DataFrame:
    """物理式だけの予測（燃費・ノック指標・筒内圧・排気温度・COV）。"""
    c = ca50(df)
    e = df["egr"].to_numpy() / 100
    load = df["load"].to_numpy()
    r = df["rpm"].to_numpy() / 3500
    eta_otto = 1 - COMPRESSION ** (1 - GAMMA)
    phase = np.minimum(0.0004 * (c - CA50_MBT) ** 2, 0.35)
    eta_ind = eta_otto * (1 - phase) - 0.08
    pump = 0.06 * (1 - load) * (1 - e)
    fric = 0.075 * r ** 0.8 / (0.6 + 0.6 * load)
    eta_b = np.maximum(eta_ind - pump - fric, 0.05)
    out = pd.DataFrame(index=df.index)
    out["bsfc"] = 3.6e6 / (eta_b * LHV)
    out["knock_index"] = 6.0 * (0.5 + 0.6 * load) * np.exp(-(c - 6) / 8) * np.maximum(1 - 2 * e, 0.05)
    out["pmax_bar"] = 90 * load * (COMPRESSION / 10) ** 1.3 * np.exp(-(c - 8) / 20) * (1 - 0.7 * e)
    out["exhaust_c"] = 500 + 6 * np.maximum(c - 8, 0) + 250 * load - 300 * e
    out["cov_pct"] = 1.2 + 200 * np.maximum(e - 0.12, 0) ** 2 + 0.01 * np.maximum(c - 24, 0) ** 2
    return out


# ML に学ばせる「ずれ」の取り方。燃費とノック指標は比（対数の差）、残りは差。
LOG_TARGETS = ("bsfc", "knock_index")


def to_residual(k, y, phys):
    return np.log(np.maximum(y, 1e-3)) - np.log(np.maximum(phys, 1e-3)) if k in LOG_TARGETS else y - phys


def from_residual(k, res, phys):
    return np.exp(res) * np.maximum(phys, 1e-3) if k in LOG_TARGETS else res + phys


class Zero:
    """「物理式だけ」の比較用：ずれを常に 0 と予測する。"""

    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.zeros(len(X))
