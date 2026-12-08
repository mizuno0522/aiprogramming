# -*- coding: utf-8 -*-
"""ロータリーエンジンの形と動き：ハウジング（ペリトロコイド）・ローター・燃焼室・ポート・点火プラグ。

寸法はマツダ技報 No.40（2023）「新型ロータリーエンジン 8C 型の開発」の諸元表から:
  13B: 創成半径 R = 105 mm、偏心量 e = 15 mm、幅 b = 80 mm
  8C : 創成半径 R = 120 mm、偏心量 e = 17.5 mm、幅 b = 76 mm
ローターの外形（フランク）とリセスの形は、見た目のための近似です。
"""
from __future__ import annotations

import math

import numpy as np

DIMS = {"13B": dict(R=105.0, e=15.0, b=80.0), "8C": dict(R=120.0, e=17.5, b=76.0)}
THETA_TDC = 270.0       # 追いかける燃焼室（フランク 1）が下側で圧縮上死点になるシャフト角 [deg]

# ポートと点火プラグの位置（ハウジング曲線のパラメータ角 alpha [deg]）。ローターは反時計回り。
# 下で燃焼 → 右で膨張・排気 → 上で吸気 → 左で圧縮 → 下へ、の順に回る。
EXH_PORT = (20.0, 55.0)
INT_PORT = (125.0, 160.0)
PLUG_L = -78.0          # リーディング側（回転の進む側＝下では右）
PLUG_T = -104.0         # トレーリング側


def housing(R, e, alpha_deg):
    a = np.radians(alpha_deg)
    return np.stack([e * np.cos(3 * a) + R * np.cos(a), e * np.sin(3 * a) + R * np.sin(a)], axis=-1)


def housing_outline(R, e, n=360):
    return housing(R, e, np.linspace(0, 360, n + 1))


def rotor_state(R, e, theta_deg):
    """シャフト角 theta でのローター中心と 3 つの頂点（アペックス）。ローターはシャフトの 1/3 の速さで回る。"""
    th = math.radians(theta_deg)
    c = np.array([e * math.cos(th), e * math.sin(th)])
    angs = [th / 3 + 2 * math.pi * k / 3 for k in range(3)]
    apex = np.array([c + R * np.array([math.cos(a), math.sin(a)]) for a in angs])
    return c, apex, [math.degrees(a) for a in angs]


def flank(R, e, c, p0, p1, n=24, recess=None, leading_long=True):
    """頂点 p0 → p1 のフランク（外へふくらんだ曲線）。recess=(深さ, 長さ比) で凹み（リセス）を付ける。"""
    m = (p0 + p1) / 2
    out = m - c
    out = out / np.linalg.norm(out)
    h = 0.85 * (R / 2 - 2 * e)            # ふくらみ（上死点でハウジングに当たらない量）
    t = np.linspace(0, 1, n)[:, None]
    ctrl = m + out * 2 * h
    pts = (1 - t) ** 2 * p0 + 2 * (1 - t) * t * ctrl + t ** 2 * p1
    if recess:
        depth, length = recess
        s = np.linspace(-1, 1, n)
        # 回転の進む側（p1 側＝リーディング）を長くする（特開2023-078856）
        center = 0.15 if leading_long else 0.0
        w = np.clip(1 - ((s - center) / length) ** 2, 0, None) ** 0.7
        pts = pts - out * depth * w[:, None]
    return pts


def chamber_polygon(R, e, theta_deg, k=1, recess=None, leading_long=True):
    """フランク k と ハウジングに囲まれた燃焼室の多角形。"""
    c, apex, angs = rotor_state(R, e, theta_deg)
    a0, a1 = angs[k], angs[(k + 1) % 3]
    if a1 < a0:
        a1 += 360
    hp = housing(R, e, np.linspace(a0, a1, 40))
    fp = flank(R, e, c, apex[k], apex[(k + 1) % 3], recess=recess, leading_long=leading_long)[::-1]
    return np.vstack([hp, fp])


def phase_name(phi):
    """追いかける燃焼室の行程（phi = 圧縮上死点からのシャフト角）。"""
    p = (phi + 540) % 1080 - 540
    if -540 <= p < -270:
        return "intake", "吸気"
    if -270 <= p < 0:
        return "compression", "圧縮"
    if 0 <= p < 270:
        return "expansion", "燃焼・膨張"
    return "exhaust", "排気"


def burned_fraction(phi, spark_btdc, delay, burn):
    """Wiebe 関数で、燃えた割合 0〜1（phi は圧縮上死点からのシャフト角 deg）。"""
    start = -spark_btdc + delay - 0.327 * burn     # 50% 燃焼が engine.py の CA50 と一致するように合わせた
    total = burn * 1.6
    x = (phi - start) / total
    if x <= 0:
        return 0.0
    return float(1 - math.exp(-5.0 * x ** 3))
