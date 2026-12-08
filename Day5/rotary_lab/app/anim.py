# -*- coding: utf-8 -*-
"""ロータリーエンジンの回転アニメーション（GIF）と、部位の説明図（plotly）。

GIF は matplotlib で 1 コマずつ描く（Gradio・Colab のどちらでも確実に動く）。
GIF の中の文字は英字（Colab に日本語フォントが無くても文字化けしない）。日本語の説明は画面の横に置く。
"""
from __future__ import annotations

import base64
import io
import math
from functools import lru_cache

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle, FancyBboxPatch, Polygon

import engine as E
import rotor as RT

BG, PANEL, INK, DIM = "#0f1117", "#171a23", "#d9dce4", "#6b7185"
C_INTAKE, C_COMP, C_EXH = "#3d8bff", "#5fd3f3", "#8a8f9e"
C_EGR, C_SPARK, C_CA50, C_GOOD = "#b48ead", "#ffd23f", "#ff4d6d", "#2ec27e"
PHASE_COL = {"intake": C_INTAKE, "compression": C_COMP, "exhaust": C_EXH}


def _flame(x):
    """燃えた割合 x（0〜1）→ 色（未燃の水色 → 橙 → 赤）。"""
    a = np.array([0xff, 0xe0, 0x66]) / 255
    b = np.array([0xff, 0x8c, 0x1a]) / 255
    c = np.array([0xe6, 0x39, 0x46]) / 255
    return tuple(a + (b - a) * (x / 0.5)) if x < 0.5 else tuple(b + (c - b) * ((x - 0.5) / 0.5))


def _frames():
    """圧縮上死点からのシャフト角 phi（deg）の並び。燃焼のあたりだけ細かく。"""
    coarse1 = np.arange(-540, -100, 24)
    fine = np.arange(-100, 130, 5)
    coarse2 = np.arange(130, 540, 24)
    return np.concatenate([coarse1, fine, coarse2])


def _spec_dims(spec: E.Spec):
    return RT.DIMS[spec.geometry]


@lru_cache(maxsize=48)
def engine_gif(spark_btdc: float, egr_pct: float, op: str = E.DEFAULT_OP, spec: E.Spec = E.SPEC_8C,
               fps: int = 12, dpi: int = 62) -> str:
    """設定から 1 ローター 1 回転分（シャフト 3 回転）のアニメーションを作り、data URI の <img> を返す。"""
    r = E.evaluate(spec, spark_btdc, egr_pct, op)
    d = _spec_dims(spec)
    R, e = d["R"], d["e"]
    egr = egr_pct if spec.cooled_egr else 0.0
    recess = (0.25 * (R / 2 - 2 * e), 0.30 if spec.compression > 11 else 0.42)   # 圧縮比が高いほどリセスは小さい
    phis = _frames()

    fig = plt.figure(figsize=(10.4, 6.4), dpi=dpi)
    fig.patch.set_facecolor(BG)
    ax = fig.add_axes([0.0, 0.18, 0.62, 0.80])
    ax.set_facecolor(BG)
    ax.set_aspect("equal")
    lim = R + e + 38
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim + 8, lim + 10)
    ax.axis("off")

    # --- 動かない部分: ハウジング・ポート・EGR 通路・点火プラグ
    hc = RT.housing_outline(R, e)
    ax.add_patch(Polygon(RT.housing_outline(R + 14, e), closed=True, fc="#232733", ec="none", zorder=0))
    ax.add_patch(Polygon(hc, closed=True, fc=PANEL, ec=INK, lw=2.6, zorder=1))
    for (a0, a1), col, lab in ((RT.EXH_PORT, C_EXH, "EXHAUST"), (RT.INT_PORT, C_INTAKE, "INTAKE")):
        arc = RT.housing(R + 3, e, np.linspace(a0, a1, 20))
        ax.plot(arc[:, 0], arc[:, 1], color=col, lw=7, solid_capstyle="butt", zorder=2)
        mid = RT.housing(R + 30, e, (a0 + a1) / 2)
        ax.text(mid[0], mid[1], lab, color=col, ha="center", va="center", fontsize=10, weight="bold")
    # EGR 通路（排気 → 吸気）。太さと濃さが EGR 率
    if spec.cooled_egr:
        a = np.linspace(RT.EXH_PORT[1] - 5, RT.INT_PORT[0] + 5, 40)
        path = RT.housing(R + 22, e, a)
        w = 1.5 + 0.45 * egr
        ax.plot(path[:, 0], path[:, 1], color=C_EGR, lw=w, alpha=0.35 + 0.02 * egr, zorder=2,
                ls="-" if egr > 0 else ":")
        top = RT.housing(R + 22, e, 90)
        ax.text(top[0], top[1] + 9, f"cooled EGR {egr:.0f}%", color=C_EGR, ha="center", fontsize=10, weight="bold")
    plugs = [("L", RT.PLUG_L)] + ([] if spec.single_plug else [("T", RT.PLUG_T)])
    plug_xy = {}
    for nm, a in plugs:
        p_in = RT.housing(R, e, a)
        p_out = RT.housing(R + 26, e, a)
        ax.plot([p_in[0], p_out[0]], [p_in[1], p_out[1]], color="#e8e8e8", lw=4, solid_capstyle="round", zorder=3)
        ax.text(p_out[0], p_out[1] - 9, f"plug {nm}", color=INK, ha="center", va="top", fontsize=9)
        plug_xy[nm] = p_in
    inj = RT.housing(R + 26, e, -128 if spec.direct_injection else 168)
    inj_in = RT.housing(R, e, -128) if spec.direct_injection else RT.housing(R + 10, e, 160)
    ax.plot([inj[0], inj_in[0]], [inj[1], inj_in[1]], color="#7ee081", lw=3, zorder=3)
    ax.text(inj[0], inj[1] - 6, "direct inj." if spec.direct_injection else "port inj.", color="#7ee081",
            ha="center", va="top", fontsize=9)
    ax.text(-lim + 4, lim + 4, f"{spec.geometry}-like  R={R:.0f} e={e:.1f} mm  CR {spec.compression:.1f}",
            color=DIM, fontsize=10, va="top")

    # --- 動く部分
    rotor_patch = Polygon(np.zeros((3, 2)), closed=True, fc="#3a3f4f", ec="#c9cdd8", lw=1.5, zorder=4)
    ch_patch = Polygon(np.zeros((3, 2)), closed=True, fc=C_COMP, ec="none", alpha=0.85, zorder=5)
    ax.add_patch(ch_patch)
    ax.add_patch(rotor_patch)
    gear = Circle((0, 0), 0.38 * R, fc="none", ec="#596075", lw=1.2, ls="--", zorder=6)
    ax.add_patch(gear)
    shaft = Circle((0, 0), 9, fc="#8a90a2", ec="none", zorder=7)
    ax.add_patch(shaft)
    lobe = Circle((0, 0), e + 6, fc="none", ec="#ffb07a", lw=2, zorder=7)
    ax.add_patch(lobe)
    crank, = ax.plot([], [], color="#ffb07a", lw=3, zorder=8)
    apex_dots, = ax.plot([], [], "o", color="#ffffff", ms=4, zorder=8)
    spark_star, = ax.plot([], [], marker="*", color=C_SPARK, ms=26, zorder=9, ls="none")
    egr_dots = ax.scatter([], [], s=10, color=C_EGR, zorder=6)

    # --- 右側: 文字の説明と、タイミングの帯
    tx = fig.add_axes([0.63, 0.18, 0.36, 0.80])
    tx.axis("off")
    tx.set_xlim(0, 1)
    tx.set_ylim(0, 1)
    t_phase = tx.text(0.02, 0.95, "", color=INK, fontsize=17, weight="bold", va="top")
    t_angle = tx.text(0.02, 0.85, "", color=DIM, fontsize=11, va="top")
    t_burn = tx.text(0.02, 0.77, "", color=INK, fontsize=12, va="top")
    tx.text(0.02, 0.64, f"spark   {spark_btdc:.1f} deg BTDC", color=C_SPARK, fontsize=12, va="top")
    tx.text(0.02, 0.57, f"CA50    {r.ca50_atdc:.1f} deg ATDC", color=C_CA50, fontsize=12, va="top")
    tx.text(0.02, 0.50, f"EGR     {egr:.0f} %   (ignition delay {r.ign_delay_deg:.0f} deg)", color=C_EGR, fontsize=11, va="top")
    tx.text(0.02, 0.43, f"BSFC    {r.bsfc:.0f} g/kWh", color=INK, fontsize=12, va="top")
    flags = []
    if r.knock:
        flags.append("KNOCK")
    if r.unstable:
        flags.append(f"UNSTABLE (COV {r.cov_imep_pct:.1f}%)")
    if not (E.CA50_GOOD[0] <= r.ca50_atdc <= E.CA50_GOOD[1]):
        flags.append("CA50 out of 10-30")
    tx.text(0.02, 0.35, "  ".join(flags) if flags else "OK: CA50 in 10-30 deg ATDC", color=C_CA50 if flags else C_GOOD,
            fontsize=11, va="top", weight="bold")
    legend = [("intake", C_INTAKE), ("compression", C_COMP), ("burning", "#ff9f1c"), ("exhaust", C_EXH), ("EGR gas", C_EGR)]
    for i, (nm, col) in enumerate(legend):
        x0, y0 = 0.02 + 0.33 * (i % 3), 0.22 - 0.07 * (i // 3)
        tx.add_patch(FancyBboxPatch((x0, y0), 0.035, 0.035, boxstyle="round,pad=0.005", fc=col, ec="none"))
        tx.text(x0 + 0.05, y0 + 0.017, nm, color=DIM, fontsize=9, va="center")

    tl = fig.add_axes([0.06, 0.05, 0.88, 0.10])
    tl.set_facecolor(PANEL)
    lo, hi = -70, 110
    tl.set_xlim(lo, hi)
    tl.set_ylim(0, 1)
    tl.axvspan(*E.CA50_GOOD, color=C_GOOD, alpha=0.18)
    tl.text(np.mean(E.CA50_GOOD), 0.83, "good CA50 (10-30 ATDC)", color=C_GOOD, ha="center", fontsize=8)
    tl.axvline(0, color=DIM, lw=1)
    tl.text(0, 0.06, "TDC", color=DIM, ha="center", fontsize=8)
    tl.axvline(-spark_btdc, color=C_SPARK, lw=2.5)
    tl.text(-spark_btdc, 0.55, "spark", color=C_SPARK, ha="right", fontsize=9)
    tl.axvline(r.ca50_atdc, color=C_CA50, lw=2.5)
    tl.text(r.ca50_atdc + 1, 0.55, "CA50", color=C_CA50, fontsize=9)
    xs = np.linspace(lo, hi, 300)
    xb = [RT.burned_fraction(x, spark_btdc, r.ign_delay_deg, r.burn_deg) for x in xs]
    tl.plot(xs, np.array(xb) * 0.9, color="#ff9f1c", lw=1.5)
    cursor = tl.axvline(lo, color="#ffffff", lw=1.5)
    tl.tick_params(colors=DIM, labelsize=8)
    tl.set_yticks([])
    tl.set_xlabel("shaft angle from compression TDC [deg]   (line = burned fraction)", color=DIM, fontsize=8)
    for s in tl.spines.values():
        s.set_color("#2a2f3d")

    rng = np.random.default_rng(0)
    egr_seed = rng.uniform(size=(60, 2))

    def draw(i):
        phi = phis[i]
        th = RT.THETA_TDC + phi
        c, apex, _ = RT.rotor_state(R, e, th)
        fl = [RT.flank(R, e, c, apex[k], apex[(k + 1) % 3], recess=recess, leading_long=spec.single_plug) for k in range(3)]
        rotor_patch.set_xy(np.vstack(fl))
        chamber = RT.chamber_polygon(R, e, th, 1, recess=recess, leading_long=spec.single_plug)
        ch_patch.set_xy(chamber)
        key, ja = RT.phase_name(phi)
        p = (phi + 540) % 1080 - 540
        xbn = RT.burned_fraction(p, spark_btdc, r.ign_delay_deg, r.burn_deg) if -60 <= p < 270 else 0.0
        if key == "expansion" or (key == "compression" and xbn > 0):
            ch_patch.set_facecolor(_flame(xbn))
            label = "COMBUSTION" if xbn < 0.98 else "EXPANSION"
        else:
            ch_patch.set_facecolor(PHASE_COL[key])
            label = key.upper()
        lobe.center = tuple(c)
        gear.center = tuple(c)
        crank.set_data([0, c[0]], [0, c[1]])
        apex_dots.set_data(apex[:, 0], apex[:, 1])
        if -spark_btdc <= p < -spark_btdc + 10:
            pts = np.array(list(plug_xy.values()))
            spark_star.set_data(pts[:, 0], pts[:, 1])
        else:
            spark_star.set_data([], [])
        # EGR を含む吸気の粒（吸気・圧縮中の燃焼室に、EGR 率に比例した数だけ紫の粒）
        if key in ("intake", "compression") and egr > 0:
            nmax = int(round(60 * egr / 30))
            cx, cy = chamber[:, 0], chamber[:, 1]
            pts = np.c_[cx.min() + egr_seed[:nmax, 0] * (cx.max() - cx.min()), cy.min() + egr_seed[:nmax, 1] * (cy.max() - cy.min())]
            from matplotlib.path import Path as MPath
            pts = pts[MPath(chamber).contains_points(pts)] if len(pts) else pts
            egr_dots.set_offsets(pts if len(pts) else np.empty((0, 2)))
        else:
            egr_dots.set_offsets(np.empty((0, 2)))
        t_phase.set_text(label)
        t_angle.set_text(f"shaft {th % 360:5.0f} deg   (from comp. TDC: {p:+5.0f} deg)\nrotor turns 1/3 as fast as the shaft")
        t_burn.set_text(f"burned {xbn * 100:5.1f} %" if key in ("compression", "expansion") else "")
        cursor.set_xdata([np.clip(p, lo, hi)] * 2)
        return []

    ani = FuncAnimation(fig, draw, frames=len(phis), blit=False)
    buf = io.BytesIO()
    import tempfile, os
    with tempfile.NamedTemporaryFile(suffix=".gif", delete=False) as f:
        tmp = f.name
    ani.save(tmp, writer=PillowWriter(fps=fps))
    plt.close(fig)
    data = open(tmp, "rb").read()
    os.unlink(tmp)
    b64 = base64.b64encode(data).decode()
    return f"<img src='data:image/gif;base64,{b64}' style='width:100%;max-width:1000px;border-radius:12px'>"


# ------------------------------------------------------------------ 部位の説明図（plotly、日本語ラベル）
PART_OF = {"spark_btdc": ["plugL", "plugT"], "egr_pct": ["egr", "intake", "exhaust"], "op": ["shaft"],
           "compression": ["recess"], "direct_injection": ["inj"], "cooled_egr": ["egr"], "single_plug": ["plugL", "plugT"],
           "map": ["plugL", "plugT"], "geometry": ["chamber"]}


def parts_figure(spec: E.Spec = E.SPEC_8C, highlight=(), theta=RT.THETA_TDC - 25):
    """ローターを点火直前の位置に止めた断面図に、部位の名前を日本語で付ける。highlight に入れた部位を強調。"""
    import plotly.graph_objects as go
    d = _spec_dims(spec)
    R, e = d["R"], d["e"]
    recess = (0.25 * (R / 2 - 2 * e), 0.30 if spec.compression > 11 else 0.42)
    hl = set()
    for h in highlight:
        hl.update(PART_OF.get(h, [h]))
    fig = go.Figure()

    def line(xy, color, width, name, dash=None, fill=None, fc=None):
        fig.add_trace(go.Scatter(x=xy[:, 0], y=xy[:, 1], mode="lines", line=dict(color=color, width=width, dash=dash),
                                 fill=fill, fillcolor=fc, name=name, hoverinfo="name", showlegend=False))

    def label(x, y, text, key, ax_=0, ay=-30):
        on = key in hl
        fig.add_annotation(x=x, y=y, text=f"<b>{text}</b>" if on else text, showarrow=True, ax=ax_, ay=ay,
                           arrowcolor="#ffd23f" if on else "#6b7185", arrowwidth=2 if on else 1,
                           font=dict(color="#ffd23f" if on else "#c9cdd8", size=14 if on else 12),
                           bgcolor="rgba(255,210,63,0.13)" if on else "rgba(0,0,0,0)")

    hc = RT.housing_outline(R, e)
    line(RT.housing_outline(R + 14, e), "#232733", 1, "ハウジング", fill="toself", fc="#232733")
    line(hc, "#d9dce4", 3, "ハウジング（ペリトロコイド）", fill="toself", fc="#171a23")
    c, apex, _ = RT.rotor_state(R, e, theta)
    fl = np.vstack([RT.flank(R, e, c, apex[k], apex[(k + 1) % 3], recess=recess, leading_long=spec.single_plug) for k in range(3)])
    ch = RT.chamber_polygon(R, e, theta, 1, recess=recess, leading_long=spec.single_plug)
    line(np.vstack([ch, ch[:1]]), "rgba(0,0,0,0)", 0, "燃焼室", fill="toself", fc="rgba(95,211,243,0.75)")
    line(np.vstack([fl, fl[:1]]), "#c9cdd8", 2, "ローター", fill="toself", fc="#3a3f4f")
    fig.add_trace(go.Scatter(x=apex[:, 0], y=apex[:, 1], mode="markers", marker=dict(color="white", size=7),
                             name="アペックスシール", hoverinfo="name", showlegend=False))
    for (a0, a1), col, key in ((RT.EXH_PORT, "#8a8f9e", "exhaust"), (RT.INT_PORT, "#3d8bff", "intake")):
        arc = RT.housing(R + 3, e, np.linspace(a0, a1, 20))
        line(arc, "#ffd23f" if key in hl else col, 9, key)
    if spec.cooled_egr:
        a = np.linspace(RT.EXH_PORT[1] - 5, RT.INT_PORT[0] + 5, 40)
        line(RT.housing(R + 22, e, a), "#ffd23f" if "egr" in hl else "#b48ead", 5, "冷却 EGR 通路")
    for nm, a in [("L", RT.PLUG_L)] + ([] if spec.single_plug else [("T", RT.PLUG_T)]):
        p_in, p_out = RT.housing(R, e, a), RT.housing(R + 26, e, a)
        line(np.array([p_in, p_out]), "#ffd23f" if f"plug{nm}" in hl else "#e8e8e8", 6, f"点火プラグ {nm}")
    inj_a = -128 if spec.direct_injection else 140
    p_in, p_out = RT.housing(R if spec.direct_injection else R + 10, e, inj_a), RT.housing(R + 26, e, inj_a)
    line(np.array([p_in, p_out]), "#ffd23f" if "inj" in hl else "#7ee081", 5, "インジェクター")
    th = math.radians(theta)
    line(np.array([[0, 0], [e * math.cos(th), e * math.sin(th)]]), "#ffd23f" if "shaft" in hl else "#ffb07a", 5, "エキセントリックシャフト")

    # ラベル
    mid_flank = RT.flank(R, e, c, apex[1], apex[2], recess=recess, leading_long=spec.single_plug)[12]
    pe = RT.housing(R + 3, e, np.mean(RT.EXH_PORT))
    pi_ = RT.housing(R + 3, e, np.mean(RT.INT_PORT))
    pl = RT.housing(R + 26, e, RT.PLUG_L)
    label(pl[0], pl[1], "点火プラグ（L 側）← 点火時期", "plugL", 70, 30)
    if not spec.single_plug:
        pt = RT.housing(R + 26, e, RT.PLUG_T)
        label(pt[0], pt[1], "点火プラグ（T 側）", "plugT", -70, 30)
    label(pe[0], pe[1], "排気ポート", "exhaust", 60, -30)
    label(pi_[0], pi_[1], "吸気ポート", "intake", -60, -30)
    if spec.cooled_egr:
        pg = RT.housing(R + 22, e, 90)
        label(pg[0], pg[1], "冷却 EGR（排気の一部を吸気へ戻す）← EGR 率", "egr", 0, -40)
    label(mid_flank[0], mid_flank[1], "ローターのリセス（凹み）← 圧縮比", "recess", -110, 10)
    chc = ch.mean(axis=0)
    label(chc[0], chc[1], "燃焼室（いま圧縮中）", "chamber", 120, 40)
    label(p_out[0], p_out[1], "直噴インジェクター" if spec.direct_injection else "ポート噴射", "inj", -60, 30)
    label(e * math.cos(th), e * math.sin(th), "エキセントリックシャフト（出力軸）← 回転数", "shaft", 110, -60)
    lim = R + e + 45
    fig.update_layout(height=520, margin=dict(l=10, r=10, t=40, b=10), paper_bgcolor="#0f1117", plot_bgcolor="#0f1117",
                      xaxis=dict(visible=False, range=[-lim - 40, lim + 40]),
                      yaxis=dict(visible=False, range=[-lim, lim], scaleanchor="x"),
                      title=dict(text=f"{spec.name} の断面（寸法は技報の諸元 R={R:.0f}, e={e:.1f} mm）　黄色＝今さわっている部位",
                                 font=dict(color="#c9cdd8", size=14)))
    return fig


if __name__ == "__main__":
    import time
    t = time.time()
    html = engine_gif(25.0, 15.0)
    print("gif", len(html) // 1024, "KB", round(time.time() - t, 1), "s")
    b64 = html.split("base64,")[1].split("'")[0]
    open("/tmp/rotary_test.gif", "wb").write(base64.b64decode(b64))
