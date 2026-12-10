# -*- coding: utf-8 -*-
"""アニメーション（GIF）2 本。matplotlib で 1 コマずつ描き、data URI の <img> で返す（Gradio・Colab のどちらでも動く）。

  org_gif    : 組織の地層。1 点＝250 人。年ごとに、学び直した人が機械・生産から MBD・ソフトへ移り（黄の軌跡）、
               採用された人が外から入り（緑）、整理された人が外へ出ていく（赤）。右は利益とエンゲージメント。
  devops_gif : DevOps の ∞ ループ。製品の学習ループ（外の ∞）と、人と組織の学習ループ（中の円）を並べ、
               時代・方針ごとにループの速さ（価値を届け直す回数）と失敗（赤）の割合を比べる。

GIF の中の文字は英字（Colab に日本語フォントが無くても文字化けしない）。日本語の説明は画面の横に置く。
"""
from __future__ import annotations

import base64
import os
import tempfile
import threading

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

import talent as T

BG, PANEL, INK, DIM = "#0f1117", "#171a23", "#d9dce4", "#6b7185"
POOL_EN = {"ME": "Mechanical / ICE", "MFG": "Monozukuri / Mfg", "SALES": "Sales / Service", "DIG": "MBD / Digital",
           "SW": "Software / E-E / AI"}
EVENT_EN = {
    1973: "Luce AP passes US Muskie standard", 1974: "EPA: rotary fuel economy ~50% worse", 1975: "All-Mazda secondment to dealers (no layoffs)",
    1978: "Japan 1978 emission rules / US CAFE", 1979: "Ford takes 25%", 1989: "5 sales channels", 1992: "Bubble bursts",
    1996: "Ford 33.4%, first foreign president", 2000: "Millennium Plan: 1,800 early retirements",
    2004: "Model-Based Development starts", 2006: "Monozukuri Innovation / bundled planning",
    2008: "Lehman shock", 2012: "Full SKYACTIV CX-5", 2016: "MBD course with Hiroshima Univ. (~900 staff)",
    2017: "Toyota alliance / EV C.A. Spirit", 2020: "COVID / EU 95 g/km: pooled with Toyota", 2022: "Retirement age -> 65 / 2030 plan",
    2023: "e-MAZDA (~300 from 23 divisions)", 2024: "Type-approval test misconduct (5 tests)", 2025: "MAX AI office / light-asset strategy",
}
_LOCK = threading.Lock()
PER_DOT = 0.25     # 1 点＝250 人


def _gif_html(fig, draw, n, fps):
    with _LOCK:
        ani = FuncAnimation(fig, draw, frames=n, interval=1000 / fps)
        tmp = tempfile.NamedTemporaryFile(suffix=".gif", delete=False).name
        try:
            ani.save(tmp, writer=PillowWriter(fps=fps))
            plt.close(fig)
            data = open(tmp, "rb").read()
        finally:
            os.remove(tmp)
    b64 = base64.b64encode(data).decode()
    return f"<img src='data:image/gif;base64,{b64}' style='width:100%;max-width:1150px;border-radius:12px'>"


def _style(ax):
    ax.set_facecolor(PANEL)
    for s in ax.spines.values():
        s.set_color("#2a2f3d")
    ax.tick_params(colors=DIM, labelsize=8)


# ---------------------------------------------------------------- 組織の地層
CENTERS = {"ME": (-1.15, 0.55), "MFG": (-1.15, -0.75), "SALES": (0.0, -1.05), "DIG": (1.15, -0.55), "SW": (1.15, 0.75)}


def _slots(n, cx, cy, r0=0.055):
    k = np.arange(n)
    ang = k * 2.39996
    rad = r0 * np.sqrt(k + 0.5)
    return np.c_[cx + rad * np.cos(ang), cy + rad * np.sin(ang)]


def _counts(rec, i):
    return {p: int(round(rec["pools"][p][i] / PER_DOT)) for p in T.POOLS}


def org_gif(rec: dict, title: str = "History (author's reading)", sub: int = 2, fps: int = 9, dpi: int = 72) -> str:
    years = T.YEARS
    counts = [_counts(rec, i) for i in range(len(years))]
    maxn = max(max(c.values()) for c in counts)
    fig = plt.figure(figsize=(12.5, 5.6), dpi=dpi, facecolor=BG)
    ax = fig.add_axes([0.01, 0.02, 0.47, 0.86])
    ax2 = fig.add_axes([0.56, 0.52, 0.42, 0.33])
    ax3 = fig.add_axes([0.56, 0.10, 0.42, 0.30])
    for a in (ax2, ax3):
        _style(a)
    head = fig.text(0.02, 0.945, "", color=INK, fontsize=13, weight="bold")
    evt = fig.text(0.02, 0.895, "", color="#ffd166", fontsize=10.5)
    rng = np.random.default_rng(0)
    scale = 0.07 * np.sqrt(220 / max(maxn, 220))
    slots = {p: _slots(maxn + 5, *CENTERS[p], r0=scale) for p in T.POOLS}

    def moves(i):
        a, b = counts[i - 1], counts[i]
        d = {p: b[p] - a[p] for p in T.POOLS}
        lay = rec["layoff"][i] > 0.05
        out = []
        src = [p for p in ("ME", "MFG") if d[p] < 0]
        dst = [p for p in ("DIG", "SW") if d[p] > 0]
        resk = int(round(rec["reskilled"][i] / PER_DOT))
        for q in dst:
            for _ in range(min(d[q], resk)):
                s = max(src, key=lambda p: -d[p]) if src else None
                if s is None or d[s] >= 0:
                    break
                out.append(("move", s, q, a[s] + d[s], b[q] - d[q]))
                d[s] += 1
                d[q] -= 1
                resk -= 1
        for p in T.POOLS:
            for k in range(max(0, -d[p])):
                out.append(("out_lay" if lay else "out", p, None, b[p] + k, None))
            for k in range(max(0, d[p])):
                out.append(("in", None, p, None, a[p] + k))
        return out

    def draw(f):
        i, s = divmod(f, sub)
        i = min(i, len(years) - 1)
        t = (s + 1) / sub
        ax.clear()
        ax.set_xlim(-2.0, 2.0)
        ax.set_ylim(-2.0, 1.65)
        ax.axis("off")
        ax.set_facecolor(BG)
        cur = counts[i]
        prev = counts[i - 1] if i > 0 else cur
        mv = moves(i) if i > 0 else []
        # 動かない人
        for p in T.POOLS:
            keep = min(cur[p], prev[p])
            for m in mv:
                if m[0] == "move" and m[1] == p:
                    keep = min(keep, m[3])
            xy = slots[p][:keep]
            ax.scatter(xy[:, 0], xy[:, 1], s=22, color=T.POOL_COLOR[p], edgecolors="none")
            cx, cy = CENTERS[p]
            ax.text(cx, cy + (0.62 if cy > 0 else -0.68), f"{POOL_EN[p]}\n{rec['pools'][p][i]*1000:,.0f}",
                    color=INK, ha="center", va="center", fontsize=8.5)
        for kind, a, b, ia, ib in mv:
            if kind == "move":
                p0, p1 = slots[a][ia], slots[b][ib]
                mid = (p0 + p1) / 2 + np.array([0, 0.5])
                pt = (1 - t) ** 2 * p0 + 2 * (1 - t) * t * mid + t ** 2 * p1
                ax.scatter(*pt, s=26, color="#ffd166", edgecolors="#fff", linewidths=0.4, zorder=5)
            elif kind.startswith("out"):
                p0 = slots[a][min(ia, len(slots[a]) - 1)]
                v = p0 / (np.linalg.norm(p0) + 1e-9)
                pt = p0 + v * 1.2 * t
                ax.scatter(*pt, s=16, color="#ff4d3d" if kind == "out_lay" else "#8a8fa0", alpha=1 - 0.8 * t, zorder=4)
            else:
                p1 = slots[b][ib]
                v = p1 / (np.linalg.norm(p1) + 1e-9)
                pt = p1 + v * 1.2 * (1 - t)
                ax.scatter(*pt, s=18, color="#2ec27e", alpha=0.3 + 0.7 * t, zorder=4)
        tot = sum(rec["pools"][p][i] for p in T.POOLS) * 1000
        head.set_text(f"{years[i]}   {title}   total {tot:,.0f} people   (1 dot = 250; non-consolidated, calibrated to actuals)")
        if years[i] in EVENT_EN:
            evt.set_text(f"{years[i]}: {EVENT_EN[years[i]]}")
        ax.text(-1.95, 1.5, "yellow = reskilled   green = hired   red = laid off / early retirement   grey = attrition",
                color=DIM, fontsize=8)
        for a in (ax2, ax3):
            a.clear()
            _style(a)
        x = years[: i + 1]
        ax2.bar(x, rec["profit"][: i + 1], color=np.where(rec["profit"][: i + 1] >= 0, "#5aa9ff", "#ff4d3d"), width=0.8)
        ax2.set_xlim(years[0] - 1, years[-1] + 1)
        ax2.set_ylim(min(-80, rec["profit"].min() * 1.1), rec["profit"].max() * 1.1)
        ax2.set_title("operating profit (JPY bn / yr; history = actual until FY2025)", color=INK, fontsize=9, loc="left")
        ax3.plot(x, rec["E"][: i + 1], color="#2ec27e", lw=2, label="engagement")
        ax3.plot(x, rec["Ml"][: i + 1], color="#c77dff", lw=2, label="DevOps maturity")
        ax3.plot(x, rec["Md"][: i + 1], color="#b279a2", lw=1.3, ls="--", label="MBD / digital")
        ax3.set_xlim(years[0] - 1, years[-1] + 1)
        ax3.set_ylim(0, 1)
        ax3.legend(loc="upper left", fontsize=7.5, facecolor=PANEL, labelcolor=INK, edgecolor="#2a2f3d", ncol=3)
        for s_ in T.SHOCKS:
            for a in (ax2, ax3):
                a.axvspan(s_["year"] - 0.4, s_["year"] + s_["dur"] - 0.6, color="#ff4d3d", alpha=0.12, lw=0)
        return []

    return _gif_html(fig, draw, len(years) * sub, fps)


# ---------------------------------------------------------------- DevOps ∞ ループ
STAGES_DEV = ["PLAN\n(bundled plan)", "MODEL\n(MBD)", "BUILD\n(common\narchitecture)", "VERIFY\n(virtual+real)",
              "RELEASE\n(safety gate)", "DEPLOY\n(OTA / factory OTA)", "OPERATE\n(field)", "LEARN\n(field data)"]
STAGES_PPL = ["SENSE\nskill gaps", "LEARN\n(AI dojo, MBD)", "MOVE\n(job posting)", "MEASURE\n(engagement)"]


_h = np.pi / 2
STAGE_T = [_h + 0.85, np.pi - 0.3, np.pi + 0.3, 3 * _h - 0.85, 3 * _h + 0.85, 2 * np.pi - 0.3, 2 * np.pi + 0.3, 5 * _h - 0.85]


def _lemniscate(t):
    s = np.sin(t)
    c = np.cos(t)
    d = 1 + s ** 2
    return 1.6 * c / d, 1.0 * s * c / d


def devops_gif(items: list, frames: int = 72, fps: int = 12, dpi: int = 72) -> str:
    """items: [(見出し(英字), rec, 年), ...] を横に並べる。"""
    n = len(items)
    fig, axes = plt.subplots(1, n, figsize=(4.6 * n, 4.7), dpi=dpi, facecolor=BG)
    axes = np.atleast_1d(axes)
    tt = np.linspace(0, 2 * np.pi, 400)
    lx, ly = _lemniscate(tt)
    params = []
    for label, rec, year in items:
        i = int(np.where(T.YEARS == year)[0][0])
        dep = float(rec["deploy"][i])
        params.append(dict(label=label, year=year, speed=0.012 + 0.012 * min(dep, 12) ** 0.8, ntok=int(2 + min(dep, 12) * 1.2),
                           cfr=float(rec["cfr"][i]), lead=float(rec["lead"][i]), dep=dep, E=float(rec["E"][i]),
                           Ml=float(rec["Ml"][i]), resk=float(rec["reskilled"][i])))
    rng = np.random.default_rng(3)
    fails = [rng.random(40) for _ in items]

    def draw(f):
        for ax, pr, fl in zip(axes, params, fails):
            ax.clear()
            ax.set_xlim(-2.1, 2.1)
            ax.set_ylim(-1.55, 1.45)
            ax.axis("off")
            ax.set_facecolor(BG)
            ax.plot(lx, ly, color="#2a2f3d", lw=10, solid_capstyle="round")
            ax.plot(lx, ly, color="#3a4150", lw=1.5)
            for k, st in enumerate(STAGES_DEV):
                th = STAGE_T[k]
                x, y = _lemniscate(th)
                c = np.array([0.85 * np.sign(x), 0.0])
                dv = np.array([x, y]) - c
                dv = dv / (np.linalg.norm(dv) + 1e-9)
                ax.scatter(x, y, s=14, color="#6b7185", zorder=4, marker="s")
                ax.text(x + 0.42 * dv[0], y + 0.36 * dv[1], st, color=DIM, fontsize=6.3, ha="center", va="center")
            # 製品の学習ループのトークン
            for j in range(pr["ntok"]):
                ph = (f * pr["speed"] + j / pr["ntok"]) % 1.0
                x, y = _lemniscate(2 * np.pi * ph)
                bad = fl[j % 40] < pr["cfr"] and 0.45 < ph < 0.75
                ax.scatter(x, y, s=70, color="#ff4d3d" if bad else "#5aa9ff", edgecolors="#fff", linewidths=0.6, zorder=5)
            # 人と組織のループ（中の円）
            r = 0.30
            th = np.linspace(0, 2 * np.pi, 100)
            ax.plot(r * np.cos(th), -1.18 + r * 0.55 * np.sin(th), color="#2ec27e", lw=1.2, alpha=0.6)
            spd = 0.01 + 0.06 * pr["E"] * (0.3 + pr["Ml"])
            for j in range(3):
                a = 2 * np.pi * ((f * spd + j / 3) % 1)
                ax.scatter(r * np.cos(a), -1.18 + r * 0.55 * np.sin(a), s=40, color="#2ec27e", zorder=5)
            for k, st in enumerate(STAGES_PPL):
                a = 2 * np.pi * k / 4
                ax.text(1.75 * r * np.cos(a) * 1.6, -1.18 + 0.9 * r * np.sin(a), st, color="#7fd6a4", fontsize=5.8,
                        ha="center", va="center")
            ax.text(0, 1.38, f"{pr['label']}  ({pr['year']})", color=INK, fontsize=10.5, ha="center", weight="bold")
            ax.text(0, 1.18, f"lead time {pr['lead']:.0f} mo  |  {pr['dep']:.1f} releases/yr  |  fail {pr['cfr']:.0%}",
                    color="#ffd166", fontsize=8, ha="center")
        return []

    return _gif_html(fig, draw, frames, fps)
