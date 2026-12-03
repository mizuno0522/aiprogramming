# -*- coding: utf-8 -*-
"""タイムアタックの走行アニメーション（GIF）。

Gradio や Colab では plotly のアニメーション（再生ボタン）が動かないことがあるので、
matplotlib で 1 コマずつ描いて GIF にする。GIF はどの画面でも確実に動く。
ラベルは英字（Colab に日本語フォントが無くても文字化けしない）。
"""
import base64
import io
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Polygon

import env as E
import learn as L
import track as T

SHORT = {"手本（Pure Pursuit）": "Expert", "模倣（BC）": "BC", "模倣＋DAgger": "DAgger", "RL（PPO）": "RL (PPO)",
         "MPC": "MPC", "MPPI": "MPPI", "RL（今回）": "RL (new)"}
COLORS = {"手本（Pure Pursuit）": "#9a9a9a", "模倣（BC）": "#e5a50a", "模倣＋DAgger": "#c061cb", "RL（PPO）": "#ff3b3b",
          "MPC": "#3d8bff", "MPPI": "#2ec27e", "RL（今回）": "#ff8a3d"}
BG, PANEL, WALL = "#0f1117", "#171a23", "#d9dce4"


def _car(x, y, yaw, scale=1.0):
    L_, W_ = 0.43 * scale, 0.22 * scale
    pts = np.array([[L_ / 2, 0], [L_ * 0.15, W_ / 2], [-L_ / 2, W_ / 2], [-L_ / 2, -W_ / 2], [L_ * 0.15, -W_ / 2]])
    c, s = math.cos(yaw), math.sin(yaw)
    return pts @ np.array([[c, s], [-s, c]]) + [x, y]


def race_gif(logs, path=None, stride=3, fps=20, trail=40, title="", dpi=80):
    """logs: {方式名: 記録のリスト}。stride 判断ごとに 1 コマ（stride=3 で 0.18 s、20 fps で約 3.6 倍速）。"""
    names = list(logs)
    fig, ax = plt.subplots(figsize=(10.0, 7.4), dpi=dpi)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(PANEL)
    for x0, y0, x1, y1 in T.WALLS:
        ax.plot([x0, x1], [y0, y1], color=WALL, lw=2.5, solid_capstyle="round")
    ref = np.vstack([T.REF, T.REF[:1]])
    ax.plot(ref[:, 0], ref[:, 1], color="#555b6e", lw=1, ls=":")
    ax.plot([T.START["x"]] * 2, [T.START["y0"], T.START["y1"]], color="#f7d038", lw=3)
    ax.set_aspect("equal")
    ax.set_xlim(-0.3, 10.6)
    ax.set_ylim(-0.3, 7.9)
    ax.axis("off")
    fig.subplots_adjust(0.01, 0.01, 0.99, 0.95)
    ax.text(-0.2, 7.85, title, color="#c9cdd8", fontsize=12, va="top")
    ax.text(-0.2, 6.6, "x = wall contact", color="#ff4d6d", fontsize=10, va="top")
    trails, cars, hits = {}, {}, {}
    for nm in names:
        col = COLORS.get(nm, "#ffffff")
        trails[nm], = ax.plot([], [], color=col, lw=2, alpha=0.6)
        cars[nm] = Polygon(_car(0, 0, 0), closed=True, fc=col, ec="white", lw=1.2, zorder=5)
        ax.add_patch(cars[nm])
        hits[nm], = ax.plot([], [], "x", color="#ff4d6d", ms=9, mew=2.5, zorder=6)
    # 右上の順位表
    ax.add_patch(plt.Rectangle((5.55, 7.88 - 0.36 * len(names) - 0.12), 5.0, 0.36 * len(names) + 0.12,
                               fc="#000000", ec="#2a2f3d", alpha=0.7, zorder=9))
    board = [ax.text(5.7, 7.82 - 0.36 * j, "", fontsize=11, family="monospace", va="top", zorder=10)
             for j in range(len(names))]
    clock = ax.text(-0.2, 7.0, "", color="white", fontsize=14, va="top", weight="bold", zorder=10)
    n_max = max(len(lg) for lg in logs.values())
    frames = list(range(0, n_max, stride)) + [n_max - 1] * 8
    laps = {nm: L.lap_times(lg) for nm, lg in logs.items()}
    t_cross = {}
    for nm, lg in logs.items():
        ts, p_last = [], None
        for r in lg:
            if r["line_e"] and (p_last is None or r["prog"] - p_last > 0.9 * T.REF_LEN):
                ts.append(r["t"]); p_last = r["prog"]
        t_cross[nm] = ts

    def draw(k):
        t = k * E.DT * E.SUB
        rows = []
        for nm in names:
            lg = logs[nm]
            i = min(k, len(lg) - 1)
            seg = lg[max(0, i - trail):i + 1]
            trails[nm].set_data([r["x"] for r in seg], [r["y"] for r in seg])
            r = lg[i]
            cars[nm].set_xy(_car(r["x"], r["y"], r["yaw"]))
            hx = [q["x"] for q in lg[:i + 1] if q["touch"]]
            hy = [q["y"] for q in lg[:i + 1] if q["touch"]]
            hits[nm].set_data(hx, hy)
            done = [l for l, tc in zip(laps[nm], t_cross[nm][1:]) if tc <= t]
            best = f"{min(done):5.2f}s" if done else "  --  "
            n_hit = len(hx)
            rows.append((min(done) if done else 99, nm, f"{SHORT.get(nm, nm):<9} lap {len(done)}  best {best}  hit {n_hit}"))
        rows.sort(key=lambda z: z[0])
        for txt, (_, nm, line) in zip(board, rows):
            txt.set_text(line)
            txt.set_color(COLORS.get(nm, "white"))
        clock.set_text(f"t = {t:4.1f} s")
        return list(trails.values()) + list(cars.values()) + list(hits.values()) + board + [clock]

    anim = FuncAnimation(fig, draw, frames=frames, blit=False)
    if path is None:
        import tempfile
        path = tempfile.mktemp(suffix=".gif")
    anim.save(path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    return path


def gif_html(path, width="100%"):
    """Gradio の HTML や Colab の出力にそのまま置ける <img>（GIF を埋め込み）。"""
    b64 = base64.b64encode(open(path, "rb").read()).decode()
    return f"<img src='data:image/gif;base64,{b64}' style='width:{width};max-width:1000px;border-radius:12px'>"
