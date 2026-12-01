# -*- coding: utf-8 -*-
"""模倣学習デモの図。色や体裁は viz.py (コーチのデモ) と共通。"""
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import track as T
import viz
from viz import ACCENT, BAD, GOOD, GRID, MUTED, SPEED_SCALE, TXT

PALETTE = ["#ff8a3d", "#3ddc97", "#7aa2ff", "#f7d038", "#d97bff", "#4dd6e8"]


def _course_traces(fig, r, c):
    viz._course(fig, r, c)


def grid_maps(runs):
    """元の走行と各モデルの走りを並べる。runs: [(タイトル, 解析済みdf, summary)]"""
    n = len(runs)
    cols = 2 if n > 1 else 1
    rows = (n + cols - 1) // cols
    titles = [f"<b>{t}</b><br><span style='font-size:12px;color:{MUTED}'>{_sub(s)}</span>" for t, _, s in runs]
    fig = make_subplots(rows=rows, cols=cols, subplot_titles=titles, horizontal_spacing=0.02, vertical_spacing=0.09)
    for k, (title, df, s) in enumerate(runs):
        r, c = k // cols + 1, k % cols + 1
        _course_traces(fig, r, c)
        lap = viz._best_lap(df)
        fig.add_trace(go.Scatter(x=df["x"], y=df["y"], mode="lines", showlegend=False, hoverinfo="skip",
                                 line=dict(color="rgba(255,255,255,0.16)", width=1)), r, c)
        fig.add_trace(go.Scatter(x=lap["x"], y=lap["y"], mode="markers", showlegend=False,
                                 marker=dict(size=4, color=lap["v"], colorscale=SPEED_SCALE, cmin=0.5, cmax=3.0,
                                             showscale=(k == 0), colorbar=dict(title="m/s", thickness=10, len=0.4, y=0.8)),
                                 hovertemplate="%{marker.color:.2f} m/s<extra></extra>"), r, c)
        hit = df[df["contact_start"]]
        if len(hit):
            fig.add_trace(go.Scatter(x=hit["x"], y=hit["y"], mode="markers", showlegend=False,
                                     marker=dict(symbol="x", size=10, color=BAD, line=dict(width=2, color=BAD)),
                                     hoverinfo="skip"), r, c)
        fig.update_xaxes(visible=False, range=[-0.3, 10.6], row=r, col=c)
        fig.update_yaxes(visible=False, range=[-0.3, 6.4], scaleanchor=f"x{k + 1 if k else ''}", row=r, col=c)
    for a in fig.layout.annotations:
        a.font = dict(size=14, color=TXT)
    fig = viz._layout(fig, 330 * rows + 40, None)
    fig.update_layout(showlegend=False, margin=dict(t=60))
    return fig


def _sub(s):
    lap = f"ベスト {s['best_lap_s']:.2f} s" if s["best_lap_s"] else "周回できず"
    return f"{lap}・{s['laps']} 周・接触 {s['wall_contacts']} 回"


def steer_compare(expert_df, runs):
    """参照線の距離に沿って、手本の舵と各モデルが sim で切った舵を重ねる。"""
    fig = go.Figure()
    for c in T.CORNERS:
        fig.add_vrect(x0=c["s0"], x1=c["s1"], fillcolor="rgba(255,255,255,0.05)", line_width=0)
        fig.add_annotation(x=(c["s0"] + c["s1"]) / 2, y=29, text=c["id"], showarrow=False, font=dict(color=MUTED, size=11))
    lap = viz._best_lap(expert_df).sort_values("s")
    fig.add_trace(go.Scatter(x=lap["s"], y=np.degrees(lap["steer_src"]), name="手本", mode="lines",
                             line=dict(color="#ffffff", width=3)))
    for k, (title, df, _) in enumerate(runs):
        l = viz._best_lap(df).sort_values("s")
        fig.add_trace(go.Scatter(x=l["s"], y=np.degrees(l["steer_rad"]), name=title, mode="lines",
                                 line=dict(color=PALETTE[k % len(PALETTE)], width=1.8)))
    fig.update_yaxes(title_text="舵角 [deg]（左が正）", range=[-30, 31], gridcolor=GRID)
    fig.update_xaxes(title_text="スタートからの距離 [m]（参照線）", gridcolor=GRID)
    return viz._layout(fig, 400, "舵の切り方：手本 vs 学習したモデル（sim で走らせたベスト周）")


def offline_vs_closed(rows, expert_best):
    """オフラインの誤差 (検証周の舵 MAE) と、走らせた成績 (ラップ・接触) の関係。周回できなかったものは上の帯に置く。"""
    laps = [r["best_lap_s"] for r in rows if r["best_lap_s"]] + ([expert_best] if expert_best else [])
    top = (max(laps) if laps else 15) + 1.5
    fig = go.Figure()
    for k, r in enumerate(rows):
        color = PALETTE[k % len(PALETTE)]
        y = r["best_lap_s"] or top
        fig.add_trace(go.Scatter(
            x=[r["steer_mae_deg"]], y=[y], mode="markers+text", name=r["label"],
            text=[f"接触 {r['wall_contacts']}" if r["best_lap_s"] else "周回できず"], textposition="middle right",
            textfont=dict(size=11, color=BAD if r["wall_contacts"] or not r["best_lap_s"] else GOOD),
            marker=dict(size=10 + min(r["wall_contacts"], 30), color=color, symbol="diamond" if r["aug"] else "circle",
                        line=dict(color="#000", width=1)),
            hovertemplate=f"{r['label']}<br>舵の誤差 %{{x:.2f}}°<br>ベスト {r['best_lap_s']}<br>接触 {r['wall_contacts']}<extra></extra>"))
    if expert_best:
        fig.add_hline(y=expert_best, line=dict(color="#fff", dash="dash"), annotation_text="手本のベスト",
                      annotation_font_color=TXT)
    fig.add_hrect(y0=top - 0.6, y1=top + 0.6, fillcolor="rgba(255,77,109,0.10)", line_width=0)
    fig.update_xaxes(title_text="検証周の舵の誤差 MAE [deg]（左ほど真似が上手）", gridcolor=GRID)
    fig.update_yaxes(title_text="sim で走らせたベストラップ s（下ほど速い）", gridcolor=GRID)
    fig = viz._layout(fig, 440, "オフラインで上手 ＝ 走らせても上手？（◆ 横ずらし拡張あり・● なし、大きさ = 壁接触）")
    fig.update_layout(legend=dict(orientation="v", x=1.01, y=1, yanchor="top"))
    return fig
