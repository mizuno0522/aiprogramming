# -*- coding: utf-8 -*-
"""改善提案の図解 (plotly)。"""
import math

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import track as T

BG = "#0f1117"
PANEL = "#171a23"
GRID = "#2a2f3d"
TXT = "#e6e8ee"
MUTED = "#8a90a2"
ACCENT = "#ff8a3d"
GOOD = "#3ddc97"
BAD = "#ff4d6d"
SPEED_SCALE = [[0, "#3b4cc0"], [0.5, "#f7d038"], [1, "#ff3d3d"]]
FONT = dict(family="Noto Sans JP, Hiragino Sans, Meiryo, sans-serif", color=TXT, size=13)


def _layout(fig, h, title=None):
    fig.update_layout(paper_bgcolor=BG, plot_bgcolor=PANEL, font=FONT, height=h,
                      margin=dict(l=10, r=10, t=50 if title else 20, b=10),
                      title=dict(text=title, x=0.01, font=dict(size=16)) if title else None,
                      legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", y=-0.04))
    return fig


def _course(fig, row=None, col=None):
    kw = dict(row=row, col=col) if row else {}
    for color, lw in (("red", 4), ("white", 4)):
        xs, ys = [], []
        for w in T.COURSE["walls"]:
            if w["color"] == color:
                xs += [w["x0"], w["x1"], None]
                ys += [w["y0"], w["y1"], None]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", hoverinfo="skip", showlegend=False,
                                 line=dict(color="#e04b4b" if color == "red" else "#d9dce4", width=lw)), **kw)
    ref = np.vstack([T.REF, T.REF[:1]])
    fig.add_trace(go.Scatter(x=ref[:, 0], y=ref[:, 1], mode="lines", name="参照線",
                             line=dict(color=MUTED, width=1, dash="dot"), hoverinfo="skip"), **kw)
    st = T.START
    fig.add_trace(go.Scatter(x=[st["x"], st["x"]], y=[st["y0"], st["y1"]], mode="lines", showlegend=False,
                             line=dict(color="#f7d038", width=3), hoverinfo="skip"), **kw)


def _best_lap(df):
    laps = sorted(set(df["lap"]))
    if len(laps) < 3:
        return df[df["v"] > 0.05]
    cand = [l for l in laps if 1 <= l < max(laps)]
    dur = {l: np.ptp(df["t"][df["lap"] == l].to_numpy()) for l in cand}
    best = min(dur, key=dur.get)
    return df[df["lap"] == best]


def coach_map(df, summary, advice, title="コーチの図解：どこで・何が・どう直す"):
    """コース図に走行軌跡 (速度で色分け) と、コーチの指摘を吹き出しで重ねる。"""
    fig = go.Figure()
    _course(fig)
    lap = _best_lap(df)
    fig.add_trace(go.Scatter(x=df["x"], y=df["y"], mode="lines", name="全周回",
                             line=dict(color="rgba(255,255,255,0.18)", width=1), hoverinfo="skip"))
    fig.add_trace(go.Scatter(
        x=lap["x"], y=lap["y"], mode="markers", name="ベスト周の速度",
        marker=dict(size=5, color=lap["v"], colorscale=SPEED_SCALE, cmin=0.5, cmax=3.0,
                    colorbar=dict(title="m/s", thickness=10, len=0.6, x=1.0)),
        customdata=np.stack([lap["v"], lap["lat"], lap["clear"]], 1),
        hovertemplate="速度 %{customdata[0]:.2f} m/s<br>横ずれ %{customdata[1]:+.2f} m<br>壁余裕 %{customdata[2]:.2f} m<extra></extra>"))
    hit = df[df["contact_start"]]
    if len(hit):
        fig.add_trace(go.Scatter(x=hit["x"], y=hit["y"], mode="markers", name=f"壁接触 ({len(hit)} 回)",
                                 marker=dict(symbol="x", size=13, color=BAD, line=dict(width=2, color=BAD))))
    # コーナー番号
    cmap = {c["id"]: c for c in summary["corners"]}
    flagged = {i["corner"]: n for n, i in enumerate(advice.get("issues", []), 1) if i["corner"] in cmap}
    for c in summary["corners"]:
        is_bad = c["id"] in flagged
        fig.add_trace(go.Scatter(
            x=[c["x"]], y=[c["y"]], mode="markers+text", text=[c["id"]], textposition="middle center",
            marker=dict(size=30 if is_bad else 22, color="rgba(255,77,109,0.25)" if is_bad else "rgba(255,255,255,0.08)",
                        line=dict(color=BAD if is_bad else MUTED, width=2)),
            textfont=dict(color=TXT, size=11), showlegend=False,
            hovertemplate=(f"<b>{c['id']} {c['name']}</b><br>進入 {c['entry_speed']} m/s → 最低 {c['min_speed']} m/s"
                           f" (目安 {c['ideal_speed']})<br>外への膨らみ 最大 {c['max_wide_m']:+.2f} m<br>"
                           f"壁余裕 最小 {c['min_clear_m']:.2f} m・接触 {c['contacts']} 回<extra></extra>")))
    # 吹き出し
    offsets = [(-120, -70), (110, -60), (-110, 70)]
    for (cid, n) in flagged.items():
        c, issue = cmap[cid], advice["issues"][n - 1]
        ax, ay = offsets[(n - 1) % 3]
        if c["x"] > 8:
            ax = -abs(ax)
        if c["x"] < 2:
            ax = abs(ax)
        fix = issue.get("fix", "")
        fig.add_annotation(x=c["x"], y=c["y"], ax=ax, ay=ay, showarrow=True, arrowhead=2, arrowcolor=BAD, arrowwidth=2,
                           text=f"<b>#{n} {cid}</b> {_wrap(issue['problem'], 18)}<br><span style='color:{GOOD}'>→ {_wrap(fix, 20)}</span>",
                           align="left", bgcolor="rgba(23,26,35,0.92)", bordercolor=BAD, borderwidth=1, borderpad=6,
                           font=dict(size=11))
    fig.update_xaxes(visible=False, range=[-0.4, 10.7])
    fig.update_yaxes(visible=False, scaleanchor="x", range=[-0.3, 6.4])
    return _layout(fig, 560, title)


def _wrap(s, n):
    s = str(s)
    return "<br>".join(s[i:i + n] for i in range(0, min(len(s), n * 3), n)) + ("…" if len(s) > n * 3 else "")


def speed_profile(df, advice):
    """ベスト周の速度と、タイヤの限界から出した速度の目安を参照線の距離で並べる。"""
    lap = _best_lap(df).sort_values("s")
    s = T.REF_S
    ideal = np.minimum(3.0, np.sqrt(T.A_LAT_PHYS / np.maximum(np.abs(T.REF_K), 1e-3)))
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.62, 0.38], vertical_spacing=0.06)
    for c in T.CORNERS:
        bad = any(i["corner"] == c["id"] for i in advice.get("issues", []))
        for r in (1, 2):
            fig.add_vrect(x0=c["s0"], x1=c["s1"], fillcolor="rgba(255,77,109,0.18)" if bad else "rgba(255,255,255,0.05)",
                          line_width=0, row=r, col=1)
        fig.add_annotation(x=(c["s0"] + c["s1"]) / 2, y=3.15, text=c["id"], showarrow=False, row=1, col=1,
                           font=dict(color=MUTED, size=11))
    fig.add_trace(go.Scatter(x=s, y=ideal, name="限界速度の目安", line=dict(color=MUTED, dash="dash")), 1, 1)
    fig.add_trace(go.Scatter(x=lap["s"], y=lap["v"], name="実際の速度", mode="lines", line=dict(color=ACCENT, width=2.5)), 1, 1)
    fig.add_trace(go.Scatter(x=lap["s"], y=lap["clear"], name="壁までの余裕", mode="lines", line=dict(color=GOOD, width=2),
                             fill="tozeroy", fillcolor="rgba(61,220,151,0.10)"), 2, 1)
    fig.add_hline(y=0, line=dict(color=BAD, width=1), row=2, col=1)
    fig.update_yaxes(title_text="速度 m/s", range=[0, 3.3], gridcolor=GRID, row=1, col=1)
    fig.update_yaxes(title_text="壁余裕 m", range=[-0.05, 0.6], gridcolor=GRID, row=2, col=1)
    fig.update_xaxes(title_text="スタートからの距離 [m]（参照線）", gridcolor=GRID, row=2, col=1)
    fig.update_xaxes(gridcolor=GRID, row=1, col=1)
    return _layout(fig, 430, "速度と壁余裕：どこで攻めすぎ／守りすぎか")


def before_after(df_a, sa, df_b, sb, label_a="提案前", label_b="提案後 (sim)"):
    """提案前後の軌跡を重ね、数値を棒で比べる。"""
    fig = make_subplots(rows=1, cols=2, column_widths=[0.66, 0.34], horizontal_spacing=0.04,
                        specs=[[{"type": "xy"}, {"type": "xy"}]])
    _course(fig, 1, 1)
    for df, name, color in ((df_a, label_a, "rgba(255,77,109,0.85)"), (df_b, label_b, GOOD)):
        lap = _best_lap(df)
        fig.add_trace(go.Scatter(x=lap["x"], y=lap["y"], mode="lines", name=name, line=dict(color=color, width=3)), 1, 1)
        hit = df[df["contact_start"]]
        if len(hit):
            fig.add_trace(go.Scatter(x=hit["x"], y=hit["y"], mode="markers", showlegend=False,
                                     marker=dict(symbol="x", size=11, color=color)), 1, 1)
    metrics = [("ベストラップ s", sa["best_lap_s"], sb["best_lap_s"]),
               ("壁接触 回", sa["wall_contacts"], sb["wall_contacts"]),
               ("横ずれ rms cm", sa["cte_rms_m"] * 100, sb["cte_rms_m"] * 100)]
    names = [m[0] for m in metrics]
    fig.add_trace(go.Bar(y=names, x=[m[1] or 0 for m in metrics], orientation="h", name=label_a,
                         marker_color="rgba(255,77,109,0.85)", text=[_fmt(m[1]) for m in metrics], textposition="auto",
                         showlegend=False), 1, 2)
    fig.add_trace(go.Bar(y=names, x=[m[2] or 0 for m in metrics], orientation="h", name=label_b,
                         marker_color=GOOD, text=[_fmt(m[2]) for m in metrics], textposition="auto",
                         showlegend=False), 1, 2)
    fig.update_layout(barmode="group")
    fig.update_xaxes(visible=False, range=[-0.4, 10.7], row=1, col=1)
    fig.update_yaxes(visible=False, scaleanchor="x", range=[-0.3, 6.4], row=1, col=1)
    fig.update_xaxes(gridcolor=GRID, row=1, col=2)
    fig.update_yaxes(autorange="reversed", row=1, col=2)
    return _layout(fig, 440, "提案を当てて走らせ直すと（簡易 sim で検証）")


def _fmt(v):
    return "—" if v is None else (f"{v:.2f}" if isinstance(v, float) else str(v))


def loop_chart(hist):
    """自動改善ループの推移。"""
    it = list(range(len(hist)))
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=it, y=[h["wall_contacts"] for h in hist], name="壁接触 回", marker_color="rgba(255,77,109,0.6)"),
                  secondary_y=True)
    fig.add_trace(go.Scatter(x=it, y=[h["best_lap_s"] for h in hist], name="ベストラップ s", mode="lines+markers+text",
                             text=[_fmt(h["best_lap_s"]) for h in hist], textposition="top center",
                             line=dict(color=ACCENT, width=3), marker=dict(size=10)), secondary_y=False)
    fig.update_xaxes(title_text="試行 (0 = 元の設定)", dtick=1, gridcolor=GRID)
    laps = [h["best_lap_s"] for h in hist if h["best_lap_s"]]
    fig.update_yaxes(title_text="ラップ s", gridcolor=GRID, secondary_y=False,
                     range=[min(laps) - 0.6, max(laps) + 0.6] if laps else None)
    fig.update_yaxes(title_text="接触 回", showgrid=False, rangemode="tozero", secondary_y=True)
    return _layout(fig, 360, "AI が AI を直すループ：コーチ → パラメータ変更 → sim で採点")
