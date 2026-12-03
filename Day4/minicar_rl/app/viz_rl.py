# -*- coding: utf-8 -*-
"""第 4 回デモの図（plotly）。色や下地はほかのミニカーデモ（viz.py）とそろえる。"""
import math

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import analysis as A
import bench as B
import env as E
import track as T
from viz import BG, PANEL, GRID, TXT, MUTED, BAD, GOOD, FONT, _layout, _course


def _axes(fig):
    fig.update_xaxes(showgrid=False, zeroline=False, visible=False)
    fig.update_yaxes(showgrid=False, zeroline=False, visible=False, scaleanchor="x", scaleratio=1)


def ghost_race(logs, title="4 台のタイムアタック（同じ sim・1 台ずつ走らせてゴーストで重ねる）", stride=3, animate=False):
    """logs: {方式名: 記録}。再生ボタンで同時に走らせる。"""
    fig = go.Figure()
    _course(fig)
    names = list(logs)
    n_static = len(fig.data)
    for nm in names:
        lg = logs[nm]
        fig.add_trace(go.Scatter(x=[r["x"] for r in lg], y=[r["y"] for r in lg], mode="lines", name=nm,
                                 line=dict(color=B.COLORS.get(nm, "#fff"), width=2), opacity=0.8 if not animate else 0.35,
                                 hoverinfo="skip"))
    for nm in names:
        lg = logs[nm]
        fig.add_trace(go.Scatter(x=[lg[0]["x"]], y=[lg[0]["y"]], mode="markers+text", showlegend=False,
                                 marker=dict(size=13, color=B.COLORS.get(nm, "#fff"), line=dict(color="white", width=1)),
                                 text=[nm.split("（")[0]], textposition="top center", textfont=dict(size=11)))
    # 壁接触の位置
    xs, ys, tx = [], [], []
    for nm in names:
        for e in A.tag_contacts(logs[nm]):
            xs.append(e["x"]); ys.append(e["y"]); tx.append(f"{nm}<br>{e['tag']}（{e['where']}）")
    if xs:
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers", name="壁接触", hovertext=tx, hoverinfo="text",
                                 marker=dict(symbol="x", size=11, color=BAD, line=dict(width=2, color=BAD))))
    n_max = max(len(lg) for lg in logs.values())
    car_idx = list(range(n_static + len(names), n_static + 2 * len(names)))
    frames = []
    for k in range(0, n_max, stride):
        data = []
        for nm in names:
            lg = logs[nm]
            r = lg[min(k, len(lg) - 1)]
            data.append(go.Scatter(x=[r["x"]], y=[r["y"]]))
        frames.append(go.Frame(data=data, traces=car_idx, name=f"{k * E.DT * E.SUB:.1f}"))
    if not animate:
        _axes(fig)
        return _layout(fig, 520, title)
    fig.frames = frames
    fig.update_layout(
        updatemenus=[dict(type="buttons", x=0.0, y=1.08, xanchor="left", direction="left",
                          buttons=[dict(label="▶ 再生", method="animate",
                                        args=[None, dict(frame=dict(duration=60, redraw=False), fromcurrent=True,
                                                         transition=dict(duration=0))]),
                                   dict(label="⏸", method="animate",
                                        args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")])])],
        sliders=[dict(active=0, x=0.12, len=0.88, y=1.1, currentvalue=dict(prefix="t = ", suffix=" s"),
                      steps=[dict(method="animate", label=f.name,
                                  args=[[f.name], dict(mode="immediate", frame=dict(duration=0, redraw=False))])
                             for f in frames[::5]])])
    _axes(fig)
    return _layout(fig, 560, title)


def bench_table(summary, names=None):
    """条件 × 方式の表（HTML）。各セル：ベストラップ・壁接触。条件ごとの最速に🏆。"""
    names = names or list(next(iter(summary.values())).keys())
    head = "<tr><th>条件</th>" + "".join(
        f"<th><span style='color:{B.COLORS.get(n)}'>●</span> {n}<br><small>{B.KIND.get(n, '')}</small></th>" for n in names) + "</tr>"
    rows = ""
    for cond, res in summary.items():
        laps = {n: res[n]["best_lap"] for n in names if n in res and res[n]["best_lap"]}
        best = min(laps.values()) if laps else None
        cells = ""
        for n in names:
            r = res.get(n)
            if not r:
                cells += "<td>—</td>"
                continue
            lap = r["best_lap"]
            mark = "🏆 " if lap is not None and lap == best else ""
            cls = "best" if mark else ("fail" if lap is None else "")
            lap_s = f"{lap:.2f} s" if lap else "周回できず"
            c = r["contacts"]
            cells += (f"<td class='{cls}'>{mark}<b>{lap_s}</b><br><span class='{'bad' if c else 'good'}'>接触 {c}</span>"
                      f" <small>判断 {r['infer_ms']:.2f} ms</small></td>")
        rows += f"<tr><td class='cond'>{cond}</td>{cells}</tr>"
    return f"<table class='score'>{head}{rows}</table>"


def degradation(summary, names=None):
    """条件を変えたとき、学習時の条件に比べて何 % 遅くなったか（ヒートマップ）。"""
    names = names or list(next(iter(summary.values())).keys())
    base = summary["学習時と同じ"]
    conds = [c for c in summary if c != "学習時と同じ"]
    Z, txt = [], []
    for c in conds:
        z, t = [], []
        for n in names:
            r, b = summary[c].get(n), base.get(n)
            if not r or not b or not b["best_lap"]:
                z.append(None); t.append("")
            elif r["best_lap"] is None:
                z.append(100); t.append("周回できず")
            else:
                d = (r["best_lap"] / b["best_lap"] - 1) * 100
                z.append(min(d, 100)); t.append(f"{d:+.0f}%<br>接触 {r['contacts']}")
        Z.append(z); txt.append(t)
    fig = go.Figure(go.Heatmap(z=Z, x=names, y=conds, text=txt, texttemplate="%{text}", zmin=0, zmax=80,
                               colorscale=[[0, "#1d3b2f"], [0.25, "#3b3b1d"], [1, "#7a1d2b"]], showscale=False,
                               hovertemplate="%{y}<br>%{x}: %{text}<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(side="top")
    return _layout(fig, 90 + 46 * len(conds), "学習時の条件より何 % 遅くなったか（赤いほど崩れた）")


def ppo_curve(hist):
    it = [h["iter"] for h in hist]
    fig = make_subplots(rows=1, cols=2, subplot_titles=("平均速度（コースに沿って進んだ速さ）", "報酬の内訳（1 判断あたり）"))
    fig.add_trace(go.Scatter(x=it, y=[h["speed"] for h in hist], name="速さ [m/s]", line=dict(color="#e01b24")), 1, 1)
    fig.add_trace(go.Scatter(x=it, y=[h["touch_per_min"] for h in hist], name="壁接触 [回/分]",
                             line=dict(color=MUTED, dash="dot")), 1, 1)
    keys = list(hist[0]["terms"].keys())
    pal = ["#26a269", "#1c71d8", "#f6d32d", "#c061cb", "#ff7800", "#99c1f1", "#e01b24"]
    for k, col in zip(keys, pal):
        fig.add_trace(go.Scatter(x=it, y=[h["terms"][k] for h in hist], name=k, line=dict(color=col)), 1, 2)
    fig.update_xaxes(title_text="更新の回数", gridcolor=GRID)
    fig.update_yaxes(gridcolor=GRID)
    return _layout(fig, 380)


def tag_bars(counts_by_name):
    """Error Analysis の ③④：原因ごとに数えて、多い順に。"""
    tags = list(A.TAGS)
    total = {t: sum(c.get(t, 0) for c in counts_by_name.values()) for t in tags}
    tags = sorted(tags, key=lambda t: -total[t])
    fig = go.Figure()
    for nm, c in counts_by_name.items():
        fig.add_trace(go.Bar(y=tags, x=[c.get(t, 0) for t in tags], name=nm, orientation="h",
                             marker_color=B.COLORS.get(nm, "#888")))
    fig.update_layout(barmode="stack")
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title_text="壁接触の回数", gridcolor=GRID)
    return _layout(fig, 340, "原因ごとの壁接触の回数（多い順）")


def trace_timeline(log, name):
    """1 回の走行の Trace を時系列で：横ずれ・舵（方式と手本）・速度。壁接触の Span を赤で。"""
    t = [r["t"] for r in log]
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.05,
                        subplot_titles=("横ずれ [cm]", "舵の指令 [°]（点線 = その場で手本ならこう切る）", "速度 [m/s]"))
    fig.add_trace(go.Scatter(x=t, y=[r["lat"] * 100 for r in log], name="横ずれ", line=dict(color="#99c1f1")), 1, 1)
    fig.add_trace(go.Scatter(x=t, y=[math.degrees(r["steer_cmd"]) for r in log], name=name,
                             line=dict(color=B.COLORS.get(name, "#fff"))), 2, 1)
    fig.add_trace(go.Scatter(x=t, y=[r["expert"][0] * math.degrees(T.DELTA_MAX) for r in log], name="手本",
                             line=dict(color=MUTED, dash="dot")), 2, 1)
    fig.add_trace(go.Scatter(x=t, y=[r["v"] for r in log], name="速度", line=dict(color="#f6d32d")), 3, 1)
    for e in A.tag_contacts(log):
        for row in (1, 2, 3):
            fig.add_vline(x=e["t"], line=dict(color=BAD, width=1), row=row, col=1)
        fig.add_annotation(x=e["t"], y=1, yref="y domain", text=e["tag"], showarrow=False, font=dict(color=BAD, size=10),
                           textangle=-90, xanchor="right", row=1, col=1)
    fig.update_xaxes(gridcolor=GRID, title_text="時刻 [s]", row=3, col=1)
    fig.update_yaxes(gridcolor=GRID)
    return _layout(fig, 560)
