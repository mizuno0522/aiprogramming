# -*- coding: utf-8 -*-
"""plotly のグラフ。どれも「数値はモデルの仮定」と図の中に書く。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import talent as T

NOTE = "売上高・営業利益・販売台数・従業員数は史実では実績値を通るよう較正。それ以外と「もしも」の差はモデルの仮定"
SCN_COLORS = ["#1f3a93", "#e4572e", "#2ec4b6", "#9b5de5", "#f4a261", "#6c757d"]
ERA_BANDS = ["#f6f7fb", "#ffffff"]


def rgba(hex_color: str, a: float) -> str:
    """'#rrggbb' → 'rgba(r,g,b,a)'（plotly は 8 桁の #rrggbbaa を受け付けない版がある）"""
    h = hex_color.lstrip("#")
    r, g, b = (int(h[k:k + 2], 16) for k in (0, 2, 4))
    return f"rgba({r},{g},{b},{a})"


def _layout(fig, title, h=460):
    fig.update_layout(title=dict(text=f"{title}<br><sup>{NOTE}</sup>", x=0.01), height=h, template="plotly_white",
                      margin=dict(l=60, r=20, t=80, b=50), legend=dict(orientation="h", y=-0.15),
                      font=dict(family="Noto Sans JP, Hiragino Sans, Meiryo, sans-serif"))
    return fig


def _eras(fig, row=None, col=None, label=True):
    for k, (_, name, a, b) in enumerate(T.ERAS):
        kw = dict(row=row, col=col) if row else {}
        fig.add_vrect(x0=a - 0.5, x1=b + 0.5, fillcolor=ERA_BANDS[k % 2], opacity=1, layer="below", line_width=0, **kw)
        if label and not row:
            fig.add_annotation(x=(a + b) / 2, y=1.0, yref="paper", text=name.split(" ")[0], showarrow=False,
                               font=dict(size=10, color="#7a8194"), yanchor="bottom")


def _events(fig, y=None, row=None, col=None):
    for yr, _ in T.EVENTS:
        kw = dict(row=row, col=col) if row else {}
        fig.add_vline(x=yr, line=dict(color="#c9ccd6", width=1, dash="dot"), **kw)


def fig_portfolio(rec: dict, title="人材ポートフォリオの移り変わり（史実の読み）"):
    fig = go.Figure()
    _eras(fig)
    for p in T.POOLS:
        fig.add_trace(go.Scatter(x=T.YEARS, y=rec["pools"][p], name=T.POOL_JA[p], stackgroup="one", mode="lines",
                                 line=dict(width=0.5, color=T.POOL_COLOR[p]),
                                 hovertemplate="%{x}年 %{y:.1f} 千人<extra>" + T.POOL_JA[p] + "</extra>"))
    need = sum(rec["need"][p] for p in T.ENG)
    fig.add_trace(go.Scatter(x=T.YEARS, y=need, name="開発・生産で要る人（需要から）", mode="lines",
                             line=dict(color="#111", dash="dash", width=1.5)))
    ax, ay = zip(*sorted(T.ANCHORS.items()))
    fig.add_trace(go.Scatter(x=ax, y=ay, mode="markers", name="単体の従業員数の実績（有価証券報告書など）",
                             marker=dict(symbol="diamond", size=9, color="#d00000"),
                             hovertemplate="%{x}年度 %{y:.1f} 千人<extra>実績</extra>"))
    for yr, txt in T.EVENTS:
        fig.add_annotation(x=yr, y=0, yref="y", text="●", showarrow=False, font=dict(size=9, color="#888"),
                           hovertext=f"{yr} {txt}")
    fig.update_yaxes(title="人数（千人）")
    fig.update_xaxes(title="年（● にマウスを当てると史実の出来事）")
    return _layout(fig, title, 500)


def fig_actuals(rec: dict, title="実績値とモデルの当てはまり（史実の方針・史実の環境）"):
    """決算資料・有価証券報告書の実績値（点）と、モデル（線）。営業利益は、補正前のモデルの値（モデルが説明できた分）も出す。"""
    A = T.ACTUAL
    fig = make_subplots(rows=2, cols=2, vertical_spacing=0.14, horizontal_spacing=0.08,
                        subplot_titles=["売上高（十億円）", "営業利益（十億円）：点＝実績、灰の線＝補正前のモデル",
                                        "グローバル販売台数（千台）", "従業員数（千人）：単体はモデルの対象、連結は参考"])
    def pts(y, row, col, name, color, sym="circle"):
        m = ~np.isnan(y)
        fig.add_trace(go.Scatter(x=T.YEARS[m], y=y[m], mode="markers", name=name, marker=dict(color=color, size=7, symbol=sym)),
                      row=row, col=col)
    fig.add_trace(go.Scatter(x=T.YEARS, y=rec["revenue"], name="モデル（較正後）", line=dict(color="#1f3a93")), row=1, col=1)
    pts(A["revenue_bn"], 1, 1, "売上高の実績", "#d00000")
    fig.add_trace(go.Bar(x=T.YEARS, y=rec["profit"], name="営業利益（史実は実績を通る）", marker_color="#9db4e8", opacity=0.6), row=1, col=2)
    fig.add_trace(go.Scatter(x=T.YEARS, y=rec["profit_raw"], name="補正前のモデル", line=dict(color="#555", dash="dot")), row=1, col=2)
    pts(A["op_bn"], 1, 2, "営業利益の実績（1970 年代・1993 年は経常利益）", "#d00000")
    pts(A["net_bn"], 1, 2, "純利益の実績（参考）", "#f4a261", "x")
    fig.add_trace(go.Scatter(x=T.YEARS, y=rec["vol"], name="販売台数（モデル。2005 年以前は仮定）", line=dict(color="#1f3a93")), row=2, col=1)
    pts(A["global_sales_k"], 2, 1, "グローバル販売台数の実績", "#d00000")
    tot = sum(rec["pools"][p] for p in T.POOLS)
    fig.add_trace(go.Scatter(x=T.YEARS, y=tot, name="単体の人数（モデル）", line=dict(color="#1f3a93")), row=2, col=2)
    pts(A["emp_single"] / 1000, 2, 2, "単体の従業員数の実績", "#d00000")
    pts(A["emp_consol"] / 1000, 2, 2, "連結の従業員数の実績（参考）", "#888", "diamond")
    fig.update_layout(title=dict(text=f"{title}<br><sup>赤い点＝決算資料・有価証券報告書の実績値。線＝モデル（較正で実績を通す）。年＝その年の 4 月から始まる年度（1984 年までは 10 月期）</sup>", x=0.01),
                      height=680, template="plotly_white", margin=dict(l=60, r=20, t=90, b=50),
                      legend=dict(orientation="h", y=-0.12), font=dict(family="Noto Sans JP, Hiragino Sans, Meiryo, sans-serif"))
    return fig


def fig_compare(recs: dict, title="施策の違いで、会社と人はどう変わるか"):
    fig = make_subplots(rows=2, cols=2, shared_xaxes=True, vertical_spacing=0.12, horizontal_spacing=0.08,
                        subplot_titles=["営業利益（十億円/年。史実は 2025 年度まで実績）", "エンゲージメント・信頼（0〜1）",
                                        "暗黙知・すり合わせ力（1970＝1）", "DevOps 成熟度（学習ループ 0〜1）"])
    for k, (name, r) in enumerate(recs.items()):
        c = SCN_COLORS[k % len(SCN_COLORS)]
        for (row, col), key in zip([(1, 1), (1, 2), (2, 1), (2, 2)], ["profit", "E", "K", "Ml"]):
            fig.add_trace(go.Scatter(x=T.YEARS, y=r[key], name=name, line=dict(color=c, width=2.2 if k == 0 else 1.8),
                                     legendgroup=name, showlegend=(row, col) == (1, 1)), row=row, col=col)
    for (row, col) in [(1, 1), (1, 2), (2, 1), (2, 2)]:
        for s in T.SHOCKS:
            fig.add_vrect(x0=s["year"] - 0.4, x1=s["year"] + s["dur"] - 0.6, fillcolor="#ffd6d6", opacity=0.5,
                          line_width=0, layer="below", row=row, col=col)
    fig.add_hline(y=0, line=dict(color="#999", width=1), row=1, col=1)
    return _layout(fig, title + "（赤い帯＝危機）", 620)


def fig_levers(policies: list, title="時代ごとの施策の強さ（0〜1）"):
    n = len(policies)
    fig = make_subplots(rows=1, cols=n, subplot_titles=[p.name for p in policies], horizontal_spacing=0.06)
    for k, p in enumerate(policies):
        fig.add_trace(go.Heatmap(z=p.x.T, x=[e[1].split(" ")[0] for e in T.ERAS], y=[T.LEVER_SHORT[l] for l in T.LEVERS],
                                 zmin=0, zmax=1, colorscale="YlGnBu", showscale=(k == n - 1),
                                 text=np.round(p.x.T, 2), texttemplate="%{text}", textfont=dict(size=10),
                                 hovertemplate="%{x} %{y}: %{z:.2f}<extra></extra>"), row=1, col=k + 1)
        fig.update_yaxes(autorange="reversed", row=1, col=k + 1, showticklabels=(k == 0))
    return _layout(fig, title, 420)


def fig_sensitivity(S: np.ndarray, title="どの時代に、どの施策が効くか（感度：0.1 動かすと点数がどれだけ変わるか）"):
    z = S.T * 0.1
    m = float(np.abs(z).max()) or 1
    fig = go.Figure(go.Heatmap(z=z, x=[e[1] for e in T.ERAS], y=[T.LEVER_JA[l] for l in T.LEVERS], zmid=0,
                               zmin=-m, zmax=m, colorscale="RdBu", text=np.round(z, 3), texttemplate="%{text}",
                               hovertemplate="%{x}<br>%{y}<br>%{z:+.3f}<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(tickangle=-20)
    return _layout(fig, title + "<br>青＝強めると良い、赤＝弱めると良い", 520)


def fig_convergence(curves: pd.DataFrame, title="同じ試行回数で、探し方を比べる"):
    fig = go.Figure()
    for k, (m, g) in enumerate(curves.groupby("方法", sort=False)):
        piv = g.pivot_table(index="試行", columns="seed", values="これまでの最良")
        mu, lo, hi = piv.mean(1), piv.min(1), piv.max(1)
        c = SCN_COLORS[k]
        fig.add_trace(go.Scatter(x=piv.index, y=hi, line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=piv.index, y=lo, fill="tonexty", line=dict(width=0), fillcolor=rgba(c, 0.2),
                                 showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=piv.index, y=mu, name=m, line=dict(color=c, width=2.5)))
    fig.add_hline(y=1.0, line=dict(color="#333", dash="dash"), annotation_text="史実＝1.00")
    fig.update_xaxes(title="試行回数（シミュレーションを回した回数）")
    fig.update_yaxes(title="これまでの最良の点数")
    return _layout(fig, title + "（線＝平均、帯＝seed の幅）")


def fig_search(hist: pd.DataFrame, title="AI が方針を探した跡"):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist["試行"], y=hist["点数"], mode="markers", name="試した方針",
                             marker=dict(size=5, color="#9aa5b1")))
    fig.add_trace(go.Scatter(x=hist["試行"], y=hist["これまでの最良"], name="これまでの最良", line=dict(color="#e4572e", width=3)))
    fig.add_hline(y=1.0, line=dict(color="#333", dash="dash"), annotation_text="史実＝1.00")
    fig.update_xaxes(title="試行")
    fig.update_yaxes(title="点数（史実＝1.00）")
    return _layout(fig, title, 380)


def fig_pareto(df: pd.DataFrame, chosen=None, title="稼ぐ力・人と組織・未来への備え（NSGA-II のパレート解）"):
    p, o = df[df["パレート"]], df[~df["パレート"]]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=o["稼ぐ力"], y=o["人と組織"], mode="markers", name="● 試した案（灰）",
                             marker=dict(size=5, color="#d0d4dc")))
    fig.add_trace(go.Scatter(x=p["稼ぐ力"], y=p["人と組織"], mode="markers", name="● パレート解（色＝未来への備え）",
                             marker=dict(size=11, color=p["未来への備え"], colorscale="Viridis", showscale=True,
                                         colorbar=dict(title=dict(text="未来への<br>備え", side="top"), thickness=14, len=0.75, x=1.02), line=dict(color="#222", width=0.5)),
                             hovertemplate="稼ぐ力 %{x:.2f}<br>人と組織 %{y:.2f}<br>未来 %{marker.color:.2f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[1], y=[1], mode="markers", name="✕ 史実（1.00, 1.00）",
                             marker=dict(symbol="x", size=14, color="#111")))
    fig.add_annotation(x=1, y=1, text="史実", showarrow=True, arrowhead=0, ax=-40, ay=30,
                       bgcolor="rgba(255,255,255,0.85)", font=dict(size=12))
    if chosen is not None:
        fig.add_trace(go.Scatter(x=[chosen[0]], y=[chosen[1]], mode="markers", name="★ 人が選んだ案",
                                 marker=dict(symbol="star", size=20, color="#e4572e", line=dict(color="#fff", width=1))))
        fig.add_annotation(x=chosen[0], y=chosen[1], text="人が選んだ案", showarrow=True, arrowhead=0, ax=40, ay=-35,
                           bgcolor="rgba(255,255,255,0.85)", font=dict(size=12, color="#e4572e"))
    fig.update_xaxes(title="稼ぐ力（史実＝1.00）")
    fig.update_yaxes(title="人と組織の健全さ（史実＝1.00）")
    fig = _layout(fig, title, 580)
    fig.update_layout(legend=dict(orientation="h", x=0, y=-0.2, yanchor="top"), margin=dict(l=60, r=20, t=80, b=110))
    return fig


def fig_stress(df: pd.DataFrame, title="起こりうる別の歴史 30 本で試す（ショックの時期・大きさ・未知の危機）"):
    fig = go.Figure()
    for k, (m, g) in enumerate(df.groupby("方針", sort=False)):
        fig.add_trace(go.Box(y=g["点数"], name=m, boxpoints="all", jitter=0.4, marker=dict(size=4),
                             line=dict(color=SCN_COLORS[k % len(SCN_COLORS)])))
    fig.add_hline(y=1.0, line=dict(color="#333", dash="dash"), annotation_text="史実の方針・史実の環境＝1.00")
    fig.update_yaxes(title="点数")
    return _layout(fig, title, 460)


def fig_dora(recs: dict, title="DevOps の 4 つの指標（DORA 風に車の開発へ置き換えた仮定の換算）"):
    fig = make_subplots(rows=1, cols=4, subplot_titles=["企画→量産・配信のリードタイム（月）↓", "価値を届け直す回数（回/年）↑",
                                                        "変更の失敗率 ↓", "問題からの復旧（月）↓"], horizontal_spacing=0.06)
    for k, (name, r) in enumerate(recs.items()):
        for j, key in enumerate(["lead", "deploy", "cfr", "mttr"]):
            fig.add_trace(go.Scatter(x=T.YEARS, y=r[key], name=name, legendgroup=name, showlegend=(j == 0),
                                     line=dict(color=SCN_COLORS[k % len(SCN_COLORS)])), row=1, col=j + 1)
    fig.update_yaxes(tickformat=".0%", row=1, col=3)
    return _layout(fig, title, 400)


RADAR = ["雇用を守り人を動かす", "学び直しの速さ", "デジタル（MBD）", "学習ループ（DevOps）", "暗黙知", "エンゲージメント", "要る能力との合致"]


def radar_values(rec: dict, year: int) -> list:
    i = int(np.where(T.YEARS == year)[0][0])
    tot = sum(rec["pools"][p][i] for p in T.POOLS)
    re_rate = np.mean(rec["reskilled"][max(0, i - 4):i + 1]) / max(tot, 1) * 25
    lay = np.sum(rec["layoff"][max(0, i - 9):i + 1]) / max(tot, 1)
    return [float(np.clip(v, 0, 1)) for v in [1 - lay * 4, re_rate, rec["Md"][i], rec["Ml"][i], min(rec["K"][i] / 1.5, 1),
                                              rec["E"][i], rec["fit"][i]]]


def fig_radar(items: list, title="組織の成熟度（レーダー）"):
    fig = go.Figure()
    for k, (name, vals) in enumerate(items):
        fig.add_trace(go.Scatterpolar(r=vals + vals[:1], theta=RADAR + RADAR[:1], name=name, fill="toself", opacity=0.55,
                                      line=dict(color=SCN_COLORS[k % len(SCN_COLORS)])))
    fig.update_layout(polar=dict(radialaxis=dict(range=[0, 1])))
    return _layout(fig, title, 480)


def fig_pools_share(rec: dict, title="開発・生産の人の構成（%）と、要る能力の構成"):
    fig = go.Figure()
    eng = sum(rec["pools"][p] for p in T.ENG)
    need = sum(rec["need"][p] for p in T.ENG)
    for p in T.ENG:
        fig.add_trace(go.Scatter(x=T.YEARS, y=rec["pools"][p] / eng, name=T.POOL_JA[p] + "（いる人）",
                                 line=dict(color=T.POOL_COLOR[p], width=2.5)))
        fig.add_trace(go.Scatter(x=T.YEARS, y=rec["need"][p] / need, name=T.POOL_JA[p] + "（要る）",
                                 line=dict(color=T.POOL_COLOR[p], width=1.5, dash="dot")))
    fig.update_yaxes(tickformat=".0%")
    return _layout(fig, title + "：実線と点線の差＝ずれ", 440)
