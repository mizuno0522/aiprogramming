# -*- coding: utf-8 -*-
"""グラフ（plotly）。"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import engine as E

DARK = dict(paper_bgcolor="#0f1117", plot_bgcolor="#171a23", font=dict(color="#c9cdd8"),
            margin=dict(l=60, r=20, t=50, b=50))
GRID = dict(gridcolor="#2a2f3d", zerolinecolor="#2a2f3d")
COL = {"v1.0": "#8a8f9e", "v1.1": "#3d8bff", "v1.2": "#ff8a3d"}


def _layout(fig, title, h=420, **kw):
    fig.update_layout(title=title, height=h, **DARK, **kw)
    fig.update_xaxes(**GRID)
    fig.update_yaxes(**GRID)
    return fig


def sweep_chart(spec, op, egr_now, egr_base, spark_now, seed=0):
    """点火時期を振ったときの燃費。今の EGR 率と基準の EGR 率の 2 本を重ね、最適点がずれることを見る。"""
    fig = go.Figure()
    for egr, col, nm in ((egr_base, "#8a8f9e", f"EGR {egr_base:.0f}%（基準）"), (egr_now, "#ff8a3d", f"EGR {egr_now:.0f}%（今）")):
        xs = np.arange(E.SPARK_RANGE[0], E.SPARK_RANGE[1] + 0.01, 0.5)
        rs = [E.evaluate(spec, s, egr, op) for s in xs]
        y = np.array([r.bsfc for r in rs])
        ok = np.array([not r.violations for r in rs])
        fig.add_trace(go.Scatter(x=xs, y=np.where(ok, y, np.nan), mode="lines", line=dict(color=col, width=3),
                                 name=nm + "：制約 OK"))
        fig.add_trace(go.Scatter(x=xs, y=np.where(ok, np.nan, y), mode="lines", line=dict(color=col, width=2, dash="dot"),
                                 name=nm + "：制約違反", hovertext=[" / ".join(r.violations) for r in rs]))
        b = E.best_spark(spec, egr, op)
        fig.add_trace(go.Scatter(x=[b.spark_btdc], y=[b.bsfc], mode="markers+text", marker=dict(color=col, size=13, symbol="star"),
                                 text=[f"最適 {b.spark_btdc:.1f}°"], textposition="top center", showlegend=False))
        rng = np.random.default_rng(seed + int(egr))
        pts = np.arange(5, 50.1, 5.0)
        meas = [E.evaluate(spec, s, egr, op, rng=rng).bsfc_meas for s in pts]
        fig.add_trace(go.Scatter(x=pts, y=meas, mode="markers", marker=dict(color=col, size=7, line=dict(color="white", width=1)),
                                 name=nm + "：台上で測った点"))
    fig.add_vline(x=spark_now, line=dict(color="#ffd23f", width=2), annotation_text="今の点火時期", annotation_font_color="#ffd23f")
    lo = min(E.best_spark(spec, egr_base, op).bsfc, E.best_spark(spec, egr_now, op).bsfc)
    _layout(fig, f"点火時期を振ると燃費はどう変わる？（{op}）　★＝制約を守った中での最適", h=460,
            xaxis_title="点火時期 [deg BTDC]（右ほど早く点火）", yaxis_title="燃料消費率 BSFC [g/kWh]（下ほど良い）",
            yaxis_range=[lo - 5, lo + 60], legend=dict(orientation="h", y=-0.25))
    return fig


def log_chart(log):
    df = pd.DataFrame(log)
    df = df[df["BSFC_測定"].notna() & (df["運転点"] != "3 点の重み付き")] if len(df) else df
    fig = go.Figure()
    if len(df):
        fig.add_trace(go.Scatter(x=df["試験"], y=df["BSFC_測定"], mode="lines+markers+text", text=df["変えたもの"],
                                 textposition="top center", marker=dict(size=10, color=["#ff4d6d" if v else "#3ddc97"
                                                                                        for v in df["制約違反"]]),
                                 line=dict(color="#596075")))
    return _layout(fig, "試験ごとの燃費（赤＝制約違反あり）", h=320, xaxis_title="試験", yaxis_title="BSFC [g/kWh]")


def which_chart(df):
    """左：13B → 8C の全体を「仕様差」と「改良」に分けた滝グラフ。右：仕様差をそろえた基準からの、改良 1 つずつの効果と合計・まとめて。"""
    g = lambda k: float(df[df["区分"] == k]["燃費向上_%"].iloc[0])
    spec, impr, total = g("仕様差"), g("改良まとめ"), g("全体")
    singles = df[df["区分"] == "改良"]
    fig = make_subplots(rows=1, cols=2, column_widths=[0.42, 0.58],
                        subplot_titles=("13B → 8C の燃費向上の内訳", "仕様差をそろえて、改良を 1 つずつ（基準＝8C の寸法に 13B の技術）"))
    fig.add_trace(go.Waterfall(x=["仕様差<br>（寸法・排気量）", "改良 4 つ", "全体<br>13B → 8C"], measure=["relative", "relative", "total"],
                               y=[spec, total - spec, total], text=[f"+{spec:.1f}%", f"+{total - spec:.1f}%", f"+{total:.1f}%"],
                               textposition="outside", connector=dict(line=dict(color="#596075")),
                               increasing=dict(marker=dict(color="#8a8f9e")), totals=dict(marker=dict(color="#ff8a3d"))), 1, 1)
    fig.add_trace(go.Bar(x=singles["条件"].str.replace(" だけ", ""), y=singles["燃費向上_%"], marker_color="#3d8bff",
                         text=[f"+{v:.1f}%" for v in singles["燃費向上_%"]], textposition="outside"), 1, 2)
    fig.add_trace(go.Bar(x=["1 つずつの合計"], y=[singles["燃費向上_%"].sum()], marker_color="#8a8f9e",
                         text=[f"+{singles['燃費向上_%'].sum():.1f}%"], textposition="outside"), 1, 2)
    fig.add_trace(go.Bar(x=["4 つまとめて"], y=[impr], marker_color="#ff8a3d", text=[f"+{impr:.1f}%"], textposition="outside"), 1, 2)
    fig.update_yaxes(title_text="ユニット燃費の向上 [%]", row=1, col=1)
    return _layout(fig, "同じ発電出力の 3 運転点で、各仕様とも点火時期と EGR を制約内で最適に合わせた値", h=460, showlegend=False)


def compare_chart(df, st, a, b):
    fig = go.Figure()
    for v in (a, b):
        d = df[df["版"] == v]
        fig.add_trace(go.Scatter(x=[v] * len(d), y=d["BSFC"], mode="markers+text", text=d["日"], textposition="middle right",
                                 marker=dict(size=13, color=COL.get(v, "#fff"), line=dict(color="white", width=1)), name=v))
        fig.add_trace(go.Scatter(x=[v], y=[d["BSFC"].mean()], mode="markers", marker=dict(symbol="line-ew-open", size=40,
                                 color=COL.get(v, "#fff"), line=dict(width=3)), showlegend=False))
    _layout(fig, f"{a} と {b} を {st['n']} 回ずつ測った結果（横線＝平均）", h=380, yaxis_title="ユニット燃費 BSFC [g/kWh]")
    return fig


def ci_chart(st, truth, a, b):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[st["mean"]], y=["今回の実験"], mode="markers", marker=dict(size=14, color="#ffd23f"),
                             error_x=dict(type="data", symmetric=False, array=[st["hi"] - st["mean"]],
                                          arrayminus=[st["mean"] - st["lo"]], color="#ffd23f", thickness=3, width=10),
                             name="差と 95% 信頼区間"))
    fig.add_vline(x=0, line=dict(color="#c9cdd8", dash="dash"), annotation_text="差なし")
    fig.add_vline(x=truth, line=dict(color="#3ddc97"), annotation_text=f"本当の差 {truth:+.2f}%（デモだから分かる）",
                  annotation_font_color="#3ddc97", annotation_position="bottom right")
    return _layout(fig, f"{b} は {a} より何 % 燃費が良いか", h=230, xaxis_title="燃費の差 [%]（右ほど " + b + " が良い）",
                   showlegend=False)


def redo_chart(r, truth, a, b):
    fig = go.Figure()
    colors = {"b が良い": "#3ddc97", "言えない": "#8a8f9e", "a が良い": "#ff4d6d"}
    for k, col in colors.items():
        d = r[r["判定"] == k]
        lab = {"b が良い": f"{b} が良いと言えた", "言えない": "差があるとは言えない", "a が良い": f"{a} が良いと（誤って）言った"}[k]
        fig.add_trace(go.Histogram(x=d["差_%"], marker_color=col, name=f"{lab}：{len(d)} 回", xbins=dict(size=0.1)))
    fig.add_vline(x=truth, line=dict(color="#3ddc97", width=2), annotation_text="本当の差")
    fig.add_vline(x=0, line=dict(color="#c9cdd8", dash="dash"))
    return _layout(fig, f"同じ計画の実験を {len(r)} 回やり直したら、測れる「差」はこれだけ散らばる", h=360, barmode="stack",
                   xaxis_title="測れた燃費の差 [%]", yaxis_title="回数", legend=dict(orientation="h", y=-0.3))


def power_chart(p_same, p_sep):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=p_same["回数"], y=p_same["正しく言えた_%"], mode="lines+markers", name="同じ日に交互：正しく言えた",
                             line=dict(color="#3ddc97", width=3)))
    fig.add_trace(go.Scatter(x=p_sep["回数"], y=p_sep["正しく言えた_%"], mode="lines+markers", name="別の日にまとめて：正しく言えた",
                             line=dict(color="#ff8a3d", width=3)))
    fig.add_trace(go.Scatter(x=p_sep["回数"], y=p_sep["逆の結論_%"], mode="lines+markers", name="別の日にまとめて：逆の結論",
                             line=dict(color="#ff4d6d", dash="dot")))
    return _layout(fig, "何回ずつ測れば「良くなった」と言えるか", h=360, xaxis_title="1 つの版あたりの試験回数",
                   yaxis_title="割合 [%]", yaxis_range=[0, 100], legend=dict(orientation="h", y=-0.3))


# ------------------------------------------------------------------ AI サロゲートモデル
def parity_chart(detail, title):
    d = detail[detail["bsfc"] < 400]
    fig = go.Figure()
    groups = [("制約 OK（境界から遠い）", (~d["true_violate"]) & (~d["near"]), "#3d8bff"),
              ("境界付近（±10%）", d["near"], "#ffd23f"),
              ("制約違反（境界から遠い）", d["true_violate"] & (~d["near"]), "#ff4d6d")]
    for nm, m, col in groups:
        x = d[m]
        wrong = x["pred_violate"] != x["true_violate"]
        fig.add_trace(go.Scatter(x=x["bsfc"], y=x["pred_bsfc"], mode="markers", name=nm,
                                 marker=dict(color=col, size=8, symbol=np.where(wrong, "x", "circle"),
                                             line=dict(color="white", width=0.5))))
    lo, hi = d["bsfc"].min() - 5, d["bsfc"].max() + 5
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(color="#8a8f9e", dash="dash"), name="予測＝実測"))
    return _layout(fig, title + "　× ＝ 制約の判定を外した点", h=420, xaxis_title="台上で測った BSFC [g/kWh]",
                   yaxis_title="サロゲートモデルの予測 BSFC [g/kWh]", legend=dict(orientation="h", y=-0.25))


def surrogate_map(sp, eg, pred_b, pred_v, true_b, true_v, opt_point=None, best_point=None, title=""):
    fig = go.Figure()
    fig.add_trace(go.Contour(x=sp, y=eg, z=np.clip(pred_b, None, np.nanmin(pred_b) + 40), colorscale="Viridis_r",
                             contours=dict(showlabels=True, labelfont=dict(color="white")), colorbar=dict(title="予測 BSFC"),
                             name="サロゲートモデルの燃費予測"))
    fig.add_trace(go.Contour(x=sp, y=eg, z=true_v.astype(float), showscale=False, contours=dict(start=0.5, end=0.5, coloring="none"),
                             line=dict(color="#ff4d6d", width=4), name="本当の制約の境界"))
    fig.add_trace(go.Contour(x=sp, y=eg, z=pred_v.astype(float), showscale=False, contours=dict(start=0.5, end=0.5, coloring="none"),
                             line=dict(color="#ffd23f", width=3, dash="dash"), name="サロゲートモデルが予測した境界"))
    if opt_point:
        fig.add_trace(go.Scatter(x=[opt_point[0]], y=[opt_point[1]], mode="markers+text", text=["AI の提案"], textposition="top center",
                                 marker=dict(symbol="star", size=18, color="#ffd23f", line=dict(color="black", width=1)), name="AI の提案"))
    if best_point:
        fig.add_trace(go.Scatter(x=[best_point[0]], y=[best_point[1]], mode="markers+text", text=["本当の最適"], textposition="bottom center",
                                 marker=dict(symbol="diamond", size=14, color="#3ddc97", line=dict(color="black", width=1)), name="本当の最適"))
    fig.add_annotation(x=0.01, y=0.99, xref="paper", yref="paper", showarrow=False, align="left",
                       text="赤＝本当の制約の境界　黄の破線＝AI が予測した境界", font=dict(color="#c9cdd8"), bgcolor="rgba(15,17,23,0.67)")
    return _layout(fig, title, h=460, xaxis_title="点火時期 [deg BTDC]", yaxis_title="EGR 率 [%]", showlegend=False)


def runs_chart(runs):
    df = pd.DataFrame(runs)
    if not len(df):
        return _layout(go.Figure(), "学習の記録", h=320)
    lab = df["モデル"].str.slice(0, 8) + "・" + df["特徴量"] + "・" + df["データ版"] + "・s" + df["seed"].astype(str)
    fig = go.Figure(go.Bar(x=lab, y=df["燃費 RMSE"], marker_color=["#3ddc97" if v == "OK" else "#ff4d6d" for v in df["最適化→台上で制約OK"]],
                           text=df["燃費 RMSE"], textposition="outside"))
    return _layout(fig, "学習ごとの燃費予測の誤差 RMSE（低いほど良い／赤＝AI の最適化結果が台上で制約違反）", h=380,
                   yaxis_title="RMSE [g/kWh]", xaxis_tickangle=-30)


def seed_chart(df, a, b):
    fig = go.Figure()
    for m, col in ((a, "#3d8bff"), (b, "#ff8a3d")):
        d = df[df["モデル"] == m]
        fig.add_trace(go.Scatter(x=[m] * len(d), y=d["燃費 RMSE"], mode="markers+text", text=["seed " + str(s) for s in d["seed"]],
                                 textposition="middle right", marker=dict(size=12, color=col), name=m))
    return _layout(fig, "seed を変えて学習し直すと、精度はこれだけ揺れる", h=360, yaxis_title="燃費 RMSE [g/kWh]", showlegend=False)


# ------------------------------------------------------------------ ⑥ LLM に次の試験を提案させる
@lru_cache(maxsize=4)
def _true_grid(op):
    sp, eg = np.arange(0, 55.01, 1.0), np.arange(0, 30.01, 1.0)
    rs = [[E.evaluate(E.SPEC_8C, a, b, op) for a in sp] for b in eg]
    tb = np.array([[r.bsfc for r in row] for row in rs])
    tv = np.array([[not r.ok for r in row] for row in rs])
    return sp, eg, tb, tv


def advisor_path(hist, op, title=""):
    """提案の足跡: 本当の燃費の等高線と制約の境界の上に、初期点と提案した点を順番に打つ。"""
    sp, eg, tb, tv = _true_grid(op)
    fig = go.Figure()
    fig.add_trace(go.Contour(x=sp, y=eg, z=np.clip(tb, None, np.nanmin(tb) + 40), colorscale="Viridis_r", opacity=0.85,
                             contours=dict(showlabels=True, labelfont=dict(color="white")), colorbar=dict(title="本当の BSFC")))
    fig.add_trace(go.Contour(x=sp, y=eg, z=tv.astype(float), showscale=False, contours=dict(start=0.5, end=0.5, coloring="none"),
                             line=dict(color="#ff4d6d", width=4)))
    best = E.best_setting(E.SPEC_8C, op)
    fig.add_trace(go.Scatter(x=[best.spark_btdc], y=[best.egr_pct], mode="markers", marker=dict(symbol="diamond", size=14,
                             color="#3ddc97", line=dict(color="black", width=1)), name="本当の最適"))
    h = pd.DataFrame(hist)
    if len(h):
        init = h[h["by"] == "初期点"]
        prop = h[h["by"] != "初期点"].reset_index(drop=True)
        fig.add_trace(go.Scatter(x=init["spark"], y=init["egr"], mode="markers", marker=dict(size=11, color="#8a8f9e",
                                 line=dict(color="white", width=1)), name="初期点"))
        fig.add_trace(go.Scatter(x=prop["spark"], y=prop["egr"], mode="lines+markers+text", text=[str(i + 1) for i in prop.index],
                                 textposition="top center", textfont=dict(color="white", size=14), line=dict(color="#ffd23f", width=1, dash="dot"),
                                 marker=dict(size=14, color=["#ff4d6d" if v else "#ffd23f" for v in prop["viol"]],
                                             line=dict(color="black", width=1)), name="提案"))
    fig.add_annotation(x=0.01, y=0.99, xref="paper", yref="paper", showarrow=False, align="left",
                       text="赤線＝制約の境界（右上はノック・筒内圧）　◆＝本当の最適　数字＝提案の順（赤い点＝制約違反）",
                       font=dict(color="#c9cdd8"), bgcolor="rgba(15,17,23,0.67)")
    return _layout(fig, title, h=470, xaxis_title="点火時期 [deg BTDC]", yaxis_title="EGR 率 [%]", showlegend=False)


def advisor_compare_chart(df):
    if not len(df):
        return _layout(go.Figure(), "提案者・プロンプト版の比較", h=360)
    g = df.groupby(["提案者", "プロンプト版"], sort=False).agg(gap=("最適との差%", "mean"), viol=("制約違反の回数", "mean"),
                                                         n=("seed", "count")).reset_index()
    lab = g["提案者"].str.slice(0, 18) + "<br>" + g["プロンプト版"].str.slice(0, 2)
    fig = make_subplots(rows=1, cols=2, subplot_titles=("見つけた最良点と本当の最適との燃費の差 [%]（低いほど良い）",
                                                        "制約違反した試験の回数（少ないほど良い）"))
    fig.add_trace(go.Bar(x=lab, y=g["gap"], marker_color="#3d8bff", text=g["gap"].round(2), textposition="outside"), 1, 1)
    fig.add_trace(go.Bar(x=lab, y=g["viol"], marker_color="#ff4d6d", text=g["viol"].round(1), textposition="outside"), 1, 2)
    return _layout(fig, "同じ 3 点から始めて、同じ回数だけ提案させた結果（seed 平均）", h=420, showlegend=False)


def leaderboard_chart(lb, runs):
    """単体とアンサンブルの燃費 RMSE（seed ごとの点と平均）。色＝種類。"""
    col = {"基準・従来": "#8a8f9e", "新しいライブラリ": "#3d8bff", "アンサンブル": "#ff8a3d", "物理＋ML": "#2ca58d"}
    fig = go.Figure()
    for _, r in lb.iterrows():
        d = runs[runs["モデル"] == r["モデル"]]
        lab = r["モデル"].split("（")[0] + ("<br>" + r["モデル"].split("（")[1].split("：")[-1].rstrip("）")[:16] if "アンサンブル" in r["モデル"] else "")
        fig.add_trace(go.Bar(x=[lab], y=[r["燃費 RMSE 平均"]], marker_color=col.get(r["種類"], "#8a8f9e"), opacity=0.75,
                             text=[f"{r['燃費 RMSE 平均']:.2f}<br>{r['判定']}"], textposition="outside", showlegend=False))
        fig.add_trace(go.Scatter(x=[lab] * len(d), y=d["燃費 RMSE"], mode="markers", marker=dict(color="white", size=7,
                                 line=dict(color="black", width=1)), showlegend=False, hovertext=[f"seed {s}" for s in d["seed"]]))
    return _layout(fig, "seed を変えて学習し直した燃費 RMSE（棒＝平均、白い点＝seed ごと。灰＝基準・従来、青＝新しいライブラリ、橙＝アンサンブル、緑＝物理＋ML）",
                   h=460, yaxis_title="燃費 RMSE [g/kWh]（低いほど良い）")


SCEN_COL = {"ガウス過程（不確かさ付き）": "#8a8f9e", "CatBoost": "#3d8bff", "物理式だけ（ML なし）": "#c9b458",
            "物理＋ML（ずれを GP で学習・不確かさ付き）": "#2ca58d", "物理＋ML（ずれを CatBoost で学習）": "#7fd1b9"}


def scenario_chart(lb, runs):
    """シナリオ（通常・少データ・外挿）ごとに、モデルの燃費 RMSE を並べる。点線＝台上ばらつき（精度の天井）。"""
    scen = list(dict.fromkeys(lb["シナリオ"]))
    fig = make_subplots(rows=1, cols=len(scen), subplot_titles=[s.replace("（", "<br>（") for s in scen], shared_yaxes=True)
    for j, sc in enumerate(scen, 1):
        r = lb[lb["シナリオ"] == sc]
        for _, row in r.iterrows():
            m = row["モデル"]
            lab = m.replace("（不確かさ付き）", "").replace("・不確かさ付き", "").replace("（ずれを ", "<br>（ずれを ")
            d = runs[(runs["シナリオ"] == sc) & (runs["モデル"] == m)]
            fig.add_trace(go.Bar(x=[lab], y=[row["燃費 RMSE 平均"]], marker_color=SCEN_COL.get(m, "#8a8f9e"), opacity=0.8,
                                 text=[f"{row['燃費 RMSE 平均']:.1f}"], textposition="outside", name=m, legendgroup=m,
                                 showlegend=(j == 1), hovertext=[row["判定"]]), row=1, col=j)
            fig.add_trace(go.Scatter(x=[lab] * len(d), y=d["燃費 RMSE"], mode="markers", showlegend=False,
                                     marker=dict(color="white", size=6, line=dict(color="black", width=1))), row=1, col=j)
        fig.add_hline(y=float(r["精度の天井（台上ばらつき）"].iloc[0]), line_dash="dot", line_color="#d62728", row=1, col=j)
        fig.update_xaxes(showticklabels=False, row=1, col=j)
    fig.update_yaxes(title_text="燃費 RMSE [g/kWh]（低いほど良い）", row=1, col=1)
    return _layout(fig, "物理＋ML は少データ・学習範囲外で効くか（棒＝平均、白い点＝seed ごと、赤い点線＝台上ばらつき＝精度の天井）", h=480)
