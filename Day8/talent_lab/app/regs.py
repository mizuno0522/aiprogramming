"""排ガス・燃費・CO2 規制と、罰金・クレジット・プール（公開資料のみ）。

data/regulations.csv に 1 行 1 出来事で、出典の URL をつけて置いています。
この表は年表の目印として重ねるだけで、シミュレータ（talent.py）の係数は動かしません。
「規制 → どの技術領域の人が要るか」の対応（domains 列）は筆者の読みです。
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import talent as T

HERE = os.path.dirname(os.path.abspath(__file__))
REGIONS = ["日本", "米国", "欧州", "中国"]
KIND_STYLE = {   # 種類: (色, 記号)
    "排ガス": ("#4c78a8", "circle"),
    "燃費": ("#72b7b2", "square"),
    "CO2": ("#54a24b", "diamond"),
    "ZEV": ("#f58518", "triangle-up"),
    "NEV": ("#e45756", "triangle-down"),
    "罰金・クレジット": ("#b22222", "star"),
    "認証": ("#9d755d", "x"),
    "緩和": ("#9e9e9e", "circle-open"),
}
DOMAIN_JA = {"PT": "エンジン・パワートレイン", "TEST": "実験・評価・認証", "MBD": "MBD・CAE", "BATT": "電池・電動駆動",
             "EE": "電気・電子", "SW": "ソフト", "BODY": "ボデー・軽量化"}

# 公表されている全体目標（数値は出典の値。2035 年 90% 減は提案で、2021 年基準の値からの筆者の計算）
TARGETS = {
    "欧州 CO2（g/km）": dict(x=[2015, 2021, 2025, 2030, 2035], y=[130, 95, 93.6, 49.5, 0],
                          note=["NEDC", "NEDC", "WLTP", "WLTP", "100% 減"], proposal=(2035, round(93.6 / 0.85 * 0.10, 1))),
    "日本 燃費（km/L、高いほど厳しい）": dict(x=[2016, 2030], y=[19.2, 25.4], note=["2016 年度実績", "2030 年度基準（CAFE 方式）"]),
    "米国 CAFE 乗用車（mpg、高いほど厳しい）": dict(x=[1978, 1985, 2031], y=[18.0, 27.5, 50.4], note=["開始", "", "2024 年の規則（概数）"]),
}
EU_PREMIUM = 95          # ユーロ / (g/km・台)
# 2020 年の EU の罰金（報道・推計）。単位は百万ユーロ
EU_FINES_2020 = [("フォルクスワーゲン", 100, "会社の開示"), ("スズキ", 160, "CarExpert の推計"), ("SUBARU", 52, "CarExpert の推計"),
                 ("その他（JLR・ベントレーなど）", 198, "合計からの差")]
EU_FINES_TOTAL = {2020: 510, 2021: 10, 2022: 0}


def load() -> pd.DataFrame:
    d = pd.read_csv(os.path.join(HERE, "data", "regulations.csv")).fillna("")
    d["domains"] = d["domains"].str.split(";")
    return d


def _shock_bands(fig, row=None, col=None):
    kw = dict(row=row, col=col) if row else {}
    for s in T.SHOCKS:
        fig.add_vrect(x0=s["year"] - 0.5, x1=s["year"] + s.get("dur", 1) - 0.5, fillcolor="rgba(120,120,120,0.12)", line_width=0, **kw)


def fig_timeline(d: pd.DataFrame | None = None):
    d = load() if d is None else d
    fig = go.Figure()
    rng = np.random.default_rng(0)
    for kind, (c, sym) in KIND_STYLE.items():
        s = d[d.kind == kind]
        if s.empty:
            continue
        y = [REGIONS.index(r) + rng.uniform(-0.18, 0.18) for r in s.region]
        big = s.mazda.str.len() > 0
        fig.add_trace(go.Scatter(
            x=s.year, y=y, mode="markers", name=kind,
            marker=dict(color=c, symbol=sym, size=np.where(big, 17, 11), line=dict(width=np.where(big, 2, 0.5), color="#222")),
            customdata=np.stack([s.region, s.title, s.detail, s.mazda], axis=1),
            hovertemplate="<b>%{x} %{customdata[0]}：%{customdata[1]}</b><br>%{customdata[2]}<br><i>マツダ：%{customdata[3]}</i><extra>" + kind + "</extra>"))
    _shock_bands(fig)
    for s in T.SHOCKS:
        fig.add_annotation(x=s["year"], y=3.55, text=s["name"].split("・")[0].split("＋")[0], showarrow=False, font=dict(size=9, color="#666"), textangle=-30)
    fig.update_yaxes(tickvals=list(range(4)), ticktext=REGIONS, range=[-0.6, 3.9])
    fig.update_xaxes(range=[1968, 2028], dtick=5)
    fig.update_layout(title="規制・罰金・認証の年表（灰色の帯は経営のショック。太枠はマツダに直接かかわる出来事。点にマウスで中身）",
                      height=440, margin=dict(l=40, r=10, t=60, b=30), legend=dict(orientation="h", y=-0.12))
    return fig


def fig_targets():
    names = list(TARGETS)
    fig = make_subplots(rows=1, cols=3, subplot_titles=names, horizontal_spacing=0.07)
    for j, n in enumerate(names, start=1):
        t = TARGETS[n]
        fig.add_trace(go.Scatter(x=t["x"], y=t["y"], mode="lines+markers+text", text=[f"{v:g}" for v in t["y"]], textposition="top center",
                                 line=dict(color="#c0392b", shape="hv" if j == 1 else "linear"), name=n, showlegend=False,
                                 customdata=t["note"], hovertemplate="%{x}年 %{y}<br>%{customdata}<extra></extra>"), row=1, col=j)
        if "proposal" in t:
            px_, py_ = t["proposal"]
            fig.add_trace(go.Scatter(x=[2030, px_], y=[49.5, py_], mode="lines+markers+text", text=["", f"提案 約{py_}"], textposition="bottom left",
                                     line=dict(dash="dash", color="#999"), showlegend=False, hoverinfo="skip"), row=1, col=j)
    fig.add_annotation(x=2025.5, y=30, text="2025 年 7 月<br>罰金 0 ドルに", showarrow=True, ax=-40, ay=-30, row=1, col=3, font=dict(size=10))
    fig.update_layout(height=340, margin=dict(l=30, r=10, t=50, b=30), title_text="", showlegend=False)
    return fig


def fig_fines():
    fig = make_subplots(rows=1, cols=2, column_widths=[0.55, 0.45], subplot_titles=["EU の CO2 罰金の業界合計（百万ユーロ）", "2020 年の内訳（推計を含む）"])
    yrs = list(EU_FINES_TOTAL)
    fig.add_trace(go.Bar(x=[str(y) for y in yrs], y=[EU_FINES_TOTAL[y] for y in yrs], marker_color="#b22222", text=[EU_FINES_TOTAL[y] for y in yrs],
                         textposition="outside", showlegend=False), row=1, col=1)
    fig.add_trace(go.Bar(y=[a for a, _, _ in EU_FINES_2020], x=[b for _, b, _ in EU_FINES_2020], orientation="h", marker_color="#e8a0a0",
                         customdata=[c for _, _, c in EU_FINES_2020], text=[b for _, b, _ in EU_FINES_2020], textposition="outside",
                         hovertemplate="%{y}：%{x} 百万ユーロ（%{customdata}）<extra></extra>", showlegend=False), row=1, col=2)
    fig.update_layout(height=320, margin=dict(l=30, r=30, t=50, b=30))
    fig.add_annotation(text="2021 年以降は各社がプール（合算）に移り、罰金はほぼ消えた。代わりにプールの相手にお金を払う（額は非公表）",
                       xref="paper", yref="paper", x=0, y=-0.2, showarrow=False, font=dict(size=10, color="#555"), xanchor="left")
    return fig


def penalty(gap_g: float, regs_k: float, yen_per_eur: float = 160.0) -> dict:
    """EU の罰金の式：超過 g/km × 95 ユーロ × 登録台数。台数とレートはスライダーで置く仮定。"""
    eur = gap_g * EU_PREMIUM * regs_k * 1000
    return dict(eur_m=eur / 1e6, yen_oku=eur * yen_per_eur / 1e8, per_car_yen=gap_g * EU_PREMIUM * yen_per_eur)


def domain_pressure(d: pd.DataFrame | None = None) -> pd.DataFrame:
    """技術領域 × 10 年ごとに、関係する規制・罰金・認証の出来事の数（対応づけは筆者の読み）。"""
    d = load() if d is None else d
    rows = []
    for _, r in d.iterrows():
        for k in r["domains"]:
            rows.append(dict(decade=f"{r.year // 10 * 10}年代", dom=DOMAIN_JA.get(k, k)))
    p = pd.DataFrame(rows).value_counts().unstack(fill_value=0)
    return p.reindex(sorted(p.index)).T


def fig_rd_link(rd_df: pd.DataFrame | None = None, d: pd.DataFrame | None = None):
    import rd as R
    d = load() if d is None else d
    rd_df = R.portfolio() if rd_df is None else rd_df
    keys = ["PT", "TEST", "MBD", "BATT", "EE", "SW"]
    tot = rd_df[R.KEYS].sum(1)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=False, row_heights=[0.62, 0.38], vertical_spacing=0.16,
                        subplot_titles=["R&D の構成比（%、構成比は仮定）と規制の出来事", "どの領域に規制の出来事が集まったか（件数、対応づけは筆者の読み）"])
    for k in keys:
        fig.add_trace(go.Scatter(x=rd_df["year"], y=rd_df[k] / tot * 100, name=R.JA[k], mode="lines", line=dict(color=R.COLOR[k], width=2.5),
                                 hovertemplate="%{x}年 %{y:.1f}%<extra>" + R.JA[k] + "</extra>"), row=1, col=1)
    for _, r in d.iterrows():
        c = KIND_STYLE.get(r.kind, ("#999", ""))[0]
        fig.add_vline(x=r.year, line=dict(color=c, width=1, dash="dot"), opacity=0.6, row=1, col=1)
    p = domain_pressure(d)
    fig.add_trace(go.Heatmap(z=p.values, x=list(p.columns), y=list(p.index), colorscale="Reds", showscale=False,
                             text=p.values, texttemplate="%{text}", hovertemplate="%{y} %{x}：%{z} 件<extra></extra>"), row=2, col=1)
    fig.update_xaxes(range=[1968, 2036], row=1, col=1)
    fig.update_layout(height=640, margin=dict(l=40, r=10, t=50, b=30), legend=dict(orientation="h", y=1.08))
    return fig


def table(d: pd.DataFrame | None = None) -> pd.DataFrame:
    d = load() if d is None else d
    out = d[["year", "region", "kind", "title", "detail", "mazda"]].copy()
    out["domains"] = d["domains"].map(lambda ks: "・".join(DOMAIN_JA.get(k, k) for k in ks))
    out.columns = ["年", "地域", "種類", "出来事", "中身（公表値）", "マツダにとって", "要る技術領域（筆者の読み）"]
    return out


def sources_md(d: pd.DataFrame | None = None) -> str:
    d = load() if d is None else d
    lines = ["| 年 | 出来事 | 出典 |", "|---|---|---|"]
    for _, r in d.iterrows():
        links = "・".join(f"[{i + 1}]({u})" for i, u in enumerate(r.source.split(";")))
        lines.append(f"| {r.year} | {r.title} | {links} |")
    return "\n".join(lines)


SECTION = """
🎯 **ねらい**：オイルショック・バブル・リーマン・CASE と同じ年表に、**排ガス・燃費・CO2 の規制と、罰金・クレジット・プール（他社との合算）** を重ねて、
「規制がどの技術領域の人を必要にしたか」を見る。

**読み方**
- 1970 年代は **排ガス**（マスキー法・昭和 53 年規制）：エンジンと実験の人が主役。ロータリーは排ガスは通したが、燃費で米国の評判を落とした。
- 2009 年からの **欧州 CO2 規制** は、1 g/km 超えるごとに 1 台 95 ユーロ。2020 年に業界は約 5.1 億ユーロを払い、翌年から各社は **プール** に移った。マツダは 2020〜22 年はトヨタと、2025〜26 年はテスラ・長安マツダと合算。
- 規制の重心は **排ガス → 燃費 → CO2 の企業平均 → 電動車の比率（ZEV・NEV）→ 電池の耐久（Euro 7）** と動き、要る人も **エンジン → MBD → 電池・電気電子・ソフト** に動く。
- 2024 年の **認証試験の不正** は、「法規適合を確かめる人と仕組み」も人材ポートフォリオの一部だと示す。
- 2025〜26 年は米国で罰金 0・GHG 基準撤回、欧州も 2035 年を 90% 減へ緩める提案。**規制は一方向に厳しくなるとは限らない** ので、内燃とxEV の両方の人を持つ「マルチソリューション」の幅が効く。

数値はすべて公表値（出典は下の表）。罰金の試算機の台数・為替・超過量は、自分で置く仮定です。マツダの欧州での超過量やプールへの支払額は公表されていません。
"""
