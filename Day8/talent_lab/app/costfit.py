"""費用の公表値で、利益モデルと R&D の人数推定の精度を上げる。

- data/costs.csv：研究開発費・減価償却費・設備投資・売上原価・販管費・給料手当・平均年間給与・関税（1 行ごとに出典 URL）
- 利益モデル：前の版は「固定費＝台数 × 1 台の限界利益 × 0.66」と比率の仮定だけ。公表値版は
  研究開発費（売上高比の実績）・減価償却費（実績）・その他の固定費・人件費（平均年間給与の実績 × 1.2）・関税（公表値）に分けた
- R&D の人数：人件費の割合 45%（仮定）→ 27.3%（総務省 科学技術研究調査、輸送用機械）、1 人あたり 平均給与 × 1.5 → × 1.2
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import talent as T

HERE = os.path.dirname(os.path.abspath(__file__))
OLD_PARAMS = dict(cost_model="old", cm=0.16)
NEW_PARAMS = dict(cost_model="published", cm=0.18, of2=0.08, pay_share=0.30)

# 2012 年度までで係数を決め、2013〜2025 年度で当てはまりを見た結果（scratch の格子探索。README に手順）
HOLDOUT = pd.DataFrame([
    ["前の版（比率の仮定）", "cm 0.14・固定費 0.66", 30.2, 79.9],
    ["公表値版", "cm 0.16・その他の固定費 0.08・人件費 0", 22.4, 67.2],
], columns=["モデル", "2012 年度までで決めた係数", "学習（〜2012）の誤差（十億円）", "検証（2013〜2025）の誤差（十億円）"])

SOURCES = {
    "アニュアルレポート 2013（11 年サマリー、2002〜2012 年度）": "https://origin.wwwmazdacom.mazda.com/contentassets/b127d00121ad433c991c9d94ed2d2c90/files/mazdaar13_e.pdf",
    "アニュアルレポート 2014（2013 年度）": "https://www.mazda.com/content/dam/mazda/corporate/mazda-com/ja/pdf/investors/library/integrated-report/backnumber/mazdaar14_j.pdf",
    "アニュアルレポート 2019 の注記（2017・2018 年度の研究開発費・減価償却費・給料手当）": "https://origin.wwwmazdacom.mazda.com/globalassets/en/assets/investors/library/annual/files/mazdaar19note_e.pdf",
    "EDINET DB（EBITDA と営業利益 → 減価償却費、2014〜2025 年度）": "https://edinetdb.jp/company/E02163",
    "the社史（売上原価・販管費、平均年間給与。有報 XBRL から）": "https://the-shashi.com/tse/7261/workforce/",
    "決算説明 2024 年 3 月期（営業利益変動要因：研究開発費 −183 億円・減価償却費 −73 億円）": "https://www2.jpx.co.jp/disc/72610/140120240509587429.pdf",
    "決算説明 2025 年 3 月期（研究開発費 −217 億円・減価償却費 −43 億円）": "https://www2.jpx.co.jp/disc/72610/140120250507532131.pdf",
    "有価証券報告書 2026 年 3 月期（研究開発費 1,609 億円）": "https://edinetdb.jp/company/E02163/text",
    "Car Watch（2026 年 3 月期の米国関税 1,549 億円）": "https://car.watch.impress.co.jp/docs/news/2107979.html",
    "総務省 科学技術研究調査 2025（輸送用機械：人件費 13,919 億円 / 社内使用研究費 51,011 億円、研究者 98,700 人）": "https://www.stat.go.jp/data/kagaku/kekka/kekkagai/pdf/2025ke_gai.pdf",
    "統合報告書 2023（研究開発費 1,280 億円、単体の年間総賃金）": "https://www.mazda.com/globalassets/ja/assets/investors/library/annual/files/ir2023j_all.pdf",
}


def load() -> pd.DataFrame:
    return pd.read_csv(os.path.join(HERE, "data", "costs.csv"))


def _with(params: dict):
    keep = {k: T.P[k] for k in params}
    T.P.update(params)
    T.calibrate()
    T._REF.clear()
    return keep


def _restore(keep: dict):
    T.P.update(keep)
    T.calibrate()
    T._REF.clear()


def raw_profit(params: dict) -> np.ndarray:
    keep = _with(params)
    try:
        return T.simulate(_raw=True)["profit_raw"].copy()
    finally:
        _restore(keep)


def rmse(p: np.ndarray, years=None) -> float:
    a = T.ACTUAL["op_bn"]
    k = ~np.isnan(a)
    if years is not None:
        k &= (T.YEARS >= years[0]) & (T.YEARS <= years[1])
    return float(np.sqrt(np.mean((p[k] - a[k]) ** 2)))


def fig_fit():
    old, new = raw_profit(OLD_PARAMS), raw_profit(NEW_PARAMS)
    a = T.ACTUAL["op_bn"]
    k = ~np.isnan(a)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=T.YEARS[k], y=a[k] * 10, mode="markers", name="営業利益の実績", marker=dict(color="#111", size=9, symbol="diamond")))
    fig.add_trace(go.Scatter(x=T.YEARS, y=old * 10, name=f"前の版（比率の仮定）誤差 {rmse(old) * 10:,.0f} 億円", line=dict(color="#9e9e9e", dash="dot")))
    fig.add_trace(go.Scatter(x=T.YEARS, y=new * 10, name=f"公表値版　誤差 {rmse(new) * 10:,.0f} 億円", line=dict(color="#c0392b", width=3)))
    fig.update_layout(height=420, margin=dict(l=40, r=10, t=60, b=30), legend=dict(orientation="h", y=-0.15),
                      title="補正（年ごとの残差）を外したモデルの営業利益と実績（億円）。誤差は実績のある 30 年の二乗平均", xaxis=dict(range=[1970, 2036]))
    return fig


def fig_structure(d: pd.DataFrame | None = None):
    d = load() if d is None else d
    rev = pd.Series(T.ACTUAL["revenue_bn"], index=T.YEARS)
    op = pd.Series(T.ACTUAL["op_bn"], index=T.YEARS)
    d = d.set_index("year")
    yrs = [y for y in d.index if not np.isnan(rev.get(y, np.nan))]
    fig = make_subplots(rows=1, cols=2, column_widths=[0.55, 0.45], subplot_titles=["売上高に対する割合（%）", "固定費の主な中身（億円）"])
    for col, name, c in [("rd_bn", "研究開発費", "#e45756"), ("da_bn", "減価償却費", "#4c78a8")]:
        s = d.loc[yrs, col] / rev[yrs] * 100
        fig.add_trace(go.Scatter(x=yrs, y=s, name=name + "（%）", mode="lines+markers", line=dict(color=c)), 1, 1)
    s = d.loc[yrs, "sga_bn"] / rev[yrs] * 100
    fig.add_trace(go.Scatter(x=yrs, y=s, name="販管費（%）", mode="lines+markers", line=dict(color="#b279a2")), 1, 1)
    fig.add_trace(go.Scatter(x=yrs, y=op[yrs] / rev[yrs] * 100, name="営業利益率（%）", mode="lines+markers", line=dict(color="#111", dash="dot")), 1, 1)
    for col, name, c in [("rd_bn", "研究開発費", "#e45756"), ("da_bn", "減価償却費", "#4c78a8"), ("tariff_bn", "米国関税", "#7f7f7f")]:
        fig.add_trace(go.Bar(x=yrs, y=d.loc[yrs, col] * 10, name=name, marker_color=c, showlegend=(col == "tariff_bn")), 1, 2)
    fig.update_layout(barmode="stack", height=400, margin=dict(l=40, r=10, t=50, b=30), legend=dict(orientation="h", y=-0.15))
    return fig


def fig_rd_people():
    import rd as R
    h = T.simulate()
    fig = go.Figure()
    for basis, name, c, dash in [("old", "前の版：人件費 45%・給与 × 1.5", "#9e9e9e", "dot"),
                                 ("mazda", "公表値版（中央）：人件費 27.3%・マツダの給与 × 1.2", "#c0392b", None),
                                 ("industry", "公表値版（幅の下限）：業界の研究者 1 人あたり人件費", "#e8a0a0", "dash")]:
        H = R.headcount(h, basis) * 1000
        fig.add_trace(go.Scatter(x=T.YEARS, y=H, name=name, line=dict(color=c, dash=dash, width=3 if basis == "mazda" else 2)))
    spend, known = R.rd_spend(h)
    fig.add_trace(go.Scatter(x=T.YEARS[known], y=(spend[known] * 0 + 200), mode="markers", name="研究開発費が公表値の年", marker=dict(symbol="line-ns-open", size=10, color="#333")))
    fig.update_layout(height=400, margin=dict(l=40, r=10, t=60, b=30), legend=dict(orientation="h", y=-0.15),
                      title="R&D の人数の推定（人）：置き方で幅がある（マツダは R&D の人数を公表していない）", yaxis=dict(rangemode="tozero"))
    return fig


def changes() -> pd.DataFrame:
    """前の版と公表値版で、主な結論がどう変わったか。"""
    import plan2030 as P30
    import rd as R
    import rd_ideal as RI

    def collect():
        out = {}
        ref = T.ref()
        for w in T.WHATIFS:
            s = T.simulate(T.whatif(w))["score"]
            out[f"もしも：{w}（稼ぐ力）"] = f"{s['value'] / ref['value']:.2f}"
        res = P30.run()
        i = 2030 - T.T0
        d = {k: (v["rec"]["profit"][i] - v["comp"].set_index("year").loc[2030, "pool_bn"]) * 10 for k, v in res.items()}
        out["⑩ 2030 年の利益の差（プラン − 今のまま、億円）"] = f"{d['2030 プランをやる'] - d['今のまま']:,.0f}"
        out["⑩ 2026 年度（2027 年 3 月期）のモデルの営業利益（億円）"] = f"{T.simulate()['profit'][2026 - T.T0] * 10:,.0f}（会社見通し 1,500）"
        so = RI.search_orders()
        f = so[so.feasible].iloc[0]
        out["⑪ 順番：条件なしの最上位 / 条件つきの最上位"] = f"{so.iloc[0].order} {so.iloc[0].score:.3f} / {f.order} {f.score:.3f}"
        return out

    keep = _with(OLD_PARAMS)
    try:
        old = collect()
        old["営業利益の誤差（30 年、億円）"] = f"{rmse(T.simulate(_raw=True)['profit_raw']) * 10:,.0f}"
    finally:
        _restore(keep)
    new = collect()
    new["営業利益の誤差（30 年、億円）"] = f"{rmse(T.simulate(_raw=True)['profit_raw']) * 10:,.0f}"
    h = T.simulate()
    old["R&D の人数 2025 年度（人）"] = f"{R.headcount(h, 'old')[2025 - T.T0] * 1000:,.0f}"
    new["R&D の人数 2025 年度（人）"] = f"{R.headcount(h, 'mazda')[2025 - T.T0] * 1000:,.0f}（幅 {R.headcount(h, 'industry')[2025 - T.T0] * 1000:,.0f}〜）"
    rows = [[k, old[k], new[k]] for k in new]
    rows.append(["⑤ 別の歴史 30 本の平均（史実 / 史実だけで鍛えた / 別の歴史でも鍛えた。CMA-ES 各 250 回・seed 0）",
                 "0.92 / 1.16 / 1.20", "0.92 / 1.05 / 1.12"])
    return pd.DataFrame(rows, columns=["見ているもの", "前の版", "公表値版"])


STILL_ASSUMED = """
| まだ仮定のまま | 置いた値 | 公表値で埋めるには |
|---|---|---|
| 1970〜2001 年度の研究開発費率 | 3〜4%（1970 年 3%、1990 年 4%） | 1990 年代以前の有価証券報告書・アニュアルレポート |
| 1970〜2001 年度の減価償却費率 | 1.6〜2.0% | 同上 |
| 2014・2015 年度の研究開発費 | 前後の実績から補間 | 2015・2016 年 3 月期の有価証券報告書 |
| 1970〜2015 年度の平均年間給与 | 1970 年 90 万円 → 2000 年 600 万円 の折れ線 | 各年の有価証券報告書「従業員の状況」 |
| 1 人あたり人件費 ＝ 平均給与 × 1.2 | 法定福利・退職給付の上乗せ | 有報の退職給付費用・法定福利費 |
| 研究開発費の人件費の割合 27.3% | 業界（輸送用機械）の平均をマツダに当てた | マツダは公表していない |
| 2026 年度以降の関税 | 2025 年度と同じ 1,549 億円が続く | 決算説明の見通し |
| 限界利益率 0.18・その他の固定費 0.08・P&L に出る人件費の割合 0.30 | 営業利益の実績 30 年分に合わせた値 | 損益分岐点・変動費の公表（2020 年の中期計画では損益分岐点 約 100 万台を目標） |
"""

SECTION = """
🎯 **ねらい**：決算資料・有価証券報告書・国の統計から **研究開発費・減価償却費・売上原価・販管費・給与・関税** を集め、
利益モデルと R&D の人数の推定にあった **比率の仮定を、公表値に置き換える**。どれだけ当たるようになり、結論がどれだけ動いたかを見る。

**変えたこと**
- 研究開発費：6 年分 → **2002〜2025 年度の 21 年分**（2016・2023・2024 年度は決算説明の「営業利益変動要因」の前年差から逆算）
- 減価償却費：**2002〜2025 年度**（2014 年度以降は EBITDA − 営業利益）。固定費として需要の規模に比例させ、販売が落ちても減らない
- 人件費：毎年 3.8% 伸びる仮定 → **有報の平均年間給与（2016〜2025 年度）× 1.2**
- 関税：**2026 年 3 月期の 1,549 億円**（公表）。それ以降も続くと置いた
- R&D の人数：人件費の割合 45%（仮定）→ **27.3%（総務省 科学技術研究調査の輸送用機械）**、1 人あたり 給与 × 1.5 → × 1.2
"""

READING = """
**読み方**
- 補正を外したモデルの営業利益の誤差は **約 540 億円 → 約 430 億円**（2 割減）。2012 年度までで係数を決めて 2013〜2025 年度を当てる検証でも、**約 800 億円 → 約 670 億円** と良くなった（過学習ではない）。
- 補正を外したモデルでも、2026 年度（2027 年 3 月期）の営業利益は約 1,160 億円と会社見通し 1,500 億円に近づいた（前の版は関税が入らず高すぎた）。いまは 2026 年度を会社見通しに合わせ、その先は横ばいを基本線にしている（⑩「売上高と営業利益は、なぜ・どこまで伸びる？」）。
- **結論の向きは変わらない**：解雇は稼ぐ力を下げ、DevOps を先に回すと未来への備えが上がり、⑪ の「安全の条件を守っても失う点数はわずか」も同じ。
- **大きさは変わった**：「5 チャネルに広げなかったら」の稼ぐ力は 1.12 → 約 1.05（固定費が台数でなく需要の規模で決まるようになり、広げた害が小さく出る）。「1975 年に解雇していたら」は 0.85 → 約 0.72 と、害が大きく出る（人件費が実額になり、雇い直しの費用が重くなる）。⑩ の利益の差も約 270 億円 → 約 120 億円に縮み、⑤ の AI の方針の上積みも 1.16・1.20 → 1.05・1.12 と小さくなった（「別の歴史でも鍛えた方が強い」という順は同じで、差はむしろ開いた）。
- **R&D の人数は大きく変わった**：2025 年度で約 6,800 人 → 約 5,100 人（下限の置き方では約 3,100 人）。マツダは R&D の人数を公表していないので、**幅として見る** のが正直な読み方です。
"""
