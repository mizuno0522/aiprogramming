# -*- coding: utf-8 -*-
"""国内自動車メーカー 7 社との比較（公開値だけ。data/peers.csv）。

他社の社内の人材ポートフォリオは公表されていないので、モデルでは作りません。比べるのは公開されている数字と、
それを 1 人あたり・1 台あたりにならした値だけです。年度は「その年の 3 月に終わる決算期」（2025 ＝ 2025 年 3 月期）。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

COMPANIES = ["トヨタ", "ホンダ", "日産", "スズキ", "マツダ", "SUBARU", "三菱自"]
COLOR = {"トヨタ": "#eb0a1e", "ホンダ": "#1f3a93", "日産": "#6c757d", "スズキ": "#2ec4b6", "マツダ": "#9b2335",
         "SUBARU": "#4c78a8", "三菱自": "#f4a261"}
FONT = dict(family="Noto Sans JP, Hiragino Sans, Meiryo, sans-serif")

SCOPE_NOTE = ("売上高の範囲は社によって違います（トヨタ・ホンダは金融事業を、ホンダは二輪・パワープロダクツを、スズキは二輪・マリンを含む）。"
              "生産台数はトヨタ単体（ダイハツ・日野を含まない）。会計基準もトヨタ・ホンダ・スズキ・SUBARU は IFRS、マツダ・日産・三菱自は日本基準などと違います。")

DISCLOSURE = [
    # 項目, トヨタ, ホンダ, 日産, スズキ, マツダ, SUBARU, 三菱自, 備考
    ("売上高・営業利益・純利益（有報）", "○", "○", "○", "○", "○", "○", "○", "全社が毎年開示"),
    ("連結・単体の従業員数（有報）", "○", "○", "○", "○", "○", "○", "○", "全社が毎年開示"),
    ("研究開発費（有報・決算資料）", "○", "○", "○", "○", "○", "○", "○", "全社が開示。計画値は 6 社が決算で公表（マツダは計画を出していない年がある）"),
    ("研究開発の人数", "—", "—", "—", "—", "—", "—", "—", "このデモで調べた範囲では、どの社も見つからず"),
    ("ソフト人材の人数・目標（社名つき）", "△", "○", "—", "—", "△", "—", "—",
     "ホンダ：KPIT と組んでホンダ向けソフト開発人員を 2030 年までに 2,000 人、ホンダソフトウェアスタジオ大阪で 2030 年までに約 500 人。"
     "マツダ：AX 人材 400 人（2031 年 3 月期目標）、MRT（R&D 約 50 人）。トヨタ：経産省資料に Woven を含む数字があるが社名の対応が書かれていない"),
    ("エンゲージメントの数値", "—", "—", "—", "—", "○", "—", "—", "マツダ：ワークエンゲージメント 4.9（2026 年 3 月期）→ 目標 5.0。他社は調べた範囲では見つからず"),
]

SOURCES = """
| 資料 | 使ったところ |
|---|---|
| [EDINET DB](https://edinetdb.jp/company/E02163)（有価証券報告書のデータ。[トヨタ](https://edinetdb.jp/company/E02144)・[ホンダ](https://edinetdb.jp/company/E02166)・[日産](https://edinetdb.jp/company/E02142)・[スズキ](https://edinetdb.jp/company/E02167)・[SUBARU](https://edinetdb.jp/company/E02152)・[三菱自](https://edinetdb.jp/company/E02213)） | 2012〜2026 年 3 月期の売上高・営業利益・純利益（2014 年 3 月期以前の営業利益は一部の社で未掲載）、マツダの 2026 年 3 月期の研究開発費 1,609 億円 |
| the社史の各社の従業員数のページ（有価証券報告書 XBRL から。[トヨタ](https://the-shashi.com/tse/7203/workforce/)・[ホンダ](https://the-shashi.com/tse/7267/workforce/)・[日産](https://the-shashi.com/tse/7201/workforce/)・[スズキ](https://the-shashi.com/tse/7269/workforce/)・[SUBARU](https://the-shashi.com/tse/7270/workforce/)・[三菱自](https://the-shashi.com/tse/7211/workforce/)・[マツダ](https://the-shashi.com/tse/7261/workforce/)） | 2017〜2026 年 3 月期の連結従業員数 |
| [MONOist：2024 年度の新車生産](https://monoist.itmedia.co.jp/mn/spv/2505/29/news071.html)・[2025 年度](https://monoist.itmedia.co.jp/mn/spv/2605/21/news020.html) | 世界生産台数（2023 年度は前年度比から逆算した概数） |
| [ニュースイッチ：研究開発費の計画（2026 年 3 月期）](https://newswitch.jp/p/46028)・[2025 年 3 月期](https://newswitch.jp/p/41645) | 研究開発費の計画値と、前期比から逆算した前期の概数 |
| [ニュースイッチ：ホンダソフトウェアスタジオ大阪](https://newswitch.jp/p/46466)・[経済産業省 SDV 資料](https://www.meti.go.jp/policy/mono_info_service/mono/automobile/jido_soko/01sdv_wg/pdf/r6dx01sdv1.pdf) | ソフト人材の目標（ホンダ）、業界全体の不足見通し（SDV 人材 2025 年 約 3.3 万人、2030 年 約 5.1 万人） |
"""

SECTION = """
🎯 **ねらい**：マツダを国内 7 社の中に置いて、**規模ではなく「1 人あたり・1 台あたり」の効率と、研究開発への張り方** を比べる。
他社の社内の人材ポートフォリオは公表されていないので、**モデルでは作らず、公開値だけ** で比べます。

**読み方**：上のバブルチャートは、横軸が 1 人あたり売上高、縦軸が営業利益率、円の大きさが連結従業員数で、2017→2026 年 3 月期を ▶ で動かせます。
右上ほど「少ない人数で稼ぐ」会社です。下の表の「○ / — 」は、その数字を公表しているかどうか（このデモで調べた範囲）です。
"""


def load() -> pd.DataFrame:
    df = pd.read_csv(Path(__file__).resolve().parent / "data" / "peers.csv")
    return df


def wide(df: pd.DataFrame | None = None) -> pd.DataFrame:
    df = load() if df is None else df
    w = df.pivot_table(index=["company", "fy"], columns="metric", values="value", aggfunc="first").reset_index()
    w["op_margin"] = w["op_m"] / w["revenue_m"]
    w["rev_per_emp"] = w["revenue_m"] / w["emp_consol"]            # 百万円 / 人
    w["op_per_emp"] = w["op_m"] / w["emp_consol"]
    w["rev_per_car"] = w["revenue_m"] / w["production"]            # 百万円 / 台
    w["emp_per_1000"] = w["emp_consol"] / w["production"] * 1000
    w["rd_ratio"] = w["rd_oku"] * 100 / w["revenue_m"]
    w["rd_per_emp"] = w["rd_oku"] * 100 / w["emp_consol"]          # 百万円 / 人
    return w


def _lay(fig, title, h):
    fig.update_layout(title=dict(text=title, x=0.01), height=h, template="plotly_white", font=FONT,
                      margin=dict(l=60, r=20, t=90, b=50), legend=dict(orientation="h", y=-0.15))
    return fig


def fig_bubble(w: pd.DataFrame | None = None):
    w = wide() if w is None else w
    d = w[(w["fy"] >= 2017) & w["op_margin"].notna() & w["emp_consol"].notna()].copy()
    d["年度"] = d["fy"].astype(int).astype(str) + " 年 3 月期"
    d["1 人あたり売上高（百万円）"] = d["rev_per_emp"].round(1)
    d["営業利益率"] = d["op_margin"]
    d["連結従業員数"] = d["emp_consol"]
    fig = px.scatter(d, x="1 人あたり売上高（百万円）", y="営業利益率", size="連結従業員数", color="company",
                     color_discrete_map=COLOR, animation_frame="年度", text="company", size_max=70,
                     range_x=[d["1 人あたり売上高（百万円）"].min() * 0.85, d["1 人あたり売上高（百万円）"].max() * 1.1],
                     range_y=[min(-0.04, d["営業利益率"].min() - 0.01), d["営業利益率"].max() + 0.02],
                     hover_data={"連結従業員数": ":,", "company": False})
    fig.update_traces(textposition="middle center", textfont=dict(color="#fff", size=11))
    fig.update_yaxes(tickformat=".0%")
    fig.add_hline(y=0, line=dict(color="#999", width=1))
    return _lay(fig, "7 社の 1 人あたり売上高 × 営業利益率（円＝連結従業員数）<br><sup>公開値（有価証券報告書）。▶ で 2017→2026 年 3 月期を動かす。"
                + SCOPE_NOTE[:60] + "…</sup>", 600)


def fig_trends(w: pd.DataFrame | None = None):
    w = wide() if w is None else w
    fig = make_subplots(rows=2, cols=2, vertical_spacing=0.14, horizontal_spacing=0.08,
                        subplot_titles=["売上高（2017 年 3 月期＝100）", "営業利益率",
                                        "連結従業員数（2017 年 3 月期＝100）", "1 人あたり営業利益（百万円）"])
    for c in COMPANIES:
        d = w[w["company"] == c].sort_values("fy")
        base = d[d["fy"] == 2017]
        lw = 3.5 if c == "マツダ" else 1.6
        kw = dict(name=c, legendgroup=c, line=dict(color=COLOR[c], width=lw))
        fig.add_trace(go.Scatter(x=d["fy"], y=d["revenue_m"] / float(base["revenue_m"].iloc[0]) * 100, showlegend=True, **kw), 1, 1)
        fig.add_trace(go.Scatter(x=d["fy"], y=d["op_margin"], showlegend=False, **kw), 1, 2)
        e = d[d["emp_consol"].notna()]
        fig.add_trace(go.Scatter(x=e["fy"], y=e["emp_consol"] / float(base["emp_consol"].iloc[0]) * 100, showlegend=False, **kw), 2, 1)
        fig.add_trace(go.Scatter(x=e["fy"], y=e["op_per_emp"], showlegend=False, **kw), 2, 2)
    fig.update_yaxes(tickformat=".0%", row=1, col=2)
    for r, c in [(1, 2), (2, 2)]:
        fig.add_hline(y=0, line=dict(color="#999", width=1), row=r, col=c)
    fig.update_xaxes(title="年 3 月期")
    return _lay(fig, "7 社の推移（公開値。マツダは太線）<br><sup>" + SCOPE_NOTE + "</sup>", 680)


def fig_rd(w: pd.DataFrame | None = None):
    w = wide() if w is None else w
    d = w[w["rd_oku"].notna() & w["fy"].isin([2025, 2026])].copy()
    d = d.sort_values(["fy", "company"])
    latest = d.sort_values("fy").groupby("company").tail(1)
    fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.09,
                        subplot_titles=["研究開発費（億円。対数）", "研究開発費 ÷ 売上高", "従業員 1 人あたり研究開発費（百万円）"])
    latest = latest.set_index("company").reindex([c for c in COMPANIES if c in latest["company"].values if True]).reset_index() \
        if "company" in latest.columns else latest
    for k, col in enumerate(["rd_oku", "rd_ratio", "rd_per_emp"]):
        fig.add_trace(go.Bar(x=latest["company"], y=latest[col], marker_color=[COLOR[c] for c in latest["company"]],
                             text=[f"{v:,.0f}" if col == "rd_oku" else (f"{v:.1%}" if col == "rd_ratio" else f"{v:.1f}") for v in latest[col]],
                             textposition="outside", showlegend=False,
                             hovertext=[f"{int(f)} 年 3 月期" for f in latest["fy"]]), 1, k + 1)
    fig.update_yaxes(type="log", row=1, col=1)
    fig.update_yaxes(tickformat=".1%", row=1, col=2)
    return _lay(fig, "研究開発への張り方（直近の年度。マツダは 2026 年 3 月期の実績、他社は 2025 年 3 月期の概数＝計画の前期比から逆算）"
                "<br><sup>研究開発の人数は、どの社も公表していない（このデモで調べた範囲）。売上高の範囲の違いに注意</sup>", 460)


def fig_per_car(w: pd.DataFrame | None = None):
    w = wide() if w is None else w
    d = w[w["production"].notna() & w["fy"].isin([2025, 2026])]
    fig = make_subplots(rows=1, cols=2, subplot_titles=["売上高 ÷ 世界生産台数（百万円/台）", "生産 1,000 台あたりの連結従業員数（人）"])
    for k, fy in enumerate([2025, 2026]):
        x = d[d["fy"] == fy].set_index("company").reindex(COMPANIES)
        kw = dict(name=f"{fy} 年 3 月期", marker_color=["#9db4e8", "#1f3a93"][k], legendgroup=str(fy))
        fig.add_trace(go.Bar(x=x.index, y=x["rev_per_car"], **kw), 1, 1)
        fig.add_trace(go.Bar(x=x.index, y=x["emp_per_1000"], showlegend=False, **kw), 1, 2)
    return _lay(fig, "1 台あたりで見る（公開値）<br><sup>トヨタ・ホンダ・スズキの売上高には金融・二輪などを含むので 1 台あたりは高めに出る。生産台数はトヨタ単体（ダイハツ・日野を除く）</sup>", 440)


def disclosure_table() -> pd.DataFrame:
    return pd.DataFrame(DISCLOSURE, columns=["項目"] + COMPANIES + ["備考"])


def summary_table(w: pd.DataFrame | None = None, fy: int = 2026) -> pd.DataFrame:
    w = wide() if w is None else w
    d = w[w["fy"] == fy].set_index("company").reindex(COMPANIES)
    out = pd.DataFrame({
        "売上高（兆円）": (d["revenue_m"] / 1e6).round(2),
        "営業利益率": (d["op_margin"] * 100).round(1).astype(str) + "%",
        "連結従業員数": d["emp_consol"].map(lambda v: f"{v:,.0f}"),
        "1 人あたり売上高（百万円）": d["rev_per_emp"].round(1),
        "1 人あたり営業利益（百万円）": d["op_per_emp"].round(2),
        "世界生産台数": d["production"].map(lambda v: f"{v:,.0f}" if not np.isnan(v) else "—"),
    })
    out.index.name = f"{fy} 年 3 月期"
    return out.reset_index()
