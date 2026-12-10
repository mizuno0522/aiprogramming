# -*- coding: utf-8 -*-
"""国内 7 社を同じ物差しで：費用の構造（公表値）と、各社の人事施策（公表資料）をマツダのモデルに入れたらどうなるか。

- 費用：data/peers_costs.csv（減価償却費 ＝ EBITDA − 営業利益、平均年間給与、研究開発費、米国関税）。
- 人事施策：各社の公表資料・報道から抽出した事実（HR_FACTS）を、7 つの施策のつまみ（0〜1）に置き換えた
  「筆者の読み」（PROFILES）。他社の社内データはないので、他社をシミュレーションするのではなく、
  **「2020 年からマツダが X 社の人事のやり方をしていたら」** をマツダのモデルで推論する。
年度は「その年の 3 月に終わる決算期」（2026 ＝ 2026 年 3 月期）。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import talent as T
import peers as PE
import rd as RD
import plan2030 as P30

HERE = Path(__file__).parent
COMPANIES = PE.COMPANIES
COLOR = PE.COLOR
FONT = PE.FONT


# ---------------------------------------------------------------- 費用（公表値）
def load_costs() -> pd.DataFrame:
    return pd.read_csv(HERE / "data" / "peers_costs.csv")


def _piv(df, m):
    return df[df.metric == m].pivot(index="fy", columns="company", values="value")


def cost_table(fy: int = 2026) -> pd.DataFrame:
    p, c = PE.load(), load_costs()
    rev, emp, prod = _piv(p, "revenue_m"), _piv(p, "emp_consol"), _piv(p, "production")
    op = _piv(c, "op_edinet_m").combine_first(_piv(p, "op_m"))
    da, sal, rd, tf = _piv(c, "da_m"), _piv(c, "salary_man"), _piv(c, "rd_oku"), _piv(c, "tariff_oku")
    note = c[(c.metric == "rd_oku") & (c.fy == fy)].set_index("company").note
    tnote = c[(c.metric == "tariff_oku")].set_index("company").note
    rows = []
    for co in COMPANIES:
        R = rev.at[fy, co]
        r = rd.at[fy, co] * 100                       # 百万円
        s = sal.at[fy, co] / 100                      # 百万円
        o = op.at[fy, co]
        t = tf.at[2026, co] * 100 if fy == 2026 else np.nan
        o_for_t = o + (1_577_800 if (co == "ホンダ" and fy == 2026) else 0)   # ホンダは EV 関連損失を戻して比べる
        d = da.at[fy, co] if fy in da.index and co in da.columns else np.nan
        rows.append({
            "会社": co,
            "営業利益率": f"{o / R * 100:.1f}%",
            "研究開発費（億円）": f"{rd.at[fy, co]:,.0f}（{note.get(co, '')}）",
            "研究開発費 / 売上高": f"{r / R * 100:.1f}%",
            "減価償却費 / 売上高": "—" if np.isnan(d) else f"{d / R * 100:.1f}%",
            "1 台あたり研究開発費（万円）": f"{r / prod.at[fy, co] * 100:.1f}" if fy in prod.index else "—",
            "平均年間給与（万円・単体）": f"{sal.at[fy, co]:,.0f}",
            "R&D の人数の推定（人）": f"{r * RD.LABOR_SHARE / (s * 1.2):,.0f}（下限 {r * RD.LABOR_SHARE / RD.IND_LABOR_PER_RESEARCHER:,.0f}）",
            "関税 / 関税前の営業利益": "—" if np.isnan(t) else f"{t / (o_for_t + t) * 100:.0f}%（{tnote.get(co, '')}）",
        })
    return pd.DataFrame(rows)


def fig_cost_struct(fy: int = 2026):
    p, c = PE.load(), load_costs()
    rev = _piv(p, "revenue_m")
    da, rd = _piv(c, "da_m"), _piv(c, "rd_oku")
    xs = COMPANIES
    fig = go.Figure()
    fig.add_bar(x=xs, y=[rd.at[fy, k] * 100 / rev.at[fy, k] * 100 for k in xs], name="研究開発費 / 売上高",
                marker_color="#c0392b")
    fig.add_bar(x=xs, y=[da.at[fy, k] / rev.at[fy, k] * 100 if k in da.columns and not np.isnan(da.at[fy, k]) else None
                         for k in xs], name="減価償却費 / 売上高", marker_color="#7f8c8d")
    fig.update_layout(barmode="group", title=f"費用の構造（{fy} 年 3 月期、%）", yaxis_title="%", height=380,
                      font=FONT, margin=dict(l=40, r=20, t=60, b=40), legend=dict(orientation="h", y=-0.15))
    return fig


def fig_salary():
    sal = _piv(load_costs(), "salary_man")
    fig = go.Figure()
    for co in COMPANIES:
        s = sal[co].dropna()
        fig.add_scatter(x=s.index, y=s.values, name=co, mode="lines+markers",
                        line=dict(color=COLOR[co], width=4 if co == "マツダ" else 2))
    fig.update_layout(title="平均年間給与（万円・提出会社、有価証券報告書）", height=380, font=FONT,
                      margin=dict(l=40, r=20, t=60, b=40), legend=dict(orientation="h", y=-0.15))
    return fig


def elasticity() -> pd.DataFrame:
    """2016〜2025 年 3 月期の売上高と営業利益の回帰：売上が 1 兆円増えると営業利益がいくら増えたか。"""
    p, c = PE.load(), load_costs()
    rev = _piv(p, "revenue_m")
    op = _piv(c, "op_edinet_m").combine_first(_piv(p, "op_m"))
    rows = []
    for co in COMPANIES:
        d = pd.DataFrame({"r": rev[co], "o": op[co]}).dropna()
        d = d[(d.index >= 2016) & (d.index <= 2025)]
        b, a = np.polyfit(d.r / 1e6, d.o / 1e6, 1)
        r2 = np.corrcoef(d.r, d.o)[0, 1] ** 2
        rows.append({"会社": co, "年数": len(d), "売上 +1 兆円あたりの営業利益（億円）": round(b * 1e4),
                     "当てはまり R²": round(r2, 2)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 人事施策（公表資料）
HR_FACTS = [
    # 会社, 年, 施策, 出典
    ("トヨタ", "2021〜2025", "春闘で 5 年連続の満額回答、2024 年以降の人への投資は 5,000 億円超。採用の約半分がキャリア採用",
     "[Car Watch 2025-03](https://car.watch.impress.co.jp/docs/news/1670572.html)"),
    ("トヨタ", "2025〜2026", "役割にもとづく評価を全職種へ（2025 年 10 月目途）、業務職から事技職への転換、技能職の DX 参画",
     "[Car Watch 2025-03](https://car.watch.impress.co.jp/docs/news/1670572.html)・[ニュースイッチ](https://newswitch.jp/p/44990)"),
    ("ホンダ", "2021", "早期退職の特別加算（特別損失 429 億円）。提出会社の従業員は 2 年で約 2,700 人減",
     "[the社史（有報から）](https://the-shashi.com/tse/7267/decisions/life-shift-program-2021/)"),
    ("ホンダ", "2023〜2025", "国内採用 年約 2,300 人、キャリア採用は約 3 割 → 6 割超、その約 6 割がソフトなど重点領域。数万人規模のリスキリング、大阪・名古屋・福岡・大宮にソフト拠点",
     "[レスポンス 2025-01](https://response.jp/article/2025/01/20/391009.html)"),
    ("日産", "2019〜2020", "2022 年度までに海外で 1 万 2,500 人削減",
     "[MONOist 2019-07](https://monoist.itmedia.co.jp/mn/spv/1907/26/news048.html)"),
    ("日産", "2025", "Re:Nissan：2027 年度までに世界で 2 万人削減（うち 17% が R&D）、工場 17 → 10、R&D の 1 人あたり人件費 −20%、部品の種類 −70%、開発期間 37 か月",
     "[Car Watch 2025-05](https://car.watch.impress.co.jp/docs/news/2013807.html)"),
    ("スズキ", "2018〜2026", "60 歳以降も 60 歳時点の給与のまま正社員として働ける。インド IIT から直接採用（累計 39 人）、生成 AI 利用 約 1 万 4,500 人、市民開発のアプリ 1,000 本超",
     "[スズキ 人的資本](https://www.suzuki.co.jp/sustainability/social/human_capital.html)"),
    ("SUBARU", "2024〜2026", "エンゲージメント 49 → 51 → 54%（目標 70%）、管理職のコーチング研修 4,830 人、SUBARU Lab（AI）を 2 拠点に拡張",
     "[SUBARU 人的資本](https://www.subaru.co.jp/en/csr/social/resources/humancapital.html)"),
    ("SUBARU", "2023〜2025 年度", "採用 新卒 519 → 540 → 492 人・中途 134 → 190 → 200 人、離職率 約 2.5%、人事主催の研修 1 人あたり 8.1 → 9.9 → 4.3 時間（部門ごとの技能研修は含まない）",
     "[SUBARU 社会データ](https://www.subaru.co.jp/csr/esg_data/social.html)"),
    ("SUBARU", "2021〜2025", "社内の公募型ジョブローテーションで 300 人超が異動、リーダー研修 約 4,000 人（2024 年度）、キャリア採用の在籍 4,747 人（2025 年 3 月末）",
     "[SUBARU 統合レポート 2025](https://www.subaru.co.jp/ir/library/pdf/Ir/Ir2025j.pdf)"),
    ("三菱自", "2020", "国内 500〜600 人の早期退職（45 歳以上の管理職中心）、パジェロの岐阜工場閉鎖、固定費 20% 超削減",
     "[ニュースイッチ 2020-10](https://newswitch.jp/p/24050)"),
    ("マツダ", "2026〜2027 年度の計画", "採用 新卒 385 人（技術 90）・キャリア 245 人（技術 130）、合計 630 人。社内公募で 100 人超が異動（2026 年 3 月期、過去最多）",
     "[マツダ 採用計画 2026-07](https://newsroom.mazda.com/ja/publicity/release/2026/202607/260721a.pdf)・[Human Capital](https://www.mazda.com/en/sustainability/social/human-capital/)"),
    ("マツダ", "2020〜2026", "雇用を守ったまま e-MAZDA（約 300 人）・社内公募の通年化・65 歳定年への延長、AI 道場 → MAX プロジェクト室（AX 人材 400 人目標）",
     "README の出典（統合報告書・広島県事例など）"),
]

# 7 つのつまみ：雇用維持・育成・採用・集中・デジタル(MBD)・学習ループ(DevOps)・協業。筆者の読み（0〜1）
PROFILES = {
    "マツダ（史実）": list(T.HISTORY["E6"]),
    "トヨタ流":   [0.90, 0.60, 0.60, 0.55, 0.80, 0.50, 0.80],
    "ホンダ流":   [0.60, 0.75, 0.80, 0.70, 0.75, 0.50, 0.60],
    "日産流":     [0.35, 0.40, 0.30, 0.85, 0.70, 0.45, 0.70],
    "スズキ流":   [0.85, 0.55, 0.35, 0.85, 0.60, 0.40, 0.85],
    "SUBARU流":  [0.85, 0.60, 0.40, 0.85, 0.65, 0.40, 0.85],
    "三菱自流":   [0.60, 0.40, 0.30, 0.85, 0.55, 0.35, 0.90],
}
WHY = {
    "トヨタ流": "雇用維持 高（解雇なし・満額回答）、採用 中〜高（約半分がキャリア）、集中 低め（フルライン）、協業 高（資本提携網）",
    "ホンダ流": "雇用維持 中（早期退職）、育成 高（数万人のリスキリング）、採用 高（キャリア 6 割超・ソフト重点）",
    "日産流": "雇用維持 低（1.25 万人・2 万人削減、R&D も対象）、育成・採用 低、集中 高（工場・車台・部品の削減）",
    "スズキ流": "雇用維持 高（60 歳以降も同じ給与）、採用 低（ソフトの直接採用は小規模）、集中 高（小型車・インド）、協業 高（トヨタ）",
    "SUBARU流": "雇用維持 高（離職率 2.5%）、育成 中（リーダー研修 約 4,000 人・コーチング 4,830 人。マツダと同じ 0.60）、採用 中〜低（キャリア採用の比率 約 3 割）、集中 高（AWD・北米）、協業 高（トヨタ）",
    "三菱自流": "雇用維持 中（早期退職・工場閉鎖）、育成・採用 低、集中 高（選択と集中・ASEAN）、協業 最高（アライアンス）",
}
FROM_YEAR = 2020   # E6（2020〜26）と E7（2027〜35）を置き換える


def _policy(v, eras=("E6", "E7")) -> T.Policy:
    x = np.array([T.HISTORY[k] for k in T.ERA_KEYS], float)
    for e in eras:
        x[T.ERA_KEYS.index(e)] = v
    return T.Policy(x, "peer")


def _scores(pol):
    ref = T.ref()
    r = T.simulate(pol)
    s = r["score"]
    return r, {k: s[k] / ref[k] for k in ("value", "people", "future")} | {"total": T.eval_policy(pol)}


def hr_table() -> pd.DataFrame:
    i30 = 2030 - T.T0
    e25 = T.simulate(T.Policy())["E"][2025 - T.T0]
    rows = []
    for name, v in PROFILES.items():
        pol = T.Policy() if name.startswith("マツダ") else _policy(v)
        r, s = _scores(pol)
        rows.append({"人事のやり方（2020 年から）": name, "稼ぐ力": round(s["value"], 3), "人と組織": round(s["people"], 3),
                     "未来への備え": round(s["future"], 3), "総合": round(s["total"], 3),
                     "2030 年の営業利益（億円・モデル）": f"{r['profit'][i30] * 10:,.0f}",
                     "2030 年の企画→量産（月）": round(float(r["lead"][i30]), 1),
                     "2030 年のエンゲージメント（換算）": round(float(P30.ENG_2025 * r["E"][i30] / e25), 2),
                     "つまみの読み": WHY.get(name, "史実の 2020 年代の強さ")})
    return pd.DataFrame(rows)


def attribution() -> pd.DataFrame:
    """マツダ（史実）から、つまみを 1 本ずつ各社の値に変えたときの総合の差（×1000）。"""
    base = T.eval_policy(_policy(PROFILES["マツダ（史実）"]))
    rows = []
    for name, v in PROFILES.items():
        if name.startswith("マツダ"):
            continue
        row = {"人事のやり方": name}
        for j, lv in enumerate(T.LEVERS):
            w = list(PROFILES["マツダ（史実）"])
            w[j] = v[j]
            row[T.LEVER_SHORT[lv]] = round((T.eval_policy(_policy(w)) - base) * 1000, 1)
        rows.append(row)
    return pd.DataFrame(rows)


def robustness(n: int = 30, noise: float = 0.10, seed: int = 0) -> pd.DataFrame:
    """つまみの読みを ±0.1 ずらしても順位が変わらないか（筆者の読みの不確かさ）。"""
    rng = np.random.default_rng(seed)
    rows = []
    for name, v in PROFILES.items():
        if name.startswith("マツダ"):
            v = list(T.HISTORY["E6"])
        tot, fut = [], []
        for _ in range(n):
            w = np.clip(np.array(v) + rng.uniform(-noise, noise, len(v)), 0, 1)
            _, s = _scores(_policy(w))
            tot.append(s["total"]); fut.append(s["future"])
        rows.append({"人事のやり方": name, "総合 平均": round(np.mean(tot), 3), "総合 最小〜最大": f"{min(tot):.3f}〜{max(tot):.3f}",
                     "未来への備え 平均": round(np.mean(fut), 3)})
    return pd.DataFrame(rows)


def fig_hr(df: pd.DataFrame | None = None):
    df = hr_table() if df is None else df
    names = df.iloc[:, 0].tolist()
    fig = make_subplots(rows=1, cols=3, subplot_titles=("稼ぐ力", "人と組織", "未来への備え"), shared_yaxes=True)
    for j, col in enumerate(["稼ぐ力", "人と組織", "未来への備え"]):
        vals = df[col].tolist()
        fig.add_bar(y=names, x=[v - 1 for v in vals], base=1, orientation="h", showlegend=False,
                    marker_color=["#9b2335" if n.startswith("マツダ") else ("#c0392b" if v < 1 else "#2e86de") for n, v in zip(names, vals)],
                    text=[f"{v:.3f}" for v in vals], textposition="outside", row=1, col=j + 1)
    fig.update_layout(title="2020 年からマツダが各社の人事のやり方をしていたら（史実＝1.00、マツダのモデル）",
                      height=420, font=FONT, margin=dict(l=110, r=30, t=70, b=30))
    fig.update_yaxes(autorange="reversed")
    return fig


SECTION = """
### 同じ物差しで 7 社を見る（費用の公表値 × 人事施策）
**費用**：決算資料・有報の公表値（減価償却費 ＝ EBITDA − 営業利益、平均年間給与、研究開発費、米国関税）を、マツダと同じ方法でならしました。
R&D の人数は、マツダと同じ式（研究開発費 × 27.3% ÷（平均給与 × 1.2）、下限は業界の研究者 1 人あたり人件費 1,410 万円）で推定。**どの社も R&D の人数は公表していません。**

**人事施策**：各社の公表資料・報道から施策を抜き出し、7 つのつまみに置き換えました（**筆者の読み**）。
他社の社内データはないので、他社を再現するのではなく、**「2020 年からマツダが X 社の人事のやり方をしていたら」** をマツダのモデルで推論します。
"""

GAPS = [
    # 観点, マツダ, 他社, 判定, 根拠の種類
    ("雇用を守ったまま人を動かす", "2020 年代に解雇・早期退職の公表なし。e-MAZDA（約 300 人）・社内公募の通年化",
     "SUBARU も解雇なし（離職率 約 2.5%、公募型ローテーションで 300 人超が異動）。一方、ホンダ 早期退職、日産 2 万人削減、三菱自 500〜600 人", "同じ（SUBARU）／進んでいる（他社）", "公表の事実＋モデル"),
    ("エンゲージメントを測って目標を出す", "ワークエンゲージメント 4.9 → 目標 5.0 を開示",
     "SUBARU も 54% → 目標 70% を開示し、回答率 95%・プレゼンティーイズムまで出している。他 5 社は数値が見つからず", "同じ（SUBARU の方が開示は細かい）", "公表の事実"),
    ("MBD・モデルで検証を前に出す", "2004 年から MBD、講座で約 900 人、開発生産性 3 倍（公表）",
     "日産は Re:Nissan で開発期間 37 か月を目標に掲げた段階", "進んでいる", "公表の事実"),
    ("採用の量とキャリア採用の比率", "計画 630 人（新卒 385・キャリア 245）、キャリア 約 39%。AX 人材 400 人目標",
     "SUBARU 692 人（新卒 492・中途 200、2025 年度）、中途 約 29%。参考：ホンダ 年約 2,300 人・キャリア 6 割超", "同程度（SUBARU）／不足（ホンダ）", "公表の事実"),
    ("育成・リスキリング", "MBD 講座 約 900 人、AI 道場 → MAX プロジェクト室。研修時間は非開示",
     "SUBARU リーダー研修 約 4,000 人・コーチング 4,830 人、人事主催の研修は 1 人 4〜10 時間（部門の研修は含まず）。参考：ホンダ 数万人規模", "比べられない（マツダは時間・人数を開示していない）", "公表の事実"),
    ("給与（採用競争力）", "711 万円、2018 → 2026 年 3 月期で +4.6%",
     "SUBARU 764 万円（+12%）。参考：トヨタ 1,006 万円（+21%）", "不足", "有報"),
    ("研究開発費の比率", "3.3%（7 社の下から 3 番目）", "SUBARU 2.9%（計画）。参考：ホンダ 5.5%", "進んでいる（SUBARU）／不足（上位 3 社）", "決算資料"),
    ("1 台あたりの研究開発費", "13.8 万円", "トヨタ 15.4 万円、SUBARU 15.9 万円、三菱自 13.8 万円（ホンダは二輪を含み 35 万円）",
     "並", "決算資料"),
    ("R&D の人数の規模", "推定 約 5,100 人（下限 3,100 人）", "SUBARU 約 4,200 人（推定）。参考：トヨタ 約 3.4 万人、ホンダ 約 2.9 万人",
     "同程度（SUBARU）／規模の壁（上位 3 社）", "推定"),
    ("増収を利益に変える力", "売上 +1 兆円あたり営業利益 +725 億円（7 社で最低、R² 0.45）",
     "SUBARU +1,294 億円。参考：三菱自 +1,905 億円、スズキ +1,461 億円", "不足", "有報の回帰"),
    ("関税への耐性", "関税 1,549 億円 ＝ 関税前の営業利益の約 75%", "SUBARU 約 84%（見通し）。参考：スズキ 約 6%、トヨタ 約 27%",
     "不足（米国の現地生産が少ない構造）", "決算資料"),
    ("協業（ライトアセット）", "トヨタと資本提携、車載 OS・E/E を共通化", "スズキ・SUBARU も同じくトヨタと。三菱自はアライアンス",
     "並", "公表の事実"),
]


def gap_table() -> pd.DataFrame:
    return pd.DataFrame(GAPS, columns=["観点", "マツダ", "SUBARU（主なベンチマーク）と他社", "マツダの位置", "根拠"])


INSIGHTS = """
**見えてきたこと**（数字は公表値、推論はマツダのモデルと筆者の読み）
1. **マツダが進んでいるのは「人を切らずに動かす」と「測る」**：2020 年代に早期退職を出していないのは 7 社でトヨタ・スズキ・SUBARU と並ぶ側。エンゲージメントを数値と目標で開示しているのは SUBARU とマツダだけ。MBD も先行。
2. **人を切ると、短期の稼ぐ力はほとんど上がらず、備えとエンゲージメントが下がる**：日産流（大規模削減）をマツダがしていたら、稼ぐ力 0.995 に対し未来への備え 0.92、2030 年のエンゲージメント換算は 4.9 → 4.2。三菱自流も 0.89・4.3。1975 年の「解雇しない」選択と同じ構図が 2020 年代にも出る。
3. **ベンチマークの SUBARU と比べると、採用の量はほぼ同じ、給与と稼ぐ力で負けている**：採用はマツダ計画 630 人（キャリア 約 39%）、SUBARU 692 人（中途 約 29%）で同程度、キャリア比率はマツダの方が高い。一方、給与は SUBARU 764 万円（+12%）に対しマツダ 711 万円（+4.6%）、連結 1 人あたり売上高は 1.27 億円と 1.04 億円。**人の量ではなく、1 人が稼ぐ力と処遇で差がついている**。
4. **「SUBARU は育成が弱い」とは言えない**：SUBARU の人事主催の研修は 1 人 4〜10 時間と少なく見えるが、部門ごとの技能研修を含まない数字で、リーダー研修 約 4,000 人・コーチング 4,830 人もある。マツダは研修時間を開示していないので、**比べられないのはむしろマツダの方**。モデルでは SUBARU の育成をマツダと同じ 0.60 と読んだ。差を作っているのは、つまみを 1 本ずつ入れ替えると **DevOps（学習ループ）と採用**（SUBARU 流はどちらも控えめ）。参考：採用・育成をさらに厚くしたホンダ流・トヨタ流は、未来への備えが史実をわずかに上回る（1.00）。
5. **規模の壁は人数に出る**：R&D の人数の推定はトヨタ約 3.4 万人・ホンダ約 2.9 万人に対し、マツダ約 5,100 人。SDV のソフトは台数に比例しない固定費なので、**協業（トヨタの車載 OS 等）と「絞って共通化」が前提**。
6. **絞り込み型（スズキ流・SUBARU 流）は今の利益は増えるが、備えが減る**：稼ぐ力 1.01〜1.02 に対し未来への備え 0.94〜0.95。協業先に SDV を頼る戦い方を、モデルは「短期は得・長期は依存」と読む。
7. **人事で消せない弱さもある**：増収を利益に変える力（売上 +1 兆円あたり +725 億円）は 7 社で最低、関税は関税前利益の約 75%。米国の現地生産の少なさという構造の問題で、人事施策の外にある。
"""

CAVEATS = """
**注意**
- つまみの値は公表資料から読んだ **筆者の解釈** です。±0.1 ずらした 30 通りでも順位が大きく変わらないかを下の表で確かめています。
- モデルはマツダの規模・歴史で較正したもの。他社の結果ではなく、**「マツダがそのやり方をしたら」** の推論です。
- 研究開発費の 2026 年 3 月期は、トヨタ・日産・マツダが実績、ホンダ・スズキ・SUBARU・三菱自は期初の計画値。関税はトヨタ・マツダが実績、ほかは 2025 年 8 月時点の見通し。
- 売上高の範囲（金融・二輪など）と会計基準は社によって違います。平均年間給与は提出会社（単体）の値。
"""

SOURCES = """
| 資料 | 使ったところ |
|---|---|
| [EDINET DB](https://edinetdb.jp/company/E02163)（各社の有価証券報告書） | EBITDA・営業利益（→ 減価償却費）、平均年間給与 |
| [日産 2026 年 3 月期 決算参考資料](https://www2.jpx.co.jp/disc/72010/140120260512526639.pdf) | 日産の減価償却費・研究開発費 |
| [ニュースイッチ（研究開発費の計画）](https://newswitch.jp/p/46028) | 2026 年 3 月期の計画と前期（前期比から逆算） |
| [レスポンス 2026-12-10](https://response.jp/article/2026/12/10/420021.html) | トヨタの 2026 年 3 月期 研究開発費、7 社の研究開発比率 |
| [くるまのニュース 2025-08-15](https://kuruma-news.jp/post/937328) | 各社の米国関税の影響（2026 年 3 月期 見通し） |
| [レスポンス 2026-05-28](https://response.jp/article/2026/05/28/411904.html) | トヨタの関税影響の実績 |
| [BSR（2026 年度中間決算）](https://bsrweb.jp/article/316176) | ホンダの EV 関連損失 1 兆 5,778 億円など |
""" + "\n".join(f"| {s} | {c}：{t} |" for c, y, t, s in HR_FACTS)


# ---------------------------------------------------------------- 最後に：一番近いライバル SUBARU と並べる
def subaru_table() -> pd.DataFrame:
    p, c = PE.load(), load_costs()
    rev, emp, prod = _piv(p, "revenue_m"), _piv(p, "emp_consol"), _piv(p, "production")
    op = _piv(c, "op_edinet_m").combine_first(_piv(p, "op_m"))
    da, sal, rd, tf = _piv(c, "da_m"), _piv(c, "salary_man"), _piv(c, "rd_oku"), _piv(c, "tariff_oku")
    el = elasticity().set_index("会社")
    hr = hr_table().set_index("人事のやり方（2020 年から）")

    def mean_margin(co, a, b):
        return np.mean([op.at[y, co] / rev.at[y, co] for y in range(a, b + 1)]) * 100

    rows = []
    for k, f in [
        ("売上高（2026 年 3 月期）", lambda co: f"{rev.at[2026, co] / 1e6:.2f} 兆円"),
        ("世界生産台数（同）", lambda co: f"{prod.at[2026, co] / 1e4:.0f} 万台"),
        ("連結従業員数（同）", lambda co: f"{emp.at[2026, co]:,.0f} 人"),
        ("従業員 1 人あたり売上高", lambda co: f"{rev.at[2026, co] / emp.at[2026, co] / 100:.2f} 億円"),
        ("営業利益率 2016〜2018 年 3 月期の平均", lambda co: f"{mean_margin(co, 2016, 2018):.1f}%"),
        ("営業利益率 2024〜2025 年 3 月期の平均", lambda co: f"{mean_margin(co, 2024, 2025):.1f}%"),
        ("営業利益率 2026 年 3 月期（関税の年）", lambda co: f"{op.at[2026, co] / rev.at[2026, co] * 100:.1f}%"),
        ("米国関税（2026 年 3 月期）", lambda co: f"{tf.at[2026, co]:,.0f} 億円（{'実績' if co == 'マツダ' else '見通し'}）"),
        ("売上 +1 兆円あたりの営業利益", lambda co: f"+{el.at[co, '売上 +1 兆円あたりの営業利益（億円）']:,} 億円"),
        ("研究開発費 / 売上高（2026 年 3 月期）", lambda co: f"{rd.at[2026, co] * 100 / rev.at[2026, co] * 100:.1f}%"),
        ("減価償却費 / 売上高（同）", lambda co: f"{da.at[2026, co] / rev.at[2026, co] * 100:.1f}%"),
        ("平均年間給与（2026 年 3 月期、2018 年からの伸び）",
         lambda co: f"{sal.at[2026, co]:,.0f} 万円（+{(sal.at[2026, co] / sal.at[2018, co] - 1) * 100:.1f}%）"),
        ("採用（新卒・キャリア）", lambda co: "630 人（385・245）2026〜27 年度の計画、キャリア 約 39%" if co == "マツダ" else "692 人（492・200）2025 年度の実績、中途 約 29%"),
        ("社内公募での異動", lambda co: "100 人超（2026 年 3 月期、過去最多）" if co == "マツダ" else "300 人超（2021 年度からの累計）"),
        ("研修の開示", lambda co: "時間・人数は非開示（MBD 講座 約 900 人などの個別の数字のみ）" if co == "マツダ" else "人事主催 1 人 4〜10 時間（部門の研修は除く）、リーダー研修 約 4,000 人"),
        ("エンゲージメントの開示", lambda co: "ワークエンゲージメント 4.9 → 目標 5.0" if co == "マツダ" else "54% → 目標 70%（2029 年 3 月期）"),
        ("トヨタの出資", lambda co: "約 5%（2017 年の資本提携）" if co == "マツダ" else "約 20%"),
    ]:
        rows.append({"観点": k, "マツダ": f("マツダ"), "SUBARU": f("SUBARU")})
    s = hr.loc["SUBARU流"]
    rows.append({"観点": "2020 年からマツダが SUBARU 流の人事だったら（モデル）", "マツダ": "史実＝1.00",
                 "SUBARU": f"稼ぐ力 {s['稼ぐ力']:.2f}・人と組織 {s['人と組織']:.2f}・未来への備え {s['未来への備え']:.2f}"})
    return pd.DataFrame(rows)


def fig_subaru():
    p, c = PE.load(), load_costs()
    rev = _piv(p, "revenue_m")
    op = _piv(c, "op_edinet_m").combine_first(_piv(p, "op_m"))
    sal = _piv(c, "salary_man")
    fig = make_subplots(rows=1, cols=2, subplot_titles=("営業利益率（%）", "平均年間給与（万円）"))
    for co in ("マツダ", "SUBARU"):
        ys = list(range(2016, 2027))
        fig.add_scatter(x=ys, y=[op.at[y, co] / rev.at[y, co] * 100 for y in ys], name=co, legendgroup=co,
                        line=dict(color=COLOR[co], width=3), row=1, col=1)
        fig.add_scatter(x=ys, y=[sal.at[y, co] for y in ys], name=co, legendgroup=co, showlegend=False,
                        line=dict(color=COLOR[co], width=3), row=1, col=2)
    fig.update_layout(title="マツダと SUBARU（2016〜2026 年 3 月期、有価証券報告書）", height=380, font=FONT,
                      margin=dict(l=40, r=20, t=70, b=40), legend=dict(orientation="h", y=-0.15))
    return fig


SUBARU_TEXT = """
### 最後に：ベンチマークは SUBARU
売上高（約 4.8〜4.9 兆円）・台数・研究開発費の規模がほぼ同じで、米国への依存が大きく、トヨタと組み、エンゲージメントを数値で開示している。
**マツダと条件が一番近いのは SUBARU** です。トヨタやホンダは規模が違いすぎて、そのままは真似できません。

**SUBARU から学べること**
- **同じ売上高を、約 1 万人少ない人で稼いでいる**：連結従業員 1 人あたり売上高は SUBARU 約 1.27 億円、マツダ 約 1.04 億円。
- **平時の稼ぐ力が強い**：営業利益率は 2016〜2018 年 3 月期で SUBARU 13.9%・マツダ 4.9%、2024〜2025 年 3 月期で 9.3%・4.4%。売上 +1 兆円あたりの増益も +1,294 億円と +725 億円。車種と市場を絞った（北米・AWD）ことが効いている。
- **給与を上げている**：2018 → 2026 年 3 月期で +12%（マツダ +4.6%）。採用競争で効く。
- **人事の数字を細かく出している**：採用・離職率・研修時間・エンゲージメントの回答率まで毎年開示。「測る」はマツダより進んでいる。

**「SUBARU は育成が弱い」のか**：公表の数字だけでは言えません。人事主催の研修は 1 人 4〜10 時間ですが部門ごとの技能研修を含まず、リーダー研修 約 4,000 人・コーチング 4,830 人もあります。マツダは研修時間を出していないので、比べられません。モデルでは SUBARU の育成はマツダと同じ 0.60 と読み、差は **DevOps（学習ループ）と採用** に置いています。

**マツダが SUBARU より進んでいる、または同じ所**
- **関税への耐性はマツダの方がまだまし**：2026 年 3 月期の営業利益率は SUBARU 0.8%・マツダ 1.0%。**どちらも米国依存の構造が弱点** で、SUBARU の高い利益率も関税で一度に消えた。
- **研究開発費の比率**：マツダ 3.3%、SUBARU 2.9%。1 台あたりでは SUBARU の方が多い（15.9 万円と 13.8 万円）。
- **キャリア採用の比率**：マツダ 約 39%（計画）、SUBARU 約 29%。採用の総数はほぼ同じ。
- **MBD・e-MAZDA**：開発のやり方を変える仕組み（MBD 講座、全社横断の電動化チーム）は、マツダの方が公表の事実が多い。

**モデルが言うこと**：2020 年から SUBARU 流（絞り込み・協業を厚く、採用・DevOps は控えめ）だったら、稼ぐ力は上がる（1.01）が未来への備えは下がる（0.95）。
**SUBARU の「絞って稼ぐ」を取り入れつつ、SDV に向けた採用・育成・DevOps は SUBARU より厚くする**。これが、⑩・⑪ の打ち手をベンチマークで言い直した形です。

**注意**：SUBARU は国際会計基準（IFRS）で、開発費の一部を資産に計上して償却するため、減価償却費の比率（5.7%）は日本基準のマツダ（2.5%）とそのまま比べられません。トヨタの出資比率は各社の公表（概数）。
"""
