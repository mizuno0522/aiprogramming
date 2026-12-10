# -*- coding: utf-8 -*-
"""R&D（研究開発）の人材ポートフォリオ：技術領域ごとの人数を 1970〜2035 年で推定する。

  研究開発の人数（推定）＝ 研究開発費 × 人件費の割合（27.3%、総務省 科学技術研究調査の輸送用機械）÷ 1 人あたりの人件費（平均年間給与 × 1.2）
  研究開発費 ＝ 実績（2013・2018〜2022 年度）、それ以外は 売上高（実績または較正後のモデル）× 研究開発費率（実績から補間・仮定）
  技術領域の構成比 ＝ 出来事から読んだ仮定の折れ線（ANCHORS_SHARE）

マツダは研究開発の人数も、技術領域ごとの内訳も公表していません。だから **人数と構成比は推定・仮定** です。
実績として使えるのは研究開発費（一部の年）と売上高、そして全社の人材施策の公開値（MBD 講座 900 人など）だけです。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import talent as T

DOMAINS = [
    # key, 日本語, 英字（GIF 用）, 色, 主にどの人材プールの動きに連れて動くか
    ("PT", "エンジン・パワートレイン（ロータリー・SKYACTIV）", "Engine / ICE powertrain", "#4c78a8", "ME"),
    ("CH", "シャシー・車両運動（人馬一体・GVC）", "Chassis / dynamics", "#72b7b2", "ME"),
    ("BODY", "ボデー・衝突安全", "Body / crash safety", "#54a24b", "ME"),
    ("DES", "デザイン・内装（魂動）", "Design / interior", "#eeca3b", "ME"),
    ("TEST", "実車の実験・評価", "Physical testing", "#9d755d", "ME"),
    ("EE", "電気・電子（E/E アーキテクチャ）", "Electrical / electronic", "#f58518", "SW"),
    ("MBD", "MBD・CAE・シミュレーション", "MBD / CAE / simulation", "#b279a2", "DIG"),
    ("BATT", "電池・電動駆動（xEV）", "Battery / e-drive", "#2ec4b6", "SW"),
    ("SW", "ソフト・SDV・コネクテッド", "Software / SDV / connected", "#e45756", "SW"),
    ("AI", "データ・AI・ADAS（Co-Pilot）", "Data / AI / ADAS", "#ff9da6", "SW"),
]
KEYS = [d[0] for d in DOMAINS]
JA = {d[0]: d[1] for d in DOMAINS}
EN = {d[0]: d[2] for d in DOMAINS}
COLOR = {d[0]: d[3] for d in DOMAINS}
POOL = {d[0]: d[4] for d in DOMAINS}

# 構成比（%）の仮定。出来事から読んだ折れ線（合計は後で 100 にそろえる）。根拠は SHARE_REASON。
ANCHORS_SHARE = {
    #       PT  CH BODY DES TEST EE  MBD BATT SW  AI
    1970: [32, 16, 18, 10, 16, 6, 1, 0, 1, 0],
    1980: [30, 16, 18, 10, 14, 8, 2, 0, 2, 0],
    1990: [28, 15, 17, 11, 12, 10, 4, 0, 3, 0],
    2000: [26, 14, 16, 10, 9, 12, 7, 0, 5, 1],
    2006: [25, 13, 15, 10, 8, 12, 9, 1, 6, 1],
    2012: [26, 12, 13, 9, 6, 12, 12, 1, 7, 2],
    2017: [23, 11, 12, 9, 5, 13, 13, 2, 9, 3],
    2022: [19, 10, 11, 8, 4, 14, 13, 5, 11, 5],
    2025: [17, 9, 10, 8, 3, 14, 13, 6, 13, 7],
    2030: [13, 8, 9, 7, 3, 14, 13, 7, 17, 9],
    2035: [11, 7, 8, 7, 3, 13, 13, 8, 20, 10],
}
SHARE_REASON = [
    ("1970s", "ロータリーに賭けた時代。パワートレインと実車の実験が厚い"),
    ("1990s", "5 チャネルで車種が増え、ボデー・デザインも厚い。デジタル化は 1990 年から"),
    ("2000s", "2004 年 MBD 着手、2006 年モノ造り革新。実車の実験が MBD に置き換わり始める"),
    ("2012", "SKYACTIV（エンジン 700 機能をモデル化）。パワートレインが再び厚くなる"),
    ("2017〜", "2015 年 統合制御システム開発本部、2017 年 EV C.A. Spirit。電気・電子と MBD が厚くなる"),
    ("2022〜", "Co-Pilot（DEA）・e-MAZDA（約 300 人）・MRT（東京のソフト拠点、2025）。ソフト・電池・AI が増える"),
    ("2030〜", "未来：SDV と自動運転でソフト・AI が最大の領域に（仮定）。エンジン制御ソフトは 2/3 に減らす計画"),
]

# 研究開発費率（研究開発費 / 売上高）の仮定（実績がある年は実績で上書き）
RD_RATIO = T.RD_RATIO_ASSUMED      # 研究開発費率の仮定（実績の無い年だけ。talent.py に移した）
# 研究開発費のうち人件費の割合：総務省「科学技術研究調査」2025 年（2024 年度）の輸送用機械器具製造業 13,919 億円 / 51,011 億円 ＝ 27.3%
LABOR_SHARE = 0.273
# 1 人あたりの人件費：有価証券報告書の単体の平均年間給与（2016〜2025 年度は実績、ほかは仮定。T.SALARY_SERIES）× 1.2（法定福利・退職給付。仮定）
# 幅を見るための別の置き方：同じ調査の研究者 1 人あたり人件費（13,919 億円 / 98,700 人 ≈ 1,410 万円、2024 年度）を給与の伸びで年ごとに動かす
IND_LABOR_PER_RESEARCHER = 14.10    # 百万円（2024 年度）
OLD = dict(LABOR_SHARE=0.45, LOADED=1.5)   # 前の版の仮定（比べる用）
# 1975〜77 年のオールマツダ出向で、設計・開発など間接部門から販売会社へ出た人のうち、R&D から出た割合（仮定）
SECOND = {1975: 0.12, 1976: 0.08, 1977: 0.04}

# 公開値の目印（人数。R&D 以外を含むものは scope に書く）
MARKERS = [
    (1975, None, "オールマツダ出向：設計・開発など間接部門を中心に販売会社へ延べ約 7,900 人（全社）"),
    (2016, 900, "広島大と MBD 基礎講座：3 年で社員約 900 人が受講（〜2018）"),
    (2023, 300, "e-MAZDA：23 本部から約 300 人（電動化。全社横断）"),
    (2025, 50, "マツダ R&D センター東京（MRT）：R&D 約 50 人。ソフトは約 8 割をキャリア採用で"),
    (2030, 400, "AX 人材 400 人が目標（2031 年 3 月期。全社）"),
]


def shares() -> np.ndarray:
    S = T._interp(ANCHORS_SHARE)
    return S / S.sum(1, keepdims=True)


def rd_spend(rec: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """研究開発費（十億円）と、それが実績かどうか。実績の無い年は売上高 × 研究開発費率（実績の比率を補間、無い所は仮定。T.RD_RATIO_SERIES）。"""
    rec = rec or T.simulate()
    a = T.ACTUAL["rd_bn"]
    known = ~np.isnan(a)
    spend = np.where(known, a, rec["revenue"] * T.RD_RATIO_SERIES)
    return spend, known


def headcount(rec: dict | None = None, basis: str = "mazda") -> np.ndarray:
    """R&D の人数（千人）＝ 研究開発費 × 人件費の割合 ÷ 1 人あたりの人件費。
    basis: "mazda"（マツダの平均給与 × 1.2、中央の推定）/ "industry"（業界の研究者 1 人あたり人件費）/ "old"（前の版の仮定）"""
    rec = rec or T.simulate()
    spend, _ = rd_spend(rec)
    sal = T.SALARY_SERIES
    if basis == "industry":
        H = spend * LABOR_SHARE / (IND_LABOR_PER_RESEARCHER * sal / sal[2024 - T.T0])
    elif basis == "old":
        H = spend * OLD["LABOR_SHARE"] / (sal * OLD["LOADED"])
    else:
        H = spend * LABOR_SHARE / (sal * T.LOADED)
    for y, f in SECOND.items():
        H[y - T.T0] *= 1 - f
    if basis != "old":
        H = H * _future_hold()
    return H


LAST_RD_YEAR = 2025
_HOLD = {}


def _future_hold() -> np.ndarray:
    """2026 年度以降：史実の方針のまま進めたとき、R&D の人数が単体の従業員数と同じ割合でしか増えないように、
    研究開発費のうち社内の人件費に回る割合を下げる（増えた分は協業・委託・ソフトの調達に回る、と置く。仮定）。"""
    key = id(T.CAL["resid"])
    if key not in _HOLD:
        hist = T.simulate()
        spend = np.where(~np.isnan(T.ACTUAL["rd_bn"]), T.ACTUAL["rd_bn"], hist["revenue"] * T.RD_RATIO_SERIES)
        raw = spend / T.SALARY_SERIES
        tot = sum(hist["pools"][p] for p in T.POOLS)
        i0 = LAST_RD_YEAR - T.T0
        f = np.ones(len(T.YEARS))
        f[i0 + 1:] = (raw[i0] * tot[i0 + 1:] / tot[i0]) / raw[i0 + 1:]
        _HOLD.clear()
        _HOLD[key] = np.minimum(f, 1.0)
    return _HOLD[key]


def portfolio(rec: dict | None = None, hist: dict | None = None) -> pd.DataFrame:
    """技術領域 × 年の人数（人）。方針が史実と違えば、人材プールの比（史実比）で人数と構成比を動かす。"""
    hist = hist or T.simulate()
    rec = rec or hist
    H = headcount(hist)
    S = shares()
    rd_pools = ["ME", "DIG", "SW"]
    tot_h = sum(hist["pools"][p] for p in rd_pools)
    tot_r = sum(rec["pools"][p] for p in rd_pools)
    H = H * tot_r / np.maximum(tot_h, 1e-9)
    w = np.stack([rec["pools"][POOL[k]] / np.maximum(hist["pools"][POOL[k]], 1e-9) for k in KEYS], axis=1)
    S = S * w
    S = S / S.sum(1, keepdims=True)
    df = pd.DataFrame(S * H[:, None] * 1000, columns=KEYS)
    df.insert(0, "year", T.YEARS)
    return df


def table(df: pd.DataFrame, years=(1970, 1975, 1990, 2005, 2015, 2025, 2035)) -> pd.DataFrame:
    sub = df[df["year"].isin(years)].set_index("year")[KEYS]
    out = sub.round(-1).astype(int).T
    out.index = [JA[k] for k in KEYS]
    out.loc["合計（推定）"] = sub.sum(1).round(-1).astype(int).values
    out.columns = [f"{y} 年" for y in out.columns]
    return out.reset_index().rename(columns={"index": "技術領域"})


# ---------------------------------------------------------------- グラフ
def _layout(fig, title, h):
    fig.update_layout(title=dict(text=title, x=0.01), height=h, template="plotly_white", margin=dict(l=60, r=60, t=95, b=50),
                      legend=dict(orientation="h", y=-0.14), font=dict(family="Noto Sans JP, Hiragino Sans, Meiryo, sans-serif"))
    return fig


def fig_area(df: pd.DataFrame, rec: dict | None = None, title="R&D の人材ポートフォリオ（技術領域ごとの人数・推定）"):
    rec = rec or T.simulate()
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    for k in KEYS:
        fig.add_trace(go.Scatter(x=df["year"], y=df[k], name=JA[k], stackgroup="one", mode="lines",
                                 line=dict(width=0.5, color=COLOR[k]),
                                 hovertemplate="%{x}年 %{y:,.0f} 人<extra>" + JA[k] + "</extra>"), secondary_y=False)
    spend, known = rd_spend(rec)
    fig.add_trace(go.Scatter(x=T.YEARS, y=spend, name="研究開発費（推定。右軸）", line=dict(color="#222", dash="dot", width=1.5)),
                  secondary_y=True)
    fig.add_trace(go.Scatter(x=T.YEARS[known], y=spend[known], name="研究開発費の実績（有報・統合報告書）", mode="markers",
                             marker=dict(color="#d00000", size=9, symbol="diamond")), secondary_y=True)
    tot = df[KEYS].sum(1).to_numpy()
    for y, n, txt in MARKERS:
        i = y - T.T0
        fig.add_annotation(x=y, y=tot[i], text=f"{y}: {n:,} 人" if n else f"{y}: 出向", hovertext=txt, showarrow=True,
                           arrowhead=2, ax=0, ay=-40, font=dict(size=10, color="#d00000"), bgcolor="#fff")
    fig.add_vrect(x0=2025.5, x1=2035.5, fillcolor="#eef0f5", opacity=0.6, line_width=0, layer="below")
    fig.add_annotation(x=2030.5, y=1.0, yref="paper", text="未来（仮定）", showarrow=False, font=dict(color="#7a8194"))
    fig.update_yaxes(title="人数（推定）", secondary_y=False)
    fig.update_yaxes(title="研究開発費（十億円）", secondary_y=True, showgrid=False)
    return _layout(fig, f"{title}<br><sup>人数＝研究開発費×人件費 27.3%÷1 人あたり人件費（推定、幅は ⑧-2）。構成比は出来事から読んだ仮定。赤い ◆ と注記（マウスを当てる）だけが公開値</sup>", 560)


def fig_share(df: pd.DataFrame, title="R&D の構成比（%）：どの技術領域に人を置いてきたか"):
    S = df[KEYS].div(df[KEYS].sum(1), axis=0)
    fig = go.Figure()
    for k in KEYS:
        fig.add_trace(go.Scatter(x=df["year"], y=S[k], name=JA[k], stackgroup="one", groupnorm="percent", mode="lines",
                                 line=dict(width=0.5, color=COLOR[k]), hovertemplate="%{x}年 %{y:.1f}%<extra>" + JA[k] + "</extra>"))
    for yr, _ in T.EVENTS:
        fig.add_vline(x=yr, line=dict(color="#ffffff", width=0.8, dash="dot"))
    fig.update_yaxes(title="構成比（%）", ticksuffix="%")
    return _layout(fig, f"{title}<br><sup>構成比はすべて仮定（出来事から読んだ折れ線）。白い点線は年表の出来事</sup>", 480)


def fig_compare(dfs: dict, years=(2025, 2035), title="方針で R&D の構成はどう変わるか"):
    fig = make_subplots(rows=1, cols=len(years), subplot_titles=[f"{y} 年" for y in years], shared_yaxes=True)
    pal = ["#1f3a93", "#e4572e", "#2ec4b6", "#9b5de5"]
    for c, y in enumerate(years):
        for k, (name, df) in enumerate(dfs.items()):
            row = df[df["year"] == y][KEYS].iloc[0]
            fig.add_trace(go.Bar(y=[JA[x] for x in KEYS], x=row.values, orientation="h", name=name,
                                 marker_color=pal[k % 4], showlegend=(c == 0)), row=1, col=c + 1)
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="人数（推定）")
    return _layout(fig, f"{title}<br><sup>方針の違いは、人材プール（機械・MBD・ソフト）の史実との比で人数と構成比を動かした推定</sup>", 520)


# ---------------------------------------------------------------- ツリーマップのアニメーション
def _squarify(vals, x, y, w, h):
    """面積が vals に比例する長方形を返す（squarified treemap）。"""
    vals = list(vals)
    rects = []
    if not vals:
        return rects
    total = sum(vals)
    vals = [v * w * h / total for v in vals]

    def worst(row, side):
        s = sum(row)
        return max(max(side * side * r / (s * s), (s * s) / (side * side * r)) for r in row)

    def layout(row, x, y, w, h):
        s = sum(row)
        out = []
        if w >= h:
            cw = s / h
            yy = y
            for r in row:
                out.append((x, yy, cw, r / cw))
                yy += r / cw
            return out, (x + cw, y, w - cw, h)
        ch = s / w
        xx = x
        for r in row:
            out.append((xx, y, r / ch, ch))
            xx += r / ch
        return out, (x, y + ch, w, h - ch)

    row = []
    i = 0
    while i < len(vals):
        side = min(w, h)
        v = vals[i]
        if not row or worst(row + [v], side) <= worst(row, side):
            row.append(v)
            i += 1
        else:
            out, (x, y, w, h) = layout(row, x, y, w, h)
            rects += out
            row = []
    if row:
        out, _ = layout(row, x, y, w, h)
        rects += out
    return rects


def treemap_gif(df: pd.DataFrame, rec: dict | None = None, label: str = "History (author's reading)", sub: int = 2,
                fps: int = 8, dpi: int = 72) -> str:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    import anim
    rec = rec or T.simulate()
    spend, known = rd_spend(rec)
    tot = df[KEYS].sum(1).to_numpy()
    fig = plt.figure(figsize=(12.5, 6.0), dpi=dpi, facecolor=anim.BG)
    ax = fig.add_axes([0.01, 0.03, 0.66, 0.82])
    ax2 = fig.add_axes([0.71, 0.53, 0.27, 0.30])
    ax3 = fig.add_axes([0.71, 0.10, 0.27, 0.30])
    head = fig.text(0.01, 0.94, "", color=anim.INK, fontsize=13, weight="bold")
    evt = fig.text(0.01, 0.895, "", color="#ffd166", fontsize=10)
    order = KEYS
    n = len(T.YEARS)
    maxtot = tot.max()

    def draw(f):
        i, s = divmod(f, sub)
        i = min(i, n - 1)
        t = s / sub
        j = min(i + 1, n - 1)
        row = df.iloc[i][KEYS].to_numpy() * (1 - t) + df.iloc[j][KEYS].to_numpy() * t
        tt = row.sum()
        ax.clear()
        ax.set_facecolor(anim.BG)
        ax.axis("off")
        scale = np.sqrt(tt / maxtot)          # 全体の人数に合わせて、枠の大きさも変える
        W, Hh = 100 * scale, 62 * scale
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 62)
        ax.add_patch(Rectangle((0, 0), 100, 62, fill=False, ec="#2a2f3d", lw=1, ls="--"))
        idx = sorted(range(len(order)), key=lambda q: -row[q])
        rects = _squarify([max(row[q], 1e-6) for q in idx], (100 - W) / 2, (62 - Hh) / 2, W, Hh)
        for q, (x, y, w, h) in zip(idx, rects):
            k = order[q]
            ax.add_patch(Rectangle((x, y), w, h, fc=COLOR[k], ec=anim.BG, lw=2))
            if w * h > 40:
                ax.text(x + w / 2, y + h / 2, f"{EN[k]}\n{row[q]:,.0f}  ({row[q] / tt:.0%})", ha="center", va="center",
                        color="#111", fontsize=6.3 if w < 15 else (7.6 if w * h < 160 else 9), weight="bold")
        yr = T.YEARS[i]
        head.set_text(f"{yr}   R&D talent portfolio  —  {label}   total ~{tt:,.0f} people (estimate)")
        hit = [txt for y, txt in anim.EVENT_EN.items() if y == yr]
        if hit:
            evt.set_text(f"{yr}: {hit[0]}")
        for a in (ax2, ax3):
            a.clear()
            anim._style(a)
        x = T.YEARS[: i + 1]
        ax2.stackplot(x, *[df[k].to_numpy()[: i + 1] for k in KEYS], colors=[COLOR[k] for k in KEYS], lw=0)
        ax2.set_xlim(T.YEARS[0], T.YEARS[-1])
        ax2.set_ylim(0, maxtot * 1.08)
        ax2.set_title("R&D people by domain (estimate)", color=anim.INK, fontsize=9, loc="left")
        ax3.plot(x, spend[: i + 1], color="#d9dce4", lw=1.6)
        kx = T.YEARS[known & (T.YEARS <= yr)]
        ax3.scatter(kx, spend[kx - T.T0], color="#ff4d3d", s=18, zorder=5, label="actual (annual reports)")
        ax3.set_xlim(T.YEARS[0], T.YEARS[-1])
        ax3.set_ylim(0, spend.max() * 1.1)
        ax3.set_title("R&D spend (JPY bn)", color=anim.INK, fontsize=9, loc="left")
        if len(kx):
            ax3.legend(loc="upper left", fontsize=7, facecolor=anim.PANEL, labelcolor=anim.INK, edgecolor="#2a2f3d")
        for a in (ax2, ax3):
            a.axvspan(2025.5, 2035.5, color="#ffffff", alpha=0.06, lw=0)
        return []

    return anim._gif_html(fig, draw, n * sub, fps)


SECTION = """
🎯 **ねらい**：研究開発（R&D）の人を、技術領域ごとに 1970〜2035 年で並べ、**どの時代にどこへ人を置いてきたか** と、方針でそれがどう変わるかを見る。

**何が実績で、何が推定か**：マツダは研究開発の人数も技術領域ごとの内訳も公表していません。

| 区分 | 中身 |
|---|---|
| 実績 | 研究開発費（2013・2018〜2022 年度。有価証券報告書・統合報告書）、売上高、平均年間給与（2016・2025 年度） |
| 推定 | 研究開発の人数 ＝ 研究開発費 × 人件費の割合 27.3%（総務省 科学技術研究調査 2025、輸送用機械の平均）÷（平均年間給与 × 1.2）。研究開発費は 2002〜2025 年度が公表値（一部は決算説明の前年差から逆算）、無い年は 売上高 × 研究開発費率（実績から補間。2001 年度以前の 3〜4% は仮定） |
| 仮定 | 技術領域ごとの構成比（下の表の出来事から読んだ折れ線）。1975〜77 年は出向で R&D の人が 12→4% 減ったと仮定 |
| 公開値の目印 | MBD 講座の受講 約 900 人（2016〜18）、e-MAZDA 約 300 人（2023）、MRT の R&D 約 50 人（2025）、AX 人材 400 人の目標（2030）。グラフの赤い注記にマウスを当てると出ます（全社の数を含む） |

**読み方**：左のツリーマップは面積が人数に比例し、外枠の点線に対する大きさで R&D 全体の規模も表します。2026 年以降は、売上高の仮定に連れて研究開発費と人数が増えます。
方針を「もしも」や AI に変えると、人材プール（機械・MBD・ソフト）の史実との比で、人数と構成比が動きます。
"""
