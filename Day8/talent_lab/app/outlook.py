# -*- coding: utf-8 -*-
"""未来の売上高・営業利益の根拠と幅：会社見通しに合わせた基本線と、下振れ・上振れ要因。

基本線（史実の方針のまま）：
- 2026 年度（2027 年 3 月期）は会社見通し（132.4 万台・5.5 兆円・1,500 億円）に合わせる。
- 2027 年度以降：需要・台数は横ばい、1 台あたり売上高は実質横ばい、研究開発費は売上高の 3.3%、
  減価償却費は売上高の 2.5%、米国関税 1,549 億円が続く、補正は見通しの年のまま。
下振れ・上振れの要因は 1 つずつ足して、2030 年度の営業利益がいくら動くかを見る（大きさは仮定。根拠は表に）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

import talent as T
import plan2030 as P30

START = 2027
FONT = dict(family="Noto Sans JP, Hiragino Sans, Meiryo, sans-serif")

# 名前, 向き, 中身, 置いた大きさ, 根拠
FACTORS = [
    ("価格競争・値引き", "下", "1 台あたり売上高が年 −1%（基本は実質横ばい）",
     "中国勢の EV・米国のインセンティブ。2027 年 3 月期 1Q は数量・構成で +434 億円だが、値上げは続かないと置く", "price"),
    ("販売の減少", "下", "需要が年 −1%",
     "中国・中東・その他の地域の減少（2027 年 3 月期 1Q は「その他」だけ減）。会社は「数ではなく選ばれる理由」", "demand"),
    ("電動化投資の償却", "下", "減価償却費 / 売上高 2.5% → 2030 年度 3.0%",
     "電動化投資 1.2 兆円（2030 年まで）、自社 EV を 2029 年ごろに投入", "da"),
    ("賃上げ", "下", "平均年間給与が年 +3%（基本は 2035 年に 800 万円へ年 +1.3%）",
     "国内の賃上げ。トヨタは 2018 → 2026 年 3 月期で +21%、マツダは +4.6%（⑧-2）", "wage"),
    ("円高", "下", "2028 年度から 10 円の円高（約 −6.5%）",
     "2027 年 3 月期の前提 155 円/ドル。2026 年 7 月に日米の協調介入で約 5 円動いた", "fx"),
    ("原材料・物流", "下", "売上高の −1% が続く",
     "2027 年 3 月期 1Q で −240 億円（中東情勢）", "material"),
    ("欧州 CO2 のプール代", "下", "⑩ の換算（2030 年で約 290 億円/年）",
     "2030 年の欧州目標 49.5 g/km に届かない分をプールで払う（⑨・⑩）", "pool"),
    ("関税の半減", "上", "1,549 億円 → 775 億円",
     "日米合意の 15% がさらに下がる場合（未定）", "tariff_half"),
    ("構造改革の上積み", "上", "固定費 −500 億円/年",
     "Phase 2（2025〜27 年）の構造コスト 1,000 億円・固定費 1,000 億円の効率化。半分は見通しに入っていると置く", "reform"),
]


class _Patch:
    """T の配列を一時的に書き換えて、終わったら元に戻す。"""

    def __init__(self, kind: str):
        self.kind = kind

    def __enter__(self):
        i0 = START - T.T0
        self.saved = {}
        yrs = np.arange(len(T.YEARS)) - i0
        if self.kind == "price":
            self.saved["u"] = T.CAL["rev_unit"].copy()
            u = T.CAL["rev_unit"]
            u[i0:] = u[i0 - 1] * 0.99 ** (yrs[i0:] + 1)
        elif self.kind == "da":
            self.saved["da"] = T.DA_RATIO_SERIES.copy()
            ramp = np.clip((T.YEARS - 2026) / 4, 0, 1)
            T.DA_RATIO_SERIES[:] = np.where(T.YEARS >= START, T.DA_RATIO_SERIES + 0.005 * ramp, T.DA_RATIO_SERIES)
        elif self.kind == "wage":
            self.saved["sal"] = T.SALARY_SERIES.copy()
            s = T.SALARY_SERIES
            s[i0:] = s[i0 - 1] * 1.03 ** (yrs[i0:] + 1)
        elif self.kind == "tariff_half":
            self.saved["tf"] = T.TARIFF.copy()
            T.TARIFF[T.YEARS >= START] *= 0.5
        return self

    def __exit__(self, *a):
        if "u" in self.saved:
            T.CAL["rev_unit"][:] = self.saved["u"]
        if "da" in self.saved:
            T.DA_RATIO_SERIES[:] = self.saved["da"]
        if "sal" in self.saved:
            T.SALARY_SERIES[:] = self.saved["sal"]
        if "tf" in self.saved:
            T.TARIFF[:] = self.saved["tf"]


def _world(kinds) -> T.World:
    w = T.history_world()
    if "demand" in kinds:
        f = np.where(T.YEARS >= START, 0.99 ** (T.YEARS - START + 1), 1.0)
        w.demand = w.demand * f
    if "fx" in kinds:
        w.shocks.append(dict(year=2028, name="円高（仮定）", demand=0.0, tech=0.0, dur=20, fx=-0.065))
    return w


def run(kinds=()) -> dict:
    """要因を入れた史実の方針の営業利益（十億円）。補正（較正）は 2026 年度までのものをそのまま使う。"""
    kinds = list(kinds)
    from contextlib import ExitStack
    with ExitStack() as st:
        for k in kinds:
            st.enter_context(_Patch(k))
        r = T.simulate(T.history_policy(), _world(kinds))
    op = r["profit"].copy()
    rev = r["revenue"].copy()
    m = T.YEARS >= START
    if "material" in kinds:
        op[m] -= 0.01 * rev[m]
    if "pool" in kinds:
        pool = _pool_path()
        op[m] -= pool[m]
    if "reform" in kinds:
        op[m] += 50.0
    return dict(op=op, revenue=rev, vol=r["vol"].copy())


def _pool_path() -> np.ndarray:
    c = P30.compliance(T.simulate())
    out = np.zeros(len(T.YEARS))
    for y, v in zip(c["year"], c["pool_bn"]):
        out[int(y) - T.T0] = float(v)          # 十億円
    return out


DOWN = [f[4] for f in FACTORS if f[1] == "下"]
UP = [f[4] for f in FACTORS if f[1] == "上"]


def table(year: int = 2030) -> pd.DataFrame:
    i = year - T.T0
    base = run()["op"][i]
    rows = [{"要因": "基本線（史実の方針のまま）", "向き": "", "置いた大きさ": "需要・台数・単価（実質）横ばい、関税が続く",
             f"{year} 年度の営業利益（億円）": f"{base * 10:,.0f}", "基本線との差（億円）": "", "根拠": T.GUIDANCE_SOURCE}]
    for name, d, what, why, k in FACTORS:
        v = run([k])["op"][i]
        rows.append({"要因": name, "向き": "下振れ" if d == "下" else "上振れ", "置いた大きさ": what,
                     f"{year} 年度の営業利益（億円）": f"{v * 10:,.0f}", "基本線との差（億円）": f"{(v - base) * 10:+,.0f}", "根拠": why})
    for label, ks in (("下振れ要因をすべて", DOWN), ("下振れすべて＋上振れすべて", DOWN + UP)):
        v = run(ks)["op"][i]
        rows.append({"要因": label, "向き": "", "置いた大きさ": "", f"{year} 年度の営業利益（億円）": f"{v * 10:,.0f}",
                     "基本線との差（億円）": f"{(v - base) * 10:+,.0f}", "根拠": "要因どうしの重なりも含めて同時に計算"})
    return pd.DataFrame(rows)


def fig_range():
    yrs = T.YEARS
    m = (yrs >= 2016)
    base, down, both, up = run(), run(DOWN), run(DOWN + UP), run(UP)
    act = T.ACTUAL["op_bn"]
    fig = go.Figure()
    fig.add_scatter(x=yrs[m], y=up["op"][m] * 10, name="上振れ要因だけ", line=dict(color="#2e86de", dash="dot"))
    fig.add_scatter(x=yrs[m], y=base["op"][m] * 10, name="基本線（見通しに合わせ、横ばい）", line=dict(color="#333", width=3))
    fig.add_scatter(x=yrs[m], y=both["op"][m] * 10, name="下振れ＋上振れ", line=dict(color="#e67e22", dash="dash"))
    fig.add_scatter(x=yrs[m], y=down["op"][m] * 10, name="下振れ要因をすべて", line=dict(color="#c0392b", dash="dash"))
    k = m & ~np.isnan(act)
    fig.add_scatter(x=yrs[k], y=act[k] * 10, mode="markers", name="実績", marker=dict(color="#c0392b", size=9))
    g = 2026 - T.T0
    fig.add_scatter(x=[2026], y=[T.GUIDANCE[2026]["op_bn"] * 10], mode="markers", name="会社見通し（2027 年 3 月期）",
                    marker=dict(color="#c0392b", size=11, symbol="diamond-open", line=dict(width=2)))
    fig.add_hline(y=0, line_color="#999", line_width=1)
    fig.update_layout(title="営業利益の見通しの幅（億円、年度＝その年の 4 月から）", height=420, font=FONT,
                      margin=dict(l=50, r=20, t=60, b=40), legend=dict(orientation="h", y=-0.18))
    return fig


SECTION = """
### 売上高と営業利益は、なぜ・どこまで伸びる？（根拠と幅）
前の版の未来は、**需要の折れ線（2025 年 115 万台 → 2035 年 145 万台）・モデルの中の競争力の伸び・単価 +2%/年** を重ねた仮定で、
2035 年度に売上高 8.7 兆円・営業利益 3,000 億円まで右肩上がりでした。**どれも実績や会社の計画に裏づけのない、楽観的な仮定** でした。

今の版は次のように置き直しています。
- **2026 年度（2027 年 3 月期）は会社見通しに合わせる**：グローバル販売 132.4 万台・売上高 5.5 兆円・営業利益 1,500 億円。
- **2027 年度以降、史実の方針のままなら台数は横ばい**（会社も「数ではなく選ばれる理由で勝つ」）。単価も実質横ばい（値上げは原価・物価の上昇で消えると置く）。
- 研究開発費は売上高の 3.3%、R&D の人数は単体の従業員数（ほぼ横ばい）と同じ割合でしか増やさない。増えた研究開発費は協業・委託に回ると置く。
- モデルの中の競争力の伸びは、**方針を変えたときの差** としてだけ効かせる。

そのうえで、**下振れ要因**（価格競争・販売減・電動化投資の償却・賃上げ・円高・原材料・欧州 CO2）と **上振れ要因**（関税の半減・構造改革の上積み）を 1 つずつ入れて、幅を見ます。
"""


def reading() -> str:
    i = 2030 - T.T0
    b, d, bo = run()["op"][i] * 10, run(DOWN)["op"][i] * 10, run(DOWN + UP)["op"][i] * 10
    r = run()
    return f"""
**読み方**
- 基本線の 2030 年度の営業利益は **約 {b:,.0f} 億円**（売上高 約 {r['revenue'][i] * 10 / 1e4:.1f} 兆円）。会社見通しの 1,500 億円からほぼ横ばいで、右肩上がりではありません。
- 下振れ要因をすべて重ねると **約 {d:,.0f} 億円**。一番大きいのは円高と原材料・物流、次に電動化投資の償却と欧州 CO2。**関税が続くうえに下振れが重なると、赤字もありうる** 水準です。
- 上振れ（関税の半減・構造改革の上積み）を足しても **約 {bo:,.0f} 億円**。
- 2030 プラン（⑩）の効果は、この幅の中での **「やる」と「今のまま」の差** として見てください。水準は当たりません。
"""
