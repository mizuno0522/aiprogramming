# -*- coding: utf-8 -*-
"""⑩-2 ファイブフォースで未来の解像度を上げる。

地域ごとのパワートレインの構成（BEV・PHEV・HEV・エンジン車）、新興メーカー（中国勢）の台頭、
新しいモビリティ（レンタカー・カーシェア・ロボタクシー）、部品・レアアースの調達、価格競争を、
ポーターのファイブフォース（5 つの競争要因）に整理し、2027 年以降の需要・価格・費用・供給の途絶としてモデルに入れる。

考え方：
- ⑩ の基本線（会社見通し 1,500 億円で横ばい）は「市場の構成は中央の見通しどおりに動き、マツダの電動化計画も
  予定どおり（ハイブリッド 1 → 4 車種、自社 EV を 2027〜29 年）」に当たると置く。
- 各要因は、その基本線からの「ずれ」として入れる（地域ごとの台数の比、1 台あたり売上の比、費用の比、途絶の年）。
- 公表の事実（2025 年の市場の構成、販売台数、輸出、規制、事業者の規模）と、2030 年の置き値（仮定）は表で分ける。
"""
from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import talent as T

START = 2027
FONT = dict(family="Noto Sans JP, Hiragino Sans, Meiryo, sans-serif")
PT = ["BEV", "PHEV", "HEV", "エンジン車"]
REGIONS = ["日本", "北米", "欧州", "中国", "その他"]

# ---------------------------------------------------------------- 公表の事実
# マツダのグローバル販売（2026 年 3 月期、台）：マツダ 2026 年 3 月期 生産・販売実績（M26P）
MAZDA_SALES = {"日本": 143_722, "北米": 394_500, "欧州": 163_841, "中国": 71_397, "その他": 449_071}

# 2025 年の新車販売に占める割合（%）。BEV, PHEV, HEV, エンジン車（マイルドハイブリッド等を含む）
MIX_2025 = {
    "日本": [1.3, 1.0, 33.8, 63.9],     # JATO（2025 年上期、乗用車）。PHEV は置き値
    "北米": [7.5, 1.6, 13.0, 77.9],     # EIA（Omdia）。HEV は「HEV・BEV・PHEV で約 22%」から差し引き
    "欧州": [17.4, 9.4, 34.5, 38.7],    # ACEA（EU、2025 年通年）。HEV はマイルドを含む
    "中国": [31.0, 17.0, 3.0, 49.0],    # CAAM（JETRO）：BEV 1,062 万台・PHV 586 万台 / 3,440 万台。HEV は置き値
    "その他": [12.0, 2.0, 10.0, 76.0],  # 置き値：東南アジアの EV 約 2 割（IEA）、豪州・中東・中南米を合わせて薄める
}

FACTS = [
    ("新規参入", "中国メーカーの世界販売は約 2,700 万台で、日本メーカー（2,500 万台弱）を初めて上回る見込み（2025 年）。海外販売は欧州約 230 万台・東南アジア約 50 万台・中南米 54 万台", "N25"),
    ("新規参入", "世界で売れた EV の 60% を中国メーカーが供給。中国・欧州・米国以外で売れた EV の 55% は中国からの輸入（5 年前は 5% 未満）", "IEA26"),
    ("新規参入", "中国の自動車輸出は 710 万台（2025 年、+21%）。NEV の比率は 47.9%", "J26"),
    ("代替品", "レンタカーの車両は 116.9 万台（2025 年 3 月末、+6.6%、過去最高）、カーシェアの車両は 7.5 万台（+12.0%）", "Y26"),
    ("代替品", "Waymo は約 3,500 台・週 50 万回超の有料乗車（米 11 都市、2026 年 6 月）。百度 Apollo Go・Pony.ai・WeRide は Uber・Grab などと海外で展開", "AX26"),
    ("売り手", "レアアース：中国が採掘の約 69%、精錬の最大 90%。2025 年 4 月から中・重希土類 7 元素が許可制、10 月の拡大措置は 1 年停止のあと 2027 年 1 月 10 日まで延長", "MT26,RF26"),
    ("売り手", "メモリー（DRAM）：AI 向けに生産が移り、車載が不足。GM は部品高で 15〜20 億ドルの費用増、1 台のメモリー搭載量は 2023 年 90GB → 2026 年 278GB（Micron）", "TH26"),
    ("売り手", "マツダの 2027 年 3 月期 1Q は、原材料・物流費等で −240 億円（インフレと中東情勢）", "MZ1Q"),
    ("買い手・競争", "世界の EV 販売は 2,000 万台超（新車の約 25%）。2026 年は約 2,300 万台・約 30% の見込み（中東の石油供給ショック）。米国は税額控除の終了で BEV の比率が 6〜7% に下がった", "IEA26"),
    ("買い手・競争", "フル HEV の世界販売 543 万台（2025 年）。EU では HEV（マイルド含む）34.5% が最大", "INO,ACEA"),
]

SRC = {
    "M26P": ("マツダ 2026 年 3 月期 生産・販売実績", "https://newsroom.mazda.com/ja/publicity/release/2026/202604/260427a.pdf"),
    "MZ1Q": ("マツダ 2027 年 3 月期 第 1 四半期決算（Car Watch）", "https://car.watch.impress.co.jp/docs/news/2130516.html"),
    "IEA26": ("IEA Global EV Outlook 2026", "https://www.iea.org/reports/global-ev-outlook-2026/trends-in-electric-cars"),
    "IEA26N": ("IEA：今年の新車の約 30% が電気自動車に", "https://www.iea.org/news/close-to-30-of-cars-sold-this-year-are-set-to-be-electric-as-countries-and-consumers-respond-to-energy-crisis"),
    "ACEA": ("ACEA：2025 年の EU 新車登録（BEV 17.4%）", "https://www.acea.auto/pc-registrations/new-car-registrations-1-8-in-2025-battery-electric-17-4-market-share/"),
    "EIA": ("EIA：米国の HEV・PHEV・BEV の比率（2025 年）", "https://www.eia.gov/todayinenergy/detail.php?id=67144"),
    "JATO": ("JATO：日本の電動化（2025 年上期）", "https://www.jato.com/resources/news-and-insights/japans-automotive-electrification-trends-2025-h1"),
    "J26": ("JETRO：中国の 2025 年の自動車販売（NEV 47.9%）", "https://www.jetro.go.jp/biznews/2026/01/801411bcbc15f719.html"),
    "INO": ("Inovev：F-HEV の世界販売 543 万台（2025 年）", "https://inovev.com/index.php/en/market-analyses/category-blog/21830-2026-06-8"),
    "N25": ("CarNewsChina（日経）：中国勢が 2025 年に日本勢を上回る", "https://carnewschina.com/2025/12/30/china-carmakers-poised-to-surpass-japan-in-global-vehicle-sales-in-2025-nikkei-report-says/"),
    "Y26": ("矢野経済研究所：レンタカー＆カーシェアリング市場 2026", "https://www.yano.co.jp/market_reports/C67124400"),
    "AX26": ("Axios：ロボタクシーの順位（2026 年 6 月）", "https://axios.com/2026/06/17/robotaxi-rankings-waymo-china"),
    "MT26": ("Mining Technology：レアアース輸出停止の期限", "https://www.mining-technology.com/news/china-rare-earth-export-pause-nears-expiry-amid-persistent-supply-concentration/"),
    "RF26": ("中国、レアアース輸出管理の停止を 2027 年 1 月まで延長", "https://regfollower.com/china-extends-suspension-of-rare-earth-export-controls-until-january-2027/"),
    "TH26": ("Tom's Hardware：AI のメモリー不足が車の値段に", "https://www.tomshardware.com/pc-components/ram/ai-memory-shortage-is-now-increasing-the-price-of-cars-gm-warns-of-vast-cost-increases-byd-hikes-driver-assistance-prices-20-percent"),
}

# ---------------------------------------------------------------- 2030 年の置き値（仮定）
# 市場の構成（%）：遅い・中央・速い
MIX_2030 = {
    "日本": {"遅い": [3, 2, 42, 53], "中央": [5, 3, 45, 47], "速い": [12, 5, 50, 33]},
    "北米": {"遅い": [6, 2, 20, 72], "中央": [10, 3, 22, 65], "速い": [20, 5, 25, 50]},
    "欧州": {"遅い": [25, 12, 40, 23], "中央": [35, 12, 38, 15], "速い": [50, 10, 32, 8]},
    "中国": {"遅い": [38, 22, 3, 37], "中央": [45, 25, 3, 27], "速い": [55, 25, 2, 18]},
    "その他": {"遅い": [15, 4, 14, 67], "中央": [25, 5, 15, 55], "速い": [40, 6, 15, 39]},
}
# マツダの品ぞろえの強さ（その方式の買い手を、エンジン車と比べてどれだけ取れるか。0〜1、仮定）
CAPABILITY = {
    # 2025 年 → 2030 年（計画どおり）/（遅れ）
    "BEV": (0.25, 0.60, 0.35),     # MX-30・CX-6e/6e（長安との共同開発）→ 自社 EV 2027〜29 年
    "PHEV": (0.45, 0.60, 0.50),    # CX-60/90 PHEV・MX-30 R-EV
    "HEV": (0.35, 0.85, 0.55),     # CX-50 HV（トヨタの方式）・マイルド → ハイブリッド 4 車種（SKYACTIV-Z）
    "エンジン車": (1.0, 1.0, 1.0),
}
# 新規参入（主に中国勢）で、基本線より 2030 年までにさらに失う台数の割合（%）：弱い・中央・強い
ENTRANT = {"日本": (0, 0.5, 2), "北米": (0, 0.5, 2), "欧州": (1, 3, 8), "中国": (5, 12, 30), "その他": (2, 5, 12)}
# 新しいモビリティ（レンタカー・カーシェア・ロボタクシー）で、個人が買う台数が 2030 年までに減る割合（%）
MOBILITY = {"日本": (0, 1, 3), "北米": (0, 0.5, 2.5), "欧州": (0, 1, 3), "中国": (0, 1.5, 4), "その他": (0, 0.3, 1)}
MOBILITY_FLEET_PRICE = (0.0, 0.2, 0.6)   # フリート（法人・レンタカー）向けの値引きで 1 台あたり売上が下がる割合（%、2030 年）
# 買い手の交渉力・業界内の競争：1 台あたり売上の変化（%/年、2027 年から）
PRICE = (0.0, -0.3, -1.0)
# 売り手の交渉力：部品・原材料の上昇（売上高に対する費用の上乗せ、%、2030 年）
MATERIAL = (0.0, 0.5, 1.5)
# レアアースなどの供給の途絶：その年の生産・販売の落ち込み（%）
DISRUPT = dict(year=2028, size=8.0, dur=1)

LEVEL = {"弱い": 0, "中央": 1, "強い": 2}
NONE = "なし"   # ⑩ の基本線（追加の圧力なし）


def _lv(tup, level: str) -> float:
    return 0.0 if level == NONE else tup[LEVEL[level]]


def scenario(elec="中央", plan=True, entrant="中央", mobility="中央", price="中央", material="中央", disrupt=False,
             name="ファイブフォース・中央") -> dict:
    return dict(elec=elec, plan=plan, entrant=entrant, mobility=mobility, price=price, material=material,
                disrupt=disrupt, name=name)


BASELINE = scenario(entrant=NONE, mobility=NONE, price=NONE, material=NONE, name="⑩ の基本線")

SCENARIOS = {
    "ファイブフォース・中央": scenario(),
    "逆風が重なる": scenario(elec="速い", plan=False, entrant="強い", mobility="強い", price="強い", material="強い",
                        disrupt=True, name="逆風が重なる"),
    "追い風": scenario(elec="遅い", plan=True, entrant="弱い", mobility="弱い", price="弱い", material="弱い",
                     name="追い風"),
}


def _ramp(y: int, end: int = 2030) -> float:
    """2026 年 0 → 2030 年 1、その先も同じ傾きで 2035 年 2.25 まで（ただし構成は 2030 年の先を半分の傾きで）。"""
    return max(0.0, (y - 2026) / (end - 2026))


def mix_path(region: str, speed: str, y: int) -> np.ndarray:
    a = np.array(MIX_2025[region], float)
    b = np.array(MIX_2030[region][speed], float)
    t = _ramp(y)
    m = a + (b - a) * min(t, 1.0) + (b - a) * 0.5 * max(t - 1.0, 0.0)    # 2030 年の先は半分の速さで続く
    m = np.clip(m, 0, None)
    return m / m.sum()


def cap_path(y: int, plan: bool) -> np.ndarray:
    """計画どおりなら 2030 年に到達。遅れる場合は 2030 年に「遅れ」の値、2033 年に計画の値に追いつく（3 年遅れ）。"""
    t = min(_ramp(y), 1.0)
    if plan:
        return np.array([c0 + (c1 - c0) * t for c0, c1, c2 in CAPABILITY.values()])
    late = np.clip((y - 2030) / 3, 0, 1)
    return np.array([c0 + (c2 - c0) * t + (c1 - c2) * late for c0, c1, c2 in CAPABILITY.values()])


def region_factor(region: str, sc: dict, y: int) -> dict:
    """地域の台数の比（基本線＝中央の構成・計画どおり＝1）を、要因ごとに分けて返す。"""
    if y < START:
        return dict(powertrain=1.0, entrant=1.0, mobility=1.0)
    base = mix_path(region, "中央", y) @ cap_path(y, True)
    pt = mix_path(region, sc["elec"], y) @ cap_path(y, sc["plan"]) / base
    t = _ramp(y)
    ent = 1 - _lv(ENTRANT[region], sc["entrant"]) / 100 * t
    mob = 1 - _lv(MOBILITY[region], sc["mobility"]) / 100 * t
    return dict(powertrain=pt, entrant=max(ent, 0.5), mobility=max(mob, 0.8))


def volume_factor(sc: dict) -> pd.DataFrame:
    """年ごとの台数の比（基本線＝1）。地域の 2025 年の台数で重み付け。"""
    w = np.array([MAZDA_SALES[r] for r in REGIONS], float)
    w /= w.sum()
    rows = []
    for y in T.YEARS:
        f = [region_factor(r, sc, int(y)) for r in REGIONS]
        row = dict(year=int(y))
        for k in ("powertrain", "entrant", "mobility"):
            row[k] = float(np.dot(w, [x[k] for x in f]))
        row["total"] = float(np.dot(w, [x["powertrain"] * x["entrant"] * x["mobility"] for x in f]))
        rows.append(row)
    return pd.DataFrame(rows)


def world(sc: dict, base: T.World | None = None) -> T.World:
    wd = base or T.history_world()
    vf = volume_factor(sc)["total"].values
    wd.demand = wd.demand * vf
    if sc["elec"] == "速い":   # 電動化が速い未来では、ソフト・電子の要る割合も早く増える（別の歴史の seed%3 と同じ形）
        fast = T._interp({2025: [0.18, 0.38, 0.19, 0.25], 2035: [0.11, 0.31, 0.18, 0.40]})
        wd.mix[T.YEARS >= 2025] = fast[T.YEARS >= 2025]
    if sc["disrupt"]:
        wd.shocks.append(dict(year=DISRUPT["year"], name="レアアース・半導体の途絶（仮定）", demand=-DISRUPT["size"] / 100,
                              tech=0.0, dur=DISRUPT["dur"]))
    return wd


@contextmanager
def patched(sc: dict):
    """1 台あたり売上（価格）と、売上高に対する費用（部品・原材料）を一時的に書き換える。"""
    T.ref()   # 史実＝1.00 の基準は、書き換える前の値で先に作っておく（書き換え中に作ると基準がずれる）
    i0 = START - T.T0
    u0, da0 = T.CAL["rev_unit"].copy(), T.DA_RATIO_SERIES.copy()
    try:
        yrs = T.YEARS[i0:] - START + 1
        p = _lv(PRICE, sc["price"]) / 100
        fleet = _lv(MOBILITY_FLEET_PRICE, sc["mobility"]) / 100
        t = np.clip((T.YEARS[i0:] - 2026) / 4, 0, None)
        T.CAL["rev_unit"][i0:] = u0[i0:] * (1 + p) ** yrs * (1 - fleet * np.minimum(t, 1.5))
        m = _lv(MATERIAL, sc["material"]) / 100
        T.DA_RATIO_SERIES[i0:] = da0[i0:] + m * np.minimum(t, 1.5)
        yield
    finally:
        T.CAL["rev_unit"][:] = u0
        T.DA_RATIO_SERIES[:] = da0


def run(sc: dict, policy: T.Policy | None = None, base: T.World | None = None) -> dict:
    with patched(sc):
        return T.simulate(policy or T.history_policy(), world(sc, base))


def score(sc: dict, policy: T.Policy, w=(1.0, 1.0, 1.0)) -> float:
    with patched(sc):
        return T.combined(T.simulate(policy, world(sc), record=False)["score"], w)


# ---------------------------------------------------------------- 表と図
def facts_table() -> pd.DataFrame:
    def link(codes):
        return "・".join(f"[{SRC[c][0]}]({SRC[c][1]})" for c in codes.split(",") if c in SRC)
    return pd.DataFrame([[f, t, link(c)] for f, t, c in FACTS], columns=["力", "公表の事実", "出典"])


def mix_table() -> pd.DataFrame:
    rows = []
    for r in REGIONS:
        rows.append([r, f"{MAZDA_SALES[r]:,}"] + [f"{v:.0f}%" if v >= 1 else f"{v:.1f}%" for v in MIX_2025[r]]
                    + ["／".join(f"{MIX_2030[r][s][0]}・{MIX_2030[r][s][2]}" for s in ("遅い", "中央", "速い"))])
    return pd.DataFrame(rows, columns=["地域", "マツダの販売（2026 年 3 月期、台）", "BEV（2025）", "PHEV（2025）", "HEV（2025）",
                                       "エンジン車（2025）", "2030 年の BEV・HEV（%、遅い／中央／速い、仮定）"])


FORCES = [
    # 名前, 2025 の強さ, 2030 の強さ（中央）, 何が起きるか, モデルへの入れ方
    ("新規参入の脅威（中国勢・新興 EV）", 4, 5, "中国勢が EV と低価格で東南アジア・欧州・中南米に出る。日本勢の牙城だった東南アジアで先に効く", "その他・欧州・中国の台数を基本線より減らす（中央 2030 年に −5%・−3%・−12%）"),
    ("代替品の脅威（新しいモビリティ）", 2, 3, "レンタカー・カーシェアは伸びるが規模は小さい。ロボタクシーは米中の都市で立ち上がり中", "個人が買う台数を減らし（中央 −0.3〜−1.5%）、フリート向けの値引きで 1 台あたり売上を −0.2%"),
    ("買い手の交渉力（顧客・販売店・フリート）", 3, 4, "EV の値下げ競争と米国の値引きで、値上げが通りにくい", "1 台あたり売上を年 −0.3%（強いと −1%）"),
    ("売り手の交渉力（部品・半導体・レアアース）", 3, 4, "メモリー不足と原材料高。レアアースは中国が精錬の 9 割で、輸出管理がいつでも戻りうる", "売上高に対する費用を 2030 年に +0.5%（強いと +1.5%）。逆風の場合は 2028 年に 1 年の途絶（台数 −8%）"),
    ("業界内の競争（既存メーカー・パワートレインの構成）", 4, 4, "HEV に強いトヨタ・ホンダ、EV に強い中国勢。マツダの強いエンジン車の割合が減る", "地域ごとの構成 × マツダの品ぞろえの強さで台数を補正（計画どおり HEV 4 車種・自社 EV なら中央は基本線のまま）"),
]


def forces_table() -> pd.DataFrame:
    return pd.DataFrame([[n, "●" * a + "○" * (5 - a), "●" * b + "○" * (5 - b), w, m] for n, a, b, w, m in FORCES],
                        columns=["力", "強さ 2025", "強さ 2030（中央）", "何が起きるか（公表の事実から）", "モデルへの入れ方（仮定）"])


ONE_BY_ONE = [
    ("電動化が速い（品ぞろえは計画どおり）", dict(elec="速い")),
    ("電動化が遅い", dict(elec="遅い")),
    ("HEV・自社 EV の投入が 3 年遅れる", dict(plan=False)),
    ("新規参入が強い（中国勢）", dict(entrant="強い")),
    ("新しいモビリティが強い", dict(mobility="強い")),
    ("買い手・価格競争が強い", dict(price="強い")),
    ("部品・原材料が強く上がる", dict(material="強い")),
    ("レアアース・半導体の途絶（2028 年）", dict(disrupt=True)),
]


def _op(r, y):
    return float(r["profit"][y - T.T0]) * 10


def table(year: int = 2030) -> pd.DataFrame:
    base = run(BASELINE)   # = ⑩ の基本線
    rows = [["⑩ の基本線（構成は中央・計画どおり、追加の圧力なし）", f"{_op(base, year):,.0f}", "—", f"{float(base['vol'][year - T.T0]):,.0f}"]]
    mid = run(SCENARIOS["ファイブフォース・中央"])
    rows.append(["ファイブフォース・中央（5 つの力を中央で入れる）", f"{_op(mid, year):,.0f}", f"{_op(mid, year) - _op(base, year):+,.0f}",
                 f"{float(mid['vol'][year - T.T0]):,.0f}"])
    for label, kw in ONE_BY_ONE:
        sc = dict(SCENARIOS["ファイブフォース・中央"], **kw)
        r = run(sc)
        rows.append([f"　中央 ＋ {label}", f"{_op(r, year):,.0f}", f"{_op(r, year) - _op(mid, year):+,.0f}（中央との差）",
                     f"{float(r['vol'][year - T.T0]):,.0f}"])
    for k in ("逆風が重なる", "追い風"):
        r = run(SCENARIOS[k])
        rows.append([k, f"{_op(r, year):,.0f}", f"{_op(r, year) - _op(base, year):+,.0f}", f"{float(r['vol'][year - T.T0]):,.0f}"])
    return pd.DataFrame(rows, columns=["場合", f"{year} 年度の営業利益（億円、モデル）", "差（億円）", f"{year} 年度の販売（千台、モデル）"])


COLORS = {"⑩ の基本線": "#333333", "ファイブフォース・中央": "#257de0", "逆風が重なる": "#ec4647", "追い風": "#00b894"}


def fig_range():
    yrs = T.YEARS
    m = yrs >= 2016
    fig = make_subplots(rows=1, cols=2, subplot_titles=("営業利益（億円）", "販売台数（千台）"))
    runs = {"⑩ の基本線": run(BASELINE)}
    runs.update({k: run(v) for k, v in SCENARIOS.items()})
    for k, r in runs.items():
        dash = None if k == "⑩ の基本線" else "dash"
        fig.add_scatter(x=yrs[m], y=r["profit"][m] * 10, name=k, legendgroup=k, line=dict(color=COLORS[k], dash=dash, width=2.5), row=1, col=1)
        fig.add_scatter(x=yrs[m], y=r["vol"][m], name=k, legendgroup=k, showlegend=False, line=dict(color=COLORS[k], dash=dash, width=2.5), row=1, col=2)
    act = T.ACTUAL["op_bn"]
    k = m & ~np.isnan(act)
    fig.add_scatter(x=yrs[k], y=act[k] * 10, mode="markers", name="実績", marker=dict(color="#191919", size=7), row=1, col=1)
    fig.add_hline(y=0, line_color="#999", line_width=1, row=1, col=1)
    fig.update_layout(title="ファイブフォースを入れた見通し（2027 年から。年度）", height=420, font=FONT,
                      margin=dict(l=50, r=20, t=70, b=40), legend=dict(orientation="h", y=-0.18))
    return fig


def fig_mix(year: int = 2030):
    fig = make_subplots(rows=1, cols=len(REGIONS), subplot_titles=REGIONS, shared_yaxes=True)
    cols = {"BEV": "#257de0", "PHEV": "#6a4ce2", "HEV": "#00b894", "エンジン車": "#9e9e9e"}
    xs = ["2025 実績", f"{year} 遅い", f"{year} 中央", f"{year} 速い"]
    for c, r in enumerate(REGIONS, start=1):
        vals = [np.array(MIX_2025[r], float)] + [np.array(MIX_2030[r][s], float) for s in ("遅い", "中央", "速い")]
        for j, p in enumerate(PT):
            fig.add_bar(x=xs, y=[v[j] / v.sum() * 100 for v in vals], name=p, legendgroup=p, showlegend=(c == 1),
                        marker_color=cols[p], row=1, col=c, hovertemplate=r + "・%{x}<br>" + p + " %{y:.0f}%<extra></extra>")
    fig.update_layout(barmode="stack", height=400, font=FONT, title="地域ごとの新車の構成（%）：2025 年の実績と 2030 年の置き値",
                      margin=dict(l=40, r=20, t=80, b=40), legend=dict(orientation="h", y=-0.2))
    return fig


def fig_drivers(sc_name: str = "逆風が重なる"):
    """台数の比（基本線＝1）を、構成・新規参入・モビリティに分けた推移。"""
    fig = go.Figure()
    for nm, col in (("ファイブフォース・中央", "#257de0"), (sc_name, "#ec4647")):
        v = volume_factor(SCENARIOS[nm])
        v = v[v.year >= 2025]
        for k, lab, dash in (("powertrain", "構成 × 品ぞろえ", "solid"), ("entrant", "新規参入", "dash"), ("mobility", "新しいモビリティ", "dot")):
            fig.add_scatter(x=v.year, y=v[k], name=f"{nm}：{lab}", line=dict(color=col, dash=dash, width=2))
    fig.add_hline(y=1.0, line_color="#666", line_width=1)
    fig.update_layout(title="台数を動かす 3 つの力（⑩ の基本線＝1.00、地域の台数で重み付け）", height=380, font=FONT,
                      margin=dict(l=50, r=20, t=60, b=40), legend=dict(orientation="h", y=-0.2), yaxis=dict(title="基本線との比"))
    return fig


STEPS = [("新規参入", "entrant"), ("新しいモビリティ", "mobility"), ("買い手・価格競争", "price"), ("部品・原材料", "material")]


def steps(year: int = 2030) -> list[tuple[str, float]]:
    """⑩ の基本線から、力を 1 つずつ中央の強さで足していったときの営業利益（億円）。"""
    sc = dict(BASELINE)
    out = [("⑩ の基本線", _op(run(sc), year))]
    for lab, key in STEPS:
        sc[key] = "中央"
        out.append((f"＋ {lab}", _op(run(sc), year)))
    return out


def fig_steps(year: int = 2030):
    st = steps(year)
    x = [s[0] for s in st] + ["ファイブフォース・中央"]
    y = [st[0][1]] + [st[i][1] - st[i - 1][1] for i in range(1, len(st))] + [st[-1][1]]
    fig = go.Figure(go.Waterfall(x=x, y=y, measure=["absolute"] + ["relative"] * (len(st) - 1) + ["total"],
                                 text=[f"{v:+,.0f}" if 0 < i < len(st) else f"{v:,.0f}" for i, v in enumerate(y)], textposition="outside",
                                 decreasing=dict(marker=dict(color="#ec4647")), increasing=dict(marker=dict(color="#257de0")),
                                 totals=dict(marker=dict(color="#257de0")), connector=dict(line=dict(color="#999"))))
    fig.update_layout(title=f"{year} 年度の営業利益（億円、モデル）：⑩ の基本線から 5 つの力を中央の強さで 1 つずつ足す", height=380, font=FONT,
                      margin=dict(l=50, r=20, t=60, b=40), showlegend=False)
    return fig


# ---------------------------------------------------------------- これまでの検証はどう変わるか
def whatif_table() -> pd.DataFrame:
    """② の「もしも」を、ファイブフォースの世界でも比べる（それぞれの世界の史実の方針＝1.00）。"""
    rows = []
    hist = T.history_policy()
    ref = {k: score(v, hist) for k, v in SCENARIOS.items()}
    for name in T.WHATIFS:
        p = T.whatif(name)
        row = {"もしも": name, "史実の環境": round(T.eval_policy(p), 3)}
        for k, v in SCENARIOS.items():
            row[k] = round(score(v, p) / ref[k], 3)
        rows.append(row)
    return pd.DataFrame(rows)


def plan_table(year: int = 2030) -> pd.DataFrame:
    """⑩ の「今のまま」と「2030 プラン」の差を、ファイブフォースの場合ごとに。"""
    import plan2030 as P30
    pols = P30.scenarios()
    rows = []
    for k, v in [("⑩ の基本線", BASELINE)] + list(SCENARIOS.items()):
        a, b = run(v, pols["今のまま"]), run(v, pols["2030 プランをやる"])
        i = year - T.T0
        rows.append({"場合": k, "今のまま（億円）": f"{_op(a, year):,.0f}", "2030 プラン（億円）": f"{_op(b, year):,.0f}",
                     "差（億円）": f"{_op(b, year) - _op(a, year):+,.0f}",
                     "未来への備え（プラン ÷ 今のまま）": f"{b['score']['future'] / a['score']['future']:.3f}",
                     "企画→量産（月、今のまま → プラン）": f"{a['lead'][i]:.1f} → {b['lead'][i]:.1f}"})
    return pd.DataFrame(rows)


def order_table() -> pd.DataFrame:
    """⑪ の入れる順番 24 通りを、ファイブフォースの場合ごとに並べ直す。"""
    import rd_ideal as RI
    from itertools import permutations
    hist = T.history_policy()
    rows = []
    for k, v in [("⑩ の基本線", BASELINE)] + list(SCENARIOS.items()):
        ref = score(v, hist)
        res = sorted(((score(v, RI.policy("".join(o))) / ref, "".join(o)) for o in permutations("ABCD")), reverse=True)
        best = res[0]
        feas = next(r for r in res if RI.feasible(r[1]))
        rows.append({"場合": k, "条件なしの最上位": f"{best[1]}（{best[0]:.3f}）",
                     "安全の条件つきの最上位": f"{feas[1]}（{feas[0]:.3f}）", "条件を守る代わりに失う点数": f"{best[0] - feas[0]:.3f}"})
    return pd.DataFrame(rows)


def random_world(seed: int) -> tuple[T.World, dict]:
    """⑤ の別の歴史に、ファイブフォースのくじを足す（電動化の速さ・参入・モビリティ・価格・部品・途絶）。"""
    rng = np.random.default_rng(10_000 + seed)
    pick = lambda opts, p: opts[rng.choice(len(opts), p=p)]
    sc = scenario(elec=pick(["遅い", "中央", "速い"], [0.25, 0.5, 0.25]), plan=bool(rng.random() < 0.7),
                  entrant=pick(["弱い", "中央", "強い"], [0.2, 0.5, 0.3]), mobility=pick(["弱い", "中央", "強い"], [0.3, 0.5, 0.2]),
                  price=pick(["弱い", "中央", "強い"], [0.2, 0.5, 0.3]), material=pick(["弱い", "中央", "強い"], [0.2, 0.5, 0.3]),
                  disrupt=bool(rng.random() < 0.35), name=f"ファイブフォースの別の歴史 {seed}")
    return T.random_world(500 + seed), sc


def stress_test(policies: list[T.Policy], n_worlds: int = 30, w=(1.0, 1.0, 1.0)) -> pd.DataFrame:
    rows = []
    for k in range(n_worlds):
        base, sc = random_world(k)
        with patched(sc):
            wd = world(sc, base)
            for p in policies:
                rows.append(dict(方針=p.name, 世界=k, 点数=T.combined(T.simulate(p, wd, record=False)["score"], w)))
    return pd.DataFrame(rows)


def stress_summary(df: pd.DataFrame, df_plain: pd.DataFrame | None = None) -> pd.DataFrame:
    t = df.groupby("方針", sort=False)["点数"].agg(["mean", "min"]).round(3).reset_index()
    t.columns = ["方針", "平均（ファイブフォース入り）", "いちばん悪い歴史（同）"]
    if df_plain is not None:
        p = df_plain.groupby("方針", sort=False)["点数"].agg(["mean", "min"]).round(3).reset_index()
        t.insert(1, "平均（⑤ の別の歴史）", p["mean"].values)
        t.insert(2, "いちばん悪い歴史（⑤）", p["min"].values)
    return t


def fig_stress(df: pd.DataFrame):
    fig = go.Figure()
    for p in df["方針"].unique():
        fig.add_box(x=df[df["方針"] == p]["点数"], name=p, boxpoints="all", jitter=0.4, pointpos=0, orientation="h")
    fig.add_vline(x=1.0, line=dict(dash="dash", color="#333"))
    fig.update_layout(title="ファイブフォースのくじを足した別の歴史 30 本での点数（史実の方針・史実の環境＝1.00）", height=360, font=FONT,
                      margin=dict(l=170, r=20, t=60, b=40), showlegend=False)
    return fig


SECTION = """
## ⑩-2 ファイブフォースで未来の解像度を上げる

🎯 **ねらい**：⑩ の基本線は「会社見通しで横ばい」という 1 本の線でした。ここでは、**地域ごとの BEV・HEV の広がり方、中国勢などの新規参入、
レンタカー・カーシェア・ロボタクシーなどの新しいモビリティ、部品・レアアースの調達、価格競争** を、ポーターの **ファイブフォース**
（業界の儲けを決める 5 つの競争の力）に整理し、2027 年からの需要・価格・費用・供給の途絶としてモデルに入れます。
そのうえで、**これまでの検証（② もしも・⑤ 別の歴史・⑩ 2030 プラン・⑪ 入れる順番）の結論が変わるか** を確かめます。

**ファイブフォースとは**：① 新規参入の脅威、② 代替品の脅威、③ 買い手の交渉力、④ 売り手（部品・材料）の交渉力、⑤ 業界内の競争。
どれかが強まるほど、業界の利益は取られやすくなります。車の業界では、電動化でこの 5 つが同時に動いています。

**区分**：公表の事実（2025 年の市場の構成・各社や業界の数字）は出典つきの表、2030 年の置き値（遅い・中央・速い／弱い・中央・強い）は仮定です。
⑩ の基本線は「市場の構成は中央、マツダの電動化計画は予定どおり、追加の圧力なし」に当たると置き、各要因はそこからのずれとして入れます。
"""


def reading(t: pd.DataFrame | None = None) -> str:
    t = table() if t is None else t
    op = {k: int(str(v).replace(",", "")) for k, v in zip(t["場合"], t.iloc[:, 1])}
    get = lambda k: next(v for key, v in op.items() if key.strip().startswith(k))
    one = sorted(((get("中央 ＋ " + lab) - get("ファイブフォース・中央"), lab) for lab, _ in ONE_BY_ONE))
    top = "、".join(f"{lab}（{d:+,} 億円）" for d, lab in one[:4])
    return f"""
**読み方**
- **5 つの力を中央で入れるだけで、2030 年度の営業利益は {get('⑩ の基本線'):,} 億円 → {get('ファイブフォース・中央'):,} 億円**（モデル）。
  中央では、市場の構成の変化はマツダの計画（HEV 4 車種・自社 EV）が吸収する前提なので、効いているのは **部品・原材料の上昇、新規参入による台数の減少、価格の圧力** です。
- 中央からさらに 1 つずつ強めると、大きい順に {top}。
  **一番効くのは「部品・原材料」と「HEV・自社 EV の投入の遅れ」** です。新しいモビリティは 2030 年までは小さく、2035 年に向けて効いてきます。
- **電動化が速いとマツダには逆風、遅いと追い風**：HEV を計画どおり 4 車種そろえても、BEV の品ぞろえが弱い分だけ、速い電動化は台数を減らします。投入が遅れると、その差がさらに開きます。
- **逆風が重なると {get('逆風が重なる'):,} 億円**、追い風なら {get('追い風'):,} 億円。
  **「会社見通しで横ばい」は、5 つの力が中央より弱いときにやっと届く線** です。
"""


IMPACT = """
#### これまでの検証は、どう変わったか
| 検証 | ファイブフォースを入れると（筆者の実行、seed 0） | 結論 |
|---|---|---|
| ② もしも | 1975 年の解雇 0.86・5 チャネル 1.02・DevOps を先に 1.04 は、どの場合でもほぼ同じ。**「ずっと短期の利益だけ」だけが、史実の環境 0.51 → 逆風が重なる場合 −0.13** と崩れる | **過去の判断についての結論は変わらない**。育成・MBD・DevOps を削る方針は、外の力が強いほど致命的になる |
| ⑤ 別の歴史 | 別の歴史 30 本に 5 つの力のくじを足すと、平均は 史実の方針 0.92 → 0.90、史実だけで鍛えた方針 1.05 → 1.03、別の歴史でも鍛えた方針 1.12 → 1.10。最悪は 0.96 → 0.95、1.04 → 1.02 | **頑健さの順位は変わらない**。別の歴史でも鍛えた方針は、5 つの力を足しても最悪で 1.0 を割らない |
| ⑩ 2030 プラン | プランと今のままの差は、基本線 +91 億円 → 中央 +80 → 逆風 +57 億円。未来への備えの比（1.07〜1.08）とリードタイム（20.2 → 18.6 か月）は変わらない | **打ち手の向きは変わらない**が、利益を守る力は小さい。利益を左右するのは **HEV・自社 EV を遅らせないこと（品ぞろえ）と部品の費用** で、ここが新しく一番効く打ち手として加わる |
| ⑪ 入れる順番 | 中央と追い風では順番の答えは同じ（条件つきの最上位は B・A・C・D）。**逆風が重なる場合だけ、人と組織（D）が先頭に来る**（条件つきの最上位 D・B・A・C）。安全の条件で失う点数は 0.002〜0.003 のまま | **「安全と法規適合が先」は変えなくてよい**。外の力が強い未来ほど、人の DevOps（学び直し・異動）を早く始める価値が上がる |
"""


CAVEATS = """
**注意**
- 2030 年の構成・参入・モビリティ・価格・部品の大きさは、公表の事実から筆者が置いた仮定で、予測ではありません。表の値を変えて回してください。
- マツダの品ぞろえの強さ（0〜1）は、車種の数と方式から読んだ値です。地域ごとの売れ方の違い（たとえば中国の長安との EV）は、平均で丸めています。
- 新しいモビリティは「個人の購入が減る」側だけでなく、レンタカー・カーシェア・ロボタクシーの車両として「法人に売る」側もあります。ここでは差し引きの小さな減少と、フリート向けの値引きとして入れています。
- レアアースの途絶は 2028 年に 1 年と置いた例です。実際には、輸出管理の停止は 2027 年 1 月 10 日まで延長されたところで、その先は決まっていません。
"""


def sources_md() -> str:
    return "\n".join(f"- [{t}]({u})" for t, u in SRC.values())
