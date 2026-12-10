# -*- coding: utf-8 -*-
"""マツダの人材ポートフォリオを 1970〜2035 年まで 1 年きざみで動かす簡易シミュレータ（システムダイナミクス）。

ねらい：危機（オイルショック・バブル崩壊・リーマンショック・CASE）のたびに、組織と人の施策（雇用を守るか・育てるか・
採るか・絞るか・デジタル化するか・学習ループを回すか・協業するか）を変えると、会社の稼ぐ力・人と組織の健全さ・
次の時代への備えがどう変わるかを、同じ物差しで比べる。

!!! 数値はすべてモデルの仮定です。マツダの実データではありません。!!!
史実の出来事（年・人数など）は出典付きで EVENTS / ANCHORS に置き、グラフに目印として重ねるだけに使います。
モデルの形（どの力が何に効くか）は、公開資料から読み取った因果を単純化したものです（README の「出典」）。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

YEARS = np.arange(1970, 2036)
T0, T1 = int(YEARS[0]), int(YEARS[-1])

# ---------------------------------------------------------------- 時代（施策を決める単位）
ERAS = [
    ("E1", "1970s ロータリーとオイルショック", 1970, 1979),
    ("E2", "1980s フォード提携と拡大（バブル）", 1980, 1990),
    ("E3", "1990s バブル崩壊とフォード傘下", 1991, 2001),
    ("E4", "2000s Zoom-Zoom・モノ造り革新・リーマン", 2002, 2010),
    ("E5", "2010s SKYACTIV と MBD", 2011, 2019),
    ("E6", "2020s CASE・電動化・SDV の入口", 2020, 2026),
    ("E7", "2027-35 SDV・自動運転（未来）", 2027, 2035),
]
ERA_KEYS = [e[0] for e in ERAS]


def era_of(year: int) -> int:
    for i, (_, _, a, b) in enumerate(ERAS):
        if a <= year <= b:
            return i
    return len(ERAS) - 1


# ---------------------------------------------------------------- 人材プール
POOLS = ["ME", "MFG", "SALES", "DIG", "SW"]
POOL_JA = {
    "ME": "機械・エンジン設計",
    "MFG": "ものづくり・生産技術",
    "SALES": "販売・サービス",
    "DIG": "MBD・CAE・デジタル",
    "SW": "ソフト・電子・AI",
}
POOL_COLOR = {"ME": "#4c78a8", "MFG": "#72b7b2", "SALES": "#f2a541", "DIG": "#b279a2", "SW": "#e45756"}
ENG = ["ME", "MFG", "DIG", "SW"]           # 開発・生産の仕事を分け合う 4 プール

# ---------------------------------------------------------------- 施策（レバー）
LEVERS = ["keep", "learn", "hire", "focus", "digital", "loop", "ally"]
LEVER_JA = {
    "keep": "雇用を守って人を動かす（出向・配置転換）",
    "learn": "育成・リスキリングへの投資",
    "hire": "キャリア採用（デジタル・ソフト人材）",
    "focus": "選択と集中（車種・チャネルを絞る）",
    "digital": "MBD・一括企画・共通化への投資",
    "loop": "DevOps（学習ループ・OTA・現場データ）",
    "ally": "協業（フォード・トヨタ・長安など）",
}
LEVER_SHORT = {"keep": "雇用維持", "learn": "育成", "hire": "採用", "focus": "集中",
               "digital": "MBD・共通化", "loop": "DevOps", "ally": "協業"}

# 史実の読み（筆者の解釈。0〜1 の強さ）。根拠は README の「史実の読み方」。
HISTORY = {
    #        keep learn hire focus digital loop ally
    "E1": [0.95, 0.30, 0.05, 0.30, 0.05, 0.10, 0.30],   # 1975 オールマツダ出向・解雇なし、ロータリーに賭ける、1979 フォード 25%
    "E2": [0.85, 0.30, 0.15, 0.10, 0.15, 0.15, 0.30],   # 1989 5 チャネル（拡大）、デジタル化は 1990 年から
    "E3": [0.60, 0.20, 0.10, 0.55, 0.35, 0.15, 0.85],   # 1996 フォード 33.4%、2001 早期退職 1,800 人、MDI
    "E4": [0.75, 0.40, 0.15, 0.90, 0.60, 0.25, 0.50],   # 2006 モノ造り革新・一括企画、HV を自社開発せず ICE に集中
    "E5": [0.85, 0.50, 0.25, 0.90, 0.85, 0.35, 0.50],   # SKYACTIV、MBD 講座（広島大と 900 人）、2017 トヨタ・EVCAS
    "E6": [0.85, 0.60, 0.50, 0.80, 0.85, 0.45, 0.75],   # 65 歳定年延長、e-MAZDA 300 人、AI 道場→MAX、ライトアセット
    "E7": [0.85, 0.60, 0.50, 0.80, 0.85, 0.50, 0.80],   # 未来：いまの延長（仮定）
}

# ---------------------------------------------------------------- 外部環境（仮定）
# 需要：世界販売のおおよその規模感（千台）。公開値に近い年を通るように手で置いた折れ線。シナリオの「ショック」は別に掛ける。
_DEM = {1970: 430, 1973: 740, 1975: 640, 1979: 970, 1985: 1150, 1990: 1420, 1993: 1150, 1996: 1000,
        2001: 950, 2005: 1200, 2007: 1360, 2009: 1200, 2012: 1250, 2017: 1600, 2019: 1450, 2020: 1250,
        2023: 1240, 2025: 1150, 2026: 1240, 2035: 1240}   # 2026 年度以降は横ばい（仮定。会社は「数ではなく選ばれる理由で勝つ」）

# 開発・生産の仕事に要る能力の構成（ME, MFG, DIG, SW）。CASE で SW が増える（仮定）。
_MIX = {1970: [0.36, 0.60, 0.02, 0.02], 1990: [0.34, 0.56, 0.06, 0.04], 2005: [0.31, 0.51, 0.11, 0.07],
        2015: [0.27, 0.46, 0.16, 0.11], 2025: [0.21, 0.40, 0.18, 0.21], 2035: [0.15, 0.35, 0.18, 0.32]}


def _interp(table: dict, years=YEARS) -> np.ndarray:
    ks = sorted(table)
    vals = np.array([table[k] for k in ks], dtype=float)
    if vals.ndim == 1:
        return np.interp(years, ks, vals)
    return np.stack([np.interp(years, ks, vals[:, j]) for j in range(vals.shape[1])], axis=1)


DEMAND = _interp(_DEM)          # 千台
# 生産性の自然な伸び（1970=1）：70〜80 年代は日本の自動車産業全体で大きく伸びた（仮定）
PROD_TREND = _interp({1970: 1.0, 1990: 2.0, 2035: 2.4})
# 1 台あたりの複雑さ（電子化・安全・環境規制で増える。仮定）
COMPLEX = _interp({1970: 1.0, 1990: 1.0, 2035: 1.6})
MIX = _interp(_MIX)             # (年, 4)

# 危機（史実の出来事）。kind: 需要ショック・技術ショック。size は仮定。
SHOCKS = [
    dict(year=1974, name="第1次オイルショック＋ロータリーの燃費問題", demand=-0.22, tech=0.25, dur=2),
    dict(year=1979, name="第2次オイルショック", demand=-0.05, tech=0.05, dur=1),
    dict(year=1992, name="バブル崩壊・円高", demand=-0.18, tech=0.05, dur=4, fx=-0.06),
    dict(year=2008, name="リーマンショック・円高", demand=-0.17, tech=0.05, dur=2, fx=-0.15),
    dict(year=2020, name="コロナ・半導体不足", demand=-0.12, tech=0.10, dur=2),
    dict(year=2025, name="米国関税", demand=-0.06, tech=0.00, dur=1),
]
# CASE の技術ショック：ソフトと電子の比重が増えたことは MIX に入れてある。ここではソフト価値（出荷後に OTA で積み上がる価値）を始める年。
SDV_START = 2022


@dataclass
class World:
    """外部環境 1 本分。seed を変えると「起こりうる別の歴史」（ショックの時期・大きさ）を作る。"""
    demand: np.ndarray
    mix: np.ndarray
    shocks: list
    label: str = "史実の環境"
    smooth_cal: bool = False      # 別の歴史では、実績の補正を 7 年の移動平均にならして使う（史実の危機の形を持ち込まない）


def history_world() -> World:
    return World(DEMAND.copy(), MIX.copy(), [dict(s) for s in SHOCKS])


def random_world(seed: int) -> World:
    """ショックの時期を ±3 年、大きさを ×0.6〜1.6 で揺らし、2027 年以降に未知の危機を 1〜2 回足す。"""
    rng = np.random.default_rng(seed)
    shocks = []
    for s in SHOCKS:
        s = dict(s)
        s["year"] = int(np.clip(s["year"] + rng.integers(-3, 4), T0 + 1, T1))
        s["demand"] *= rng.uniform(0.6, 1.6)
        s["tech"] *= rng.uniform(0.6, 1.6)
        shocks.append(s)
    for _ in range(rng.integers(1, 3)):
        shocks.append(dict(year=int(rng.integers(2027, 2035)), name="未知の危機", demand=-rng.uniform(0.08, 0.25),
                           tech=rng.uniform(0.0, 0.2), dur=int(rng.integers(1, 4))))
    trend = DEMAND * np.exp(np.cumsum(rng.normal(0, 0.015, len(YEARS))))
    mix = MIX.copy()
    if seed % 3 == 0:   # SDV 化が早く進む未来
        mix[YEARS >= 2025] = _interp({2025: [0.18, 0.38, 0.19, 0.25], 2035: [0.11, 0.31, 0.18, 0.40]})[YEARS >= 2025]
    return World(trend, mix, shocks, label=f"別の歴史 seed={seed}", smooth_cal=True)


# ---------------------------------------------------------------- 方針（7 時代 × 7 レバー）
@dataclass
class Policy:
    x: np.ndarray = field(default_factory=lambda: np.array([HISTORY[k] for k in ERA_KEYS], dtype=float))
    name: str = "史実（筆者の読み）"
    yearly: dict | None = None      # 年ごとの上書き {年: [7 つのつまみ]}（打ち手を入れる順番を試すとき用）

    def lever(self, era: int, name: str) -> float:
        return float(self.x[era, LEVERS.index(name)])

    def copy(self, name=None) -> "Policy":
        return Policy(self.x.copy(), name or self.name, dict(self.yearly) if self.yearly else None)

    @staticmethod
    def from_flat(v, name="最適化") -> "Policy":
        return Policy(np.clip(np.asarray(v, float).reshape(len(ERAS), len(LEVERS)), 0, 1), name)


def history_policy() -> Policy:
    return Policy()


# 「もしも」のシナリオ（反実仮想）
def whatif(kind: str) -> Policy:
    p = history_policy()
    if kind == "1975 年に解雇していたら":
        p.x[0, 0] = 0.05
    elif kind == "5 チャネルに広げなかったら":
        p.x[1, 3] = 0.6
    elif kind == "リーマンで開発投資を止めていたら":
        p.x[3, 4], p.x[3, 1] = 0.15, 0.15
    elif kind == "SDV をすべて自前でやったら":
        p.x[5:, 6] = 0.1
    elif kind == "DevOps を 2011 年から先に回していたら":
        p.x[4:, 5] = 0.85
        p.x[4:, 2] = 0.45
    elif kind == "ずっと短期の利益だけを見ていたら":
        p.x[:, 0], p.x[:, 1], p.x[:, 4], p.x[:, 5] = 0.1, 0.1, 0.15, 0.1
    p.name = kind
    return p


WHATIFS = ["1975 年に解雇していたら", "5 チャネルに広げなかったら", "リーマンで開発投資を止めていたら",
           "SDV をすべて自前でやったら", "DevOps を 2011 年から先に回していたら", "ずっと短期の利益だけを見ていたら"]


# ---------------------------------------------------------------- シミュレーション本体
# 係数（すべて仮定）。ひと目で追えるように 1 か所に置く。
P = dict(
    wage0=1.1, wage_g=0.038,          # 1 人あたり人件費（1970 年 百万円）と年の伸び（名目）
    cm=0.18,                          # 売上高に対する限界利益の割合（1 台あたり売上高は実績から。公表値版で営業利益の実績 30 年分との差が最小になる値。前の版は 0.16）
    load=48.0,                        # 千台あたりに要る開発・生産の人（人/千台）…1970 の基準
    sales_ratio=0.10,                 # 販売・サービスの人の比率（集中が低いと増える）
    attr=0.035,                       # 自然離職・定年（年）
    cost_model="published",           # "published"＝研究開発費・減価償却費・給与・関税の公表値を使う / "old"＝前の版（比率の仮定）
    pay_share=0.30, of2=0.08,         # 公表値版：P&L に出る人件費の割合、その他の固定費（需要から見た売上高に対する割合）。較正で決める
    other_fixed=0.66,                 # （cm と一緒に、営業利益の実績 30 年分との二乗誤差が最小になる組を格子探索で選んだ）                 # 人件費以外の固定費（売上総利益に対する割合の基準）
)


def _shock_factor(world: World, year: int):
    d, t, f = 0.0, 0.0, 0.0
    for s in world.shocks:
        k = year - s["year"]
        if 0 <= k < s["dur"] + 2:
            w = 1.0 if k < s["dur"] else (0.5 if k == s["dur"] else 0.2)   # 回復は 2 年かけて
            d += s["demand"] * w
            t += s.get("tech", 0.0) * w
            f += s.get("fx", 0.0) * w
    return d, t, f


# ---------------------------------------------------------------- 実績値（決算資料・有価証券報告書。出典は README）
import csv as _csv
from pathlib import Path as _Path

ACTUAL_COLS = ["revenue_bn", "op_bn", "net_bn", "global_sales_k", "emp_single", "emp_consol", "rd_bn"]


def _load_actuals():
    out = {k: np.full(len(YEARS), np.nan) for k in ACTUAL_COLS}
    meta = {}
    path = _Path(__file__).resolve().parent / "data" / "actuals.csv"
    for r in _csv.DictReader(open(path, encoding="utf-8")):
        y = int(r["year"])
        if T0 <= y <= T1:
            i = y - T0
            for k in ACTUAL_COLS:
                if r[k].strip():
                    out[k][i] = float(r[k])
            meta[y] = r
    return out, meta


ACTUAL, ACTUAL_META = _load_actuals()


# モデルの年 y ＝ y 年 4 月〜y+1 年 3 月の年度（1984 年までは y 年 10 月期）。

# 較正（calibrate() が埋める）。史実の方針・史実の環境で回すと、販売台数・売上高・営業利益・単体の従業員数が
# 実績値をそのまま通るように、年ごとの補正をかける。施策を変えたときの「差」だけがモデルの計算になる。
CAL = {"vol_mult": np.ones(len(YEARS)), "head_mult": np.ones(len(YEARS)),
       "rev_unit": 0.6 * 1.031 ** (YEARS - T0), "resid": np.zeros(len(YEARS)), "on": False}


def _interp_known(vals, mask, log=False, left=None, right=None):
    x = YEARS[mask]
    v = np.log(vals[mask]) if log else vals[mask]
    out = np.interp(YEARS, x, v, left=v[0] if left is None else left, right=v[-1] if right is None else right)
    return np.exp(out) if log else out


def _smooth(a, k=7):
    pad = np.pad(a, k // 2, mode="edge")
    return np.convolve(pad, np.ones(k) / k, mode="valid")


# ---------------------------------------------------------------- 費用の公表値（data/costs.csv。出典は 1 行ごと）
COST_COLS = ["rd_bn", "da_bn", "capex_bn", "cogs_bn", "sga_bn", "salaries_sga_bn", "avg_salary_m", "tariff_bn"]


def _load_costs():
    out = {k: np.full(len(YEARS), np.nan) for k in COST_COLS}
    path = _Path(__file__).resolve().parent / "data" / "costs.csv"
    for r in _csv.DictReader(open(path, encoding="utf-8")):
        y = int(r["year"])
        if T0 <= y <= T1:
            for k in COST_COLS:
                if r[k].strip():
                    out[k][y - T0] = float(r[k])
    return out


COSTS = _load_costs()
# 研究開発費は costs.csv を優先し、actuals.csv の値で補う
ACTUAL["rd_bn"] = np.where(np.isnan(COSTS["rd_bn"]), ACTUAL["rd_bn"], COSTS["rd_bn"])

# 公表値が無い年の置き方（仮定）
RD_RATIO_ASSUMED = {1970: 0.030, 1990: 0.040, 2001: 0.040, 2027: 0.033, 2035: 0.033}   # 研究開発費 / 売上高（2027 年度以降は直近の 3.3% のまま）
DA_RATIO_ASSUMED = {1970: 0.020, 2001: 0.016, 2027: 0.025, 2035: 0.025}                # 減価償却費 / 売上高
SALARY_ASSUMED = {1970: 0.9, 1980: 3.0, 1990: 5.0, 2000: 6.0, 2035: 8.0}               # 平均年間給与（百万円）
LOADED = 1.2      # 1 人あたりの人件費 ＝ 平均年間給与 × 1.2（法定福利・退職給付。仮定）


def _ratio_series(num, assumed):
    rev = ACTUAL["revenue_bn"]
    r = np.full(len(YEARS), np.nan)
    known = ~np.isnan(num) & ~np.isnan(rev)
    r[known] = num[known] / rev[known]
    m = known.copy()
    for y, v in assumed.items():
        i = y - T0
        if not known[i]:
            r[i], m[i] = v, True
    return _interp_known(r, m), known


RD_RATIO_SERIES, RD_KNOWN = _ratio_series(ACTUAL["rd_bn"], RD_RATIO_ASSUMED)
DA_RATIO_SERIES, DA_KNOWN = _ratio_series(COSTS["da_bn"], DA_RATIO_ASSUMED)
_sal = COSTS["avg_salary_m"].copy()
_m = ~np.isnan(_sal)
for _y, _v in SALARY_ASSUMED.items():
    if not _m[_y - T0]:
        _sal[_y - T0], _m[_y - T0] = _v, True
SALARY_SERIES = _interp_known(_sal, _m)        # 百万円（2016〜2025 年度は有報の実績）
TARIFF = np.nan_to_num(COSTS["tariff_bn"])     # 公表された関税の減益（十億円）
TARIFF[YEARS > 2025] = TARIFF[2025 - T0]      # 2026 年度以降も同じ額が続くと置く（仮定）


# 会社の見通し（2027 年 3 月期 ＝ モデルの 2026 年度）。実績のように較正の的にする。出典：Car Watch 2026-05（マツダ決算）
GUIDANCE = {2026: dict(global_sales_k=1324.0, revenue_bn=5500.0, op_bn=150.0)}
GUIDANCE_SOURCE = "マツダ 2026 年 3 月期決算の 2027 年 3 月期見通し（グローバル販売 132.4 万台・売上高 5.5 兆円・営業利益 1,500 億円）"
FUTURE = dict(unit_growth=0.0)    # 2027 年度以降、1 台あたり売上高は実質横ばい（値上げは原価・物価の上昇で相殺されると置く。仮定）


def _targets() -> dict:
    t = {k: v.copy() for k, v in ACTUAL.items()}
    for y, g in GUIDANCE.items():
        for k, v in g.items():
            t[k][y - T0] = v
    return t


def calibrate(iters: int = 5):
    """史実の方針・史実の環境のシミュレーションを、実績値に合わせる年ごとの補正を求める。"""
    A = _targets()
    CAL.update(vol_mult=np.ones(len(YEARS)), head_mult=np.ones(len(YEARS)), resid=np.zeros(len(YEARS)), on=False)
    vm_known = ~np.isnan(A["global_sales_k"])
    hm_known = ~np.isnan(ACTUAL["emp_single"])
    for _ in range(iters):
        r = simulate(history_policy(), history_world(), _raw=True)
        # 販売台数：実績のある 2006 年以降は実績に合わせる。2001 年以前は補正なし（実績を集められていない）
        ratio = np.where(vm_known, A["global_sales_k"] / np.maximum(r["vol"], 1e-9), np.nan)
        m = np.full(len(YEARS), np.nan)
        m[vm_known] = CAL["vol_mult"][vm_known] * ratio[vm_known]
        m[YEARS <= 2001] = 1.0
        known = ~np.isnan(m)
        CAL["vol_mult"] = _interp_known(m, known, log=True)
        # 単体の従業員数
        tot = sum(r["pools"][p] for p in POOLS)
        h = np.full(len(YEARS), np.nan)
        h[hm_known] = CAL["head_mult"][hm_known] * ACTUAL["emp_single"][hm_known] / 1000 / np.maximum(tot[hm_known], 1e-9)
        CAL["head_mult"] = _interp_known(h, hm_known, log=True)
        # 1 台あたり売上高（百万円）＝ 売上高 / 台数
        rk = ~np.isnan(A["revenue_bn"])
        unit = np.full(len(YEARS), np.nan)
        unit[rk] = CAL["rev_unit"][rk] * A["revenue_bn"][rk] / np.maximum(r["revenue"][rk], 1e-9)
        last = int(np.where(rk)[0][-1])
        u = _interp_known(unit, rk, log=True)
        u[last + 1:] = unit[last] * (1 + FUTURE["unit_growth"]) ** np.arange(1, len(YEARS) - last)   # 見通しの翌年度からは FUTURE["unit_growth"] で伸ばす（基本は 0）
        CAL["rev_unit"] = u
    # 見通しの翌年度から：史実の方針のまま進めたときの台数は「需要 × 見通しの年の比」で横ばいにそろえる。
    # モデルの中の競争力の伸び（成熟度など）は、方針を変えたときの差としてだけ効かせる。
    r = simulate(history_policy(), history_world(), _raw=True)
    lv = int(np.where(vm_known | ~np.isnan(A["global_sales_k"]))[0][-1])
    share = r["vol"] / history_world().demand
    CAL["vol_mult"][lv + 1:] *= share[lv] / share[lv + 1:]
    r = simulate(history_policy(), history_world(), _raw=True)
    ok = ~np.isnan(A["op_bn"])
    res = np.full(len(YEARS), np.nan)
    res[ok] = A["op_bn"][ok] - r["profit_raw"][ok]
    res[0] = 0.0                                      # 1970 年は補正なし
    last = int(np.where(ok)[0][-1])
    # 見通しの翌年度から：史実の方針のままなら営業利益は見通しの水準で横ばい（実質）にそろえる。
    # モデルの中の伸び（成熟度・暗黙知など）は、方針を変えたときの差としてだけ効かせる。
    res[last + 1:] = res[last] - (r["profit_raw"][last + 1:] - r["profit_raw"][last])
    CAL["resid"] = _interp_known(res, ~np.isnan(res))
    CAL["on"] = True
    _REF.clear()


def simulate(policy: Policy | None = None, world: World | None = None, record: bool = True,
             _raw: bool = False) -> dict:
    policy = policy or history_policy()
    world = world or history_world()
    n = len(YEARS)
    # 1970 年の初期人員（千人。仮定）：ME 4.5, MFG 22.5, SALES 3.0, DIG 0.3, SW 0.2 → 30.5 千人
    N = {"ME": 4.5, "MFG": 22.5, "SALES": 3.0, "DIG": 0.3, "SW": 0.2}
    K = 1.0          # 暗黙知・すり合わせ力（知識資本。1970=1）
    E = 0.70         # エンゲージメント・信頼（0〜1）
    Md = 0.05        # デジタル成熟度（MBD・共通化）
    Ml = 0.05        # DevOps 成熟度（学習ループ）
    cash = 40.0      # 手元資金（十億円。仮定）
    soft_base = 0.0  # 出荷後にソフトで価値を足せる台数（千台、2022〜）
    rec = {k: np.zeros(n) for k in ["vol", "profit", "fit", "E", "K", "Md", "Ml", "cash", "layoff", "hired",
                                     "reskilled", "lead", "deploy", "cfr", "mttr", "soft", "train_cost", "excess",
                                     "need_total", "ready"]}
    pools = {p: np.zeros(n) for p in POOLS}
    need_rec = {p: np.zeros(n) for p in ENG}
    layoffs_total, distress_years = 0.0, 0
    vmul, hmul, resid = CAL["vol_mult"], CAL["head_mult"], CAL["resid"]
    if world.smooth_cal:
        vmul, resid = np.exp(_smooth(np.log(vmul))), _smooth(resid)
    if _raw:
        resid = np.zeros(n)
    rec["profit_raw"], rec["revenue"] = np.zeros(n), np.zeros(n)
    for i, y in enumerate(YEARS):
        e = era_of(int(y))
        L = {k: policy.lever(e, k) for k in LEVERS}
        if policy.yearly and int(y) in policy.yearly:
            L = dict(zip(LEVERS, map(float, policy.yearly[int(y)])))
        dshock, tshock, fx = _shock_factor(world, int(y))
        mix = world.mix[i].copy()
        # ロータリー燃費問題のような技術ショック：今の得意技が急に古くなる → ME の要求が揺れ、DIG/SW へ寄る
        mix = mix * np.array([1 + tshock * 0.3, 1, 1 + tshock, 1 + tshock])
        mix /= mix.sum()
        # 協業で自前の仕事が減る（とくに SW・DIG）
        ally_cut = np.array([0.10, 0.05, 0.25, 0.45]) * L["ally"]
        mix_inhouse = mix * (1 - ally_cut)

        # ---- 需要と販売
        comp = 0.55 + 0.25 * K / (1 + 0.4 * K) + 0.20 * E + 0.15 * Md + (0.25 * Ml if y >= SDV_START else 0.05 * Ml)
        comp *= 1.0 - 0.10 * L["ally"] * (y >= 2015)   # 協業しすぎると「らしさ」が薄まる
        breadth = 1.0 + 0.25 * (1 - L["focus"])          # 車種・チャネルを広げると好況は売れる
        boom = 1.0 + dshock * (1.0 + 0.6 * (1 - L["focus"]))   # 広げていると落ち込みは深い
        redeploy_sales = 0.0
        vol = world.demand[i] * comp / 0.95 * breadth ** (0.5 if dshock >= 0 else 0.2) * max(boom, 0.3) * vmul[i]

        # ---- 仕事の量と、要る人
        prod = PROD_TREND[i] / COMPLEX[i] * (1 + 0.5 * Md) * (1 + 0.25 * Ml) * (1 + 0.15 * L["ally"])
        programs = 1.0 + 0.6 * (1 - L["focus"])          # 車種・派生が多いほど開発の仕事が増える
        need_eng = vol * P["load"] / 1000 * programs ** 0.5 / prod * hmul[i]   # 千人（hmul：単体の従業員数の実績に合わせる補正）
        need = {p: need_eng * mix_inhouse[j] / mix_inhouse.sum() * (1 - ally_cut[j] * 0.5) for j, p in enumerate(ENG)}
        need_sales = need_eng * P["sales_ratio"] * (1 + 0.8 * (1 - L["focus"]))

        # ---- 人の動き：自然減
        attr = P["attr"] * (1 + 1.5 * max(0, 0.6 - E))
        for p in POOLS:
            extra = 0.04 * (1 - Ml) * (p == "SW") * (y >= 2015)   # 学習ループの無い会社からソフト人材は出ていく
            N[p] *= 1 - attr - extra
        # ---- 余り：雇用を守る（出向・研修）か、減らすか
        excess = sum(max(0, N[p] - need[p]) for p in ENG) + max(0, N["SALES"] - need_sales)
        layoff = 0.0
        if excess > 0.02 * sum(N.values()):
            tot = sum(N.values())
            cut = min(excess * (1 - L["keep"]) * 0.7, 0.06 * tot)   # 1 年に減らせるのは 6% まで（早期退職・採用停止など）
            for p in POOLS:
                N[p] -= cut * N[p] / tot
            layoff = cut
            redeploy_sales = excess - cut     # 残した人は販売の応援・研修へ（1975 の出向）
        layoffs_total += layoff
        # ---- リスキリング：ME/MFG の余り・古くなった人 → DIG/SW の不足へ
        gap_new = max(0, need["DIG"] - N["DIG"]) + max(0, need["SW"] - N["SW"])
        slack = max(0, N["ME"] - need["ME"]) + max(0, N["MFG"] - need["MFG"]) + 0.3 * redeploy_sales
        rate = (0.03 + 0.20 * L["learn"]) * (0.5 + 0.5 * E) * (0.6 + 0.4 * min(K, 2) / 2)
        move = min(gap_new, slack * rate + 0.02 * L["learn"] * (N["ME"] + N["MFG"]))
        if move > 0:
            share_sw = max(0, need["SW"] - N["SW"]) / max(gap_new, 1e-9)
            src_me = N["ME"] / (N["ME"] + N["MFG"])
            N["ME"] -= move * src_me
            N["MFG"] -= move * (1 - src_me)
            N["SW"] += move * share_sw * 0.9      # 移った人は 1 年目は 9 割の力
            N["DIG"] += move * (1 - share_sw) * 0.9
        # ---- 採用：新卒で自然減を埋める＋キャリア採用で DIG/SW の不足を埋める
        hired, hired_ds = 0.0, 0.0
        scarcity = 1.0 + 3.0 * max(0, (1995 - y) / 25) + 1.5 * max(0, (y - 2012) / 23)   # デジタル・ソフト人材は、昔は市場に少なく、いまは奪い合い
        for p in POOLS:
            tgt = need[p] if p in need else need_sales
            short = max(0, tgt - N[p])
            if p in ("DIG", "SW"):
                h = short * (0.10 + 0.55 * L["hire"]) / scarcity ** 0.5
            else:
                h = short * 0.6 * (0.4 + 0.6 * (cash > 0))
            N[p] += h
            hired += h
            hired_ds += h if p in ("DIG", "SW") else 0.0
        # ---- 能力の合い具合（要る能力を、いる人でどれだけ満たせるか）
        cap = {p: N[p] * (1 + 0.3 * K / (1 + K)) for p in ENG}
        tot_need = sum(need.values())
        fit = sum(min(cap[p], need[p]) for p in ENG) / max(tot_need, 1e-9)
        idle = sum(max(0, N[p] - need[p]) for p in ENG) + max(0, N["SALES"] - need_sales)

        # ---- 知識・エンゲージメント・成熟度
        engN = sum(N[p] for p in ENG)
        K += 0.03 * (1 + 0.6 * Ml + 0.4 * L["learn"]) * min(fit, 1) - 0.025 * K - 1.6 * layoff / max(engN, 1) * K
        K -= 0.5 * hired_ds / max(engN, 1) * K     # 外から来た人がなじむまでは、すり合わせ力が薄まる
        K = max(K, 0.2)
        tgt = 0.42 + 0.20 * L["learn"] + 0.15 * Ml + 0.08 * L["keep"] + 0.05 * L["focus"]
        E += 0.25 * (tgt - E) + 0.05 * (dshock < 0) * (L["keep"] - 0.5) \
             - 1.6 * layoff / max(sum(N.values()), 1) - 0.06 * max(0, 1 - fit)
        E = float(np.clip(E, 0.2, 0.95))
        dig_share = N["DIG"] / max(engN, 1e-9)
        sw_share = N["SW"] / max(engN, 1e-9)
        Md += 0.12 * L["digital"] * min(1, dig_share / 0.12) * (1 - Md) - 0.02 * Md
        Ml += 0.10 * L["loop"] * min(1, (sw_share + dig_share) / 0.30) * (0.5 + 0.5 * E) * (1 - Ml) * (1 + Md) - 0.02 * Ml
        Md, Ml = float(np.clip(Md, 0, 1)), float(np.clip(Ml, 0, 1))

        # ---- お金（十億円）
        if P["cost_model"] == "published":
            wage = SALARY_SERIES[i] * LOADED     # 百万円 / 人（千人 × 百万円 ＝ 十億円）
        else:
            wage = P["wage0"] * (1 + P["wage_g"]) ** (y - T0)
        payroll = sum(N.values()) * wage
        margin0 = CAL["rev_unit"][i] * P["cm"] * (0.8 + 0.25 * min(fit, 1.05) + 0.1 * K / (1 + K))   # 1 台あたり限界利益
        margin = margin0 * (1 + fx)     # 円高は 1 台あたりの利益を削る
        gross = vol * margin
        other = vol * margin0 * P["other_fixed"] * (1 + 0.18 * (1 - L["focus"])) * (1 - 0.10 * L["ally"])
        # 固定費は好況の需要に合わせて積み上がるので、落ち込むと重い（損益分岐点が上がる）
        other = max(other, world.demand[i] * margin0 * P["other_fixed"] * (1 + 0.18 * (1 - L["focus"])) * 0.9)
        train = payroll * 0.05 * L["learn"]
        hire_cost = hired * wage * 0.4 + layoff * wage * 1.5        # 採用費・退職金
        invest = gross * (0.03 * L["digital"] + 0.03 * L["loop"]) * (1 - 0.3 * L["ally"])
        soft = 0.0
        if y >= SDV_START:
            soft_base = soft_base * 0.88 + vol
            soft = soft_base * 0.012 * Ml ** 1.5 * margin   # 出荷後にソフト更新で積み上がる価値
            soft -= vol * margin * 0.04 * max(0, 0.5 - Ml)  # 学習ループが弱いと不具合対応の費用
        if P["cost_model"] == "published":
            # 公表値版：研究開発費（売上高比の実績）、減価償却費（固定）、その他の固定費（需要から見た売上高に比例）、関税
            rev_now = vol * CAL["rev_unit"][i]
            rev_ref = max(world.demand[i], vol) * CAL["rev_unit"][i]
            rd_cost = RD_RATIO_SERIES[i] * rev_now * (1 + 0.15 * (L["digital"] - HISTORY[ERA_KEYS[e]][4]))
            da_cost = DA_RATIO_SERIES[i] * rev_ref
            other = P["of2"] * rev_ref * (1 + 0.18 * (1 - L["focus"])) * (1 - 0.10 * L["ally"])
            profit_raw = gross - payroll * P["pay_share"] - rd_cost - da_cost - other - train - hire_cost - invest + soft - TARIFF[i]
        else:
            profit_raw = gross - payroll * 0.55 - other - train - hire_cost - invest + soft   # 人件費は一部を原価側に含む
        profit = profit_raw + resid[i]        # 史実では営業利益の実績そのものになる
        revenue = vol * CAL["rev_unit"][i] * (1 + 0.5 * fx)
        cash += profit * 0.5 - 0.06 * max(cash, 0)   # 残りは配当・設備へ
        if cash < -0.15 * gross:   # 借りられる範囲を超えて資金が尽きかけた
            distress_years += 1

        # ---- DevOps の指標（DORA 風。仮定の換算）
        lead = 48 * (1 - 0.45 * Md) * (1 - 0.55 * Ml) * (1 + 0.3 * (1 - fit))    # 企画から量産・配信まで（月）
        deploy = 0.3 + 12 * Ml ** 2 if y >= 2015 else 0.2 + Ml                 # 年に何回、価値を届け直せるか
        cfr = 0.30 * (1 - 0.6 * Ml) * (1 - 0.3 * Md) * (1 + 0.5 * max(0, 1 - fit))   # 変更の失敗率
        mttr = 18 * (1 - 0.8 * Ml) * (1 - 0.2 * Md)                               # 問題から復旧まで（月）
        ready = min(1, fit) * (0.3 + 0.35 * Md + 0.35 * Ml) * (0.7 + 0.3 * E)

        rec["profit_raw"][i], rec["revenue"][i] = profit_raw, revenue
        if record or _raw:
            for p in POOLS:
                pools[p][i] = N[p]
            for p in ENG:
                need_rec[p][i] = need[p]
            for k, v in dict(vol=vol, profit=profit, fit=fit, E=E, K=K, Md=Md, Ml=Ml, cash=cash, layoff=layoff,
                             hired=hired, reskilled=max(move, 0), lead=lead, deploy=deploy, cfr=cfr, mttr=mttr,
                             soft=soft, train_cost=train, excess=idle, need_total=tot_need + need_sales,
                             ready=ready).items():
                rec[k][i] = v
        else:
            rec["profit"][i], rec["E"][i], rec["K"][i], rec["layoff"][i], rec["ready"][i] = profit, E, K, layoff, ready
            rec["fit"][i] = fit
            rec["vol"][i] = vol
    rec.update(pools=pools, need=need_rec, layoffs_total=layoffs_total, distress_years=distress_years)
    rec["score"] = score(rec)
    return rec


# ---------------------------------------------------------------- 物差し（3 つ）
def score(r: dict) -> dict:
    disc = 0.96 ** (YEARS - T0)
    value = float(np.sum(r["profit"] * disc)) / 1000          # 割引した累積利益（兆円・仮定の単位）
    value -= 0.3 * r["distress_years"]                        # 資金が尽きかけた年は信用を失う
    people = float(np.mean(r["E"]) * 0.5 + np.mean(np.minimum(r["K"], 3)) / 3 * 0.3
                   + 0.2 * np.exp(-r["layoffs_total"] / 4))       # 人と組織の健全さ（0〜1）
    future = float(np.mean(r["ready"][YEARS >= 2030]))          # 2030〜35 の備え（0〜1）
    return dict(value=value, people=people, future=future)


_REF: dict = {}


def ref() -> dict:
    """史実（筆者の読み）の 3 つの物差し。点数はこれを 1.00 とした比で表す。"""
    if not _REF:
        _REF.update(simulate(history_policy(), history_world())["score"])
    return _REF


def combined(s: dict, w=(1.0, 1.0, 1.0)) -> float:
    """3 つの物差しを、史実＝1.00 の比にそろえてから重み付きで平均する（重みは人が決める）。史実はちょうど 1.00。"""
    r = ref()
    parts = [s["value"] / r["value"], s["people"] / r["people"], s["future"] / r["future"]]
    return float(np.dot(w, parts) / max(sum(w), 1e-9))


def eval_policy(policy: Policy, worlds=None, w=(1.0, 1.0, 1.0)) -> float:
    worlds = worlds or [history_world()]
    return float(np.mean([combined(simulate(policy, wd, record=False)["score"], w) for wd in worlds]))


# ---------------------------------------------------------------- 史実の目印（出典は README）
EVENTS = [
    (1967, "コスモスポーツ（ロータリー量産）"),
    (1973, "ルーチェ AP が米マスキー法の排ガス基準をクリア"),
    (1974, "米 EPA：ロータリー車の燃費が一般車より約 50% 悪いと公表"),
    (1975, "オールマツダ出向：販売会社へ延べ約 7,900 人（解雇せず）"),
    (1978, "昭和 53 年排ガス規制（NOx 0.25 g/km）・米 CAFE 開始"),
    (1979, "フォードが 25% 出資"),
    (1989, "5 チャネル体制（ユーノス・オートザム…）"),
    (1996, "フォード 33.4%、ウォレス社長"),
    (2000, "ミレニアムプラン：間接職 1,800 人の早期退職"),
    (2004, "MBD に着手"),
    (2006, "モノ造り革新・一括企画"),
    (2008, "リーマンショック。フォードは持株を 13% に"),
    (2012, "SKYACTIV 全面の CX-5"),
    (2016, "広島大と MBD 基礎講座（3 年で社員約 900 人）"),
    (2017, "トヨタと資本提携・EV C.A. Spirit"),
    (2020, "EU 95 g/km 規制：トヨタとプールして罰金を回避（業界の罰金 約 5.1 億ユーロ）"),
    (2022, "65 歳定年へ段階延長／2030 経営方針"),
    (2023, "e-MAZDA（23 本部から約 300 人）・社内公募を通年に"),
    (2024, "型式指定の認証試験で不正（5 試験・約 15 万台、2 車種を出荷停止）"),
    (2025, "MAX プロジェクト室（AI 道場から）・ライトアセット戦略"),
]
ANCHORS = {int(y): float(v) / 1000 for y, v in zip(YEARS, ACTUAL["emp_single"]) if not np.isnan(v)}   # 単体の従業員数（千人）


# ---------------------------------------------------------------- 時代ごとの「効き目」（感度）
def sensitivity(policy: Policy | None = None, w=(1.0, 1.0, 1.0), delta: float = 0.2, worlds=None) -> np.ndarray:
    """各時代・各レバーを ±delta 動かしたとき、まとめた点数がどれだけ変わるか（中心差分）。"""
    policy = policy or history_policy()
    base = policy.x
    out = np.zeros_like(base)
    for i in range(base.shape[0]):
        for j in range(base.shape[1]):
            up, dn = policy.copy(), policy.copy()
            up.x[i, j] = min(1, base[i, j] + delta)
            dn.x[i, j] = max(0, base[i, j] - delta)
            span = up.x[i, j] - dn.x[i, j]
            out[i, j] = (eval_policy(up, worlds, w) - eval_policy(dn, worlds, w)) / max(span, 1e-9)
    return out


calibrate()
