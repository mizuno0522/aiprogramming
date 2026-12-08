# -*- coding: utf-8 -*-
"""ロータリー発電エンジンの「台上試験」シミュレータ（教育用に単純化した 0 次元モデル）。

実機の値ではありません。考え方だけを次の公開資料から借りています。
  - 特開2023-078856（特許7750057）「ロータリーエンジン」マツダ:
      点火は BTDC 55° 以内。EGR 率が高いほど着火遅れが長くなるので、その分だけ点火を進角し、
      燃焼重心を ATDC 10〜30° の熱効率の高い位置に置く。
  - マツダ技報 No.40（2023）「新型ロータリーエンジン 8C 型の燃焼技術」:
      13B 型 → 8C 型で 圧縮比 10.0→11.9、ポート噴射→直噴、冷却 EGR の採用、点火プラグを L 側 1 本に。
      ユニット燃費は 13B 型比で最大 25% 向上。

モデルの流れ（1 回の「試験」= 1 つの運転点で燃費を測る）
  点火時期・EGR 率 → 着火遅れ・燃焼期間 → 燃焼重心 CA50
  → 図示熱効率（理論効率 × 燃焼位相の損失 − 冷却損失 − ポンプ損失） → 正味熱効率 → 燃料消費率 BSFC [g/kWh]
  さらに ノック・燃焼の不安定（COV）・計測のばらつき を足す。
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
LHV_KJ_PER_KG = 43_000.0          # ガソリンの低位発熱量（概数）
CA50_GOOD = (10.0, 30.0)          # 特許に書かれた「熱効率の高い」燃焼重心の範囲 [deg ATDC]
CA50_OPT = 16.0                   # このモデルで効率が最大になる燃焼重心
LIMITS = dict(pmax_bar=75, exhaust_c=850, cov_pct=5.0, egr_deposit_pct=22)
TWO_PLUG_COOL = 1.00             # 2 本点火（二段燃焼）は冷却損失が増える（S/V の分は寸法で別に効かせる）
SV_EXP = 1.0                     # 冷却損失 ∝ (S/V)^SV_EXP
LOAD_EXP = 1.0                   # 同じ出力での負荷 ∝ (排気量比)^LOAD_EXP
SPARK_RANGE = (0.0, 55.0)         # 点火時期 [deg BTDC]。特許の「BTDC 55° 以下」
EGR_RANGE = (0.0, 30.0)           # EGR 率 [%]

# ------------------------------------------------------------------ 運転点
# 発電専用エンジンなので、使う運転点は少数に限られる（技報: 走行負荷によらない発電機の運転マップ）。
# 回転数・負荷・重みはこのデモで決めた架空の値。
OPERATING_POINTS = {
    "低出力 (2300 rpm・負荷 40%)": dict(rpm=2300, load=0.40, weight=0.45),
    "中出力 (3500 rpm・負荷 65%)": dict(rpm=3500, load=0.65, weight=0.40),
    "高出力 (4700 rpm・負荷 90%)": dict(rpm=4700, load=0.90, weight=0.15),
}
DEFAULT_OP = "中出力 (3500 rpm・負荷 65%)"


# ------------------------------------------------------------------ エンジン仕様
@dataclass(frozen=True)
class Spec:
    """エンジンの仕様（ハードウェア）。13B 相当 → 8C 相当の 4 つの違いを切り替えられる。"""
    compression: float = 11.9      # 圧縮比
    direct_injection: bool = True  # 直噴（False ならポート噴射）
    cooled_egr: bool = True        # 冷却 EGR（False なら EGR なし）
    single_plug: bool = True       # 点火プラグ L 側 1 本（False なら L・T の 2 本）
    geometry: str = "8C"           # 寸法・排気量（"13B": R105・e15・幅80・2 ローター / "8C": R120・e17.5・幅76・1 ローター）
    name: str = "8C 相当"


# ------------------------------------------------------------------ 仕様の違い（そもそもの寸法・排気量）
# 技報の諸元。排気量 = 3√3·R·e·幅 × ローター数。
GEOMETRY = {
    "13B": dict(R=105.0, e=15.0, b=80.0, rotors=2, label="13B（R105・e15・幅80 mm・2 ローター 1308 cc）"),
    "8C": dict(R=120.0, e=17.5, b=76.0, rotors=1, label="8C（R120・e17.5・幅76 mm・1 ローター 830 cc）"),
}
for _g in GEOMETRY.values():
    _g["cc"] = 3 * math.sqrt(3) * _g["R"] * _g["e"] * _g["b"] * _g["rotors"] / 1000
# 上死点付近の燃焼室の表面積/体積（S/V）。rotor.py の燃焼室の形（上死点）から計算した値 [1/mm]。
# 大きいほど壁から熱が逃げやすい（冷却損失が増える）。13B は 8C より約 13% 大きい。
SV_AT_TDC = {"13B": 0.3104, "8C": 0.2754}


def effective_load(spec, p):
    """同じ発電出力（kW）を出すときの負荷。運転点の負荷は 8C（830 cc）基準なので、
    排気量の大きい 13B（1308 cc）では同じ出力でも負荷が下がる（＝ポンプ損失・機械損失の比率が増える）。"""
    return p["load"] * (GEOMETRY["8C"]["cc"] / GEOMETRY[spec.geometry]["cc"]) ** LOAD_EXP


SPEC_13B = Spec(compression=10.0, direct_injection=False, cooled_egr=False, single_plug=False, geometry="13B", name="13B 相当")
# 仕様差（寸法・排気量）をそろえた 13B 相当：8C の寸法で、技術だけ 13B のまま。改良 4 つの効果はこれと比べる
SPEC_13B_TECH_ON_8C = Spec(compression=10.0, direct_injection=False, cooled_egr=False, single_plug=False, geometry="8C",
                           name="8C の寸法に 13B の技術")
SPEC_8C = Spec(name="8C 相当")

SPEC_DIFF = {"寸法・排気量 13B → 8C": dict(geometry="8C")}   # 改良ではない「そもそもの仕様差」
CHANGES_13B_TO_8C = {
    "圧縮比 10.0 → 11.9": dict(compression=11.9),
    "ポート噴射 → 直噴": dict(direct_injection=True),
    "冷却 EGR を追加": dict(cooled_egr=True),
    "点火プラグ 2 本 → L 側 1 本": dict(single_plug=True),
}


# ------------------------------------------------------------------ 1 回の試験の結果
@dataclass
class Result:
    spark_btdc: float
    egr_pct: float
    ca50_atdc: float
    ign_delay_deg: float
    burn_deg: float
    eta_brake: float
    bsfc: float                 # 真の値（ばらつき無し）[g/kWh]
    bsfc_meas: float            # 台上で測った値（ばらつき込み）[g/kWh]
    knock: bool
    knock_index: float
    cov_imep_pct: float
    unstable: bool
    exhaust_c: float
    pmax_bar: float
    violations: list = field(default_factory=list)
    notes: list = field(default_factory=list)

    def as_dict(self):
        d = asdict(self)
        d["notes"] = " / ".join(self.notes)
        d["violations"] = " / ".join(self.violations)
        return d

    @property
    def ok(self):
        return not self.violations


def _op(op):
    return OPERATING_POINTS[op] if isinstance(op, str) else op


def _op_for(spec, op):
    p = _op(op)
    return p if spec.geometry == "8C" else dict(p, load=effective_load(spec, p))


def combustion(spec: Spec, spark_btdc: float, egr_pct: float, op=DEFAULT_OP):
    """着火遅れ・燃焼期間・燃焼重心 CA50 を返す（すべて偏心軸角度 deg）。"""
    p = _op_for(spec, op)
    e = egr_pct / 100.0 if spec.cooled_egr else 0.0
    # 着火遅れ: EGR で長くなる（特許の記述）。回転が上がると角度では長くなる。負荷が高いと短くなる。
    delay = 14.0 * (1 + 2.6 * e + 1.8 * e * e) * (p["rpm"] / 3500) ** 0.35 * (1.15 - 0.25 * p["load"])
    # 燃焼期間（10→90%）: EGR で遅くなる。L 側 1 本は 1 段の急速燃焼（技報）、2 本は T 側の二段燃焼で長め
    burn = 40.0 * (1 + 1.4 * e) * (1.0 if spec.single_plug else 1.12) * (p["rpm"] / 3500) ** 0.25
    if spec.direct_injection:
        burn *= 0.96
    ca50 = -spark_btdc + delay + 0.5 * burn
    return delay, burn, ca50, e


def evaluate(spec: Spec, spark_btdc: float, egr_pct: float, op=DEFAULT_OP, rng=None, noise=1.0, day_offset=0.0):
    """1 回の台上試験。rng を渡すと計測のばらつきが乗る（noise=0 で真値）。
    運転点は「発電機が求める回転数と出力」。13B の寸法なら同じ出力でも負荷が下がる（effective_load）。"""
    p = _op_for(spec, op)
    notes = []
    spark_btdc = float(np.clip(spark_btdc, *SPARK_RANGE))
    egr_pct = float(np.clip(egr_pct, *EGR_RANGE))
    if not spec.cooled_egr and egr_pct > 0:
        notes.append("この仕様は EGR なし（EGR 率は 0 として計算）")
    delay, burn, ca50, e = combustion(spec, spark_btdc, egr_pct, p)

    # --- 図示熱効率
    gamma = 1.30 + 0.08 * e                         # EGR で比熱比が少し上がる（希釈）
    eta_otto = 1 - spec.compression ** (1 - gamma)
    phase_loss = 0.00035 * (ca50 - CA50_OPT) ** 2 + 0.000006 * abs(ca50 - CA50_OPT) ** 3
    if ca50 < CA50_OPT:                             # 早すぎる燃焼は圧縮仕事と冷却損失が増える
        phase_loss *= 1.25
    phase_loss = min(phase_loss, 0.35)
    burn_loss = 0.0011 * (burn - 36)                # 燃焼が長いと等容度が下がる
    # 冷却損失: 燃焼室の S/V（寸法で決まる＝仕様差）と、1 段燃焼（点火プラグ L 側 1 本＝改良）で減る
    cool = 0.084 * (1 - 0.10 * e) * (SV_AT_TDC[spec.geometry] / SV_AT_TDC["8C"]) ** SV_EXP
    if not spec.single_plug:
        cool *= TWO_PLUG_COOL
    if spec.direct_injection:
        cool *= 0.93
    if spec.compression > 11:
        cool *= 1.04                                # 圧縮比を上げると燃焼室の面積比で少し不利
    eta_ind = eta_otto * (1 - phase_loss - burn_loss) - cool
    # --- ポンプ損失: 負荷が低いほど大きい。EGR で吸気が絞られにくくなり減る
    pump = 0.060 * (1 - p["load"]) ** 1.3 * (1 - 1.0 * e)
    # --- 機械損失: 回転で増える（技報: 可変油圧で低回転の機械抵抗を 14% 低減）
    fric = (0.055 + 0.015 * (p["rpm"] / 3500) ** 1.5) / (0.6 + 0.6 * p["load"])
    eta_b = max(0.05, eta_ind - pump - fric)

    # --- ノック: 圧縮比・負荷・早い燃焼重心で起きやすい。直噴の気化冷却と冷却 EGR で起きにくい
    ki = 8.0 * (spec.compression / 11.9) ** 3.2 * (0.55 + 0.6 * p["load"]) * math.exp(-(ca50 - 6.0) / 7.0)
    ki *= 0.62 if spec.direct_injection else 1.0
    ki *= (1 - 2.2 * e)
    ki *= 0.93 if spec.single_plug else 1.10   # 2 本だと T 側の点火が疑似ノックを生む（技報）
    knock = ki > 1.0
    if knock:
        notes.append("ノック発生（この点火時期は使えない）")

    # --- 燃焼の安定性（図示平均有効圧の変動率 COV）: EGR が多い・燃焼が遅いと不安定
    cov = 1.2 + 220 * max(0.0, e - 0.12) ** 2 * (1.3 - 0.5 * p["load"]) + 0.012 * max(0.0, ca50 - 24) ** 2
    if not spec.single_plug:
        cov *= 0.85                             # 2 本点火は着火は安定しやすい
    eta_b *= 1 - 0.004 * max(0.0, cov - 2.0)      # 燃焼がばらつくとサイクル平均の効率が落ちる
    unstable = cov > 5.0
    if unstable:
        notes.append(f"燃焼が不安定（COV {cov:.1f}% > 5%）")
    if not (CA50_GOOD[0] <= ca50 <= CA50_GOOD[1]):
        notes.append(f"燃焼重心 {ca50:.1f}° が ATDC 10〜30° の外")

    bsfc = 3.6e6 / (eta_b * LHV_KJ_PER_KG)
    exhaust = 520 + 6.5 * max(0.0, ca50 - 8) + 260 * p["load"] - 350 * e
    pmax = 95 * p["load"] * (spec.compression / 10) ** 1.3 * math.exp(-(ca50 - 8) / 22) * (1 - 0.8 * e)

    # --- 守るべき制約（過去のリコールや量産の約束ごとから、デモ用に単純化した上限）
    viol = []
    if knock:
        viol.append("ノック")
    if pmax > LIMITS["pmax_bar"]:
        viol.append(f"筒内最高圧 {pmax:.0f} bar > {LIMITS['pmax_bar']}")
    if exhaust > LIMITS["exhaust_c"]:
        viol.append(f"排気温度 {exhaust:.0f}℃ > {LIMITS['exhaust_c']}")
    if cov > LIMITS["cov_pct"]:
        viol.append(f"燃焼変動 COV {cov:.1f}% > {LIMITS['cov_pct']}")
    if e * 100 > LIMITS["egr_deposit_pct"] and p["load"] < 0.5:
        viol.append(f"低負荷で EGR {e * 100:.0f}% > {LIMITS['egr_deposit_pct']}（デポジット）")

    # --- 計測のばらつき: 計測器・吸気温・燃料性状など（約 0.5%）＋ 燃焼の不安定分 ＋ 日による差
    meas = bsfc
    if rng is not None and noise > 0:
        sd = math.sqrt(0.005 ** 2 + (0.0012 * cov) ** 2) * noise
        meas = bsfc * (1 + rng.normal(0, sd) + day_offset)
    return Result(spark_btdc, egr_pct, ca50, delay, burn, eta_b, bsfc, meas, knock, ki, cov, unstable, exhaust, pmax, viol, notes)


def best_spark(spec: Spec, egr_pct: float, op=DEFAULT_OP, constrained=True):
    """ノックしない範囲で燃費が最小になる点火時期（いわゆる MBT か、ノック限界）。真値で探す。"""
    grid = np.arange(SPARK_RANGE[0], SPARK_RANGE[1] + 0.01, 0.5)
    best = None
    for s in grid:
        r = evaluate(spec, s, egr_pct, op)
        if (r.violations if constrained else r.knock):
            continue
        if best is None or r.bsfc < best.bsfc:
            best = r
    return best if best is not None else evaluate(spec, SPARK_RANGE[0], egr_pct, op)


def best_setting(spec: Spec, op=DEFAULT_OP):
    """点火時期と EGR 率を両方合わせた最良点（各仕様を公平に比べるための「適合済み」状態）。"""
    best = None
    egrs = np.arange(0, 30.01, 1.0) if spec.cooled_egr else [0.0]
    for e in egrs:
        r = best_spark(spec, e, op)
        if r.violations:
            continue
        if best is None or r.bsfc < best.bsfc:
            best = r
    return best


def unit_bsfc(spec: Spec, setting_fn=None):
    """3 つの運転点の重み付き平均 BSFC（＝このデモの「ユニット燃費」）。"""
    total = 0.0
    for name, p in OPERATING_POINTS.items():
        r = setting_fn(name) if setting_fn else best_setting(spec, name)
        total += p["weight"] * r.bsfc
    return total


# ------------------------------------------------------------------ 点火マップ（版を付けて固定する）
MAP_DIR = HERE / "maps"


def load_map(version: str) -> dict:
    return json.loads((MAP_DIR / f"spark_map_{version}.json").read_text(encoding="utf-8"))


def map_versions():
    return sorted(p.stem.replace("spark_map_", "") for p in MAP_DIR.glob("spark_map_*.json"))


def map_revision(version: str) -> str:
    """マップファイルの中身のハッシュ先頭 7 桁（Git のコミット ID のように「どの版か」を一意に示す）。"""
    return hashlib.sha1((MAP_DIR / f"spark_map_{version}.json").read_bytes()).hexdigest()[:7]


def map_spark(m: dict, op: str, egr_pct: float) -> float:
    """マップ（運転点ごとの EGR 率 → 点火時期の表）を線形補間して点火時期を返す。"""
    t = m["table"][op]
    xs = [float(k) for k in t]
    ys = [float(v) for v in t.values()]
    return float(np.interp(egr_pct, xs, ys))


def run_map(version: str, op: str, rng=None, noise=1.0, day_offset=0.0, spec: Spec = SPEC_8C):
    m = load_map(version)
    egr = m["egr_pct"][op]
    return evaluate(spec, map_spark(m, op, egr), egr, op, rng=rng, noise=noise, day_offset=day_offset)


def make_maps():
    """maps/ の 2 つの版を作り直す（開発用）。
    v1.0: EGR 率によらず点火時期をほぼ一定にした素朴なマップ。
    v1.1: 特許の考え方どおり、EGR 率が高いほど点火を進角して燃焼重心をそろえたマップ。
    """
    MAP_DIR.mkdir(exist_ok=True)
    egr_grid = [0, 5, 10, 15, 20, 25, 30]
    egr_use = {"低出力 (2300 rpm・負荷 40%)": 18, "中出力 (3500 rpm・負荷 65%)": 15, "高出力 (4700 rpm・負荷 90%)": 12}
    v10 = {"version": "v1.0", "note": "EGR 率によらず点火時期をほぼ一定（EGR 0% で合わせた値を流用）",
           "egr_pct": egr_use, "table": {}}
    v11 = {"version": "v1.1", "note": "EGR 率が高いほど点火を進角し、燃焼重心を保つ（特開2023-078856 の考え方）",
           "egr_pct": egr_use, "table": {}}
    for op in OPERATING_POINTS:
        s0 = best_spark(SPEC_8C, 0, op).spark_btdc
        v10["table"][op] = {str(e): round(s0 + 0.4 * e, 1) for e in egr_grid}
        # v1.1 は最適点火に 1.5° だけ控えめ（量産で余裕を持たせた想定）
        v11["table"][op] = {str(e): round(max(0.0, best_spark(SPEC_8C, e, op).spark_btdc - 1.5), 1) for e in egr_grid}
    v12 = {"version": "v1.2", "note": "燃費だけを見て攻めたマップ（最適点火そのまま・低出力の EGR を増やし・高出力は 3° 進角）",
           "egr_pct": {**egr_use, "低出力 (2300 rpm・負荷 40%)": 23}, "table": {}}
    for op in OPERATING_POINTS:
        extra = 3.0 if op.startswith("高出力") else 0.0
        v12["table"][op] = {str(e): round(best_spark(SPEC_8C, e, op, constrained=False).spark_btdc + extra, 1) for e in egr_grid}
    for m in (v10, v11, v12):
        (MAP_DIR / f"spark_map_{m['version']}.json").write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    for spec in (SPEC_13B, SPEC_8C):
        print(spec.name, {op[:3]: (round(r.spark_btdc, 1), round(r.egr_pct), round(r.ca50_atdc, 1), round(r.bsfc, 1), round(r.eta_brake, 3))
                          for op in OPERATING_POINTS for r in [best_setting(spec, op)]})
    b13, b8 = unit_bsfc(SPEC_13B), unit_bsfc(SPEC_8C)
    print(f"unit BSFC 13B {b13:.1f}  8C {b8:.1f}  燃費向上 {(b13 / b8 - 1) * 100:.1f}%")
    from dataclasses import replace
    for k, ch in CHANGES_13B_TO_8C.items():
        print(k, f"{(b13 / unit_bsfc(replace(SPEC_13B, **ch)) - 1) * 100:+.1f}%")
    for e in (0, 10, 20):
        r = best_spark(SPEC_8C, e)
        print("EGR", e, "best spark", r.spark_btdc, "CA50", round(r.ca50_atdc, 1), "bsfc", round(r.bsfc, 1), "cov", round(r.cov_imep_pct, 2))
