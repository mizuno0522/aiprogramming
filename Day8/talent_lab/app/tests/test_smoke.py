# -*- coding: utf-8 -*-
"""通し確認用のテスト。  cd talent_lab && python -m pytest -q tests  （1 分ほど）"""
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

import optimize as O  # noqa: E402
import talent as T  # noqa: E402


def test_history_is_one_and_headcount_near_anchors():
    r = T.simulate()
    assert abs(T.combined(r["score"]) - 1.0) < 1e-9
    tot = sum(r["pools"][p] for p in T.POOLS)
    for y, v in T.ANCHORS.items():
        i = int(np.where(T.YEARS == y)[0][0])
        assert abs(tot[i] - v) / v < 0.25, (y, tot[i], v)


def test_crisis_years_lose_money():
    r = T.simulate()
    for y in (1975, 1993, 2008, 2011):
        assert r["profit"][T.YEARS == y][0] < 0, y


def test_history_passes_through_actuals():
    r = T.simulate()
    for key, col in (("profit", "op_bn"), ("vol", "global_sales_k")):
        a = T.ACTUAL[col]
        m = ~np.isnan(a)
        assert np.max(np.abs(r[key][m] - a[m]) / np.maximum(np.abs(a[m]), 30)) < 0.05, key


def test_layoffs_hurt_people_and_value():
    h = T.simulate()["score"]
    w = T.simulate(T.whatif("1975 年に解雇していたら"))["score"]
    assert w["people"] < h["people"] and w["value"] < h["value"]


def test_devops_first_prepares_future():
    h = T.simulate()["score"]
    d = T.simulate(T.whatif("DevOps を 2011 年から先に回していたら"))["score"]
    assert d["future"] > h["future"] * 1.03


def test_optimizer_beats_history():
    best, hist = O.optimize(n_trials=60, method="Optuna CMA-ES")
    assert hist["これまでの最良"].iloc[-1] > 1.02


def test_pareto_and_stress():
    df = O.pareto(n_trials=60)
    assert df["パレート"].sum() >= 1
    st = O.stress_test([T.history_policy()], n_worlds=3)
    assert len(st) == 3


def test_app_builds():
    import app
    out = app.do_history("史実（筆者の読み）", make_gif=False)
    assert "まとめた点数" in out[1]
    gif, dora, radar = app.do_devops({}, make_gif=False)
    assert dora is not None and radar is not None


def test_rd_portfolio():
    import rd as R
    df = R.portfolio()
    tot = df[R.KEYS].sum(1)
    assert (tot > 0).all() and abs(df[R.KEYS].iloc[-1].div(tot.iloc[-1]).sum() - 1) < 1e-9
    spend, known = R.rd_spend()
    assert np.allclose(spend[known], T.ACTUAL["rd_bn"][known])
    i = 2035 - T.T0
    assert df["SW"].iloc[i] > df["SW"].iloc[2005 - T.T0] * 2      # ソフトは 2005 年より大きく増える


def test_peers():
    import peers as PE
    w = PE.wide()
    assert set(PE.COMPANIES) <= set(w["company"])
    m = w[(w.company == "マツダ") & (w.fy == 2026)].iloc[0]
    assert 4.0e6 < m["revenue_m"] < 6.0e6 and 0 < m["op_margin"] < 0.1
    for f in (PE.fig_bubble, PE.fig_trends, PE.fig_rd, PE.fig_per_car):
        assert f(w) is not None
    assert len(PE.summary_table(w)) == 7


def test_regs():
    import regs as G
    d = G.load()
    assert len(d) >= 20 and d.source.str.startswith("http").all()
    assert set(d.region) <= set(G.REGIONS) and set(d.kind) <= set(G.KIND_STYLE)
    for f in (G.fig_timeline, G.fig_targets, G.fig_fines, G.fig_rd_link):
        assert f() is not None
    p = G.penalty(1, 1)          # 1 g/km × 1,000 台 × 95 ユーロ
    assert abs(p["eur_m"] - 0.095) < 1e-9


def test_plan2030():
    import plan2030 as P
    res = P.run()
    sq, pl = res["今のまま"], res["2030 プランをやる"]
    i = 2030 - T.T0
    assert pl["score"] > sq["score"]                                   # プランの方が点が高い
    assert pl["rec"]["lead"][i] < sq["rec"]["lead"][i]                 # リードタイムが短い
    c_sq, c_pl = sq["comp"].set_index("year"), pl["comp"].set_index("year")
    assert c_pl.loc[2030, "gap"] < c_sq.loc[2030, "gap"]               # 欧州 CO2 の差が小さい
    assert np.allclose(sq["rec"]["profit"][:2027 - T.T0], pl["rec"]["profit"][:2027 - T.T0])   # 2026 年までは同じ史実
    assert len(P.summary(res)) >= 10
    import app
    f1, f2, t, gif = app.do_plan(app._plan_df())
    assert f1 is not None and len(t) >= 10


def test_rd_ideal():
    import rd_ideal as RI
    df = RI.search_orders()
    assert len(df) == 24 and df.feasible.sum() == 8                    # A・B が C より先になる順番は 24 通り中 8 通り
    assert RI.feasible("ABCD") and not RI.feasible("CABD")
    res = RI.run()
    rec_pick = res[next(k for k, v in res.items() if v["order"] == "ABCD")]
    rec_sq = res[next(k for k, v in res.items() if v["order"] == "")]
    assert rec_pick["score"] > rec_sq["score"]
    s_pick, s_sq = RI.state(rec_pick["rec"], 2030), RI.state(rec_sq["rec"], 2030)
    assert s_pick["lead"] < s_sq["lead"] and s_pick["deploy"] > s_sq["deploy"]
    assert np.allclose(rec_pick["rec"]["profit"][:2027 - T.T0], rec_sq["rec"]["profit"][:2027 - T.T0])
    assert len(RI.gap_table(res)) == len(RI.TARGETS)


def test_costfit():
    import costfit as CF
    d = CF.load()
    assert d.rd_bn.notna().sum() >= 20 and d.da_bn.notna().sum() >= 20
    old, new = CF.raw_profit(CF.OLD_PARAMS), CF.raw_profit(CF.NEW_PARAMS)
    assert CF.rmse(new) < CF.rmse(old)                                  # 公表値版の方が実績に近い
    assert T.P["cost_model"] == "published"                             # 比べたあと元に戻っている
    import rd as R
    h = T.simulate()
    i = 2025 - T.T0
    assert R.headcount(h, "industry")[i] < R.headcount(h, "mazda")[i] < R.headcount(h, "old")[i]
    for f in (CF.fig_fit, CF.fig_structure, CF.fig_rd_people):
        assert f() is not None


def test_peers_deep():
    import peers_deep as PD
    c = PD.load_costs()
    assert set(PD.COMPANIES) <= set(c.company)
    assert len(PD.cost_table()) == 7 and len(PD.gap_table()) >= 10
    h = PD.hr_table()
    assert abs(h.iloc[0]["総合"] - 1.0) < 1e-6                         # マツダ（史実）＝1.00
    nis = h.set_index(h.columns[0]).loc["日産流"]
    assert nis["未来への備え"] < 0.95                                    # 大規模削減は備えを下げる
    assert len(PD.attribution()) == 6
    assert PD.fig_hr(h) is not None and PD.fig_cost_struct() is not None
    assert len(PD.subaru_table()) >= 10 and PD.fig_subaru() is not None


def test_outlook_flat_and_anchored():
    import outlook as OL
    r = T.simulate()
    i26, i30, i35 = 2026 - T.T0, 2030 - T.T0, 2035 - T.T0
    assert abs(r["profit"][i26] - T.GUIDANCE[2026]["op_bn"]) < 1.0          # 会社見通しを通る
    assert abs(r["vol"][i35] / r["vol"][i26] - 1) < 0.02                    # 台数は横ばい
    assert abs(r["profit"][i35] - r["profit"][i26]) < 2.0                   # 営業利益も横ばい（右肩上がりにしない）
    import rd as R
    h = R.headcount(r)
    assert h[i30] <= h[2025 - T.T0] * 1.05                                  # R&D の人数は増やしすぎない
    base, down = OL.run()["op"][i30], OL.run(OL.DOWN)["op"][i30]
    assert down < base


def test_forces_baseline_and_order():
    import forces as FF
    i30 = 2030 - T.T0
    base = FF.run(FF.BASELINE)
    assert abs(base["profit"][i30] - T.simulate()["profit"][i30]) < 0.5      # 追加の圧力なし＝⑩ の基本線
    mid, bad, good = (FF.run(FF.SCENARIOS[k])["profit"][i30] for k in ("ファイブフォース・中央", "逆風が重なる", "追い風"))
    assert bad < mid < base["profit"][i30] < good                            # 逆風 < 中央 < 基本線 < 追い風
    m = FF.mix_path("欧州", "中央", 2030)
    assert abs(m.sum() - 1) < 1e-9 and m[0] > FF.mix_path("欧州", "中央", 2025)[0]
    before = T.CAL["rev_unit"].copy()
    FF.score(FF.SCENARIOS["逆風が重なる"], T.history_policy())
    assert np.allclose(before, T.CAL["rev_unit"])                            # 書き換えは元に戻る
    assert abs(T.eval_policy(T.history_policy()) - 1.0) < 1e-9               # 基準（史実＝1.00）がずれない
    assert len(FF.facts_table()) >= 8 and FF.fig_steps() is not None
