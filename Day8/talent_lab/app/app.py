# -*- coding: utf-8 -*-
"""マツダ人材ポートフォリオ・タイムマシン — 第 8 回「AI Engineering と継続的改善」のデモ。

  pip install -r requirements.txt
  python app.py                 # http://127.0.0.1:7860

オイルショック・バブル崩壊・リーマンショック・CASE（電動化・SDV・自動運転）と、危機のたびに組織と人の施策を変えると、
会社の稼ぐ力・人と組織の健全さ・未来への備えはどう変わるか。1970〜2035 年をシミュレーションし、Optuna で施策を最適化し、
最後に R&D のあるべき姿から逆算して、DevOps をどう取り入れるかをまとめる。数値はすべてモデルの仮定です（マツダの実データではありません）。
"""
from __future__ import annotations

import html
import warnings

import gradio as gr
import numpy as np
import pandas as pd

import anim
import explain as X
import optimize as O
import peers as PE
import peers_deep as PD
import outlook as OL
import guide as GD
import forces as FF
import regs as G
import plan2030 as P30
import rd_ideal as RI
import costfit as CF
import rd as R
import talent as T
import viz as V

warnings.filterwarnings("ignore")

HERO = """
<div id="hero">
  <div><span class="tag">第 8 回 AI Engineering と継続的改善</span><span class="tag">システムダイナミクス</span><span class="tag">Optuna・NSGA-II</span><span class="tag">DevOps</span></div>
  <h1>🏭🧑‍🔧 マツダ人材ポートフォリオ・タイムマシン</h1>
  <p>オイルショック・バブル崩壊・リーマンショック・<b>CASE（電動化・SDV・自動運転）</b>。危機のたびに、人を<b>守る・育てる・採る・絞る・デジタル化する・学習ループを回す・組む</b>の配分を変えると、
  会社と人はどう変わったか。1970〜2035 年を早回しし、<b>AI に施策を最適化</b>させ、最後に <b>R&D のあるべき姿</b>から逆算して、そこへ向かう <b>DevOps の取り入れ方</b>を描きます。</p>
  <p style="font-size:12px;opacity:.8">売上高・営業利益・販売台数・単体の従業員数は、決算資料・有価証券報告書の実績値を通るよう較正しています。エンゲージメント・暗黙知・成熟度と「もしも」の差はモデルの仮定です（出典タブ）。</p>
</div>
"""

QUESTIONS = """
| 第 8 回で考えること | このデモでは |
|---|---|
| 何を目指すか | DevOps そのものではなく **R&D のあるべき姿**（速さ・構成・能力・出荷時の品質と安全・学ぶ速さ）。DevOps は手段（⑪） |
| 何を測るか | 3 つの物差し（稼ぐ力・人と組織・未来への備え）と、DORA 風の 4 指標＋人の指標（スキルの不足・学び直し・エンゲージメント） |
| AI に何を任せ、人は何を決めるか | 49 個のつまみの探索は Optuna に。**何を大事にするか（重み）と、パレート解のどれを採るか** は人 |
| 継続的改善 | 史実だけに合わせると過学習する。別の歴史（30 本）で確かめ、毎年測り直す |
| 安全 | 製品の学習ループには安全ゲートを置く。安全機能はワーストケースで設計して出荷時に固定し、OTA は検証済みの範囲の改善に限る（第 7 回と同じ前提） |
"""

CSS = """
.gradio-container {max-width: 1320px !important}
#hero {padding: 22px 26px; border-radius: 18px; background: linear-gradient(120deg,#0f1b2d 0%,#3a1c3a 55%,#9b1c1c 100%); color:#fff}
#hero h1 {margin: 6px 0 0; font-size: 30px; color: #fff}
#hero p {margin: 6px 0 0; color: #e6e1ea} #hero b {color: #ffcf6b}
#hero .tag {display:inline-block; margin-right:6px; padding:2px 10px; border-radius:99px; background:#ffffff22;
            color:#fff; font-size:12px; border:1px solid #ffffff55}
.cards {display:grid; grid-template-columns: repeat(4, 1fr); gap:10px}
@media (max-width: 800px) {.cards {grid-template-columns: repeat(2, 1fr)}}
.card {padding:10px 14px; border-radius:14px; background:#f5f7fb; border:1px solid #dfe4ee}
.card .lbl {font-size:12px; color:#5b6475} .card .val {font-size:23px; font-weight:700; color:#14213d}
.card .sub {font-size:12px; color:#5b6475} .card.bad {border-color:#e0452f; background:#fff3f1} .card.bad .val {color:#c0321d}
.figcap {margin:2px 0 14px; padding:10px 14px; border-left:4px solid #9b1c1c; background:#faf7f5; border-radius:6px; font-size:14px; line-height:1.65; color:#1f2937}
.figcap .mute {color:#6b7280; font-size:13px}
.card.good {border-color:#2a9d5b; background:#f0faf4}
.note {padding:10px 14px; border-radius:12px; background:#fff8e6; border:1px solid #f1d58a; color:#4a3b10}
"""


def card(label, value, sub="", tone=""):
    return (f"<div class='card {tone}'><div class='lbl'>{label}</div><div class='val'>{value}</div>"
            f"<div class='sub'>{html.escape(str(sub))}</div></div>")


def cards(items):
    return "<div class='cards'>" + "".join(card(*it) for it in items) + "</div>"


def score_cards(pol: T.Policy, rec=None):
    rec = rec or T.simulate(pol)
    s, r = rec["score"], T.ref()
    tot = T.combined(s)

    def tone(v):
        return "good" if v > 1.005 else ("bad" if v < 0.995 else "")
    return cards([("まとめた点数（史実＝1.00）", f"{tot:.3f}", pol.name, tone(tot)),
                  ("稼ぐ力", f"{s['value'] / r['value']:.3f}", f"割り引いた累積営業利益 {s['value']:.2f} 兆円", tone(s['value'] / r['value'])),
                  ("人と組織の健全さ", f"{s['people'] / r['people']:.3f}", f"整理した人 延べ {rec['layoffs_total'] * 1000:,.0f} 人", tone(s['people'] / r['people'])),
                  ("未来への備え（2030〜35）", f"{s['future'] / r['future']:.3f}", f"2035 年の DevOps 成熟度 {rec['Ml'][-1]:.2f}", tone(s['future'] / r['future']))])


def policy_df(pol: T.Policy) -> pd.DataFrame:
    df = pd.DataFrame(np.round(pol.x, 2), columns=[T.LEVER_SHORT[l] for l in T.LEVERS])
    df.insert(0, "時代", [e[1] for e in T.ERAS])
    return df


def df_policy(df: pd.DataFrame, name: str) -> T.Policy:
    x = np.clip(df[[T.LEVER_SHORT[l] for l in T.LEVERS]].astype(float).to_numpy(), 0, 1)
    return T.Policy(x, name)


def explain_diff(best: T.Policy, base: T.Policy | None = None, k: int = 6) -> str:
    base = base or T.history_policy()
    d = best.x - base.x
    idx = np.dstack(np.unravel_index(np.argsort(-np.abs(d).ravel()), d.shape))[0][:k]
    lines = [f"**{best.name} が史実と大きく違うところ**（上位 {k} つ）", ""]
    for i, j in idx:
        arrow = "強める ⬆" if d[i, j] > 0 else "弱める ⬇"
        lines.append(f"- {T.ERAS[i][1]}：**{T.LEVER_JA[T.LEVERS[j]]}** を {arrow}（{base.x[i, j]:.2f} → {best.x[i, j]:.2f}）")
    lines += ["", "これは仮定の式の上での提案です。史実の判断には、モデルに入っていない事情（資金調達・労使の合意・技術の見通し）があったはずです。"]
    return "\n".join(lines)


def do_penalty(gap, regs_k, rate):
    p = G.penalty(gap, regs_k, rate)
    return cards([("罰金（百万ユーロ）", f"{p['eur_m']:,.0f}", f"{gap:g} g/km × 95 ユーロ × {regs_k:,.0f} 千台"),
                  ("円にすると（億円）", f"{p['yen_oku']:,.0f}", f"1 ユーロ {rate:.0f} 円（仮定）"),
                  ("1 台あたり（円）", f"{p['per_car_yen']:,.0f}", "超過量 × 95 ユーロ")])


def _plan_df(vals=None):
    vals = vals or P30.PLAN
    return pd.DataFrame([[T.LEVER_JA[k], P30.STATUS_QUO[j], vals[j]] for j, k in enumerate(T.LEVERS)],
                        columns=["つまみ（2027〜35 年）", "今のまま", "2030 プラン"])


def do_plan(df, make_gif=False):
    try:
        vals = [float(np.clip(float(v), 0, 1)) for v in df["2030 プラン"]]
    except Exception:
        vals = P30.PLAN
    old = P30.PLAN
    P30.PLAN = vals
    try:
        res = P30.run()
    finally:
        P30.PLAN = old
    gif = anim.org_gif(res["2030 プランをやる"]["rec"], title="2030 plan") if make_gif else ""
    return P30.fig_before_after(res), P30.fig_rd(res), P30.summary(res), gif


def do_plan_gif(df):
    return do_plan(df, make_gif=True)[3]


def do_ideal():
    res = RI.run()
    df = RI.search_orders()
    return RI.fig_gap(res), RI.gap_table(res), RI.fig_search(df), RI.fig_trajectory(res), RI.order_table(res)


# ---------------------------------------------------------------- ① 歴史を早回し
def do_history(scn: str, make_gif=True):
    pol = T.history_policy() if scn == "史実（筆者の読み）" else T.whatif(scn)
    rec = T.simulate(pol)
    gif = anim.org_gif(rec, title="History (author's reading)" if scn.startswith("史実") else "What-if") if make_gif else ""
    ev = pd.DataFrame(T.EVENTS, columns=["年", "出来事（公開資料）"])
    return (gif, score_cards(pol, rec), V.fig_portfolio(rec, f"人材ポートフォリオの移り変わり：{pol.name}"), V.fig_pools_share(rec), ev,
            V.fig_actuals(T.simulate()), actual_table())


def actual_table() -> pd.DataFrame:
    df = pd.read_csv(T._Path(T.__file__).resolve().parent / "data" / "actuals.csv", dtype=str).fillna("")
    return df.rename(columns={"year": "年度（4 月始まり）", "fiscal_year": "決算期", "revenue_bn": "売上高（十億円）",
                              "op_bn": "営業利益（十億円）", "op_kind": "利益の種類", "net_bn": "純利益（十億円）",
                              "global_sales_k": "グローバル販売（千台）", "emp_single": "従業員（単体）",
                              "emp_consol": "従業員（連結）", "basis": "売上・利益の基準", "source": "出典", "note": "注"})


# ---------------------------------------------------------------- ①-2 R&D の人材ポートフォリオ
RD_CHOICES = ["史実（筆者の読み）"] + T.WHATIFS + ["AI（史実だけで最適化）", "AI（別の歴史でも鍛えた）"]


def _policy_by_name(name: str, st) -> T.Policy:
    st = st or {}
    if name.startswith("AI（"):
        key = "plain" if "史実だけ" in name else "robust"
        if key not in st:
            raise gr.Error("先に ③ で AI に最適化させてください（「別の歴史でも鍛える」をオンにすると頑健な方の方針）")
        return T.Policy(np.array(st[key]), name)
    return T.history_policy() if name.startswith("史実") else T.whatif(name)


def do_rd(name: str, st, make_gif=True):
    hist = T.simulate()
    pol = _policy_by_name(name, st)
    rec = T.simulate(pol)
    df_h = R.portfolio(hist, hist)
    df = R.portfolio(rec, hist)
    gif = R.treemap_gif(df, rec, label="History (author's reading)" if name.startswith("史実") else "Alternative policy") if make_gif else ""
    cmp = R.fig_compare({"史実（筆者の読み）": df_h, pol.name: df}) if not name.startswith("史実") else R.fig_compare({"史実（筆者の読み）": df_h})
    reason = pd.DataFrame(R.SHARE_REASON, columns=["時代", "構成比をこう置いた理由（出来事）"])
    return gif, R.fig_area(df, rec, f"R&D の人材ポートフォリオ：{pol.name}"), R.fig_share(df), cmp, R.table(df), reason


# ---------------------------------------------------------------- ② もしも
def do_whatif(chosen: list):
    pols = [T.history_policy()] + [T.whatif(c) for c in (chosen or [])]
    recs = {p.name: T.simulate(p) for p in pols}
    rows = []
    for p in pols:
        s = recs[p.name]["score"]
        r = T.ref()
        rows.append({"方針": p.name, "まとめた点数": round(T.combined(s), 3), "稼ぐ力": round(s["value"] / r["value"], 3),
                     "人と組織": round(s["people"] / r["people"], 3), "未来への備え": round(s["future"] / r["future"], 3),
                     "整理した人（延べ）": int(recs[p.name]["layoffs_total"] * 1000)})
    return V.fig_compare(recs), pd.DataFrame(rows), V.fig_levers(pols[:3])


# ---------------------------------------------------------------- ③ 最適化
def do_opt(w1, w2, w3, n, method, robust, st, progress=gr.Progress()):
    w = (float(w1), float(w2), float(w3))
    n = int(n)

    def cb(study, trial):
        progress((trial.number + 1) / n, desc=f"{method}：{trial.number + 1}/{n} 回目")
    best, hist = O.optimize(w, n, method, bool(robust), seed=0, callback=cb)
    st = dict(st or {})
    st["robust" if robust else "plain"] = best.x.tolist()
    st["w"] = w
    recs = {"史実（筆者の読み）": T.simulate(), best.name: T.simulate(best)}
    return (score_cards(best), V.fig_search(hist), V.fig_levers([T.history_policy(), best]), explain_diff(best),
            V.fig_compare(recs, "史実と AI の方針"), policy_df(best), st)


def do_compare_methods(w1, w2, w3, n):
    summ, curves = O.compare_methods((float(w1), float(w2), float(w3)), int(n), seeds=(0, 1, 2))
    tab = summ.groupby("方法", sort=False)["最良"].agg(["mean", "min", "max"]).round(3).reset_index()
    tab.columns = ["方法", "最良の平均", "いちばん悪い seed", "いちばん良い seed"]
    return V.fig_convergence(curves), tab


def do_custom(df):
    pol = df_policy(pd.DataFrame(df), "手で直した方針")
    recs = {"史実（筆者の読み）": T.simulate(), pol.name: T.simulate(pol)}
    return score_cards(pol), V.fig_compare(recs, "史実と手で直した方針")


# ---------------------------------------------------------------- ④ パレート
def do_pareto(n, w1, w2, w3, st, progress=gr.Progress(track_tqdm=False)):
    progress(0.1, desc="NSGA-II で探しています")
    df = O.pareto(int(n), seed=0)
    st = dict(st or {})
    st["pareto"] = df[df["パレート"]].assign(x=lambda d: d["x"].apply(lambda v: v.tolist())).to_dict("records")
    return _pick(df, w1, w2, w3, st)


def _pick(df, w1, w2, w3, st):
    w = (float(w1), float(w2), float(w3))
    pol = O.pick_from_pareto(df, w)
    rec = T.simulate(pol)
    s, r = rec["score"], T.ref()
    chosen = (s["value"] / r["value"], s["people"] / r["people"])
    tab = df[df["パレート"]].drop(columns=["x", "パレート"]).sort_values("稼ぐ力").round(3)
    st = dict(st)
    st["picked"] = pol.x.tolist()
    return V.fig_pareto(df, chosen), score_cards(pol, rec), V.fig_levers([T.history_policy(), pol]), tab, st


def do_repick(w1, w2, w3, st):
    if not st or "pareto" not in st:
        raise gr.Error("先に「NSGA-II で探す」を押してください")
    df = pd.DataFrame(st["pareto"])
    df["x"] = df["x"].apply(np.array)
    return _pick(df, w1, w2, w3, st)


# ---------------------------------------------------------------- ⑤ 別の歴史
def do_stress(nw, st, progress=gr.Progress()):
    st = dict(st or {})
    w = tuple(st.get("w", (1.0, 1.0, 1.0)))
    if "plain" not in st:
        progress(0.1, desc="「史実だけ」で最適化しています")
        st["plain"] = O.optimize(w, 200, "Optuna CMA-ES", False, seed=0)[0].x.tolist()
    if "robust" not in st:
        progress(0.4, desc="「別の歴史でも鍛える」で最適化しています")
        st["robust"] = O.optimize(w, 200, "Optuna CMA-ES", True, seed=0)[0].x.tolist()
    pols = [T.history_policy(), T.Policy(np.array(st["plain"]), "AI（史実だけで最適化）"),
            T.Policy(np.array(st["robust"]), "AI（別の歴史でも鍛えた）")]
    if "picked" in st:
        pols.append(T.Policy(np.array(st["picked"]), "パレート解から人が選んだ方針"))
    progress(0.8, desc="別の歴史で試しています")
    df = O.stress_test(pols, int(nw), w)
    tab = df.groupby("方針", sort=False)["点数"].agg(["mean", "std", "min"]).round(3).reset_index()
    tab.columns = ["方針", "平均", "ばらつき（標準偏差）", "いちばん悪い歴史"]
    return V.fig_stress(df), tab, st


# ---------------------------------------------------------------- ⑥ 感度
def do_sens(which, st):
    st = st or {}
    if which == "史実（筆者の読み）" or which not in ("AI（史実だけで最適化）", "AI（別の歴史でも鍛えた）"):
        pol = T.history_policy()
    else:
        key = "plain" if which.startswith("AI（史実") else "robust"
        if key not in st:
            raise gr.Error("先に ③ で最適化してください")
        pol = T.Policy(np.array(st[key]), which)
    S = T.sensitivity(pol, w=tuple(st.get("w", (1.0, 1.0, 1.0))))
    top = np.dstack(np.unravel_index(np.argsort(-np.abs(S).ravel()), S.shape))[0][:5]
    md = "**いちばん効くところ（上位 5）**\n\n" + "\n".join(
        f"- {T.ERAS[i][1]}：{T.LEVER_JA[T.LEVERS[j]]}（0.1 強めると {S[i, j] * 0.1:+.3f}）" for i, j in top)
    return V.fig_sensitivity(S), md


# ---------------------------------------------------------------- ⑦ DevOps
def do_devops(st, make_gif=True):
    st = st or {}
    hist = T.simulate()
    items = [("Baton-pass era", hist, 1995), ("History today", hist, 2026), ("History path", hist, 2035)]
    recs = {"史実（筆者の読み）": hist}
    key = "robust" if "robust" in st else ("plain" if "plain" in st else None)
    if key:
        pol = T.Policy(np.array(st[key]), "AI の方針")
    else:
        pol = T.whatif("DevOps を 2011 年から先に回していたら")
    opt = T.simulate(pol)
    items[2] = ("AI / DevOps-first" if key else "DevOps-first", opt, 2035)
    recs[pol.name] = opt
    gif = anim.devops_gif(items) if make_gif else ""
    radar = V.fig_radar([("1995（史実）", V.radar_values(hist, 1995)), ("2026（史実）", V.radar_values(hist, 2026)),
                         (f"2035（{pol.name}）", V.radar_values(opt, 2035))])
    return gif, V.fig_dora(recs), radar



# ---------------------------------------------------------------- ⑩-2 ファイブフォース
def do_forces_stress(st, progress=gr.Progress()):
    st = dict(st or {})
    w = tuple(st.get("w", (1.0, 1.0, 1.0)))
    if "plain" not in st:
        progress(0.1, desc="「史実だけ」で最適化しています")
        st["plain"] = O.optimize(w, 250, "Optuna CMA-ES", False, seed=0)[0].x.tolist()
    if "robust" not in st:
        progress(0.4, desc="「別の歴史でも鍛える」で最適化しています")
        st["robust"] = O.optimize(w, 250, "Optuna CMA-ES", True, seed=0)[0].x.tolist()
    pols = [T.history_policy(), T.Policy(np.array(st["plain"]), "AI（史実だけで最適化）"),
            T.Policy(np.array(st["robust"]), "AI（別の歴史でも鍛えた）")]
    progress(0.8, desc="5 つの力のくじを足した別の歴史で試しています")
    d = FF.stress_test(pols, 30, w)
    d0 = O.stress_test(pols, 30, w)
    return FF.fig_stress(d), FF.stress_summary(d, d0), st

# ---------------------------------------------------------------- 画面
with gr.Blocks(title="マツダ人材ポートフォリオ・タイムマシン") as demo:
    st = gr.State({})
    gr.HTML(HERO)
    with gr.Accordion("📘 はじめに：このデモで言いたいこと・言葉の前提（まずここを読んでください）", open=True):
        gr.Markdown(X.OVERVIEW)
        gr.Markdown("**使う順番**：①②⑥⑦⑧⑨ はいつでも。③ → ④ → ⑤ の順に押すと、AI が作った方針が ⑤⑥⑦ にも使われます。⑩ で 2030 年の目標と打ち手を見て、⑩-2 で外の力（ファイブフォース）を入れてから、締めの ⑪ へ。")
    with gr.Accordion("第 8 回で考えることとの対応", open=False):
        gr.Markdown(QUESTIONS)
    with gr.Tabs():
        with gr.Tab("① 歴史を早回し"):
            gr.Markdown(X.SECTIONS["history"])
            with gr.Row():
                scn1 = gr.Dropdown(["史実（筆者の読み）"] + T.WHATIFS, value="史実（筆者の読み）", label="方針", scale=3)
                b1 = gr.Button("▶ 1970→2035 を早回し", variant="primary", scale=1)
            gif1 = gr.HTML()
            cards1 = gr.HTML()
            plot1 = gr.Plot()
            gr.HTML(GD.cap("portfolio"))
            plot1b = gr.Plot()
            gr.HTML(GD.cap("pools_share"))
            with gr.Accordion("📊 実績値（決算資料・有価証券報告書）とモデルの当てはまり", open=True):
                gr.Markdown(X.ACTUALS_NOTE)
                plot1c = gr.Plot()
                gr.HTML(GD.cap("actuals"))
                gr.HTML(GD.tcap("actual_table"))
                tab1c = gr.Dataframe(interactive=False, wrap=True)
            with gr.Accordion("史実の読み方（各時代の施策の強さの根拠）・年表", open=False):
                gr.Markdown(X.HISTORY_READING)
                ev1 = gr.Dataframe(interactive=False, wrap=True)
            b1.click(do_history, [scn1], [gif1, cards1, plot1, plot1b, ev1, plot1c, tab1c])

        with gr.Tab("①-2 R&D の人材ポートフォリオ"):
            gr.Markdown(R.SECTION)
            with gr.Row():
                scn_rd = gr.Dropdown(RD_CHOICES, value="史実（筆者の読み）", label="方針", scale=3)
                b_rd = gr.Button("🔬 1970→2035 の R&D を早回し", variant="primary", scale=1)
            gif_rd = gr.HTML()
            plot_rd1 = gr.Plot()
            gr.HTML(GD.cap("rd_area"))
            plot_rd2 = gr.Plot()
            gr.HTML(GD.cap("rd_share"))
            plot_rd3 = gr.Plot()
            gr.HTML(GD.cap("rd_compare"))
            with gr.Accordion("数字の表（推定）・構成比の根拠", open=False):
                tab_rd = gr.Dataframe(interactive=False, wrap=True)
                tab_rd2 = gr.Dataframe(interactive=False, wrap=True)
            b_rd.click(do_rd, [scn_rd, st], [gif_rd, plot_rd1, plot_rd2, plot_rd3, tab_rd, tab_rd2])

        with gr.Tab("② もしも（反実仮想）"):
            gr.Markdown(X.SECTIONS["whatif"])
            with gr.Row():
                chk2 = gr.CheckboxGroup(T.WHATIFS, value=T.WHATIFS[:3], label="比べる「もしも」", scale=4)
                b2 = gr.Button("⚖️ 史実と比べる", variant="primary", scale=1)
            gr.HTML(GD.tcap("whatif"))
            tab2 = gr.Dataframe(interactive=False)
            plot2 = gr.Plot()
            gr.HTML(GD.cap("compare"))
            plot2b = gr.Plot()
            gr.HTML(GD.cap("levers"))
            b2.click(do_whatif, [chk2], [plot2, tab2, plot2b])

        with gr.Tab("③ AI に最適化させる"):
            gr.Markdown(X.SECTIONS["opt"])
            with gr.Row():
                w1 = gr.Slider(0, 3, 1, step=0.5, label="重み：稼ぐ力")
                w2 = gr.Slider(0, 3, 1, step=0.5, label="重み：人と組織の健全さ")
                w3 = gr.Slider(0, 3, 1, step=0.5, label="重み：未来への備え")
            with gr.Row():
                n3 = gr.Slider(50, 600, 250, step=50, label="試行回数（シミュレーションを回す回数）")
                m3 = gr.Radio(O.METHODS, value="Optuna CMA-ES", label="探し方")
                rb3 = gr.Checkbox(False, label="別の歴史でも鍛える（6 本＋史実。約 7 倍の時間）")
                b3 = gr.Button("🤖 AI に探させる", variant="primary")
            cards3 = gr.HTML()
            with gr.Row():
                plot3a = gr.Plot()
                md3 = gr.Markdown()
            gr.HTML(GD.cap("search"))
            plot3b = gr.Plot()
            gr.HTML(GD.cap("levers"))
            plot3c = gr.Plot()
            gr.HTML(GD.cap("compare"))
            with gr.Accordion("✍️ AI の方針を人が手で直して回す（表の数字を書き換えてから押す）", open=False):
                df3 = gr.Dataframe(policy_df(T.history_policy()), interactive=True)
                b3c = gr.Button("▶ この方針で回す")
                cards3c = gr.HTML()
                plot3d = gr.Plot()
                gr.HTML(GD.cap("custom"))
                b3c.click(do_custom, [df3], [cards3c, plot3d])
            with gr.Accordion("🔬 探し方を比べる（同じ回数・seed 3 個。1〜2 分）", open=False):
                n3m = gr.Slider(50, 300, 120, step=10, label="試行回数")
                b3m = gr.Button("📈 TPE・CMA-ES・ランダムを比べる")
                tab3m = gr.Dataframe(interactive=False)
                plot3m = gr.Plot()
                gr.HTML(GD.cap("convergence"))
                b3m.click(do_compare_methods, [w1, w2, w3, n3m], [plot3m, tab3m])
            b3.click(do_opt, [w1, w2, w3, n3, m3, rb3, st], [cards3, plot3a, plot3b, md3, plot3c, df3, st])

        with gr.Tab("④ 3 つの物差しのトレードオフ"):
            gr.Markdown(X.SECTIONS["pareto"])
            with gr.Row():
                n4 = gr.Slider(100, 800, 400, step=50, label="試行回数")
                b4 = gr.Button("🧬 NSGA-II で探す", variant="primary")
            with gr.Row():
                v1 = gr.Slider(0, 3, 1, step=0.5, label="人が選ぶときの重み：稼ぐ力")
                v2 = gr.Slider(0, 3, 2, step=0.5, label="人と組織")
                v3 = gr.Slider(0, 3, 1, step=0.5, label="未来への備え")
                b4r = gr.Button("★ この重みで選び直す")
            plot4 = gr.Plot()
            gr.HTML(GD.cap("pareto"))
            cards4 = gr.HTML()
            plot4b = gr.Plot()
            gr.HTML(GD.cap("levers"))
            with gr.Accordion("パレート解の一覧", open=False):
                gr.HTML(GD.tcap("pareto"))
                tab4 = gr.Dataframe(interactive=False)
            b4.click(do_pareto, [n4, v1, v2, v3, st], [plot4, cards4, plot4b, tab4, st])
            b4r.click(do_repick, [v1, v2, v3, st], [plot4, cards4, plot4b, tab4, st])

        with gr.Tab("⑤ 別の歴史で試す"):
            gr.Markdown(X.SECTIONS["stress"])
            with gr.Row():
                nw5 = gr.Slider(10, 60, 30, step=5, label="別の歴史の本数")
                b5 = gr.Button("🌪️ 別の歴史で試す", variant="primary")
            gr.HTML(GD.tcap("stress"))
            tab5 = gr.Dataframe(interactive=False)
            plot5 = gr.Plot()
            gr.HTML(GD.cap("stress"))
            b5.click(do_stress, [nw5, st], [plot5, tab5, st])

        with gr.Tab("⑥ どこが効く？（感度）"):
            gr.Markdown(X.SECTIONS["sens"])
            with gr.Row():
                which6 = gr.Radio(["史実（筆者の読み）", "AI（史実だけで最適化）", "AI（別の歴史でも鍛えた）"],
                                  value="史実（筆者の読み）", label="どの方針のまわりで調べるか")
                b6 = gr.Button("🔎 感度を調べる", variant="primary")
            plot6 = gr.Plot()
            gr.HTML(GD.cap("sensitivity"))
            md6 = gr.Markdown()
            b6.click(do_sens, [which6, st], [plot6, md6])

        with gr.Tab("⑦ 学習ループを見る（DevOps）"):
            gr.Markdown(X.SECTIONS["devops"])
            b7 = gr.Button("♾️ ループを回す", variant="primary")
            gif7 = gr.HTML()
            with gr.Row():
                plot7b = gr.Plot()
            gr.HTML(GD.cap("radar"))
            plot7 = gr.Plot()
            gr.HTML(GD.cap("dora"))
            gr.Markdown(X.DEVOPS_NOTE)
            b7.click(do_devops, [st], [gif7, plot7, plot7b])

        with gr.Tab("⑧ 国内 7 社との比較と費用"):
            gr.Markdown("## ⑧-1 公開値で 7 社を比べる")
            gr.Markdown(PE.SECTION)
            _pw = PE.wide()
            gr.Plot(PE.fig_bubble(_pw))
            gr.HTML(GD.cap("bubble"))
            gr.HTML(GD.tcap("summary"))
            gr.Dataframe(PE.summary_table(_pw), interactive=False, wrap=True)
            gr.Plot(PE.fig_trends(_pw))
            gr.HTML(GD.cap("trends"))
            with gr.Row():
                gr.Plot(PE.fig_rd(_pw))
                gr.Plot(PE.fig_per_car(_pw))
            gr.HTML(GD.cap("peer_rd") + GD.cap("per_car"))
            gr.Markdown("#### 何を公表しているか（○ 公表 / △ 一部 / — 見つからず）")
            gr.HTML(GD.tcap("disclosure"))
            gr.Dataframe(PE.disclosure_table(), interactive=False, wrap=True)
            gr.Markdown(PE.SCOPE_NOTE)
            with gr.Accordion("出典", open=False):
                gr.Markdown(PE.SOURCES)

            gr.Markdown("## ⑧-2 費用の公表値で精度を上げ、7 社を同じ物差しで比べる")
            gr.Markdown("### まずマツダ：費用の公表値でモデルの精度を上げる")
            gr.Markdown(CF.SECTION)
            gr.Plot(CF.fig_fit())
            gr.HTML(GD.cap("fit"))
            gr.HTML(GD.tcap("holdout"))
            gr.Dataframe(CF.HOLDOUT, interactive=False, wrap=True)
            gr.Plot(CF.fig_structure())
            gr.HTML(GD.cap("structure"))
            gr.Plot(CF.fig_rd_people())
            gr.HTML(GD.cap("rd_people"))
            gr.Markdown("#### 結論はどれだけ動いたか（▶ で前の版と公表値版を両方計算します。10 秒ほど）")
            b12 = gr.Button("▶ 前の版と比べる")
            gr.HTML(GD.tcap("changes"))
            tab12 = gr.Dataframe(interactive=False, wrap=True)
            b12.click(lambda: CF.changes(), None, tab12)
            gr.Markdown(CF.READING)
            gr.Markdown("#### まだ仮定のまま残っている所")
            gr.Markdown(CF.STILL_ASSUMED)
            with gr.Accordion("費用の公表値（data/costs.csv）と出典", open=False):
                gr.Dataframe(CF.load().drop(columns=["source", "note"]), interactive=False)
                gr.Markdown("\n".join(f"- [{k}]({u})" for k, u in CF.SOURCES.items()))

            gr.Markdown(PD.SECTION)
            gr.Markdown("#### マツダは他社に比べて、どこが進んでいて、どこが足りないか")
            gr.HTML(GD.tcap("gap_table"))
            gr.Dataframe(PD.gap_table(), interactive=False, wrap=True)
            gr.Markdown("#### 費用の構造（公表値をマツダと同じ方法でならす）")
            gr.HTML(GD.tcap("cost_table"))
            gr.Dataframe(PD.cost_table(), interactive=False, wrap=True)
            with gr.Row():
                gr.Plot(PD.fig_cost_struct())
                gr.Plot(PD.fig_salary())
            gr.HTML(GD.cap("cost_struct") + GD.cap("salary"))
            gr.HTML(GD.tcap("elasticity"))
            gr.Dataframe(PD.elasticity(), interactive=False, wrap=True)
            gr.Markdown("#### 各社の人事施策（公表資料から抽出）")
            gr.Dataframe(pd.DataFrame(PD.HR_FACTS, columns=["会社", "年", "施策", "出典"]), interactive=False, wrap=True,
                         datatype=["str", "str", "str", "markdown"])
            _hr = PD.hr_table()
            gr.Plot(PD.fig_hr(_hr))
            gr.HTML(GD.cap("hr"))
            gr.HTML(GD.tcap("hr_table"))
            gr.Dataframe(_hr, interactive=False, wrap=True)
            gr.Markdown("**つまみを 1 本ずつ各社の値に変えたときの総合の差（×1000）**：どの施策が差を作るか")
            gr.HTML(GD.tcap("attribution"))
            gr.Dataframe(PD.attribution(), interactive=False, wrap=True)
            gr.Markdown(PD.INSIGHTS)
            pd_btn = gr.Button("筆者の読みを ±0.1 ずらして 30 通り試す（数秒）")
            gr.HTML(GD.tcap("robustness"))
            pd_out = gr.Dataframe(interactive=False, wrap=True)
            pd_btn.click(lambda: PD.robustness(), outputs=pd_out)
            gr.Markdown(PD.CAVEATS)
            with gr.Accordion("出典（費用・人事施策）", open=False):
                gr.Markdown(PD.SOURCES)
            gr.Markdown(PD.SUBARU_TEXT)
            gr.Plot(PD.fig_subaru())
            gr.HTML(GD.cap("subaru"))
            gr.HTML(GD.tcap("subaru_table"))
            gr.Dataframe(PD.subaru_table(), interactive=False, wrap=True)

        with gr.Tab("⑨ 規制と罰金"):
            gr.Markdown(G.SECTION)
            _rg = G.load()
            gr.Plot(G.fig_timeline(_rg))
            gr.HTML(GD.cap("timeline"))
            gr.Plot(G.fig_targets())
            gr.HTML(GD.cap("targets"))
            gr.Plot(G.fig_rd_link(d=_rg))
            gr.HTML(GD.cap("rd_link"))
            gr.Plot(G.fig_fines())
            gr.HTML(GD.cap("fines"))
            gr.Markdown("#### 🧮 EU の罰金の試算機（式は規則どおり。超過量・台数・為替は自分で置く仮定）")
            with gr.Row():
                gap9 = gr.Slider(0, 20, value=5, step=0.5, label="目標からの超過（g/km）")
                regs9 = gr.Slider(50, 300, value=150, step=10, label="EU での登録台数（千台、仮定）")
                rate9 = gr.Slider(100, 200, value=160, step=5, label="1 ユーロ＝何円（仮定）")
            cards9 = gr.HTML(do_penalty(5, 150, 160))
            for _c in (gap9, regs9, rate9):
                _c.change(do_penalty, [gap9, regs9, rate9], cards9)
            gr.Markdown("#### 出来事の一覧")
            gr.HTML(GD.tcap("regs"))
            gr.Dataframe(G.table(_rg), interactive=False, wrap=True)
            with gr.Accordion("出典", open=False):
                gr.Markdown(G.sources_md(_rg))

        with gr.Tab("⑩ 2030 年に向けて"):
            gr.Markdown(P30.SECTION)
            gr.Markdown("### ① 起こしたい変化（マツダの公表）")
            gr.HTML(GD.tcap("published"))
            gr.Dataframe(P30.table_published(), interactive=False, wrap=True, datatype=["str", "str", "str", "str", "markdown"])
            gr.Markdown("### ② 課題（公表の事実）")
            gr.HTML(GD.tcap("challenges"))
            gr.Dataframe(P30.table_challenges(), interactive=False, wrap=True, datatype=["str", "str", "str", "markdown"])
            gr.Markdown("### ③ 打ち手（デモの提案）")
            gr.HTML(GD.tcap("actions"))
            gr.Dataframe(P30.table_actions(), interactive=False, wrap=True)
            gr.Markdown("### ④ やるとどんな姿になるか（シミュレーション）　右の列の数字を変えて ▶ を押すと、自分のプランで比べられます")
            with gr.Row():
                df10 = gr.Dataframe(_plan_df(), interactive=True, scale=2)
                with gr.Column(scale=1):
                    b10 = gr.Button("▶ 2030 年まで走らせる", variant="primary")
                    b10g = gr.Button("🎞 プランの組織アニメ（30 秒ほど）")
            _f1, _f2, _t, _ = do_plan(_plan_df())
            plot10 = gr.Plot(_f1)
            gr.HTML(GD.cap("before_after"))
            gr.HTML(GD.tcap("plan"))
            tab10 = gr.Dataframe(_t, interactive=False, wrap=True)
            plot10b = gr.Plot(_f2)
            gr.HTML(GD.cap("plan_rd"))
            gif10 = gr.HTML()
            gr.Markdown(P30.READING)
            gr.Markdown(OL.SECTION)
            gr.Plot(OL.fig_range())
            gr.HTML(GD.cap("range"))
            gr.HTML(GD.tcap("outlook"))
            gr.Dataframe(OL.table(), interactive=False, wrap=True)
            gr.Markdown(OL.reading())
            with gr.Accordion("仮定と出典", open=False):
                gr.Markdown(P30.ASSUMPTIONS + "\n\n" + P30.SOURCES_MD)
            b10.click(do_plan, [df10], [plot10, plot10b, tab10, gif10])
            b10g.click(do_plan_gif, [df10], gif10)

        with gr.Tab("⑩-2 ファイブフォースで未来を検証"):
            gr.Markdown(FF.SECTION)
            gr.Markdown("### 1. 公表の事実（2025〜26 年）")
            gr.HTML(GD.tcap("ff_facts"))
            gr.Dataframe(FF.facts_table(), interactive=False, wrap=True, datatype=["str", "str", "markdown"])
            gr.Markdown("### 2. 地域ごとの BEV・HEV の広がり方")
            gr.Plot(FF.fig_mix())
            gr.HTML(GD.cap("ff_mix"))
            gr.HTML(GD.tcap("ff_mix_table"))
            gr.Dataframe(FF.mix_table(), interactive=False, wrap=True)
            gr.Markdown("### 3. 5 つの力の強さと、モデルへの入れ方")
            gr.HTML(GD.tcap("ff_forces"))
            gr.Dataframe(FF.forces_table(), interactive=False, wrap=True)
            gr.Markdown("### 4. 未来の見通しはどう変わるか")
            gr.Plot(FF.fig_steps())
            gr.HTML(GD.cap("ff_steps"))
            gr.Plot(FF.fig_range())
            gr.HTML(GD.cap("ff_range"))
            gr.Plot(FF.fig_drivers())
            gr.HTML(GD.cap("ff_drivers"))
            _fft = FF.table()
            gr.HTML(GD.tcap("ff_table"))
            gr.Dataframe(_fft, interactive=False, wrap=True)
            gr.Markdown(FF.reading(_fft))
            gr.Markdown("### 5. これまでの検証はどう変わるか")
            gr.Markdown("#### ② もしも")
            gr.HTML(GD.tcap("ff_whatif"))
            gr.Dataframe(FF.whatif_table(), interactive=False, wrap=True)
            gr.Markdown("#### ⑩ 2030 プラン")
            gr.HTML(GD.tcap("ff_plan"))
            gr.Dataframe(FF.plan_table(), interactive=False, wrap=True)
            gr.Markdown("#### ⑪ 入れる順番")
            gr.HTML(GD.tcap("ff_order"))
            gr.Dataframe(FF.order_table(), interactive=False, wrap=True)
            gr.Markdown("#### ⑤ 別の歴史（▶ で計算。③ の最適化が済んでいなければ、ここで最適化します。1 分ほど）")
            b10f = gr.Button("🌪️ 5 つの力のくじを足した別の歴史で試す")
            plot10f = gr.Plot()
            gr.HTML(GD.cap("ff_stress"))
            gr.HTML(GD.tcap("ff_stress"))
            tab10f = gr.Dataframe(interactive=False, wrap=True)
            b10f.click(do_forces_stress, [st], [plot10f, tab10f, st])
            gr.Markdown(FF.IMPACT)
            gr.Markdown(FF.CAVEATS)
            with gr.Accordion("出典", open=False):
                gr.Markdown(FF.sources_md())

        with gr.Tab("⑪ 締め：R&D のあるべき姿と DevOps"):
            gr.Markdown(RI.SECTION)
            gr.Markdown("### 1. R&D の目標の姿（2030 年）")
            gr.HTML(GD.tcap("target"))
            gr.Dataframe(RI.target_table(), interactive=False, wrap=True)
            _g1, _gt, _gs, _gtr, _go = do_ideal()
            gr.Markdown("### 2. ギャップ：今のままでは、どこが届かないか")
            gr.Plot(_g1)
            gr.HTML(GD.cap("gap"))
            gr.HTML(GD.tcap("gap_ri"))
            gr.Dataframe(_gt, interactive=False, wrap=True)
            gr.Markdown("### 3. ギャップを埋める実践（DevOps・MLOps・人の DevOps）と入れる順番")
            gr.HTML(GD.tcap("practice"))
            gr.Dataframe(RI.practice_table(), interactive=False, wrap=True)
            gr.Plot(RI.fig_roadmap())
            gr.HTML(GD.cap("roadmap"))
            gr.Plot(_gs)
            gr.HTML(GD.cap("order_search"))
            gr.Markdown("### 4. 入れたときの R&D の姿")
            gr.Plot(_gtr)
            gr.HTML(GD.cap("trajectory"))
            gr.HTML(GD.tcap("order"))
            gr.Dataframe(_go, interactive=False, wrap=True)
            gr.Markdown(RI.READING)
            gr.Markdown(RI.PRINCIPLES)

        with gr.Tab("📖 用語集"):
            gr.Dataframe(pd.DataFrame(X.GLOSSARY, columns=["用語", "正式名・別名", "意味", "たとえ"]), interactive=False, wrap=True)
        with gr.Tab("出典と仮定"):
            gr.Markdown(X.SOURCES)

    demo.load(lambda: do_history("史実（筆者の読み）"), None, [gif1, cards1, plot1, plot1b, ev1, plot1c, tab1c])

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft(primary_hue="red", neutral_hue="slate"), css=CSS)
