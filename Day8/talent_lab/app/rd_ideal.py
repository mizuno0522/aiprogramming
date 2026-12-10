"""締め：R&D のあるべき姿から逆算して、DevOps をどう取り入れるか。

順番は「① R&D の目標の姿 → ② ギャップ → ③ ギャップごとの DevOps・MLOps・人の DevOps と入れる順番 → ④ 入れたときの R&D の姿 → ⑤ 原則」。
DevOps は目的ではなく手段。目的は R&D の姿です。

区分：【公表】マツダの目標／【提案】このデモの目標値と打ち手／【仮定】効き目の換算／【条件】安全と法規適合（点数と引き換えにしない）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import plan2030 as P30
import rd as R
import talent as T

SQ = np.array(P30.STATUS_QUO, float)
YRS = list(range(2027, 2036))

# ---------------------------------------------------------------- ① R&D の目標の姿（2030）
# key, 面, 指標, 向き(+1 大きいほど良い / -1 小さいほど良い), 目標, 区分, 根拠
TARGETS = [
    ("lead", "速さ", "企画→量産・配信のリードタイム（月）", -1, 18.0, "提案", "EV の開発工数 50% 減・開発生産性 3 倍（公表）に合わせた置き値"),
    ("elec", "構成", "R&D のうち電気電子・電池・ソフト・AI の割合", +1, 0.47, "提案", "電動車 15%（公表）と SDV に要る構成の置き値"),
    ("ready", "能力", "2030〜35 年への備え（MBD・DevOps の成熟 × 人の合い方）", +1, 0.78, "提案", "これに届けば電動車 15%（公表）に届く、という ⑩ の仮定"),
    ("cfr", "出荷時の品質", "変更の失敗率（検証で戻る割合）", -1, 0.13, "提案", "安全はワーストケースで設計して出荷時に固定。そのうえでの改善の失敗率"),
    ("deploy", "学ぶ速さ（製品）", "価値を届け直す回数（回/年）", +1, 6.0, "提案", "OTA・現場データで毎年届け直す（安全機能は除く）"),
    ("mttr", "学ぶ速さ（製品）", "問題からの復旧（月）", -1, 6.5, "提案", "現場データから原因を見つけて直すまで"),
    ("eng", "学ぶ速さ（人）", "ワークエンゲージメント（換算）", +1, 5.0, "公表", "2028 年 3 月期に 5.0 以上（マツダの人的資本の目標）"),
    ("xev", "規制・市場", "電動車（EV）比率（換算）", +1, 0.15, "公表", "2030 年に 20〜25 万台・約 15%（2030 経営方針の進捗、2026-05）"),
]
FIXED = [
    ("出荷時の安全", "安全機能はワーストケースで設計し、出荷時に固定。OTA は検証済みの範囲の改善だけ", "提案（第 7 回と同じ前提）"),
    ("法規適合", "認証試験の条件・手順・結果を、モデルと記録で 100% 追える（2024 年の不正を繰り返さない）", "提案"),
    ("差別化", "自前で持つのは「走る歓び」の制御と体験。共通部分は組む（ライトアセット）", "公表の方針に沿う"),
]

# ---------------------------------------------------------------- ③ ギャップを埋める実践（束）と順番
#           keep learn hire focus digital loop ally
BUNDLES = {
    "A": dict(name="測る・追える土台", delta=[0, .05, 0, .05, .05, 0, 0],
              practices=[("DevOps", "DORA の 4 指標＋人の指標（スキル不足・学び直し・異動・エンゲージメント）を毎月測る"),
                         ("DevOps", "要求 → モデル → 試験 → 認証の記録をつなぐトレーサビリティ（法規適合をコードと記録で守る）"),
                         ("人の DevOps", "スキル台帳：誰が何をできるかを測る")],
              gaps="出荷時の品質・法規適合・能力"),
    "B": dict(name="検証を前へ（MBD の継続的インテグレーション）", delta=[0, 0, 0, 0, .05, .15, 0],
              practices=[("DevOps", "クルマ 1 台分のモデルを毎日つないで自動で回す（SILS・HILS の回帰試験）"),
                         ("DevOps", "仮想と実機の検証を同じパイプラインに（安全ゲートつき）"),
                         ("MLOps", "AI で作った車両モデル・制御モデルの版管理と精度の監視")],
              gaps="速さ・出荷時の品質"),
    "C": dict(name="出荷後も学ぶ（OTA＋現場データ）", delta=[0, 0, .2, 0, 0, .25, .15],
              practices=[("DevOps", "OTA の配信パイプライン：段階配信・ロールバック・安全機能は対象外"),
                         ("MLOps", "Co-Pilot・ADAS の現場データ → 学習 → 検証 → 配信、性能の劣化（ドリフト）の監視"),
                         ("協業", "E/E・車載 OS・電池は組んで共通化し、自前の人はソフトの体験に回す")],
              gaps="学ぶ速さ（製品）・構成"),
    "D": dict(name="人と組織の DevOps", delta=[.05, .2, 0, 0, 0, 0, 0],
              practices=[("人の DevOps", "スキル不足を測る → 学ぶ（MBD 講座・AI 道場）→ 社内公募で動く → また測る、を四半期で回す"),
                         ("人の DevOps", "エンジン・実験の人を解雇せず電池・電気電子・ソフトへ（オールマツダ出向・e-MAZDA の型）"),
                         ("MLOps", "AX 人材 400 人が業務の AI を作り、運用し、測る（MAX プロジェクト）")],
              gaps="学ぶ速さ（人）・構成・能力"),
}
ORDERS = {
    "おすすめ：土台 → 前倒し検証 → 出荷後の学習 → 人の本格投資": "ABCD",
    "OTA から先に：出荷後の学習 → 前倒し検証 → 土台 → 人": "CBAD",
    "今のまま（何も足さない）": "",
}
# 【条件】安全の条件：出荷後の学習（C＝OTA・MLOps の配信）は、測る・追える土台（A）と前倒しの検証（B）の後でなければ入れない。
# 安全と法規適合は点数と引き換えにしない「条件」なので、順番の探索では満たさない順番を外す。


def feasible(order: str) -> bool:
    return "C" not in order or all(order.index(x) < order.index("C") for x in "AB" if x in order)


def policy(order: str, start: int = 2027, name: str = "") -> T.Policy:
    """2027 年から 1 年に 1 束ずつ足していく方針（足した束はそのあとも続ける）。"""
    p = T.history_policy()
    p.x[P30.E7] = SQ
    yearly = {}
    for y in YRS:
        v = SQ.copy()
        for k, b in enumerate(order):
            if y >= start + k:
                v = v + np.array(BUNDLES[b]["delta"], float)
        yearly[y] = list(np.clip(v, 0, 1))
    p.yearly = yearly
    p.name = name or order
    return p


def search_orders() -> pd.DataFrame:
    """4 つの束の入れ方 24 通りを全部シミュレーションして並べる（安全の条件を満たすかの印つき）。"""
    import itertools
    rows = []
    for o in itertools.permutations("ABCD"):
        o = "".join(o)
        pol = policy(o)
        rec = T.simulate(pol)
        rows.append(dict(order=o, label=" → ".join(BUNDLES[b]["name"].split("（")[0] for b in o), score=T.eval_policy(pol),
                         lead=rec["lead"][2030 - T.T0], feasible=feasible(o)))
    return pd.DataFrame(rows).sort_values("score", ascending=False).reset_index(drop=True)


def fig_search(df: pd.DataFrame | None = None):
    df = search_orders() if df is None else df
    fig = go.Figure(go.Bar(x=df.order, y=df.score, marker_color=np.where(df.feasible, "#c0392b", "#cfcfcf"),
                           customdata=np.stack([df.label, np.where(df.feasible, "満たす", "満たさない（OTA が土台・検証より先）")], axis=1),
                           hovertemplate="%{x}：%{customdata[0]}<br>点数 %{y:.4f}<br>安全の条件：%{customdata[1]}<extra></extra>"))
    best = df[df.feasible].iloc[0]
    fig.add_annotation(x=best.order, y=best.score, text="条件を満たす中で最上位", showarrow=True, ay=-35)
    fig.update_layout(height=340, margin=dict(l=40, r=10, t=60, b=40), yaxis=dict(range=[df.score.min() - 0.002, df.score.max() + 0.002]),
                      title="入れる順番 24 通りを全部ためす（赤＝安全の条件を満たす、灰＝満たさない。A 土台／B 前倒し検証／C 出荷後の学習／D 人）")
    return fig


def state(rec: dict, year: int) -> dict:
    """その年の R&D の姿（指標の値）。"""
    i = year - T.T0
    df = R.portfolio(rec)
    tot = df[R.KEYS].sum(1).iloc[i]
    comp = P30.compliance(rec).set_index("year")
    return dict(lead=rec["lead"][i], elec=df[["EE", "BATT", "SW", "AI"]].sum(1).iloc[i] / tot,
                ready=rec["ready"][i], cfr=rec["cfr"][i], deploy=rec["deploy"][i], mttr=rec["mttr"][i],
                eng=P30._eng(rec, i), xev=comp.loc[year, "xev"] if year >= 2025 else np.nan, rd_people=tot)


def progress(v: float, v0: float, target: float, sign: int) -> float:
    """2025 年の値から目標までのうち、何割進んだか（1 で到達）。"""
    if (target - v0) * sign <= 0:
        return 1.0
    return float(np.clip((v - v0) / (target - v0), -0.5, 1.2))


def run() -> dict:
    out = {}
    for label, order in ORDERS.items():
        pol = policy(order, name=label)
        rec = T.simulate(pol)
        out[label] = dict(order=order, rec=rec, policy=pol, score=T.eval_policy(pol))
    pl = T.simulate(P30.scenarios()["2030 プランをやる"])
    out["（参考）全部を 2027 年に一度に"] = dict(order="ABCD 同時", rec=pl, policy=None, score=T.eval_policy(P30.scenarios()["2030 プランをやる"]))
    return out


def gap_table(res: dict | None = None, year: int = 2030) -> pd.DataFrame:
    res = res or run()
    base = next(iter(res.values()))["rec"]
    s0 = state(base, 2025)
    rows = []
    for key, face, label, sign, tgt, kind, why in TARGETS:
        fmt = (lambda x: f"{x:.0%}") if key in ("elec", "xev") else ((lambda x: f"{x:.1%}") if key == "cfr" else (lambda x: f"{x:.2f}" if key in ("ready", "eng") else f"{x:.1f}"))
        row = [face, label, fmt(s0[key]), fmt(tgt), kind]
        for name, v in res.items():
            s = state(v["rec"], year)
            row.append(f"{fmt(s[key])}（{progress(s[key], s0[key], tgt, sign):.0%}）")
        rows.append(row)
    return pd.DataFrame(rows, columns=["面", "指標", "2025", "2030 目標", "区分"] + [f"2030・{k}" for k in res])


def fig_gap(res: dict | None = None, year: int = 2030):
    res = res or run()
    base = next(iter(res.values()))["rec"]
    s0 = state(base, 2025)
    labels = [f"{face}｜{label}" for _, face, label, *_ in TARGETS]
    colors = ["#c0392b", "#e67e22", "#9e9e9e", "#5b8def"]
    fig = go.Figure()
    for k, (name, v) in enumerate(res.items()):
        s = state(v["rec"], year)
        vals = [progress(s[key], s0[key], tgt, sign) * 100 for key, _, _, sign, tgt, *_ in TARGETS]
        fig.add_trace(go.Bar(y=labels, x=vals, name=name, orientation="h", marker_color=colors[k % 4],
                             hovertemplate="%{y}<br>2025→目標のうち %{x:.0f}% 進んだ<extra>" + name + "</extra>"))
    fig.add_vline(x=100, line=dict(color="#2e7d32", dash="dash"))
    fig.add_annotation(x=100, y=1.04, yref="paper", text="目標", showarrow=False, font=dict(color="#2e7d32"))
    fig.update_layout(barmode="group", height=560, margin=dict(l=10, r=10, t=60, b=30), legend=dict(orientation="h", y=-0.08),
                      title=f"R&D の目標の姿までの距離（{year} 年。2025 年→目標のうち何 % 進んだか、100% で到達）",
                      yaxis=dict(autorange="reversed"), xaxis=dict(title="%", range=[-20, 125]))
    return fig


def fig_roadmap(order: str = "ABDC"):
    fig = go.Figure()
    pal = {"A": "#4c78a8", "B": "#b279a2", "C": "#e45756", "D": "#54a24b"}
    for k, b in enumerate(order):
        bd = BUNDLES[b]
        y0 = 2027 + k
        fig.add_trace(go.Bar(y=[f"{k + 1}. {bd['name']}"], x=[2035.5 - y0], base=[y0 - 0.5], orientation="h", marker_color=pal[b],
                             text=[f"{y0} 年から：" + "／".join(p for _, p in bd["practices"][:1])], textposition="inside", insidetextanchor="start",
                             hovertemplate="<br>".join(f"[{t}] {p}" for t, p in bd["practices"]) + f"<br>埋めるギャップ：{bd['gaps']}<extra></extra>",
                             showlegend=False))
    fig.update_layout(height=300, margin=dict(l=10, r=10, t=50, b=30), title="入れる順番（1 年に 1 つずつ足して、そのあとは続ける。棒にマウスで中身）",
                      yaxis=dict(autorange="reversed"), xaxis=dict(range=[2026.5, 2035.5], dtick=1), barmode="overlay")
    return fig


def fig_trajectory(res: dict | None = None):
    res = res or run()
    keys = [("lead", "リードタイム（月）↓"), ("deploy", "届け直す回数（回/年）↑"), ("cfr", "変更の失敗率 ↓"), ("ready", "備え ↑"),
            ("elec", "電気電子・電池・ソフト・AI の割合 ↑"), ("eng", "エンゲージメント（換算）↑")]
    fig = make_subplots(rows=2, cols=3, subplot_titles=[t for _, t in keys], vertical_spacing=0.16, horizontal_spacing=0.07)
    yrs = list(range(2024, 2036))
    colors = ["#c0392b", "#e67e22", "#9e9e9e", "#5b8def"]
    tgt = {k: t for k, _, _, _, t, *_ in TARGETS}
    for c, (name, v) in enumerate(res.items()):
        df = R.portfolio(v["rec"])
        tot = df[R.KEYS].sum(1)
        for j, (k, _) in enumerate(keys):
            if k == "elec":
                ys = [(df[["EE", "BATT", "SW", "AI"]].sum(1) / tot).iloc[y - T.T0] for y in yrs]
            elif k == "eng":
                ys = [P30._eng(v["rec"], y - T.T0) for y in yrs]
            else:
                ys = [v["rec"][k][y - T.T0] for y in yrs]
            fig.add_trace(go.Scatter(x=yrs, y=ys, name=name, legendgroup=name, showlegend=(j == 0),
                                     line=dict(color=colors[c % 4], width=3 if c == 0 else 2, dash="dot" if name.startswith("（参考）") else None)),
                          j // 3 + 1, j % 3 + 1)
    for j, (k, _) in enumerate(keys):
        fig.add_hline(y=tgt[k], line=dict(color="#2e7d32", dash="dash"), row=j // 3 + 1, col=j % 3 + 1)
        fig.add_vline(x=2026.5, line=dict(color="#bbb", dash="dot"), row=j // 3 + 1, col=j % 3 + 1)
    fig.update_yaxes(tickformat=".0%", row=1, col=3)
    fig.update_yaxes(tickformat=".0%", row=2, col=2)
    fig.update_layout(height=600, margin=dict(l=40, r=10, t=60, b=30), legend=dict(orientation="h", y=1.12),
                      title="入れる順番で R&D の姿はどう動くか（緑の破線が目標）")
    return fig


def order_table(res: dict | None = None) -> pd.DataFrame:
    res = res or run()
    rows = []
    for name, v in res.items():
        s = state(v["rec"], 2030)
        rows.append([name, f"{v['score']:.3f}", f"{s['lead']:.1f}", f"{s['cfr']:.1%}", f"{s['deploy']:.1f}", f"{s['ready']:.2f}", f"{s['rd_people']:,.0f}"])
    return pd.DataFrame(rows, columns=["入れ方", "まとめた点数（史実＝1）", "リードタイム（月）", "失敗率", "届け直す回数", "備え", "R&D 人数"])


def practice_table() -> pd.DataFrame:
    rows = []
    for b, bd in BUNDLES.items():
        for t, p in bd["practices"]:
            rows.append([f"{b}. {bd['name']}", t, p, bd["gaps"], "・".join(f"{T.LEVER_SHORT[l]} +{d:.2f}" for l, d in zip(T.LEVERS, bd["delta"]) if d)])
    return pd.DataFrame(rows, columns=["束", "種類", "実践", "埋めるギャップ", "モデルのつまみ（2027〜）"])


def target_table() -> pd.DataFrame:
    a = [(face, label, (f"{t:.0%}" if key in ("elec", "xev") else (f"{t:.0%}" if key == "cfr" else f"{t:g}")), kind, why) for key, face, label, sign, t, kind, why in TARGETS]
    a += [(face, txt, "固定", kind, "") for face, txt, kind in FIXED]
    return pd.DataFrame(a, columns=["面", "指標・条件", "2030 の目標", "区分", "根拠"])


SECTION = """
🎯 **ねらい**：ゴールは **DevOps ではなく R&D の姿**。2030 年にマツダの R&D がどうなっていたいかを先に決め、そこから逆算して、どの仕組みをどの順番で入れるかを決める。

#### まず言葉をそろえる：3 つの「回す仕組み」
3 つとも **「作る → 出す → 測る → 直す」を小さく速く回し続ける仕組み** です。違うのは **何を回すか** だけです。

| 仕組み | 何を回すか | クルマの開発でいうと | 回っているかを測る指標 |
|---|---|---|---|
| **DevOps** | ソフトと車両の **変更** | 設計を変えたら、クルマ 1 台分のモデルで自動で試験し（MBD）、安全の確認を通ったものだけを量産や OTA（無線の更新）で届け、市場の不具合から直す | 企画→量産のリードタイム、届け直す回数、変更の失敗率、復旧の速さ（DORA の 4 指標を車向けに換算） |
| **MLOps** | **AI のモデル** | Co-Pilot・運転支援・AI で作った制御モデルを、現場データで学ばせ → 検証して → 配信し、性能が落ちていないか見張る | 精度、性能の劣化（ドリフト）、学び直すまでの日数（第 7 回） |
| **人の DevOps**（このデモの造語） | **人のスキルと配置** | 足りないスキルを測る → 学ぶ（MBD 講座・AI 道場）→ 社内公募で動く → また測る、を四半期ごとに回す。解雇せずに、エンジンの人を電池・ソフトへ | スキルの不足、学び直した人数、異動の人数、エンゲージメント |

#### 5 つの段（このタブの順番）
1. **R&D の目標の姿を決める**：速さ・構成（電気電子・電池・ソフト・AI の割合）・能力・出荷時の品質と安全・学ぶ速さ。⑩ の公表目標から逆算
2. **ギャップを測る**：2025 年と、今のままの 2030 年は、目標からどれだけ離れているか
3. **打ち手を 4 つの「束」にまとめ、どれから入れるかを決める**：上の 3 つの仕組みから、必要な実践を選んで束ねる
   - **A 測る・追える土台**：指標と記録とスキル台帳。何が速く・遅く・壊れているかが見えないと、直せない
   - **B 検証を前へ**：クルマ 1 台分のモデルを毎日回し、量産の前に不具合を見つける（DevOps）
   - **C 出荷後も学ぶ**：OTA と現場データで、売った後も機能を直し・良くする（DevOps＋MLOps）
   - **D 人と組織**：スキルの不足を測って学び、社内公募で動かす（人の DevOps）
4. **順番を変えると 2030 年の R&D がどうなるかを見る**：A〜D を 2027 年から 1 年に 1 つずつ入れる順番は 24 通り。全部シミュレーションし、「安全と法規適合が先」という条件で絞る
5. **言えることを原則にまとめる**：歴史とシミュレーションから、R&D の姿ごとに「どう取り入れるか」を 7 つに
"""

READING = """
**読み方**
- **順番は 24 通りを全部ためして、AI ではなく「全数探索」で比べる**。条件なしの最上位は「出荷後の学習（OTA）を先に」。上げ幅が一番大きい束を先に入れると、早く効くからです。
- しかし **安全と法規適合は点数と引き換えにしない条件**。記録と安全ゲート（A）、前倒しの検証（B）が無いまま OTA を回すことはしない、という条件で外すと、残った中の上位は **B・A → C → D の並び**（土台と検証の順は点数がほぼ同じなので、「測ってから変える」で A を先に置いた）。
- 条件を守るために払う点数は **ほんのわずか**（条件なしの最上位 1.024 に対して 1.021、2030 年のリードタイムで約 0.4 か月）。「もしも」の差（0.9〜1.1）と比べると誤差の大きさです。**安全を先に置いても、R&D の姿はほとんど遅れない**、というのがこの探索の答えです。
- 人の DevOps（D）が最後に来るのは、モデルでは育成の効き目が遅れて出るため。実際には **A のスキル台帳で 2027 年から測り始め**、本格的な投資を 2030 年に足す、と読んでください。
- どの順番でも **R&D の構成は目標の割合に近づく**（エンジン・実験の人を解雇せず、電池・電気電子・ソフトへ動かす前提）。差が出るのは **速さと学ぶ速さ**。
- 「全部を 2027 年に一度に」は点数が一番高いが、人と予算に限りがある実際の組織では難しい（モデルには人と予算の上限が入っていない）。
"""

PRINCIPLES = """
### R&D のあるべき姿と、そこへ向かう DevOps の原則（歴史とシミュレーションから）

| # | R&D の姿（目的） | DevOps の取り入れ方（手段） | 歴史の根拠（公開資料） | シミュレーションで見えたこと（仮定のモデル） |
|---|---|---|---|---|
| 1 | **人を資産として持ち続け、構成を毎年入れ替える R&D** | 人の DevOps：スキル不足を測る → 学ぶ → 社内公募で動く → また測る | 1975 年のオールマツダ出向（延べ約 7,900 人、解雇なし）、e-MAZDA（23 本部から約 300 人）、社内公募の通年化 | 「1975 年に解雇していたら」は稼ぐ力 0.72・人と組織 0.85。2030 年に向けても、構成の入れ替わりは解雇なしで起きる |
| 2 | **出荷時に安全と法規適合が固まっている R&D** | 先に「測る・追える土台」：要求 → モデル → 試験 → 認証の記録をつなぐ。安全機能はワーストケースで設計し出荷時に固定 | 2024 年の型式指定の不正（5 試験）、第 7 回の前提 | 24 通りの順番のうち、安全の条件（OTA は土台と検証の後）を満たす最上位と、条件なしの最上位との差は 0.003（リードタイムで約 0.4 か月）。安全を先に置いても R&D の姿はほとんど遅れない |
| 3 | **検証が前にある R&D（Shift-left）** | MBD の継続的インテグレーション：クルマ 1 台分のモデルを毎日回す | 2004 年の MBD 着手、MBD 講座で約 900 人、開発生産性 3 倍（公表） | MBD の成熟がリードタイムと失敗率を下げる。「リーマンで開発投資を止めていたら」は 0.99 |
| 4 | **出荷後も学ぶ R&D（ただし安全機能は除く）** | OTA の段階配信とロールバック、MLOps（現場データ → 学習 → 検証 → 配信、ドリフト監視） | ファクトリー OTA、Co-Pilot、トヨタ・デンソーと E/E・ADAS の協業 | 学ぶ速さ（届け直す回数）が一番伸びる束。点数だけなら最初に入れたくなるが、安全の条件で A・B の後に置く |
| 5 | **絞って共通化し、差別化に人を集める R&D** | 共通は組む（ライトアセット）、エンジン半分・制御ソフト 2/3 で浮いた人を SDV へ | 5 チャネルの失敗、2006 年の一括企画、電動化投資 1.2 兆円（公表） | 「5 チャネルに広げなかったら」1.05、「SDV をすべて自前で」0.95 |
| 6 | **AI を使う人が運用まで持つ R&D** | MLOps を R&D と業務の両方に：AX 人材 400 人が AI を作り・運用し・測る | AI 道場 → MAX プロジェクト、2026 年に MBD・AI イノベーションを含むクルマ開発本部 | 人の DevOps はエンゲージメントを公表目標 5.0 の上に保つ。育成の効き目は遅れて出るので、測るのは 2027 年から（A のスキル台帳） |
| 7 | **方針も継続的に直す R&D 経営** | 目標の姿・指標・前提条件を毎年見直す（過学習しない） | 危機は毎回違う形で来た（燃費・バブル・金融・感染症・関税・規制の揺り戻し） | 別の歴史 30 本の平均は「史実だけで鍛えた方針」1.05、「別の歴史でも鍛えた方針」1.12、いちばん悪い歴史で 0.96 と 1.04（筆者の実行、seed で変わる） |

#### ひとことで

**「R&D のあるべき姿を先に決め、そこへ向けて、測る・追える土台 → 前倒しの検証 → 出荷後の学習 → 人と組織の学習の本格投資 の順に DevOps を取り入れる。安全と法規適合は点数と引き換えにせず、出荷時に固定する」**。
DevOps は目的ではなく、R&D の姿に近づくための手段です。入口は、R&D の指標（リードタイム・失敗率・届け直す回数・構成）と人の指標（スキル不足・学び直し・異動・エンゲージメント）を、毎月同じ画面で測ることです。

> 注意：シミュレーションの数字は、実績に較正したうえで仮定の式から出た「差」の傾向です。順番の点数差は小さく、式の形で入れ替わりえます。だから順番は点数ではなく、安全の条件で決めています。大事なのは、**仮定を書き出し、測り、外れたら直す** というループそのものです。
"""
