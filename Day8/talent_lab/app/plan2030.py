"""2030 年に向けて：起こしたい変化・課題・打ち手・到達像。

区分を 3 つに分けています。
- 【公表】マツダが公表している目標・事実（出典つき）
- 【提案】このデモが置いた打ち手（筆者の提案。シミュレータのつまみ E7 = 2027〜35 年に対応）
- 【仮定】打ち手の効き目を数字にするための換算（電動車比率・欧州 CO2・エンゲージメントの換算など）
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import rd as R
import talent as T

Y0, Y1 = 2020, 2035
E7 = T.ERA_KEYS.index("E7")

SRC = {
    "M26": ("Car Watch：2026 年 3 月期決算と 2030 経営方針の進捗（2026-05-12）", "https://car.watch.impress.co.jp/docs/news/2107979.html"),
    "K26": ("くるまのニュース：毛籠社長の 2030 年ビジョン", "https://kuruma-news.jp/post/1057446"),
    "L25": ("マツダ：マルチソリューション説明会・ライトアセット戦略（2025-03-18）", "https://newsroom.mazda.com/en/publicity/release/2025/202503/250318a.html"),
    "P22": ("MONOist：2030 経営方針（2022-11）", "https://monoist.itmedia.co.jp/mn/articles/2211/24/news073.html"),
    "HC": ("マツダ：人的資本（Human capital）", "https://www.mazda.com/en/sustainability/social/human-capital/"),
    "O26": ("マツダ：2026 年 4 月の組織改正（2026-01-30）", "https://newsroom.mazda.com/en/publicity/release/2026/202601/260130a.html"),
    "EDB": ("EDINET DB：マツダの中期経営計画のまとめ", "https://edinetdb.jp/company/E02163/midterm-plans/"),
    "EU": ("欧州委員会：乗用車の CO2 基準", "https://climate.ec.europa.eu/eu-action/transport-decarbonisation/road-transport/cars-and-vans_en"),
    "MT": ("経済産業省：SDV 人材の見通し", "https://www.meti.go.jp/policy/mono_info_service/mono/automobile/jido_soko/01sdv_wg/pdf/r6dx01sdv1.pdf"),
}


def _link(codes: str) -> str:
    return "・".join(f"[{c}]({SRC[c][1]})" for c in codes.split(","))


# ---------------------------------------------------------------- 1. 起こしたい変化【公表】
PUBLISHED = [
    ("ビジョン", "「走る歓び」で移動体験の感動を創造し続ける、クルマ好きの会社（2030 VISION）。台数ではなく「選ばれる理由」で勝つ", "2030", "O26,K26"),
    ("電動化", "電動車（EV）を 20〜25 万台、グローバル販売の約 15% に。ハイブリッドを 1 車種から 4 車種へ。自社開発 EV は 2027〜29 年に投入", "2030", "M26,K26"),
    ("投資", "2030 年までの電動化投資を、当初の 1.5〜2 兆円規模から 1.2 兆円に絞る（ライトアセット・長安との共同開発 4 車種）", "2030", "M26,K26"),
    ("収益構造", "フェーズ 2 で原価 1,000 億円・固定費 1,000 億円、計 2,000 億円の構造改革。営業利益率で約 4% 相当の改善。関税などを自力で吸収できる構造へ", "2027 頃", "M26"),
    ("開発の効率", "開発生産性 3 倍。2027 年の EV は開発工数 50% 減・開発投資 40% 減。エンジンの種類は半分以下、制御ソフトは 2/3 に", "2027", "L25"),
    ("生産", "国内生産 70 万台を維持。EV とエンジン車を既存ラインで混流（初期投資 85% 減・量産準備 80% 減）", "2030", "M26,L25"),
    ("AI・組織", "AI で全社を変える「MAX プロジェクト」をフェーズ 3 で推進。2026 年 4 月に R&D を 8 本部から 4 本部へ、MBD・AI イノベーションを含むクルマ開発本部", "2028〜30", "M26,O26"),
    ("人", "ワークエンゲージメント 4.9 → 5.0 以上（2028 年 3 月期）。AX 人材（業務と AI がわかる人）400 人、間接部門 1 人あたり売上高を 2023 年 3 月期の 2 倍（2031 年 3 月期）", "2028〜31", "HC"),
    ("環境", "自社工場のカーボンニュートラル 2035 年、2050 年に全体", "2035", "P22"),
]

# ---------------------------------------------------------------- 2. 課題【公表の事実】
CHALLENGES = [
    ("稼ぐ力が細った", "2026 年 3 月期の営業利益率 1.0%（515 億円）。米国の関税で 1,549 億円の減益。台数 122.3 万台（8 万台減）", "M26"),
    ("電動化の時期が読めない", "EV 市場の拡大は 2030 年以降と見るが時期は不確実。米国の電動車補助金の終了、中国の需要の落ち込み", "K26"),
    ("規制が両方向に揺れる", "欧州は 2030 年 49.5 g/km（2021 年の約半分）。一方で米国は CAFE の罰金 0・GHG 基準を撤回。両にらみの技術と人が要る", "EU"),
    ("規模が小さい", "国内 7 社で売上高 5 位、生産台数 5 位。規模が一番近い SUBARU（売上高 4.8 兆円）とほぼ同じ。研究開発費比率 3.3% は SUBARU 2.9% より高いが、ホンダ 5.5%・日産 4.7% より低い（⑧ タブ）", "M26"),
    ("ソフト・SDV の人が足りない", "国内の SDV 人材は 2030 年に約 5.1 万人必要という国の見通し。ベンチマークの SUBARU は人数を出していない（AI 拠点 SUBARU Lab を 2 拠点に拡張）。ホンダは社名つきで 2,000 人の目標（⑧ タブ）", "MT"),
    ("法規適合の仕組み", "2024 年に型式指定の認証試験で不正（5 試験）。確認の仕組みとガバナンスの弱さを原因に挙げた（⑨ タブ）", "M26"),
]

# ---------------------------------------------------------------- 3. 打ち手【提案】（つまみ E7 = 2027〜35 年）
#                 keep  learn hire focus digital loop ally
STATUS_QUO = list(T.HISTORY["E6"])                   # 2020 年代前半の強さのまま
PLAN = [0.90, 0.85, 0.70, 0.85, 0.95, 0.85, 0.90]
ACTIONS = [
    ("人", "雇用維持 0.85 → 0.90", "keep", "エンジン・実験の人を、解雇ではなく社内公募と配置転換で電池・電気電子・ソフトへ動かす（オールマツダ出向・e-MAZDA の型）"),
    ("人", "育成 0.60 → 0.85", "learn", "MBD 講座・AI 道場を全技術者へ。AX 人材 400 人を前倒しし、制御・電池・認証のリスキリングを常設に"),
    ("人", "採用 0.50 → 0.70", "hire", "ソフト・電池・AI のキャリア採用を東京・リモート拠点で増やす（中途の約 3 割がすでに首都圏・リモート）"),
    ("組織", "集中 0.80 → 0.85", "focus", "エンジン半分・制御ソフト 2/3・EV は協業車で品目を絞り、浮いた人を SDV に回す"),
    ("R&D", "MBD・共通化 0.85 → 0.95", "digital", "クルマ 1 台分のモデルを全車種に。認証試験もモデルと記録で追える形にし、法規適合を仕組みで守る"),
    ("DevOps", "DevOps 0.45 → 0.85", "loop", "OTA・現場データ・品質データを毎月の改善につなぐ。開発と人の学習ループを同じ速さで回す"),
    ("協業", "協業 0.75 → 0.90", "ally", "長安・トヨタ・電池の協業で投資を 1.2 兆円に抑え、自前は「走る歓び」の制御と体験に集中"),
]

# ---------------------------------------------------------------- 4. 効き目の換算【仮定】
XEV_2025 = 0.02         # 2025 年の電動車（EV）比率の置き値
XEV_TARGET = 0.15       # 公表：2030 年 約 15%
READY_NEED = 0.78       # 公表の計画を予定どおり出すのに要る「備え」（0〜1、仮定）
XEV_EXP = 2.0           # 備えが足りないと投入が遅れて比率が下がる強さ（仮定）
EU_ICE_G = 125.0        # マツダの欧州のエンジン車・HV の平均 CO2（g/km、WLTP の置き値）
EU_BEV_MULT = 2.0       # 欧州の EV 比率は世界平均の何倍か（仮定）
EU_REGS_K = 150         # 欧州の登録台数（千台、仮定）
POOL_PRICE = 0.3        # プールに払う額は罰金の何割か（仮定。額は非公表）
YEN_EUR = 160
ENG_2025 = 4.9          # 公表：2026 年 3 月期のワークエンゲージメント


def eu_target(y: int) -> float:
    return 93.6 if y < 2030 else (49.5 if y < 2035 else 0.0)


def scenarios() -> dict:
    sq = T.history_policy(); sq.x[E7] = STATUS_QUO; sq.name = "今のまま"
    pl = T.history_policy(); pl.x[E7] = PLAN; pl.name = "2030 プランをやる"
    return {"今のまま": sq, "2030 プランをやる": pl}


def compliance(rec: dict) -> pd.DataFrame:
    """電動車比率 → 欧州の CO2 → 目標との差 → プール代（すべて仮定の換算）。"""
    rows = []
    for y in range(2025, Y1 + 1):
        i = y - T.T0
        ach = min(1.1, rec["ready"][i] / READY_NEED) ** XEV_EXP
        t = min(1, (y - 2025) / 5)
        plan_share = XEV_2025 + (XEV_TARGET - XEV_2025) * t if y <= 2030 else XEV_TARGET + 0.03 * (y - 2030)
        share = XEV_2025 + (plan_share - XEV_2025) * ach
        bev_eu = min(1, share * EU_BEV_MULT)
        g = EU_ICE_G * (1 - bev_eu)
        gap = max(0, g - eu_target(y))
        cost = gap * 95 * EU_REGS_K * 1000 * POOL_PRICE * YEN_EUR / 1e9      # 十億円
        rows.append(dict(year=y, xev=share, eu_g=g, eu_target=eu_target(y), gap=gap, pool_bn=cost))
    return pd.DataFrame(rows)


def run() -> dict:
    out = {}
    for name, pol in scenarios().items():
        rec = T.simulate(pol)
        c = compliance(rec)
        out[name] = dict(policy=pol, rec=rec, comp=c, rd=R.portfolio(rec), score=T.eval_policy(pol))
    return out


def _eng(rec, i):
    return ENG_2025 * rec["E"][i] / rec["E"][2025 - T.T0]


def summary(res: dict | None = None, year: int = 2030) -> pd.DataFrame:
    res = res or run()
    i, i0 = year - T.T0, 2025 - T.T0
    base = next(iter(res.values()))
    rows = []

    def add(label, f, target="", unit=""):
        r = [label, f(base, i0)] + [f(v, i) for v in res.values()] + [target]
        rows.append(r)

    def comp(v, ii, k):
        c = v["comp"]
        return c.loc[c.year == T.YEARS[ii], k].iloc[0] if T.YEARS[ii] >= 2025 else np.nan

    tot = lambda v: v["rd"][R.KEYS].sum(1)
    elec = lambda v, ii: (v["rd"][["EE", "BATT", "SW", "AI"]].sum(1) / tot(v)).iloc[ii]
    add("営業利益（億円・モデル）", lambda v, ii: f"{v['rec']['profit'][ii] * 10:,.0f}", "利益率 約 4% 改善")
    add("　うち欧州 CO2 のプール代を引くと", lambda v, ii: f"{(v['rec']['profit'][ii] - comp(v, ii, 'pool_bn')) * 10:,.0f}", "")
    add("電動車（EV）比率", lambda v, ii: f"{comp(v, ii, 'xev'):.0%}", "約 15%（20〜25 万台）")
    add("欧州 CO2（g/km）と目標", lambda v, ii: f"{comp(v, ii, 'eu_g'):.0f}（目標 {comp(v, ii, 'eu_target'):g}）", "49.5（2030〜34）")
    add("プール代（億円/年）", lambda v, ii: f"{comp(v, ii, 'pool_bn') * 10:,.0f}", "罰金は避ける")
    add("R&D の人数（人）", lambda v, ii: f"{tot(v).iloc[ii]:,.0f}", "")
    add("R&D のうち電気電子・電池・ソフト・AI", lambda v, ii: f"{elec(v, ii):.0%}", "")
    add("企画→量産・配信（月）", lambda v, ii: f"{v['rec']['lead'][ii]:.1f}", "EV 開発工数 50% 減")
    add("価値を届け直す回数（回/年）", lambda v, ii: f"{v['rec']['deploy'][ii]:.1f}", "")
    add("変更の失敗率", lambda v, ii: f"{v['rec']['cfr'][ii]:.1%}", "")
    add("ワークエンゲージメント（換算）", lambda v, ii: f"{_eng(v['rec'], ii):.2f}", "5.0 以上（2028 年 3 月期）")
    add("2030〜35 の備え（0〜1）", lambda v, ii: f"{v['rec']['ready'][ii]:.2f}", "")
    cols = ["指標", "2025（実績を通るモデル）"] + [f"{year}・{k}" for k in res] + ["マツダの公表目標"]
    df = pd.DataFrame(rows, columns=cols)
    return df


COLORS = {"今のまま": "#9e9e9e", "2030 プランをやる": "#c0392b"}


def fig_before_after(res: dict | None = None):
    res = res or run()
    titles = ["営業利益－プール代（億円・モデル）", "電動車（EV）比率（換算）", "欧州 CO2（g/km）と目標",
              "企画→量産・配信（月）↓", "価値を届け直す回数（回/年）↑", "ワークエンゲージメント（換算）"]
    fig = make_subplots(rows=2, cols=3, subplot_titles=titles, vertical_spacing=0.16, horizontal_spacing=0.07)
    yrs = np.arange(Y0, Y1 + 1)
    idx = yrs - T.T0
    for name, v in res.items():
        r, c = v["rec"], v["comp"].set_index("year")
        col = COLORS[name]
        pool = np.array([c.pool_bn.get(y, 0.0) for y in yrs])
        series = [(r["profit"][idx] - pool) * 10, None, None, r["lead"][idx], r["deploy"][idx], [_eng(r, i) for i in idx]]
        for k, s in enumerate(series):
            rr, cc = k // 3 + 1, k % 3 + 1
            if k == 1:
                fig.add_trace(go.Scatter(x=c.index, y=c.xev * 100, name=name, legendgroup=name, showlegend=False, line=dict(color=col, width=3)), rr, cc)
            elif k == 2:
                fig.add_trace(go.Scatter(x=c.index, y=c.eu_g, name=name, legendgroup=name, showlegend=False, line=dict(color=col, width=3)), rr, cc)
            else:
                fig.add_trace(go.Scatter(x=yrs, y=s, name=name, legendgroup=name, showlegend=(k == 0), line=dict(color=col, width=3)), rr, cc)
    c0 = next(iter(res.values()))["comp"]
    fig.add_trace(go.Scatter(x=c0.year, y=c0.eu_target, name="EU 目標", line=dict(color="#2e7d32", dash="dash", shape="hv")), 1, 3)
    fig.add_trace(go.Scatter(x=[2030], y=[15], mode="markers+text", text=["公表 15%"], textposition="top left",
                             marker=dict(symbol="star", size=14, color="#2e7d32"), showlegend=False), 1, 2)
    fig.add_trace(go.Scatter(x=[2027], y=[5.0], mode="markers+text", text=["公表 5.0"], textposition="top left",
                             marker=dict(symbol="star", size=14, color="#2e7d32"), showlegend=False), 2, 3)
    for k in range(6):
        fig.add_vline(x=2026.5, line=dict(color="#aaa", dash="dot"), row=k // 3 + 1, col=k % 3 + 1)
    fig.update_layout(height=620, margin=dict(l=40, r=10, t=60, b=30), legend=dict(orientation="h", y=1.1),
                      title="Before / After：2027 年から打ち手を変えると（点線より右が未来。数値はモデルと仮定の換算）")
    return fig


def fig_rd(res: dict | None = None):
    res = res or run()
    base = next(iter(res.values()))["rd"]
    bars = [("2025", base[base.year == 2025])] + [(f"2030<br>{k}", v["rd"][v["rd"].year == 2030]) for k, v in res.items()]
    fig = go.Figure()
    for k in R.KEYS:
        fig.add_trace(go.Bar(x=[b for b, _ in bars], y=[float(d[k].iloc[0]) for _, d in bars], name=R.JA[k], marker_color=R.COLOR[k],
                             hovertemplate="%{x}：%{y:,.0f} 人<extra>" + R.JA[k] + "</extra>"))
    fig.update_layout(barmode="stack", height=430, margin=dict(l=40, r=10, t=50, b=30),
                      title="R&D の人材ポートフォリオ：2025 → 2030（人数の推定。領域の構成比は仮定）")
    return fig


def table_published() -> pd.DataFrame:
    return pd.DataFrame([(a, b, c, "公表", _link(d)) for a, b, c, d in PUBLISHED], columns=["領域", "起こしたい変化", "時期", "区分", "出典"])


def table_challenges() -> pd.DataFrame:
    return pd.DataFrame([(a, b, "公表の事実", _link(c)) for a, b, c in CHALLENGES], columns=["課題", "中身", "区分", "出典"])


def table_actions() -> pd.DataFrame:
    return pd.DataFrame([(a, b, T.LEVER_SHORT[c], d, "デモの提案") for a, b, c, d in ACTIONS],
                        columns=["対象", "つまみ（2027〜35）", "レバー", "具体策", "区分"])


ASSUMPTIONS = f"""
| 仮定 | 置いた値 | 意味 |
|---|---|---|
| 2025 年の電動車比率 | {XEV_2025:.0%} | 置き値（公表値ではない） |
| 計画どおりに出すのに要る「備え」 | {READY_NEED} | 備え（MBD・DevOps の成熟と人の合い方、0〜1）がこれに届けば、公表の 15% に届く |
| 備え不足の効き方 | {XEV_EXP:g} 乗 | 備えが 1 割足りないと、投入が遅れて比率は約 2 割下がる |
| 欧州のエンジン車・HV の平均 CO2 | {EU_ICE_G:g} g/km | 置き値（マツダの欧州の実績値は未確認） |
| 欧州の EV 比率 | 世界の {EU_BEV_MULT:g} 倍 | 欧州は電動化が先行する前提 |
| 欧州の登録台数 | {EU_REGS_K} 千台 | 置き値 |
| プールに払う額 | 罰金の {POOL_PRICE:.0%} | 実際の額は非公表 |
| 為替 | 1 ユーロ {YEN_EUR} 円 | 置き値 |
| エンゲージメントの換算 | 2025 年のモデルの E を 4.9 に合わせて比例 | 公表 4.9（2026 年 3 月期） |
"""

SOURCES_MD = "\n".join(f"- {c}：[{t}]({u})" for c, (t, u) in SRC.items())

SECTION = """
🎯 **ねらい**：2030 年に向けて **①起こしたい変化（公表）→ ②課題（公表の事実）→ ③打ち手（デモの提案）→ ④その姿（シミュレーション）** を 1 本の線にする。
**公表** はマツダが出している目標と事実、**提案** はこのデモの打ち手、**仮定** は効き目を数字にする換算です。混ぜないように表ごとに区分の列をつけています。

**どう比べるか**：2026 年までは同じ史実を通り、**2027 年から** のつまみ（E7）だけを変えます。
- **今のまま**：2020 年代前半の強さ（育成 0.6・採用 0.5・DevOps 0.45・協業 0.75 …）を続ける
- **2030 プランをやる**：下の 7 つの打ち手（育成 0.85・採用 0.7・MBD 0.95・DevOps 0.85・協業 0.9 …）
"""

READING = """
**読み方**
- 一番効くのは **DevOps（0.45 → 0.85）と育成**。開発の学習ループが速くなると、企画→量産のリードタイムが縮み、電動車の投入が遅れにくくなる。その分だけ欧州の CO2 の差が縮み、プール代が減る。
- R&D の **構成の入れ替わり（電気電子・電池・ソフト・AI が 2025 年の約 4 割 → 2030 年に約 5 割弱）はどちらでも起きる**。差が出るのは **人数**：プランは MBD と DevOps で 1 人あたりの開発量が増えるので、同じ仕事を約 250 人少なく回せる（公表の「開発生産性 3 倍」と同じ向き）。浮いた人は、解雇ではなく次の領域へ動かす前提です。
- エンゲージメント（換算）は、プランだと公表目標の 5.0 を超えて 5.1〜5.2 で保たれる。今のままだと 2027 年に一度 5.0 に届いたあと、4.9 前後に戻る。
- 2030 年の欧州目標 49.5 g/km には、どちらでも届かない（換算上）。**プールや協業は「つなぎ」として要り続ける**。ここは打ち手で消せない課題として残しておく。
- 利益の水準は、2027 年 3 月期の会社見通し（1,500 億円）に合わせ、その先は史実の方針のままなら横ばいと置いた基本線です（関税 1,549 億円が続く）。見るのは **2 本の差**（2030 年で約 120 億円、プール代を引いて）。下振れ・上振れ要因の幅は下の「売上高と営業利益は、なぜ・どこまで伸びる？」で見てください。
"""
