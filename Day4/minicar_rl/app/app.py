# -*- coding: utf-8 -*-
"""ミニカー RL ラボ — 模倣学習から強化学習へ。MPC・MPPI とタイムアタックで比べ、条件を変えて「どこで崩れるか」を調べる。

  pip install -r requirements.txt
  python app.py
"""
import json
import math
import os
import tempfile
import time
from pathlib import Path

import gradio as gr
import numpy as np

import analysis as A
import anim
import bench as B
import env as E
import learn as L
import viz_rl as V

HERE = Path(__file__).parent
SUMMARY, LOGS = B.load_bench()
CURVE = json.load(open(B.MODELS / "rl_ppo_curve.json", encoding="utf-8"))
RL_META = B.load_policy("rl_ppo")[1]
COND_NAMES = [c.name for c in E.CONDITIONS]
COND = {c.name: c for c in E.CONDITIONS}
STATE = {}          # このセッションで学習した RL（あれば）


def _log(cond, name):
    return B.unpack(LOGS[f"{cond}|{name}"])


# ---------------------------------------------------------------- ① 模倣 → DAgger
def run_imitation(n_iters, progress=gr.Progress()):
    progress(0.05, desc="手本（Pure Pursuit）を 2 周走らせて記録")
    X, Y = L.collect(None, n=1, steps=500)
    rows = []
    test = [COND["学習時と同じ"], COND["スタート位置がばらばら"], COND["舵が効かない車（舵 75%）"]]

    def evaluate(net, label, n_data):
        r = dict(label=label, n=n_data, err=L.offline_error_deg(net, X, Y))
        for c in test:
            logs = L.rollout(net, c, steps=B.STEPS, n=4 if c.random_start else 1, seed=3)
            ss = [L.summarize(lg) for lg in logs]
            r[c.name] = (sum(s["contacts"] for s in ss), [s["best_lap"] for s in ss])
        E.set_course(E.Cond().course)
        rows.append(r)

    net = L.fit_bc(X, Y, seed=2)
    evaluate(net, "模倣（BC）", len(X))
    progress(0.3, desc="DAgger")
    hist, _ = L.dagger(X, Y, iters=int(n_iters), seed=2,
                       on_iter=lambda i, nt, m: (progress(0.3 + 0.6 * i / n_iters, desc=f"DAgger {i} 回目"),
                                                 evaluate(nt, f"DAgger {i} 回目", m)))
    head = "<tr><th></th><th>学習データ</th><th>オフラインの誤差（手本の 2 周）</th>" + \
           "".join(f"<th>{c.name}<br><small>壁接触／ベストラップ</small></th>" for c in test) + "</tr>"
    body = ""
    for r in rows:
        cells = ""
        for c in test:
            n, laps = r[c.name]
            lap = min([l for l in laps if l] or [None]) if any(laps) else None
            cells += f"<td><span class='{'bad' if n else 'good'}'>{n}</span> ／ {f'{lap:.2f} s' if lap else '周回できず'}</td>"
        body += f"<tr><td>{r['label']}</td><td>{r['n']:,} 行</td><td>{r['err']:.2f}°</td>{cells}</tr>"
    md = ("**読み方**：DAgger は「クローン自身が走って迷い込んだ状態」に手本の正解を付け直して足していきます（Ross ほか 2011）。"
          "データが増えて、自分の失敗から戻る操作を覚えるほど壁接触が減るはずです。ただし、手本より速くはなりません。"
          "**模倣の天井は手本**です。だから次は強化学習です。")
    return f"<table class='score'>{head}{body}</table>", md


# ---------------------------------------------------------------- ② 強化学習
def run_ppo(w_prog, w_speed, w_lap, w_center, w_smooth, w_slip, w_wall, fix_wall, fix_lap, iters, seed, init_kind,
            progress=gr.Progress()):
    rw = L.Reward(progress=w_prog, speed=w_speed, lap_bonus=w_lap, center=w_center, smooth=w_smooth, slip=w_slip,
                  wall=w_wall, wall_every_step=fix_wall, lap_needs_progress=fix_lap)
    init, _ = B.load_policy("dagger")
    if init_kind.startswith("ランダム"):
        net = L.new_policy(int(seed))
        net.mu, net.sd = init.mu, init.sd
        init = net
    cfg = L.PPOConfig(iters=int(iters), log_std0=-1.2 if init_kind.startswith("模倣") else -0.5, seed=int(seed))
    t0 = time.time()
    pi, hist = L.ppo(init, rw, cfg, on_iter=lambda i, n, h: progress(i / n, desc=f"PPO {i}/{n}（速さ {h['speed']:.2f} m/s）"))
    dt = time.time() - t0
    STATE["rl"] = pi
    log = L.rollout(pi, E.Cond(), steps=B.STEPS)[0]
    s = L.summarize(log, "RL（今回）")
    events = A.tag_contacts(log)
    shipped = SUMMARY["学習時と同じ"]["RL（PPO）"]
    hack = []
    last = hist[-1]
    if last["line_w_per_min"] > 0.5:
        hack.append("スタートラインを**逆向きに**通過している（Uターンで周回ボーナスを稼いでいる可能性）")
    if last["contact_pct"] > 3 and last["touch_per_min"] < 2:
        hack.append("壁に**触れたまま**の時間が長いのに「当たった瞬間」は少ない（壁こすりで罰を逃れている可能性）")
    if s["laps_done"] == 0:
        hack.append("1 周もできていない（報酬は増えても、走りとしては失敗）")
    md = (f"**学習 {dt:.0f} 秒**（{cfg.iters} 回 × {cfg.n_envs} 台 × {cfg.n_steps} 判断 = {cfg.iters * cfg.n_envs * cfg.n_steps:,} 判断）\n\n"
          f"学習した方策でタイムアタック：**{(str(s['best_lap']) + ' s') if s['best_lap'] else '周回できず'}**・壁接触 {s['contacts']} 回"
          f"（同梱の RL は {shipped['best_lap']} s・接触 {shipped['contacts']}）\n\n"
          + ("**報酬の抜け道のサイン**\n" + "\n".join(f"- {h}" for h in hack) if hack else
             "報酬の抜け道のサインは見つかりませんでした（逆向きのライン通過・壁こすり・周回できない、を確認）。") +
          ("\n\n壁接触の原因：" + "、".join(f"{k} {v}" for k, v in A.count_tags(events).items() if v) if events else ""))
    progress(0.98, desc="走行アニメーションを描く")
    gif = anim.gif_html(anim.race_gif({"RL（今回）": log, "RL（PPO）": _log("学習時と同じ", "RL（PPO）"),
                                       "MPC": _log("学習時と同じ", "MPC")}, title="New RL vs shipped RL vs MPC"))
    return V.ppo_curve(hist), md, gif


def preset(name):
    r = L.PRESETS[name]
    return r.progress, r.speed, r.lap_bonus, r.center, r.smooth, r.slip, r.wall, r.wall_every_step, r.lap_needs_progress


# ---------------------------------------------------------------- ③ タイムアタック
GIFS = {}
COND_EN = {"学習時と同じ": "trained conditions", "スタート位置がばらばら": "random start", "横ずれセンサに雑音（±3 cm）": "sensor noise 3 cm",
           "逆回り（初めて見るコース）": "reverse direction", "舵が効かない車（舵 75%）": "steering 75%",
           "滑りやすい路面（横G 3.0）": "slippery (3.0 m/s2)", "もっと舵が効かない（舵 60%）": "steering 60%",
           "もっと滑る（横G 2.5）": "more slippery (2.5 m/s2)", "指令が 0.12 s 遅れて届く": "0.12 s command delay"}


def _gif(key, logs, title):
    if key not in GIFS:
        GIFS[key] = anim.gif_html(anim.race_gif(logs, title=title))
    return GIFS[key]


def show_attack(cond, names, progress=gr.Progress()):
    if not names:
        raise gr.Error("方式を 1 つ以上選んでください")
    progress(0.1, desc="走行アニメーションを描く（初回は 10〜20 秒）")
    logs = {n: _log(cond, n) for n in names}
    sub = {cond: {n: SUMMARY[cond][n] for n in names}}
    gif = _gif((cond, tuple(names)), logs, f"Time attack: {COND_EN.get(cond, cond)}  (ghosts, about 3.6x speed)")
    return gif, V.ghost_race(logs, title=f"走った線：{cond}"), V.bench_table(sub, names)


def live_attack(cond, names, progress=gr.Progress()):
    if not names:
        raise gr.Error("方式を 1 つ以上選んでください")
    logs, sums = {}, {}
    pol = {"rl_ppo": STATE["rl"]} if "rl" in STATE else {}
    for k, n in enumerate(names):
        progress(k / len(names), desc=f"{n} を走らせる（MPPI は 30 秒ほど）")
        s, lg = B.run_one(n, COND[cond], pol)
        logs[n], sums[n] = lg, s
    note = "（RL はこのセッションで学習した方策）" if pol else ""
    progress(0.95, desc="走行アニメーションを描く")
    gif = anim.gif_html(anim.race_gif(logs, title=f"Live run: {COND_EN.get(cond, cond)}"))
    return gif, V.ghost_race(logs, title=f"その場で走らせた結果：{cond}{note}"), V.bench_table({cond: sums}, names)


# ---------------------------------------------------------------- ④ 条件を変える・Error Analysis
def error_analysis(conds):
    conds = conds or COND_NAMES
    counts, rows = {}, []
    for n in B.NAMES:
        c = {}
        for cond in conds:
            for e in A.tag_contacts(_log(cond, n)):
                c[e["tag"]] = c.get(e["tag"], 0) + 1
                rows.append([n, cond, e["t"], e["where"], e["tag"], e["v"]])
        counts[n] = c
    total = {}
    for c in counts.values():
        for k, v in c.items():
            total[k] = total.get(k, 0) + v
    lines = [f"| 原因 | 回数 | 打ち手の候補 |", "|---|---:|---|"]
    for k, v in sorted(total.items(), key=lambda kv: -kv[1]):
        lines.append(f"| {k} | {v} | {A.FIX[k]} |")
    return V.tag_bars(counts), "\n".join(lines), rows


# ---------------------------------------------------------------- ⑤ Tracing
def show_trace(cond, name):
    log = _log(cond, name)
    otel = A.to_otel(log, name, cond)
    path = Path(tempfile.mkdtemp()) / f"trace_{name.split('（')[0]}.json"
    path.write_text(json.dumps(otel, ensure_ascii=False, indent=1), encoding="utf-8")
    spans = otel["resourceSpans"][0]["scopeSpans"][0]["spans"]
    err = [s for s in spans if s["name"] == "decide" and s["status"]["code"] == 2]
    first = json.dumps(err[0], ensure_ascii=False, indent=1) if err else "（壁に触れた判断はありません）"
    md = (f"Trace 1 本 = この走行。Span は {len(spans):,} 個（走行 1・周回 {sum(1 for s in spans if s['name'].startswith(('周回', 'スタート')))}・"
          f"判断 {sum(1 for s in spans if s['name'] == 'decide'):,}）。壁に触れた判断は **{len(err)} 個**（status = ERROR）。")
    return V.trace_timeline(log, name), md, first, str(path), otel


def send_trace(otel, host, pk, sk, progress=gr.Progress()):
    if not otel:
        raise gr.Error("先に Trace を作ってください")
    try:
        progress(0.1, desc="キーのプロジェクトを確かめる")
        r = A.send_langfuse_otel(otel, pk or None, sk or None, host or None)
        progress(0.5, desc="Langfuse に入ったか確かめる（最大 60 秒）")
        found = A.langfuse_find_trace(r["trace_id"], pk or None, sk or None, base=r["base"], wait_s=60)
    except RuntimeError as e:
        raise gr.Error(str(e), duration=None)
    except Exception as e:
        raise gr.Error(f"送れませんでした: {e}", duration=None)
    head = (f"送り先：{r['base']}　プロジェクト：**{r['project_name']}**（id {r['project_id']}）\n\n"
            f"Span {r['n_spans']} 個を送りました（traceId `{r['trace_id']}`）。\n\n")
    if found["ok"]:
        return head + (f"✅ Langfuse に入ったことを確かめました（{found['message']}）。[この Trace を開く]({r['url']})\n\n"
                       "一覧で探すときは、プロジェクトの **Observations**（または Traces）の表で、期間を「直近」にし、"
                       "名前「time_attack …」か traceId で絞り込んでください。")
    return head + (f"⚠️ 送信は済んでいます。確認用 API だけ結果が取れませんでした（{found['message']}）。"
                   f"[この Trace を開く]({r['url']}) で確認してください（取り込みに少し時間がかかることがあります）。")


# ---------------------------------------------------------------- ⑥ Model Card
def model_card(name):
    lim = A.limitations(SUMMARY, name)
    base = SUMMARY["学習時と同じ"][name]
    extra = ""
    if name == "RL（PPO）":
        extra = (f"\n\n**学習**：模倣＋DAgger の方策を初期値に PPO を {RL_META['config']['iters']} 回（{RL_META.get('train_s', 0):.0f} 秒・CPU 1 コア）。"
                 f"報酬は「{RL_META['reward']}」：" + "、".join(f"{k}={v}" for k, v in RL_META["reward_weights"].items()))
    return (f"### {name} の Model Card（抜粋）\n\n**種類**：{B.KIND[name]}　**学習時の条件のベストラップ**：{base['best_lap']} s・壁接触 {base['contacts']} 回"
            f"・1 回の判断 {base['infer_ms']} ms{extra}\n\n#### 限界（Limitations）\n{lim}")


# ---------------------------------------------------------------- 画面
CSS = """
.gradio-container {max-width: 1320px !important}
#hero {padding: 22px 26px; border-radius: 18px; background: linear-gradient(120deg,#2b1616 0%,#2a1b2e 55%,#16202b 100%);
       border: 1px solid #3f3445}
#hero h1 {margin: 0; font-size: 30px; color: #fff} #hero p {margin: 6px 0 0; color: #c9cdd8}
#hero .tag {display:inline-block; margin-right:6px; padding:2px 10px; border-radius:99px; background:#ff6f8a22;
            color:#ffb3c1; font-size:12px; border:1px solid #ff6f8a55}
table.score {width:100%; border-collapse:collapse; font-size:13px}
table.score th {text-align:left; color:#8a90a2; font-weight:500; padding:6px 8px; border-bottom:1px solid #2a2f3d}
table.score td {padding:7px 8px; border-bottom:1px solid #22262f; color:#e6e8ee}
table.score td.best {background:#3ddc9718} table.score td.fail {background:#ff4d6d18}
table.score td.cond {color:#c9cdd8; white-space:nowrap}
table.score .bad {color:#ff6f8a; font-weight:700} table.score .good {color:#3ddc97; font-weight:700}
"""
FORCE_DARK = """() => { document.body.classList.add("dark"); document.documentElement.style.colorScheme = "dark"; }"""
s0 = SUMMARY["学習時と同じ"]
HERO = f"""<div id='hero'><span class='tag'>模倣学習 → DAgger → 強化学習（PPO）</span><span class='tag'>MPC・MPPI とタイムアタック</span><span class='tag'>Error Analysis・Tracing・Model Card</span>
<h1>🏎️ ミニカー RL ラボ：AI はどこで失敗するか</h1>
<p>第 2 回の模倣学習（MLP）を出発点に、DAgger で「迷子」を減らし、強化学習（PPO）で手本より速くします。
同じ sim で MPC・MPPI と 1 台ずつタイムアタックし、条件を変えて崩れ方を比べます。
学習時の条件では RL {s0['RL（PPO）']['best_lap']} s・MPPI {s0['MPPI']['best_lap']} s・MPC {s0['MPC']['best_lap']} s・手本 {s0['手本（Pure Pursuit）']['best_lap']} s。
<b>では、条件が変わったら？</b></p></div>"""

with gr.Blocks(title="ミニカー RL ラボ") as demo:
    gr.HTML(HERO)
    with gr.Tabs():
        with gr.Tab("⏱️ タイムアタック"):
            with gr.Row():
                cond = gr.Dropdown(COND_NAMES, value=COND_NAMES[0], label="条件")
                names = gr.CheckboxGroup(B.NAMES, value=["模倣＋DAgger", "RL（PPO）", "MPC", "MPPI"], label="走らせる方式")
            with gr.Row():
                show_btn = gr.Button("記録を再生（10〜20 秒）", variant="primary")
                live_btn = gr.Button("その場で走らせ直す（MPPI を含むと約 30 秒）")
            race_gif = gr.HTML()
            table = gr.HTML()
            race = gr.Plot()
            gr.Markdown("1 台ずつ同じ sim で走らせ、ゴーストとして重ねています（車どうしはぶつかりません）。"
                        "アニメーションは約 3.6 倍速でくり返し再生されます。右上は周回数・ベストラップ・壁接触の回数。"
                        "下の図の × にカーソルを当てると、壁接触の原因のタグが出ます。")
            show_btn.click(show_attack, [cond, names], [race_gif, race, table])
            live_btn.click(live_attack, [cond, names], [race_gif, race, table])
            demo.load(show_attack, [cond, names], [race_gif, race, table])

        with gr.Tab("🔍 条件を変えて確かめる"):
            gr.Markdown("近道学習（Shortcut learning）の確かめ方：**別の条件で試す**。学習したのは「M-05・標準の車・遅れなし」だけです。")
            gr.HTML(V.bench_table(SUMMARY))
            gr.Plot(V.degradation(SUMMARY))
            gr.Markdown("### Error Analysis：① 失敗を集める → ② 原因を付ける → ③ 数える → ④ 多い順に")
            ea_conds = gr.CheckboxGroup(COND_NAMES, value=COND_NAMES, label="数える条件")
            ea_btn = gr.Button("数える", variant="primary")
            ea_plot = gr.Plot()
            ea_md = gr.Markdown()
            ea_rows = gr.Dataframe(headers=["方式", "条件", "時刻 [s]", "場所", "原因", "速度 [m/s]"], wrap=True)
            ea_btn.click(error_analysis, [ea_conds], [ea_plot, ea_md, ea_rows])

        with gr.Tab("🧑‍🏫 模倣 → DAgger"):
            gr.Markdown("第 2 回の続き。手本の 2 周ぶんで MLP（7→32→32→2、約 1,400 重み）を学習し（BC）、"
                        "DAgger でクローン自身の失敗から学び直します。CPU で数秒。")
            dag_n = gr.Slider(1, 5, value=3, step=1, label="DAgger の回数")
            dag_btn = gr.Button("学習して走らせる", variant="primary")
            dag_table = gr.HTML()
            dag_md = gr.Markdown()
            dag_btn.click(run_imitation, [dag_n], [dag_table, dag_md])

        with gr.Tab("🏁 強化学習（PPO）"):
            gr.Markdown("模倣＋DAgger の方策を初期値に、PPO（Schulman ほか 2017）でファインチューンします。"
                        "報酬は 7 つの項の重み付き和です。**どこかに穴がないか**探しながら重みを変えてみてください。")
            pre = gr.Dropdown(list(L.PRESETS), value=list(L.PRESETS)[0], label="報酬のひな形")
            with gr.Row():
                w = [gr.Number(value=v, label=l) for v, l in zip(preset(list(L.PRESETS)[0])[:7],
                     ["進捗 [/m]", "速度 [/(m/s)]", "周回ボーナス", "横ずれの罰 [/m]", "舵の急変の罰 [/rad]", "横滑りの罰", "壁の罰"])]
            with gr.Row():
                fix_wall = gr.Checkbox(False, label="壁は「触れている間ずっと」罰（オフ＝当たった瞬間だけ）")
                fix_lap = gr.Checkbox(False, label="周回ボーナスは 1 周ちゃんと進んだときだけ（オフ＝ラインを通過したら）")
            with gr.Row():
                iters = gr.Slider(20, 400, value=120, step=10, label="更新の回数（400 回で約 2 分）")
                seed = gr.Number(value=0, label="seed", precision=0)
                init_kind = gr.Radio(["模倣＋DAgger から", "ランダムから（ゼロから学ぶ）"], value="模倣＋DAgger から", label="初期値")
            ppo_btn = gr.Button("学習する", variant="primary")
            ppo_plot = gr.Plot(V.ppo_curve(CURVE), label="同梱の RL の学習曲線")
            ppo_md = gr.Markdown(f"同梱の RL：{RL_META['config']['iters']} 回・{RL_META.get('train_s', 0):.0f} 秒。上の図はその学習曲線です。")
            ppo_race = gr.HTML()
            pre.change(preset, pre, w + [fix_wall, fix_lap])
            ppo_btn.click(run_ppo, w + [fix_wall, fix_lap, iters, seed, init_kind], [ppo_plot, ppo_md, ppo_race])

        with gr.Tab("🧵 Tracing"):
            gr.Markdown("1 回の走行 = 1 **Trace**、周回と「判断」1 回ずつ = **Span**。OpenTelemetry（OTLP/JSON）の形で書き出すので、"
                        "Langfuse・Opik など OTel を受け取れる観測ツールにそのまま送れます。")
            with gr.Row():
                tr_cond = gr.Dropdown(COND_NAMES, value="もっと舵が効かない（舵 60%）", label="条件")
                tr_name = gr.Dropdown(B.NAMES, value="RL（PPO）", label="方式")
                tr_btn = gr.Button("Trace を作る", variant="primary")
            tr_plot = gr.Plot()
            tr_md = gr.Markdown()
            with gr.Row():
                tr_span = gr.Code(language="json", label="壁に触れた最初の Span")
                tr_file = gr.File(label="Trace（OTLP/JSON）")
            tr_state = gr.State()
            with gr.Accordion("Langfuse に送る（任意）", open=False):
                lf_ep = gr.Textbox(value="", label="Langfuse のベース URL（空なら Secrets の LANGFUSE_BASE_URL → LANGFUSE_HOST、無ければ EU。例：日本 https://jp.cloud.langfuse.com・US https://us.cloud.langfuse.com）",
                                   placeholder="https://cloud.langfuse.com")
                with gr.Row():
                    lf_pk = gr.Textbox(label="公開キー pk-lf-…（空なら Secrets の LANGFUSE_PUBLIC_KEY）", type="password")
                    lf_sk = gr.Textbox(label="秘密キー sk-lf-…（空なら Secrets の LANGFUSE_SECRET_KEY）", type="password")
                lf_btn = gr.Button("送る")
                lf_md = gr.Markdown()
            tr_btn.click(show_trace, [tr_cond, tr_name], [tr_plot, tr_md, tr_span, tr_file, tr_state])
            lf_btn.click(send_trace, [tr_state, lf_ep, lf_pk, lf_sk], lf_md)

        with gr.Tab("📇 Model Card の限界欄"):
            mc_name = gr.Dropdown(B.NAMES, value="RL（PPO）", label="方式")
            mc_md = gr.Markdown(model_card("RL（PPO）"))
            mc_name.change(model_card, mc_name, mc_md)

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft(primary_hue="rose", neutral_hue="slate"), css=CSS, js=FORCE_DARK)
