# -*- coding: utf-8 -*-
"""ミニカー AI コーチ — rosbag を入れると、改善提案を図解して、簡易 sim で効き目まで確かめる Gradio デモ。

  pip install -r requirements.txt
  python app.py                 # http://127.0.0.1:7860
  HF_TOKEN=hf_xxx python app.py # LLM でコーチ (無ければルールベースで動く)
  GEMINI_API_KEY=xxx python app.py # Gemini API でコーチ (Colab 向け・無料枠あり)
"""
import json
import os
from dataclasses import asdict
from pathlib import Path

import gradio as gr
import pandas as pd

import bagio
import coach as C
import track as T
import viz

HERE = Path(__file__).parent
SAMPLES = {
    "舵が効かない車（sim）": (HERE / "samples" / "sim_weak_steer.zip", T.Params(steer_realization=0.6)),
    "突っ込みすぎる車（sim）": (HERE / "samples" / "sim_overdrive.zip", T.Params(a_lat_target=6.0, brake_decel=5.5, v_max=3.0)),
    "M-05 MPPI ゴースト（記録）": (HERE / "samples" / "m05_mppi_ghost.zip", T.Params()),
}
PKEYS = list(T.Params.ranges())
PLABEL = {"steer_realization": "舵の効き steer_realization", "lookahead_m": "注視距離 lookahead_m [m]",
          "v_max": "直線の上限 v_max [m/s]", "a_lat_target": "コーナーの横G a_lat_target [m/s²]",
          "brake_decel": "ブレーキの強さ brake_decel [m/s²]"}


# ---------------------------------------------------------------- 表示の部品
def cards(s, engine=""):
    def card(label, value, sub="", tone=""):
        return f"<div class='card {tone}'><div class='lbl'>{label}</div><div class='val'>{value}</div><div class='sub'>{sub}</div></div>"
    laps = " / ".join(f"{x:.2f}" for x in s["lap_times_s"]) or "周回なし"
    c = s["wall_contacts"]
    return "<div class='cards'>" + "".join([
        card("ベストラップ", f"{s['best_lap_s']:.2f} s" if s["best_lap_s"] else "—", laps),
        card("壁接触", f"{c} 回", f"最小余裕 {max(0.0, s['min_wall_clear_m']):.2f} m", "bad" if c else "good"),
        card("参照線からの横ずれ", f"{s['cte_rms_m'] * 100:.1f} cm", "rms（周回中）"),
        card("速度", f"{s['mean_speed']:.2f} m/s", f"最高 {s['max_speed']:.2f} m/s"),
    ]) + "</div>" + (f"<div class='engine'>コーチ: {engine}</div>" if engine else "")


def advice_md(a):
    out = [f"### 🧑‍🔧 {a.get('summary', '')}"]
    for n, i in enumerate(a.get("issues", []), 1):
        out.append(f"**#{n}　{i.get('corner', '')}　{i.get('problem', '')}**  \n"
                   f"<span class='ev'>根拠: {i.get('evidence', '')}</span>  \n➡️ {i.get('fix', '')}")
    if a.get("params"):
        out.append("**パラメータの提案**　" + "、".join(f"`{k}` → **{v:g}**" for k, v in a["params"].items()))
    if a.get("expected"):
        out.append(f"**予想**　{a['expected']}")
    if a.get("next_experiment"):
        out.append(f"**次の実験**　{a['next_experiment']}")
    return "\n\n".join(out)


def corner_table(s):
    rows = [{"コーナー": f"{c['id']} {c['name']}", "R最小 m": c["r_min_m"], "進入 m/s": c["entry_speed"], "最低 m/s": c["min_speed"],
             "目安 m/s": c["ideal_speed"], "外へ膨らみ m": c["max_wide_m"], "壁余裕 m": c["min_clear_m"], "接触": c["contacts"]}
            for c in s["corners"]]
    return pd.DataFrame(rows)


def _params(*vals):
    return T.Params(**dict(zip(PKEYS, vals))).clipped()


# ---------------------------------------------------------------- 処理
def run_coach(path, label, use_llm, model, *pvals):
    if not path:
        raise gr.Error("rosbag（.mcap / .db3 / .bag / フォルダの .zip）か CSV を入れるか、サンプルを選んでください")
    try:
        df, desc = bagio.read_any(path)
    except Exception as e:
        raise gr.Error(f"読み込めませんでした: {e}")
    summary, dfa = T.analyze(df, label or Path(path).name)
    cur = _params(*pvals)
    advice = C.coach(summary, cur, use_llm=use_llm, model=model or None)
    state = dict(summary=summary, df=dfa, advice=advice, params=asdict(cur))
    new = C.apply(cur, advice)
    return (state, cards(summary, advice["engine"]), viz.coach_map(dfa, summary, advice), advice_md(advice),
            viz.speed_profile(dfa, advice), corner_table(summary), f"**入力**　{desc}",
            json.dumps({"to_llm": C._user_prompt(summary, cur), "from_coach": {k: v for k, v in advice.items() if k != "raw"},
                        "raw": advice.get("raw", "")}, ensure_ascii=False, indent=1),
            *[gr.update(value=getattr(new, k)) for k in PKEYS])


def load_sample(name, use_llm, model):
    path, p = SAMPLES[name]
    pv = [getattr(p, k) for k in PKEYS]
    return (str(path), *run_coach(str(path), name, use_llm, model, *pv))


def try_suggestion(state, *pvals):
    if not state:
        raise gr.Error("先に「解析してコーチに聞く」を押してください")
    p = _params(*pvals)
    sb, dfb = T.run_and_analyze(p, "提案後")
    sa = state["summary"]
    d_lap = (sb["best_lap_s"] or 0) - (sa["best_lap_s"] or 0)
    verdict = (f"ベストラップ **{sa['best_lap_s']} → {sb['best_lap_s']} s**（{d_lap:+.2f} s）、"
               f"壁接触 **{sa['wall_contacts']} → {sb['wall_contacts']} 回**。　設定: " +
               "、".join(f"`{k}`={v:g}" for k, v in asdict(p).items()))
    return viz.before_after(state["df"], sa, dfb, sb), verdict


def auto_loop(state, n_iter, use_llm, model, *pvals, progress=gr.Progress()):
    if not state:
        raise gr.Error("先に「解析してコーチに聞く」を押してください")
    cur = T.Params(**state["params"])
    s0 = state["summary"]
    hist = [dict(params=asdict(cur), best_lap_s=s0["best_lap_s"], wall_contacts=s0["wall_contacts"], note="元の走行")]
    summary, best = s0, (s0["wall_contacts"], s0["best_lap_s"] or 99, cur)
    log = []
    for i in progress.tqdm(range(int(n_iter)), desc="コーチ → sim"):
        a = C.coach(summary, cur, hist, use_llm=use_llm, model=model or None)
        cur = C.apply(cur, a)
        summary, _ = T.run_and_analyze(cur, f"試行 {i + 1}")
        hist.append(dict(params=asdict(cur), best_lap_s=summary["best_lap_s"], wall_contacts=summary["wall_contacts"]))
        log.append(f"| {i + 1} | {', '.join(f'{k}={v:g}' for k, v in a['params'].items()) or '変更なし'} | "
                   f"{summary['best_lap_s']} | {summary['wall_contacts']} | {a['issues'][0]['problem'] if a['issues'] else ''} |")
        key = (summary["wall_contacts"], summary["best_lap_s"] or 99)
        if key < best[:2]:
            best = (*key, cur)
    bp = best[2]
    md = ("| 試行 | コーチが変えたもの | ベスト s | 接触 |  一番の指摘 |\n|---|---|---|---|---|\n" + "\n".join(log) +
          f"\n\n**一番よかった設定**（接触が少ない → 速い の順）: " + "、".join(f"`{k}`={v:g}" for k, v in asdict(bp).items()) +
          f"　→ ベスト {best[1]} s・接触 {best[0]} 回")
    return viz.loop_chart(hist), md, *[gr.update(value=getattr(bp, k)) for k in PKEYS]


# ---------------------------------------------------------------- 画面
CSS = """
.gradio-container {max-width: 1280px !important}
#hero {padding: 22px 26px; border-radius: 18px; background: linear-gradient(120deg,#1b1f2b 0%,#2a1b2e 55%,#3a1f1a 100%);
       border: 1px solid #2f3445}
#hero h1 {margin: 0; font-size: 30px; letter-spacing: .02em; color: #fff}
#hero p {margin: 6px 0 0; color: #c9cdd8}
#hero code {color:#ffb07a; background:#00000040; padding:0 4px; border-radius:4px}
#hero .tag {display:inline-block; margin-right:6px; padding:2px 10px; border-radius:99px; background:#ff8a3d22;
            color:#ffb07a; font-size:12px; border:1px solid #ff8a3d55}
.cards {display:grid; grid-template-columns: repeat(4, 1fr); gap:10px}
@media (max-width: 800px) {.cards {grid-template-columns: repeat(2, 1fr)}}
.card {padding:12px 14px; border-radius:14px; background:#171a23; border:1px solid #2a2f3d}
.card .lbl {font-size:12px; color:#8a90a2} .card .val {font-size:24px; font-weight:700; color:#fff}
.card .sub {font-size:12px; color:#8a90a2} .card.bad {border-color:#ff4d6d88} .card.bad .val {color:#ff6f8a}
.card.good .val {color:#3ddc97}
.engine {margin-top:6px; font-size:12px; color:#8a90a2}
.ev {color:#9aa0b3; font-size: 13px}
"""

FORCE_DARK = """() => { document.body.classList.add("dark"); document.documentElement.style.colorScheme = "dark"; }"""

HERO = """<div id='hero'><span class='tag'>rosbag → 図解</span><span class='tag'>LLM コーチ</span><span class='tag'>sim で検証</span>
<h1>🏁 ミニカー AI コーチ</h1>
<p>走行の rosbag（<code>/sim/ground_truth</code>・<code>/odom</code> など）を入れると、どのコーナーで何が起きているかを図で示し、
制御パラメータの直し方を提案します。提案は簡易シミュレータで走らせ直して、本当に速くなるかまで確かめます。</p></div>"""

with gr.Blocks(title="ミニカー AI コーチ") as demo:
    state = gr.State(None)
    gr.HTML(HERO)
    with gr.Row(equal_height=False):
        with gr.Column(scale=1, min_width=300):
            gr.Markdown("#### ① 走行ログを入れる")
            file = gr.File(label="rosbag（.mcap / .db3 / .bag / bag フォルダの .zip）または CSV（t,x,y[,v]）",
                           file_types=[".mcap", ".db3", ".bag", ".zip", ".csv"], type="filepath")
            gr.Markdown("またはサンプル（M-05 コース）")
            sample_btns = [gr.Button(n, size="sm", variant="secondary") for n in SAMPLES]
            with gr.Accordion("② 今の設定（分かる範囲で）", open=False):
                gr.Markdown("コーチはこの値を基準に「いくつに変えるか」を提案します。提案後はここが提案値に変わります。")
                sliders = [gr.Slider(lo, hi, step=st, value=getattr(T.Params(), k), label=PLABEL[k])
                           for k, (lo, hi, st) in T.Params.ranges().items()]
            with gr.Accordion("コーチの設定", open=False):
                use_llm = gr.Checkbox(value=True, label="LLM を使う（GEMINI_API_KEY か HF_TOKEN があるとき。無ければルールベース）")
                model = gr.Textbox(value=C.DEFAULT_MODEL, label="モデル（gemini で始まれば Gemini API、それ以外は Hugging Face）")
            go_btn = gr.Button("🔍 解析してコーチに聞く", variant="primary", size="lg")
            src = gr.Markdown()
        with gr.Column(scale=3):
            card_html = gr.HTML(cards(dict(best_lap_s=None, lap_times_s=[], wall_contacts=0, min_wall_clear_m=0,
                                           cte_rms_m=0, mean_speed=0, max_speed=0)))
            cmap = gr.Plot(label="コーチの図解")
            adv = gr.Markdown()
    with gr.Tabs():
        with gr.Tab("📈 速度と壁余裕"):
            prof = gr.Plot()
        with gr.Tab("🧪 提案を sim で試す"):
            gr.Markdown("左の設定（＝コーチの提案値。手で動かしてもよい）で簡易 sim を 3 周走らせ、元の走行と比べます。")
            try_btn = gr.Button("▶ この設定で走らせる", variant="primary")
            ba = gr.Plot()
            verdict = gr.Markdown()
        with gr.Tab("🔁 自動改善ループ"):
            gr.Markdown("コーチの提案 → sim で採点 → その結果をまたコーチへ、を繰り返します（第 6 回「AI に AI を改善させる」）。")
            with gr.Row():
                n_iter = gr.Slider(1, 8, value=4, step=1, label="回数")
                loop_btn = gr.Button("🔁 ループを回す", variant="primary")
            loop_plot = gr.Plot()
            loop_md = gr.Markdown()
        with gr.Tab("📋 コーナー別の数字"):
            table = gr.Dataframe(interactive=False, wrap=True)
        with gr.Tab("🔎 コーチへの入力と出力"):
            io_json = gr.Code(language="json")

    outs = [state, card_html, cmap, adv, prof, table, src, io_json, *sliders]
    go_btn.click(lambda f, u, m, *p: run_coach(f, None, u, m, *p), [file, use_llm, model, *sliders], outs)
    for b in sample_btns:
        b.click(load_sample, [b, use_llm, model], [file, *outs])
    try_btn.click(try_suggestion, [state, *sliders], [ba, verdict])
    loop_btn.click(auto_loop, [state, n_iter, use_llm, model, *sliders], [loop_plot, loop_md, *sliders])

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft(primary_hue="orange", neutral_hue="slate"), css=CSS, js=FORCE_DARK,
                allowed_paths=[str(HERE / "samples")])
