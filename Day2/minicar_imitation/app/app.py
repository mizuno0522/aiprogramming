# -*- coding: utf-8 -*-
"""ミニカー模倣学習ラボ — rosbag を入れると、その場で小さな方策を学習し、sim で走らせて手本と並べて比べる Gradio デモ。

  pip install -r requirements.txt
  python app.py
"""
import shutil
import tempfile
import time
from pathlib import Path

import gradio as gr
import pandas as pd

import bagio
import explore as E
import modelcard as MC
import policy as P
import track as T
import viz
import viz_il

HERE = Path(__file__).parent
SAMPLES = {
    "上手な運転（sim）": HERE / "samples" / "sim_good.zip",
    "M-05 MPPI ゴースト（記録）": HERE / "samples" / "m05_mppi_ghost.zip",
    "舵が効かない車（sim）": HERE / "samples" / "sim_weak_steer.zip",
    "突っ込みすぎる車（sim）": HERE / "samples" / "sim_overdrive.zip",
}
AUG = {"あり": [True], "なし": [False], "あり・なしを両方比べる": [True, False]}


def scoreboard(expert, rows):
    def tr(cells, cls=""):
        return f"<tr class='{cls}'>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>"
    head = "<tr>" + "".join(f"<th>{h}</th>" for h in
                            ["", "学習", "舵の誤差（検証周）", "ベストラップ", "周回", "壁接触", "横ずれ rms"]) + "</tr>"
    body = tr(["🧑 手本（入力した bag）", "—", "—", _lap(expert["best_lap_s"]), expert["laps"], expert["wall_contacts"],
               f"{expert['cte_rms_m'] * 100:.1f} cm"], "expert")
    best = _best(rows)
    for r in rows:
        mark = "🏆 " if r is best else ""
        body += tr([f"{mark}{r['label']}", f"{r['train_s']:.1f} s", f"{r['steer_mae_deg']:.2f}°", _lap(r["best_lap_s"]),
                    r["laps"], f"<span class='{'bad' if r['wall_contacts'] else 'good'}'>{r['wall_contacts']}</span>",
                    f"{r['cte_rms_m'] * 100:.1f} cm"], "best" if r is best else "")
    return f"<table class='score'>{head}{body}</table>"


def _lap(v):
    return f"{v:.2f} s" if v else "周回できず"


def _best(rows):
    ok = [r for r in rows if r["laps"] >= 1]
    return min(ok, key=lambda r: (r["wall_contacts"], r["best_lap_s"])) if ok else None


def run(path, label, model_names, aug_mode, progress=gr.Progress()):
    if not path:
        raise gr.Error("rosbag（.mcap / .db3 / .bag / フォルダの .zip）か CSV を入れるか、サンプルを選んでください")
    if not model_names:
        raise gr.Error("モデルを 1 つ以上選んでください")
    progress(0.02, desc="bag を読む")
    try:
        raw, desc = bagio.read_any(path)
    except Exception as e:
        raise gr.Error(f"読み込めませんでした: {e}")
    expert, edf = T.analyze(raw, label or Path(path).name)
    edf["steer_src"], src = P.expert_steer(edf)

    rows, runs_by_key, infos = [], {}, []
    jobs = [(aug, name) for aug in AUG[aug_mode] for name in model_names]
    for j, aug in enumerate(AUG[aug_mode]):
        progress(0.05 + 0.1 * j, desc=f"学習（拡張{'あり' if aug else 'なし'}）")
        res, info, _ = P.train(edf, model_names, augment_data=aug)
        infos.append((aug, info))
        for r in res:
            k = len(rows)
            progress(0.2 + 0.75 * k / len(jobs), desc=f"sim で走らせる: {r['name']}")
            t0 = time.time()
            df = P.drive(r["model"])
            s, dfa = T.analyze(df, r["name"])
            lab = r["name"] + ("＋拡張" if aug else "") if len(AUG[aug_mode]) > 1 else r["name"]
            rows.append(dict(label=lab, aug=aug, name=r["name"], train_s=r["train_s"], steer_mae_deg=r["steer_mae_deg"],
                             speed_mae=r["speed_mae"], best_lap_s=s["best_lap_s"], laps=s["laps"],
                             wall_contacts=s["wall_contacts"], cte_rms_m=s["cte_rms_m"], drive_s=time.time() - t0))
            runs_by_key[lab] = (lab, dfa, s)

    shown = [runs_by_key[r["label"]] for r in rows if r["aug"] == AUG[aug_mode][0]]
    grid = viz_il.grid_maps([("🧑 手本", edf, expert)] + shown)
    steer = viz_il.steer_compare(edf, shown)
    scatter = viz_il.offline_vs_closed(rows, expert["best_lap_s"])

    best = _best(rows)
    if best:
        _, bdf, bs = runs_by_key[best["label"]]
        adv = diff_issues(expert, bs)
        cmap = viz.coach_map(bdf, bs, adv, title=f"手本との違い：一番よかった「{best['label']}」はどこで差が出たか")
        adv_md = (f"### 🔍 {adv['summary']}\n\n" + "\n\n".join(
            f"**#{n} {i['corner']}　{i['problem']}**  \n<span class='muted'>根拠: {i['evidence']}</span>  \n➡️ {i['fix']}"
            for n, i in enumerate(adv["issues"], 1)))
    else:
        cmap, adv_md = None, "どのモデルも 1 周できませんでした。"

    verdict = _verdict(expert, rows, best)
    info_md = (f"**入力**　{desc}\n\n**手本の舵**　{src}\n\n" + "\n\n".join(
        f"**学習データ（拡張{'あり' if a else 'なし'}）**　{i['n_train']} サンプル・検証 {i['n_val']}（{i['split']}）"
        for a, i in infos) +
        f"\n\n**観測**　{', '.join(P.FEATURES)}　→　**行動**　舵角・0.3 s 先の速度")
    table = pd.DataFrame([{k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k != "name"} for r in rows])
    return scoreboard(expert, rows), verdict, grid, steer, scatter, cmap, adv_md, info_md, table


def diff_issues(expert, clone):
    """コーナーごとに手本とクローンを比べ、差の大きい順に 3 つ (コーチの図解と同じ形)。"""
    ex = {c["id"]: c for c in expert["corners"]}
    cand = []
    for c in clone["corners"]:
        e = ex.get(c["id"])
        if not e or c["min_speed"] is None or e["min_speed"] is None:
            continue
        dv = c["min_speed"] - e["min_speed"]
        dw = c["max_wide_m"] - e["max_wide_m"]
        dc = c["contacts"] - e["contacts"]
        score = 2 * max(dc, 0) + 5 * abs(dw) + abs(dv)
        parts = []
        if abs(dw) >= 0.03:
            parts.append(f"手本より {abs(dw):.2f} m {'外へ膨らむ' if dw > 0 else 'インに入る'}")
        if abs(dv) >= 0.1:
            parts.append(f"最低速度が {abs(dv):.2f} m/s {'速い' if dv > 0 else '遅い'}")
        if dc > 0:
            parts.append(f"壁接触が {dc} 回多い")
        if not parts:
            continue
        if dc > 0 or dw > 0.05:
            fix = "外にずれた状態からの戻り方を知らない可能性。横ずらし拡張の幅を広げるか、このコーナーで外れた走行も記録して足す"
        elif dv < 0:
            fix = "速度の予測が平均に寄って慎重になっている。速度の出力だけ別モデルにするか、コーナーの手前の観測を増やす"
        else:
            fix = "手本より攻めている。真似としてはずれだが、タイムには効いている"
        cand.append((score, dict(corner=c["id"], problem=f"{c['name']}：" + "、".join(parts),
                                 evidence=f"手本 最低 {e['min_speed']} m/s・膨らみ {e['max_wide_m']:+.2f} m・接触 {e['contacts']} ／ "
                                          f"クローン 最低 {c['min_speed']} m/s・膨らみ {c['max_wide_m']:+.2f} m・接触 {c['contacts']}",
                                 fix=fix)))
    cand.sort(key=lambda x: -x[0])
    issues = [i for _, i in cand[:3]]
    summary = (f"手本との差が一番大きいのは {issues[0]['corner']}。" if issues else "コーナーごとの差はほとんどありません。")
    return dict(summary=summary, issues=issues, params={})


def _verdict(expert, rows, best):
    if not best:
        return "#### 😵 どのモデルも周回できませんでした（手本の状態から外れると戻れない＝共変量シフト）。拡張「あり」を試してください。"
    e = expert["best_lap_s"]
    diff = f"（手本 {e:.2f} s との差 {best['best_lap_s'] - e:+.2f} s）" if e else ""
    off = min(rows, key=lambda r: r["steer_mae_deg"])
    note = ""
    if off is not best:
        note = (f"　オフラインで一番真似が上手だったのは **{off['label']}**（誤差 {off['steer_mae_deg']:.2f}°）でしたが、"
                f"走らせると一番ではありませんでした。")
    return (f"#### 🏆 {best['label']}：ベスト {best['best_lap_s']:.2f} s{diff}・壁接触 {best['wall_contacts']} 回{note}")


# ---- 第 2 回「モデルを探索する」：同じタスク、違う大きさ ＋ Model Card ----
def run_sizes(path, aug_mode, progress=gr.Progress()):
    path = path or str(SAMPLES["上手な運転（sim）"])
    progress(0.01, desc="bag を読む")
    try:
        raw, desc = bagio.read_any(path)
    except Exception as e:
        raise gr.Error(f"読み込めませんでした: {e}")
    expert, edf = T.analyze(raw, Path(path).name)
    edf["steer_src"], src = P.expert_steer(edf)
    rows, infos, _ = E.compare_sizes(edf, aug_modes=AUG[aug_mode], progress=progress)
    meta = MC.dataset_meta(edf, expert, desc, src, path)
    state = dict(rows=rows, infos=infos, meta=meta, expert=expert)
    head = f"**手本**　{meta['title']}（ベスト {_lap(expert['best_lap_s'])}・接触 {expert['wall_contacts']} 回）\n\n"
    labels = [r["label"] for r in rows]
    best, _ = E.pick(rows)
    return (head + E.summary_md(rows, expert), E.table(rows, expert), viz_il.size_chart(rows, expert["best_lap_s"]), state,
            gr.update(choices=labels, value=(best or rows[0])["label"]))


def show_card(label, state):
    if not state or not label:
        return "左の「📏 大きさ比べ」を先に実行してください。", "", None
    row = next(r for r in state["rows"] if r["label"] == label)
    tmp = Path(tempfile.mkdtemp())
    d = MC.save_bundle(row, state["infos"][row["aug"]], state["meta"], state["expert"], state["rows"], tmp)
    card = (d / "README.md").read_text(encoding="utf-8")
    _, front, body = card.split("---", 2)
    z = shutil.make_archive(str(tmp / d.name), "zip", d)
    return body, f"```yaml\n---{front}---\n```", z


def load_sample(name, models, aug, progress=gr.Progress()):
    p = str(SAMPLES[name])
    return (p, *run(p, name, models, aug, progress))


CSS = """
.gradio-container {max-width: 1280px !important}
#hero {padding: 22px 26px; border-radius: 18px; background: linear-gradient(120deg,#16202b 0%,#1b2a2e 55%,#1a2a1f 100%);
       border: 1px solid #2f3445}
#hero h1 {margin: 0; font-size: 30px; color: #fff} #hero p {margin: 6px 0 0; color: #c9cdd8}
#hero code {color:#7ee8b8; background:#00000040; padding:0 4px; border-radius:4px}
#hero .tag {display:inline-block; margin-right:6px; padding:2px 10px; border-radius:99px; background:#3ddc9722;
            color:#7ee8b8; font-size:12px; border:1px solid #3ddc9755}
table.score {width:100%; border-collapse:collapse; font-size:14px}
table.score th {text-align:left; color:#8a90a2; font-weight:500; padding:6px 8px; border-bottom:1px solid #2a2f3d}
table.score td {padding:8px; border-bottom:1px solid #22262f; color:#e6e8ee}
table.score tr.expert td {background:#ffffff08} table.score tr.best td {background:#3ddc9714}
table.score .bad {color:#ff6f8a; font-weight:700} table.score .good {color:#3ddc97; font-weight:700}
.muted {color:#8a90a2; font-size:12px}
"""
FORCE_DARK = """() => { document.body.classList.add("dark"); document.documentElement.style.colorScheme = "dark"; }"""
HERO = """<div id='hero'><span class='tag'>rosbag → 学習</span><span class='tag'>模倣学習（行動クローニング）</span><span class='tag'>sim で並べて比較</span>
<h1>🧠 ミニカー模倣学習ラボ</h1>
<p>走行の rosbag（<code>/sim/ground_truth</code>・<code>/odom</code>、あれば <code>/actuator_cmd</code>）を入れると、その運転を真似る小さな方策を
その場で学習し、簡易シミュレータで走らせます。手本と、線形・小さな NN・勾配ブースティングのクローンを並べて、
「真似が上手 ＝ 走りが上手？」を確かめます。</p></div>"""

with gr.Blocks(title="ミニカー模倣学習ラボ") as demo:
    gr.HTML(HERO)
    with gr.Row(equal_height=False):
        with gr.Column(scale=1, min_width=300):
            gr.Markdown("#### ① 手本の走行ログ")
            file = gr.File(label="rosbag（.mcap / .db3 / .bag / bag フォルダの .zip）または CSV（t,x,y[,v,steer_rad]）",
                           file_types=[".mcap", ".db3", ".bag", ".zip", ".csv"], type="filepath")
            gr.Markdown("またはサンプル（押すと学習まで走ります）")
            sample_btns = [gr.Button(n, size="sm", variant="secondary") for n in SAMPLES]
            gr.Markdown("#### ② 学習の設定")
            models = gr.CheckboxGroup(list(P.MODELS), value=list(P.MODELS), label="モデル")
            aug = gr.Radio(list(AUG), value="あり・なしを両方比べる", label="横ずらし拡張（PilotNet 風）")
            go_btn = gr.Button("🧠 学習して走らせる", variant="primary", size="lg")
        with gr.Column(scale=3):
            verdict = gr.Markdown()
            board = gr.HTML("<div class='muted'>サンプルを押すか、bag を入れて「学習して走らせる」を押してください（30 秒ほど）。</div>")
            grid = gr.Plot(label="手本とクローンを並べる")
    with gr.Tabs():
        with gr.Tab("🎯 オフライン vs 走らせた結果"):
            scatter = gr.Plot()
        with gr.Tab("🕹️ 舵の切り方"):
            steer = gr.Plot()
        with gr.Tab("🔍 手本との違い"):
            cmap = gr.Plot()
            adv = gr.Markdown()
        with gr.Tab("📋 数字と学習データ"):
            info = gr.Markdown()
            table = gr.Dataframe(interactive=False)
        with gr.Tab("📏 大きさ比べ（第 2 回）"):
            gr.Markdown("Whisper の tiny〜large と同じく、**同じタスクを大きさの違うモデルで** 解いて並べます。"
                        "線形 → MLP tiny / small / base / large → 勾配ブースティング。"
                        "大きさ・ファイル・1 回の判断の速さ・オフラインの誤差・sim で走らせた成績を 1 つの表に。"
                        "上の ① の bag（空ならサンプル「上手な運転」）と ② の拡張の設定を使います（1 分ほど）。")
            size_btn = gr.Button("📏 大きさを比べる", variant="primary")
            size_md = gr.Markdown()
            size_plot = gr.Plot()
            size_table = gr.Dataframe(interactive=False)
        with gr.Tab("📇 Model Card（第 2 回）"):
            gr.Markdown("「📏 大きさ比べ」で学習したモデルに、講義の **5 つの問い**（何のため・入出力・学習データ・学習方法・評価）"
                        "で Model Card を自動で書きます。zip には README.md（カード）・DATASHEET.md・model.skops・config.json が入り、"
                        "そのまま Hugging Face Hub のモデルリポジトリにできます（Colab の ⑩ で公開）。bag そのものは入りません。")
            card_pick = gr.Dropdown(label="モデル", choices=[])
            card_zip = gr.File(label="カード＋モデル（zip）")
            with gr.Accordion("Hub が読むメタデータ（YAML）", open=False):
                card_yaml = gr.Markdown()
            card_md = gr.Markdown()
    size_state = gr.State()

    outs = [board, verdict, grid, steer, scatter, cmap, adv, info, table]
    go_btn.click(lambda f, m, a, progress=gr.Progress(): run(f, None, m, a, progress), [file, models, aug], outs)
    for b in sample_btns:
        b.click(load_sample, [b, models, aug], [file, *outs])
    size_btn.click(run_sizes, [file, aug], [size_md, size_table, size_plot, size_state, card_pick])
    card_pick.change(show_card, [card_pick, size_state], [card_md, card_yaml, card_zip])

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft(primary_hue="emerald", neutral_hue="slate"), css=CSS, js=FORCE_DARK,
                allowed_paths=[str(HERE / "samples")])
