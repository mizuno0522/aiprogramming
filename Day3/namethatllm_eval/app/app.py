"""どの LLM が書いた? — 文章の「書きぐせ」から、コンペ「Name That LLM」の 18 モデルのどれが書いたかを当てる Gradio デモ。
(学習時の --classes で選んだモデルの数だけ選択肢が出る。既定は 18 択、--classes 3 で 3 択)

Kaggle「Name That LLM」に参加したときの自作の文体特徴(TF-IDF 4 種 + LinearSVC)を、
無料の CPU でも一瞬で動くように軽くしたもの。学習は train.py で手元で行い、
このアプリは model.joblib を読み込んで推論だけをする。
"""
import json
from pathlib import Path

import gradio as gr
import joblib
import numpy as np
import pandas as pd

from features import PRETTY, VIEW_LABELS, family_of, softmax

HERE = Path(__file__).parent
MODEL_PATH = HERE / "model.joblib"
SAMPLES_PATH = HERE / "samples.json"
METRICS_PATH = HERE / "metrics.json"

# 会社ごとの色(カテゴリ色を固定の順に割り当て。順位ではなく会社に色が付く)
FAMILY_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]

bundle = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None
samples = json.loads(SAMPLES_PATH.read_text()) if SAMPLES_PATH.exists() else {"source": "", "samples": []}
metrics = json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else {}

if bundle:
    VEC, CLF, CLASSES, TEMP = bundle["vec"], bundle["clf"], np.array(bundle["classes"]), bundle["temperature"]
    FAMILIES = sorted({family_of(c) for c in CLASSES})
    COLOR_MAP = {f: FAMILY_COLORS[i % len(FAMILY_COLORS)] for i, f in enumerate(FAMILIES)}
else:
    CLASSES, FAMILIES, COLOR_MAP = np.array([]), [], {}

# 画面に出す名前は features.PRETTY(ないものはクラス名のまま)
N = len(CLASSES)
NAMES = [PRETTY.get(c, c) for c in CLASSES]


def empty_outputs(msg):
    return {}, pd.DataFrame({"モデル": [], "確率": [], "会社": []}), pd.DataFrame(columns=["見方", "特徴(n-gram)", "寄与"]), msg


def explain(x, k):
    """予測したクラスの点数に効いた n-gram の上位(寄与 = 特徴量の値 × 重み)。"""
    x = x.tocsr()
    contrib = x.data * CLF.coef_[k, x.indices]
    order = np.argsort(-contrib)[:12]
    rows = []
    for o in order:
        if contrib[o] <= 0:
            break
        view, gram = VEC.feature_names[x.indices[o]]
        rows.append({"見方": VIEW_LABELS[view], "特徴(n-gram)": gram.replace(" ", "␣").replace("\n", "⏎"), "寄与": round(float(contrib[o]), 3)})
    return pd.DataFrame(rows, columns=["見方", "特徴(n-gram)", "寄与"])


def predict(text):
    text = (text or "").strip()
    if bundle is None:
        return empty_outputs("model.joblib が見つかりません。先に train.py で学習してください。")
    if len(text.split()) < 5:
        return empty_outputs("英語の文章を 5 語以上入れてください。")

    x = VEC.transform([text])
    scores = CLF.decision_function(x)[0]
    prob = softmax(scores, TEMP)
    k = int(prob.argmax())

    label = {n: float(p) for n, p in zip(NAMES, prob)}
    chart = pd.DataFrame({"モデル": NAMES, "確率": prob.round(4), "会社": [family_of(c) for c in CLASSES]})
    fam = chart.groupby("会社")["確率"].sum().sort_values(ascending=False)

    n = len(text.split())
    notes = [f"**いちばん近い書きぐせ:{NAMES[k]}**({prob[k]:.0%})",
             ]
    if fam.size < N:  # 同じ会社のモデルが複数あるときだけ、会社ごとの合計も出す
        notes.append("会社でまとめると:" + "、".join(f"{f} {p:.0%}" for f, p in fam.items()))
    if not 40 <= n <= 250:
        notes.append(f"⚠️ {n} 語。学習に使った文章は 40〜250 語の 1 段落なので、外れると精度が落ちます。")
    if "\n" in text or "**" in text or "# " in text:
        notes.append("⚠️ 改行や Markdown が入っています。学習データは装飾のない 1 段落なので、外して試すと公平です。")
    return label, chart, explain(x, k), "\n\n".join(notes)


def cv_summary():
    cv = metrics.get("cv")
    if not cv:
        return ""
    lines = [f"交差検証(学習データ内、同じ質問は同じ側):balanced accuracy **{cv['balanced_accuracy']:.3f}**"
             f"(当てずっぽうなら {cv['chance_balanced_accuracy']:.3f})"
             + (f"、上位 3 位以内 {cv['top3_accuracy']:.3f}、会社だけなら {cv['family_accuracy']:.3f}" if N > 3 else "")]
    ev = metrics.get("eval")
    if ev:
        lines.append(f"別データ(コンペの学習データ {ev['n']} 件)での balanced accuracy:**{ev['balanced_accuracy']:.3f}**")
    return "  \n".join(lines)


examples = [[s["text"], PRETTY.get(s["model"], s["model"])] for s in samples.get("samples", [])]

# ---------------------------------------------------------------- 評価タブ(第 3 回)
EVAL_PATH = HERE / "eval_scores.npz"
LLM_PATH = HERE / "llm_results.json"


def build_eval_tab():
    """train.py が書いた eval_scores.npz(正解と点数だけ)から、講義の指標を画面で動かす。"""
    import evaluate as E

    if not EVAL_PATH.exists():
        gr.Markdown("eval_scores.npz がありません。train.py で学習し直すと、このタブが使えるようになります。")
        return
    y, scores, classes, T, src = E.load_scores(EVAL_PATH)
    prob = softmax(scores, T)
    pred = classes[scores.argmax(1)]
    s = E.summary(y, pred, classes)
    gr.Markdown(
        f"### 何で測るか\nこのデモは **分類**({len(classes)} モデルのうちどれが書いたか)なので、「どれだけ当たるか」で測ります。"
        f"評価に使った文章:**{src or '不明'}** {s['件数']} 件。\n\n"
        f"| Accuracy | Balanced accuracy | Macro F1 | 当てずっぽう |\n|---|---|---|---|\n"
        f"| {s['Accuracy']:.3f} | **{s['Balanced accuracy']:.3f}** | {s['Macro F1']:.3f} | {s['当てずっぽう']:.3f} |")
    if "会社まで合っていた割合" in s:
        gr.Markdown(f"作者を外しても、**同じ会社のモデル**までは合っていた割合:**{s['会社まで合っていた割合']:.3f}**")
    if len(classes) > 6:   # 18 択は混同行列が大きいので、表と縦に並べる
        gr.Plot(E.confusion_fig(y, pred, classes))
        gr.Dataframe(E.per_class(y, pred, classes), label="モデル別の Precision / Recall / F1", wrap=True)
    else:
        with gr.Row():
            gr.Plot(E.confusion_fig(y, pred, classes))
            gr.Dataframe(E.per_class(y, pred, classes), label="モデル別の Precision / Recall / F1", wrap=True)

    gr.Markdown("### 見逃しを減らすか、誤報を減らすか(スライド 5)\n"
                "「このモデルが書いた?」の二択にして、確率のしきい値を動かします。外観検査の「不良」が、ここでは選んだモデルです。")
    names = [E.pretty(c) for c in classes]
    with gr.Row():
        first = E.pretty("claude-opus-5") if "claude-opus-5" in classes else names[0]
        target = gr.Dropdown(names, value=first, label="見つけたいモデル")
        thr = gr.Slider(0.05, 0.95, value=0.5, step=0.05, label="しきい値(確率がこれ以上なら「このモデル」と判定)")
    def update(name, t):
        k = names.index(name)
        b = E.binary(y, prob[:, k], classes[k], t)
        return (E.binary_table(b, classes[k]).reset_index(names=""), E.binary_md(b, classes[k], t),
                E.threshold_fig(y, prob[:, k], classes[k], t))

    t0, m0, f0 = update(first, 0.5)
    with gr.Row():
        with gr.Column():
            table = gr.Dataframe(t0, label="2×2 の表", interactive=False)
            md = gr.Markdown(m0)
        curve = gr.Plot(f0)
    gr.on([target.change, thr.change], update, [target, thr], [table, md, curve])

    gr.Markdown("### 偏ったテストで Accuracy にだまされる\nテストを 1 つのモデルだけ 60% に偏らせ、「いちばん多いモデルだと全部答える」と同じ物差しで比べます。")
    df = pd.DataFrame({"model": y, "pred": pred})
    imb, mix, n = E.imbalanced(df)
    gr.Markdown(f"割合:{mix}({n} 件)")
    gr.Dataframe(imb, interactive=False)

    if LLM_PATH.exists():
        import json as _json
        j = _json.loads(LLM_PATH.read_text())
        if j.get("author"):
            gr.Markdown(f"### 学習した小さな分類器 vs 学習していない LLM(LLM:{j.get('llm_model', '')}、ノートブックで測った結果)\n"
                        "同じ文章で、LLM には選択肢だけ見せて作者を答えさせました(ゼロショット)。\n\n"
                        + "正解率:" + "、".join(f"{k} **{v:.0%}**" for k, v in j["author"].items()))
            if j.get("params"):
                gr.Dataframe(pd.DataFrame(j["params"]), label="パラメータの大きさと、このデータで学習したか", interactive=False)
            with gr.Row():
                if j.get("by_model"):
                    gr.Dataframe(pd.DataFrame(j["by_model"]), label="書いたモデルごとの、LLM の正解率", interactive=False)
                if j.get("share"):
                    gr.Dataframe(pd.DataFrame(j["share"]), label=f"LLM がどのモデル名を答えたか(偏りが無ければ約 1/{len(classes)} ずつ)",
                                 interactive=False)

with gr.Blocks(title="どの LLM が書いた?") as demo:
    gr.Markdown(
        "# どの LLM が書いた?\n"
        + (f"LLM の回答(英語・1 段落)を貼ると、**{N} つのモデル({'・'.join(NAMES)})のどれの書きぐせに近いか**を確率で出します。"
         if N <= 6 else f"LLM の回答(英語・1 段落)を貼ると、**コンペ「Name That LLM」の {N} モデルのどれの書きぐせに近いか**を確率で出します。")
        + 
        "見ているのは中身ではなく、句読点・言い回し・機能語の使い方などの「書き方」です。"
    )
    with gr.Tab("🕵️ 当てる"):
        with gr.Row():
            with gr.Column(scale=3):
                inp = gr.Textbox(label="LLM の回答(英語、40〜250 語の 1 段落がおすすめ)", lines=8)
                answer = gr.Textbox(label="正解(サンプルを選んだときだけ表示)", interactive=False)
                btn = gr.Button("当てる", variant="primary")
            with gr.Column(scale=2):
                top = gr.Label(label="予測", num_top_classes=max(1, min(5, N)))
                note = gr.Markdown()
        chart = gr.BarPlot(x="モデル", y="確率", color="会社", color_map=COLOR_MAP, sort="-y",
                           y_lim=[0, 1], x_label_angle=-45 if N > 6 else 0, height=380 if N > 6 else 300, label="モデルごとの確率")
        feats = gr.Dataframe(label="この予測に効いた特徴(上位 12)", wrap=True)
        if examples:
            gr.Examples(examples, [inp, answer], label="サンプル(公開データから。各モデル 1 件)")
        gr.Markdown(cv_summary())
        gr.Markdown(
            "特徴の ␣ は空白。「形」は単語を X/x に置き換えた並び、「機能語」は内容語を CONTENT に置き換えた並びです。\n\n"
            f"**注意**:この {N} モデル以外(例:人間の文章や別の LLM)が書いた文章でも、"
            f"必ずこの {N} つのどれかに割り当てます。確率は「書きぐせの近さ」で、断定ではありません。"
            + (f"  \n学習データ:{samples['source']}" if samples.get("source") else "")
        )

        btn.click(predict, inp, [top, chart, feats, note])
        inp.submit(predict, inp, [top, chart, feats, note])
        inp.input(lambda: "", None, answer)  # 自分で書き換えたら正解欄を消す
    with gr.Tab("📏 評価(第 3 回)"):
        build_eval_tab()


if __name__ == "__main__":
    demo.launch()
