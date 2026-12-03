"""第 3 回「モデルをどう評価するか」:「どの LLM が書いた?」の分類器を、講義の物差しで評価し直す。

Colab ノートブック(namethatllm_eval_colab.ipynb)とアプリの「評価」タブが共通で使う。
文章そのものは画面にもファイルにも出さず、集計値と図だけを出す。

  1. 指標を宣言してから学習・採点する        (スライド 2・4)
  2. 混同行列とモデル別の Precision / Recall / F1  (スライド 5)
  3. 「Claude が書いた?」の二値問題としきい値   (スライド 5 の外観検査と同じ 2×2)
  4. 偏ったテストで Accuracy にだまされる       (スライド 5)
  5. 特徴の見方別リーダーボード                 (スライド 7)
  6. データの混入(分け方・テストを見たモデル)   (スライド 9)
  7. グッドハートの法則(公開 LB / 非公開 LB)   (スライド 9)
"""
from __future__ import annotations

import re
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.cluster import MiniBatchKMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from sklearn.model_selection import KFold, StratifiedGroupKFold
from sklearn.svm import LinearSVC

from features import (ALL_CLASSES, PRETTY, THREE_CLASSES, VIEW_LABELS, VIEWS, StyleVectorizer, family_of,  # noqa: F401
                      pretty, softmax)

GROUP_COLS = ("prompt_id", "prompt", "question_id")
DEFAULT_CLASSES = ALL_CLASSES   # 3 択に戻すなら THREE_CLASSES
TEMPLATE = "plotly_white"


# ---------------------------------------------------------------- データ
def load(path, classes=DEFAULT_CLASSES, max_per_class=None, seed=0, n_topics=60):
    """text・model 列の CSV / Parquet を読み、クラスを絞って各クラス最大 max_per_class 件にする。

    group 列(同じ質問 = 同じグループ)を必ず付ける。データに prompt_id / prompt 列があればそれを使い、
    無ければ内容語の TF-IDF をクラスタリングした「話題」をグループにする(group_src に書く)。
    """
    df = pd.read_parquet(path) if str(path).endswith(".parquet") else pd.read_csv(path)
    df = df.dropna(subset=["text", "model"]).copy()
    df["text"], df["model"] = df["text"].astype(str), df["model"].astype(str)
    if classes:
        missing = sorted(set(classes) - set(df["model"]))
        if missing:
            print(f"⚠️ データに無いモデル({len(missing)} 個)は除きます: {', '.join(missing)}")
        df = df[df["model"].isin(classes)]
        if df["model"].nunique() < 2:
            raise ValueError("指定したモデルがデータにほとんどありません")
    gcol = next((c for c in GROUP_COLS if c in df.columns), None)
    if gcol:
        df["group"] = df[gcol].astype(str)
        src = f"データの {gcol} 列(同じ質問への回答)"
    else:
        df["group"] = topic_groups(df["text"], n_topics, seed)
        src = f"話題(内容語の TF-IDF を {n_topics} 個にクラスタリング)"
    df = cap(df, max_per_class, seed)
    df["words"] = df["text"].str.split().str.len()
    df.attrs["group_src"] = src
    df.attrs["has_prompt"] = "prompt" in df.columns
    return df


def cap(df, max_per_class=None, seed=0):
    """各クラス最大 max_per_class 件に減らす(None ならそのまま)。"""
    if not max_per_class:
        return df.reset_index(drop=True)
    return pd.concat([g.sample(min(len(g), max_per_class), random_state=seed)
                      for _, g in df.groupby("model")]).reset_index(drop=True)


def topic_groups(texts, k=60, seed=0):
    """機能語を除いた内容語だけで文章をまとめる(「何について書いたか」のグループ)。"""
    content = [" ".join(w for w in re.findall(r"[A-Za-z]{4,}", t.lower())) for t in texts]
    # max_df:多くの文章に出る語(However・Overall などの書きぐせの語)は話題ではないので外す
    X = TfidfVectorizer(stop_words="english", max_features=20000, min_df=2, max_df=0.05).fit_transform(content)
    k = max(2, min(k, X.shape[0] // 5))
    lab = MiniBatchKMeans(k, random_state=seed, n_init=3, batch_size=2048).fit_predict(X)
    # 大きすぎるまとまり(話題の言葉が少ない文章が 1 つに集まりやすい)は、ばらばらに小分けする
    rng = np.random.default_rng(seed)
    out = lab.astype(str).astype(object)
    limit = max(10, X.shape[0] // (2 * k))
    for c, n in zip(*np.unique(lab, return_counts=True)):
        if n > 3 * limit:
            idx = np.where(lab == c)[0]
            out[idx] = [f"{c}_{j}" for j in rng.integers(0, n // limit + 1, len(idx))]
    return out.astype(str)


def holdout(df, test_size=0.25, seed=0):
    """同じグループ(質問・話題)が学習とテストの両方に入らないように分ける。"""
    # クラスの割合もそろえる(話題のグループがクラスと重なっていても、片方のクラスだけにならないように)
    k = max(2, round(1 / test_size))
    folds = StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(df, df["model"], df["group"])
    tr, te = min(folds, key=lambda f: abs(len(f[1]) / len(df) - test_size))  # いちばん狙いの割合に近い分け方
    return df.iloc[tr].reset_index(drop=True), df.iloc[te].reset_index(drop=True)


# ---------------------------------------------------------------- 学習・採点
class Model:
    """features.py の 4 つの見方のうち一部だけを使う版も作れる、TF-IDF + LinearSVC。"""

    def __init__(self, views=("char", "word", "shape", "function"), C=0.5):
        self.views, self.C = tuple(views), C

    def fit(self, texts, labels, classes):
        self.classes = np.asarray(classes)
        y = pd.Series(labels).map({c: i for i, c in enumerate(self.classes)}).to_numpy()
        if len(set(y)) < len(self.classes):
            raise ValueError("学習側に入っていないモデルがあります。グループ(話題)の数が少なすぎるかもしれません")
        self.vec = StyleVectorizer({v: VIEWS[v] for v in self.views}).fit(list(texts))
        self.clf = LinearSVC(C=self.C, max_iter=5000, random_state=42).fit(self.vec.transform(list(texts)), y)
        return self

    def scores(self, texts):
        return self.clf.decision_function(self.vec.transform(list(texts)))

    def predict(self, texts):
        return self.classes[self.scores(texts).argmax(1)]

    @property
    def name(self):
        if len(self.views) == len(VIEWS):
            return "全部"
        return "+".join(VIEW_LABELS[v] for v in self.views)


def fit_temperature(scores, y_idx):
    grid = np.exp(np.linspace(np.log(0.02), np.log(5), 80))
    nll = [-np.log(softmax(scores, T)[np.arange(len(y_idx)), y_idx] + 1e-12).mean() for T in grid]
    return float(grid[int(np.argmin(nll))])


def summary(y_true, y_pred, classes):
    """1 行の成績表。Accuracy だけでなく、偏りに強い指標も並べる。"""
    return {
        "件数": len(y_true),
        "Accuracy": round(accuracy_score(y_true, y_pred), 3),
        "Balanced accuracy": round(balanced_accuracy_score(y_true, y_pred), 3),
        "Macro F1": round(f1_score(y_true, y_pred, labels=list(classes), average="macro", zero_division=0), 3),
        **({"会社まで合っていた割合": round(float(np.mean([family_of(t) == family_of(p) for t, p in zip(y_true, y_pred)])), 3)}
           if len({family_of(c) for c in classes}) < len(classes) else {}),
        "当てずっぽう": round(1 / len(classes), 3),
    }


# ---------------------------------------------------------------- 2. 混同行列と P/R/F1
def per_class(y_true, y_pred, classes):
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=list(classes), zero_division=0)
    return pd.DataFrame({"モデル": [pretty(c) for c in classes], "件数(実際)": s,
                         "Precision(そう言ったうち当たり)": p.round(3), "Recall(本物のうち見つけた)": r.round(3),
                         "F1": f.round(3)})


def confusion_fig(y_true, y_pred, classes, title="混同行列(行 = 実際、列 = 予測)"):
    cm = confusion_matrix(y_true, y_pred, labels=list(classes))
    names = [pretty(c) for c in classes]
    rate = cm / cm.sum(1, keepdims=True).clip(1)
    n = len(names)
    if n <= 6:
        text = [[f"{cm[i, j]}<br>({rate[i, j]:.0%})" for j in range(n)] for i in range(n)]
    else:   # 18 択では数字を詰め込まず、1 割以上のマスだけ割合を書く
        text = [[f"{rate[i, j]:.0%}" if rate[i, j] >= 0.1 else "" for j in range(n)] for i in range(n)]
    fig = go.Figure(go.Heatmap(z=rate, x=[f"予測:{n}" for n in names], y=[f"実際:{n}" for n in names],
                               text=text, texttemplate="%{text}", colorscale="Blues", zmin=0, zmax=1,
                               showscale=False, hovertemplate="%{y} → %{x}<br>%{text}<extra></extra>"))
    fig.update_layout(title=title, template=TEMPLATE, height=max(360, 30 * n + 160), margin=dict(l=10, r=10, t=50, b=10),
                      yaxis=dict(autorange="reversed"), font=dict(size=11 if n > 6 else 13))
    return fig


def top_confusions(y_true, y_pred, k=5):
    s = pd.Series([f"{pretty(t)} → {pretty(p)}" for t, p in zip(y_true, y_pred) if t != p])
    return s.value_counts().head(k)


# ---------------------------------------------------------------- 3. 二値問題としきい値
def binary(y_true, prob_target, target, threshold):
    """「target が書いた?」を確率のしきい値で判定したときの 2×2 と指標(スライド 5 の外観検査と同じ形)。"""
    actual = np.asarray(y_true) == target
    said = np.asarray(prob_target) >= threshold
    tp, fn = int((actual & said).sum()), int((actual & ~said).sum())
    fp, tn = int((~actual & said).sum()), int((~actual & ~said).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"tp": tp, "fn": fn, "fp": fp, "tn": tn, "accuracy": (tp + tn) / max(1, len(actual)),
            "precision": prec, "recall": rec, "f1": f1}


def binary_table(b, target):
    t = pretty(target)
    return pd.DataFrame({f"判定:{t}": [f"{b['tp']}(見つけた)", f"{b['fp']}(誤報)"],
                         "判定:ちがう": [f"{b['fn']}(見逃し)", f"{b['tn']}(正しく「ちがう」)"]},
                        index=[f"実際:{t}", "実際:ちがう"])


def binary_md(b, target, threshold):
    t = pretty(target)
    return (f"しきい値 **{threshold:.2f}**(「{t} の確率がこれ以上なら {t} と判定」)\n\n"
            f"| 指標 | 値 | 低いと困ること |\n|---|---|---|\n"
            f"| Accuracy | **{b['accuracy']:.0%}** | 「ちがう」が多いので、高く見えやすい |\n"
            f"| Precision | **{b['precision']:.0%}** | {t} と言ったのに別のモデル(誤報 {b['fp']} 件) |\n"
            f"| Recall | **{b['recall']:.0%}** | {t} の文章を見逃す(見逃し {b['fn']} 件) |\n"
            f"| F1 | **{b['f1']:.0%}** | 片方だけ高くても上がらない |")


def threshold_fig(y_true, prob_target, target, threshold=None):
    ts = np.linspace(0.05, 0.95, 37)
    rows = [binary(y_true, prob_target, target, t) for t in ts]
    fig = go.Figure()
    for key, name, dash in [("precision", "Precision(誤報の少なさ)", None), ("recall", "Recall(見逃しの少なさ)", None),
                            ("f1", "F1", "dot"), ("accuracy", "Accuracy", "dash")]:
        fig.add_scatter(x=ts, y=[r[key] for r in rows], name=name, mode="lines", line=dict(dash=dash, width=3))
    if threshold is not None:
        fig.add_vline(x=threshold, line=dict(color="gray", dash="dot"))
    fig.update_layout(title=f"「{pretty(target)} が書いた?」しきい値を動かすと", template=TEMPLATE, height=360,
                      xaxis_title="しきい値", yaxis=dict(range=[0, 1.02], tickformat=".0%"),
                      margin=dict(l=10, r=10, t=50, b=10), legend=dict(orientation="h", y=-0.25))
    return fig


# ---------------------------------------------------------------- 4. 偏ったテスト
def imbalanced(test, pred_col="pred", major="claude-opus-5", share=0.6, seed=0):
    """テストの割合を偏らせ(1 モデルだけ share、残りは等分)、モデルと「いちばん多いモデルだけ答える」を同じ指標で並べる。"""
    classes = sorted(test["model"].unique())
    if major not in classes:
        major = test["model"].value_counts().index[0]
    others = [c for c in classes if c != major]
    ratios = {major: share, **{c: (1 - share) / len(others) for c in others}}
    n_max = min(len(test[test["model"] == c]) / r for c, r in ratios.items())
    parts = [test[test["model"] == c].sample(max(1, int(n_max * r)), random_state=seed) for c, r in ratios.items()]
    sub = pd.concat(parts).reset_index(drop=True)
    rows = []
    for name, pred in [("このモデル", sub[pred_col]), (f"全部「{pretty(major)}」と答える", np.full(len(sub), major))]:
        rows.append({"答え方": name, **summary(sub["model"], pred, classes)})
    mix = f"{pretty(major)} {share:.0%}・残りの {len(others)} モデルは各 {(1 - share) / len(others):.1%}"
    return pd.DataFrame(rows), mix, len(sub)


# ---------------------------------------------------------------- 5. リーダーボード
VIEW_SETS = [("char",), ("word",), ("shape",), ("function",), ("shape", "function"),
             ("char", "word", "shape", "function")]


def cv_score(df, classes, views, C=0.5, folds=3, splitter="group"):
    """交差検証の balanced accuracy。splitter="group" は同じ質問・話題を同じ側に、"random" は気にせず分ける。"""
    if splitter == "group":
        it = StratifiedGroupKFold(folds, shuffle=True, random_state=0).split(df, df["model"], df["group"])
    else:
        it = KFold(folds, shuffle=True, random_state=0).split(df)
    pred = np.empty(len(df), dtype=object)
    for tr, va in it:
        m = Model(views, C).fit(df["text"].iloc[tr], df["model"].iloc[tr], classes)
        pred[va] = m.predict(df["text"].iloc[va])
    return balanced_accuracy_score(df["model"], pred)


def leaderboard(train, tests: dict, classes, view_sets=VIEW_SETS, folds=3, log=print):
    """見方ごとに、学習データ内の CV と、各テストでの balanced accuracy を並べ、順位を付ける。"""
    rows, models = [], {}
    for vs in view_sets:
        t0 = time.time()
        m = Model(vs)
        row = {"特徴の見方": m.name, "CV(学習データ内)": cv_score(train, classes, vs, folds=folds)}
        m.fit(train["text"], train["model"], classes)
        for name, te in tests.items():
            row[name] = balanced_accuracy_score(te["model"], m.predict(te["text"]))
        rows.append(row)
        models[m.name] = m
        log(f"  {m.name:<12} CV {row['CV(学習データ内)']:.3f}  ({time.time() - t0:.0f}s)")
    lb = pd.DataFrame(rows)
    for col in ["CV(学習データ内)", *tests]:
        lb[f"{col} の順位"] = lb[col].rank(ascending=False, method="min").astype(int)
        lb[col] = lb[col].round(3)
    return lb.sort_values("CV(学習データ内)", ascending=False).reset_index(drop=True), models


def leaderboard_fig(lb, cols):
    fig = go.Figure()
    for c in cols:
        fig.add_bar(x=lb["特徴の見方"], y=lb[c], name=c, text=lb[c].map("{:.2f}".format), textposition="outside")
    fig.update_layout(barmode="group", template=TEMPLATE, height=380, yaxis=dict(range=[0, 1.08], title="balanced accuracy"),
                      title="特徴の見方別リーダーボード(順位は「その評価データでの」順位)",
                      margin=dict(l=10, r=10, t=50, b=10), legend=dict(orientation="h", y=-0.2))
    return fig


# ---------------------------------------------------------------- 6. データの混入
def leakage(train, test, classes, folds=3, log=print):
    """同じ点数でも、テストを「もう見ていた」かどうかで意味が変わることを 3 つの数字で見る。"""
    rows = []
    t0 = time.time()
    s_rand = cv_score(train, classes, VIEW_SETS[-1], folds=folds, splitter="random")
    rows.append({"評価のしかた": "CV:同じ質問・話題が両側に入ってもよい(普通の KFold)", "balanced accuracy": s_rand})
    log(f"  random KFold {s_rand:.3f} ({time.time() - t0:.0f}s)")
    s_grp = cv_score(train, classes, VIEW_SETS[-1], folds=folds, splitter="group")
    rows.append({"評価のしかた": "CV:同じ質問・話題は同じ側(StratifiedGroupKFold)", "balanced accuracy": s_grp})
    log(f"  GroupKFold   {s_grp:.3f}")
    clean = Model().fit(train["text"], train["model"], classes)
    s_clean = balanced_accuracy_score(test["model"], clean.predict(test["text"]))
    rows.append({"評価のしかた": "テスト:学習に使っていない文章", "balanced accuracy": s_clean})
    both = pd.concat([train, test])
    seen = Model().fit(both["text"], both["model"], classes)
    s_seen = balanced_accuracy_score(test["model"], seen.predict(test["text"]))
    rows.append({"評価のしかた": "テスト:同じテストを学習にも混ぜた(混入)", "balanced accuracy": s_seen})
    out = pd.DataFrame(rows)
    out["balanced accuracy"] = out["balanced accuracy"].round(3)
    return out


# ---------------------------------------------------------------- 7. グッドハートの法則
def goodhart(train, test, classes, n_tries=16, public_frac=0.2, seed=0, log=print):
    """Kaggle の公開 / 非公開リーダーボードと同じ形で、「公開 LB の点を上げること」を目標にしたらどうなるかを見る。

    テストを公開 LB(小さい)と非公開 LB(大きい)に分け、設定(特徴の見方・C)を n_tries 通り試して
    公開 LB でいちばん良いものを選ぶ。選んだ設定の公開 LB の点は、非公開 LB では再現しにくい。
    """
    rng = np.random.default_rng(seed)
    pub_idx = rng.random(len(test)) < public_frac
    pub, priv = test[pub_idx], test[~pub_idx]
    combos = [(vs, C) for vs in VIEW_SETS for C in (0.05, 0.5, 5.0)]
    rng.shuffle(combos)
    rows = []
    fitted = {}
    for vs, C in combos[:n_tries]:
        key = (vs, C)
        m = Model(vs, C).fit(train["text"], train["model"], classes)
        fitted[key] = m
        p = m.predict(test["text"])
        rows.append({"設定": f"{m.name} / C={C}",
                     "公開 LB": balanced_accuracy_score(pub["model"], p[pub_idx]),
                     "非公開 LB": balanced_accuracy_score(priv["model"], p[~pub_idx])})
    df = pd.DataFrame(rows)
    df["公開 LB の順位"] = df["公開 LB"].rank(ascending=False, method="min").astype(int)
    df["非公開 LB の順位"] = df["非公開 LB"].rank(ascending=False, method="min").astype(int)
    best = df.loc[df["公開 LB"].idxmax()]
    log(f"  {len(df)} 通り試した。公開 LB 1 位: {best['設定']}")
    return df.sort_values("公開 LB", ascending=False).reset_index(drop=True), int(pub_idx.sum()), int((~pub_idx).sum())


def goodhart_fig(gh):
    fig = go.Figure()
    lo = min(gh["公開 LB"].min(), gh["非公開 LB"].min()) - 0.02
    hi = max(gh["公開 LB"].max(), gh["非公開 LB"].max()) + 0.02
    fig.add_scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(color="lightgray", dash="dot"), name="公開 = 非公開")
    top = gh.iloc[0]
    fig.add_scatter(x=gh["公開 LB"], y=gh["非公開 LB"], mode="markers", marker=dict(size=10, color="#257de0"),
                    text=gh["設定"], hovertemplate="%{text}<br>公開 %{x:.3f} / 非公開 %{y:.3f}<extra></extra>", name="試した設定")
    fig.add_scatter(x=[top["公開 LB"]], y=[top["非公開 LB"]], mode="markers+text", text=["公開 LB 1 位"],
                    textposition="top left", marker=dict(size=16, color="#ec4647", symbol="star"), name="公開 LB で選んだ設定")
    fig.update_layout(template=TEMPLATE, height=420, title="公開 LB の点(横)と非公開 LB の点(縦)",
                      xaxis_title="公開 LB(選ぶのに使った小さいテスト)", yaxis_title="非公開 LB(本番の大きいテスト)",
                      margin=dict(l=10, r=10, t=50, b=10))
    return fig


# ---------------------------------------------------------------- アプリ用の保存
def load_scores(path):
    """train.py が書く eval_scores.npz(正解ラベル・点数・クラス・温度・どのデータか)を読む。"""
    d = np.load(path, allow_pickle=False)
    src = str(d["source"]) if "source" in d.files else ""
    return d["y"], d["scores"], d["classes"], float(d["temperature"]), src


# ---------------------------------------------------------------- ⑨ の続き:記号の書き換えで答えが変わるか
REWRITES = {
    "ダッシュ — → -": lambda t: t.replace("—", " - "),
    "引用符 “ ” ’ → \" '": lambda t: t.replace("“", '"').replace("”", '"').replace("’", "'"),
}
REWRITES["両方"] = lambda t: REWRITES["引用符 “ ” ’ → \" '"](REWRITES["ダッシュ — → -"](t))


def punctuation_probe(predict_fn, df, n=300):
    """意味を変えない記号の書き換えで、予測がどれだけ変わるかを、書き換えの種類・モデルごとに数える。

    predict_fn(texts) -> 予測ラベルの配列。df は text・model 列(学習に使っていない文章)。
    """
    rows, flips = [], None
    for name, f in REWRITES.items():
        sub = df[df["text"].map(lambda t: f(t) != t)].head(n)
        if sub.empty:
            continue
        a, b = np.asarray(predict_fn(sub["text"])), np.asarray(predict_fn(sub["text"].map(f)))
        rows.append({"書き換え": name, "対象の文章": len(sub), "答えが変わった割合": round(float((a != b).mean()), 3),
                     "書き換え前の正解率": round(float((a == sub["model"].to_numpy()).mean()), 3),
                     "書き換え後の正解率": round(float((b == sub["model"].to_numpy()).mean()), 3)})
        if name == "両方":
            flips = pd.DataFrame({"実際": sub["model"].map(pretty).to_numpy(), "書き換え前": [pretty(x) for x in a],
                                  "書き換え後": [pretty(x) for x in b]})
    by_model = None
    if flips is not None:
        flips["変わった"] = flips["書き換え前"] != flips["書き換え後"]
        by_model = (flips.groupby("実際")["変わった"].agg(["size", "mean"])
                    .rename(columns={"size": "対象", "mean": "答えが変わった割合"}).round(3))
        flips = flips[flips["変わった"]].value_counts(["書き換え前", "書き換え後"]).rename("件数").reset_index()
    return pd.DataFrame(rows), by_model, flips
