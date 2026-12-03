"""学習スクリプト:公開データで文体分類器を学習し、model.joblib・metrics.json・samples.json を書き出す。

使い方(手元の Mac などで。Spaces 上では実行しない):
    python train.py --train passages_clean.csv --out .
    # コンペの train.csv で「評価だけ」する場合(学習には使わない・中身は保存しない)
    python train.py --train passages_clean.csv --eval ../data/train.csv --out .

入力の CSV / Parquet には text 列と model 列が必要。prompt_id / prompt 列があれば、
同じ質問への回答が学習側と検証側に分かれないようにグループ分割する(話題で当てるズルを防ぐ)。
"""
import argparse
import json
import time
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.svm import LinearSVC

from features import ALL_CLASSES, THREE_CLASSES, StyleVectorizer, family_of, softmax

GROUP_COLS = ("prompt_id", "prompt", "question_id", "group")  # group は評価ノートブックが付ける「話題」
# デモの既定:コンペのレギュレーションの 18 モデル(--classes 3 で、会社の違う 3 モデルの版)
DEFAULT_CLASSES = ALL_CLASSES


def load(path):
    p = Path(path)
    df = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
    df = df.dropna(subset=["text", "model"]).reset_index(drop=True)
    df["text"] = df["text"].astype(str)
    df["model"] = df["model"].astype(str)
    return df


def fit(texts, y, C):
    vec = StyleVectorizer().fit(texts)
    clf = LinearSVC(C=C, max_iter=5000, random_state=42).fit(vec.transform(texts), y)
    return vec, clf


def report(y_true, scores, classes, T):
    """balanced accuracy などを集計する。文章そのものは含めない。"""
    pred = scores.argmax(1)
    prob = softmax(scores, T)
    top3 = np.argsort(-scores, 1)[:, :3]
    fam = np.array([family_of(c) for c in classes])
    recall = {c: float((pred[y_true == i] == i).mean()) for i, c in enumerate(classes) if (y_true == i).any()}
    pairs = Counter((classes[t], classes[p]) for t, p in zip(y_true, pred) if t != p)
    return {
        "n": int(len(y_true)),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, pred)), 4),
        "accuracy": round(float((pred == y_true).mean()), 4),
        "top3_accuracy": round(float((top3 == y_true[:, None]).any(1).mean()), 4),
        "family_accuracy": round(float((fam[pred] == fam[y_true]).mean()), 4),
        "chance_balanced_accuracy": round(1 / len(classes), 4),
        "mean_top1_prob": round(float(prob.max(1).mean()), 4),
        "recall_per_model": {k: round(v, 3) for k, v in sorted(recall.items(), key=lambda kv: -kv[1])},
        "top_confusions": [{"true": a, "pred": b, "count": n} for (a, b), n in pairs.most_common(10)],
    }


def fit_temperature(scores, y):
    """確率の出し方(softmax の温度)を、検証側の対数尤度が最大になるよう決める。"""
    grid = np.exp(np.linspace(np.log(0.02), np.log(5), 80))
    nll = [-np.log(softmax(scores, T)[np.arange(len(y)), y] + 1e-12).mean() for T in grid]
    return float(grid[int(np.argmin(nll))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True, help="学習に使う公開データ(text, model 列)")
    ap.add_argument("--eval", help="評価だけに使うデータ(例:コンペの train.csv)。保存はしない")
    ap.add_argument("--out", default=".")
    ap.add_argument("--C", type=float, default=0.5)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--classes", default="18",
                    help="18(既定。コンペの 18 モデル)/ 3(Gemini 3.1 Pro・Claude Opus 5・GPT-5.6 Sol)/ all(データにある全部)/ カンマ区切り")
    ap.add_argument("--max-per-class", type=int, default=0, help="1 クラスあたりの件数の上限(0 なら全部)")
    ap.add_argument("--source", default="", help="samples.json に書く出典(データセット名とライセンス)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df = load(args.train)
    if args.classes and args.classes != "all":
        keep = {"18": ALL_CLASSES, "3": THREE_CLASSES}.get(args.classes) or [c.strip() for c in args.classes.split(",")]
        missing = sorted(set(keep) - set(df["model"]))
        if missing:
            print(f"⚠️ 学習データに無いモデルは除きます: {missing}")
        df = df[df["model"].isin(keep)].reset_index(drop=True)
    if args.max_per_class:
        df = pd.concat([g.sample(min(len(g), args.max_per_class), random_state=0)
                        for _, g in df.groupby("model")]).reset_index(drop=True)
    classes = np.array(sorted(df["model"].unique()))
    y = df["model"].map({c: i for i, c in enumerate(classes)}).to_numpy()
    gcol = next((c for c in GROUP_COLS if c in df.columns), None)
    print(f"train: {len(df)} 件, {len(classes)} クラス, グループ列: {gcol}")

    # 1) 交差検証(同じ質問は同じ側に)
    if gcol:
        folds = list(GroupKFold(n_splits=args.folds).split(df, y, df[gcol]))
    else:
        folds = list(StratifiedKFold(args.folds, shuffle=True, random_state=42).split(df, y))
    oof = np.zeros((len(df), len(classes)), dtype=np.float32)
    t0 = time.time()
    for k, (tr, va) in enumerate(folds):
        vec, clf = fit(df["text"].iloc[tr].tolist(), y[tr], args.C)
        oof[va] = clf.decision_function(vec.transform(df["text"].iloc[va].tolist()))
        print(f"  fold {k}: balanced acc {balanced_accuracy_score(y[va], oof[va].argmax(1)):.4f}")
    T = fit_temperature(oof, y)
    metrics = {"model": "TF-IDF(文字・単語・形・機能語)+ LinearSVC",
               "train_file": Path(args.train).name, "classes": classes.tolist(), "temperature": T,
               "cv": {"split": f"GroupKFold({gcol})" if gcol else "StratifiedKFold", **report(y, oof, classes, T)}}
    print(f"CV balanced acc {metrics['cv']['balanced_accuracy']}  (温度 {T:.3f}, {time.time() - t0:.0f}s)")

    # 2) 全データで学習し直して保存
    vec, clf = fit(df["text"].tolist(), y, args.C)
    clf.coef_ = clf.coef_.astype(np.float32)
    joblib.dump({"vec": vec, "clf": clf, "classes": classes.tolist(), "temperature": T}, out / "model.joblib",
                compress=3)
    print(f"保存: {out / 'model.joblib'} ({(out / 'model.joblib').stat().st_size / 1e6:.1f} MB)")

    # 3) 別のデータで評価(コンペの train.csv など。集計値だけ残す)
    if args.eval:
        ev = load(args.eval)
        known = ev["model"].isin(classes)
        if (~known).any():
            print(f"評価データのうち学習にないクラス {sorted(ev.loc[~known, 'model'].unique())} は除外")
        ev = ev[known].reset_index(drop=True)
        ye = ev["model"].map({c: i for i, c in enumerate(classes)}).to_numpy()
        metrics["eval"] = {"file": Path(args.eval).name, **report(ye, clf.decision_function(
            vec.transform(ev["text"].tolist())), classes, T)}
        print(f"eval balanced acc {metrics['eval']['balanced_accuracy']} ({len(ev)} 件)")

    # 4) デモ用のサンプル(学習に使った公開データから各クラス 1 件。交差検証での予測も付ける)
    rng = np.random.default_rng(0)
    words = df["text"].str.split().str.len()
    samples = []
    for i, c in enumerate(classes):
        idx = np.where((y == i) & words.between(60, 160))[0]
        if len(idx):
            j = int(rng.choice(idx))
            samples.append({"text": df["text"][j], "model": c, "cv_pred": classes[oof[j].argmax()]})
    (out / "samples.json").write_text(json.dumps({"source": args.source, "samples": samples},
                                                 ensure_ascii=False, indent=1))
    # 5) アプリの「評価」タブ用:正解ラベルと点数だけ(文章は保存しない)。別データがあればそちら、無ければ交差検証
    if args.eval:
        np.savez_compressed(out / "eval_scores.npz", y=classes[ye].astype(str), scores=clf.decision_function(
            vec.transform(ev["text"].tolist())).astype(np.float32), classes=classes.astype(str),
            temperature=np.float32(T), source=np.str_("別データ(学習に使っていない文章)"))
    else:
        np.savez_compressed(out / "eval_scores.npz", y=classes[y].astype(str), scores=oof.astype(np.float32),
                            classes=classes.astype(str), temperature=np.float32(T),
                            source=np.str_("交差検証(学習データ内、同じ質問は同じ側)"))
    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=1))
    print("保存: metrics.json, samples.json, eval_scores.npz")


if __name__ == "__main__":
    main()
