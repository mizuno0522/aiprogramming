"""文体の特徴量(Kaggle「Name That LLM」の自作 TF-IDF を軽量化したもの)。

4 つの見方で文章を数値にする:
  char     : 文字 3〜5-gram(言い回し・綴り)
  word     : 単語 1〜2-gram(句読点も 1 語として数える)
  shape    : 単語を X/x に置き換えた文字 2〜5-gram(大文字・記号・数字の並び方だけを見る)
  function : 内容語を CONTENT に置き換えた単語 1〜3-gram(機能語と句読点の使い方だけを見る)

shape と function は「何について書いたか」ではなく「どう書いたか」を見るためのもの。
train.py と app.py の両方がこのファイルを import する(joblib で保存したモデルの復元に必要)。
"""
import re

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer

FUNCTION_WORDS = set("""a an the and or but if while although because as so than that which who whom whose this these
those it its they them their theirs he him his she her hers we us our ours you your yours i me my mine in on at to from
with without for of by over under between through into about is are was were be been being have has had do does did can
could will would shall should may might must not no nor all any some each every both either neither other another such
only also just very too more most less least here there when where why how what whether then now still yet even much
many few little""".split())


def shape_text(t: str) -> str:
    """単語 -> X / x(先頭が大文字かどうかだけ残す)。句読点・数字・空白はそのまま。"""
    return re.sub(r"[^\W\d_]+", lambda m: "X" if m[0].isupper() else "x", t)


def function_text(t: str) -> str:
    """内容語 -> CONTENT。機能語と句読点はそのまま。"""
    return " ".join(w.lower() if w.lower() in FUNCTION_WORDS or not w.isalnum() else "CONTENT"
                    for w in re.findall(r"\w+|[^\w\s]", t))


def identity(t: str) -> str:
    return t


TOKEN = r"(?u)\b\w+\b|[^\w\s]"

# name: (前処理, analyzer, ngram, max_features, 重み)
# max_features は Spaces の無料 CPU とファイルサイズ(数十 MB)に収まるよう、元の実験より小さくしてある
VIEWS = {
    "char": (identity, "char", (3, 5), 60_000, 1.0),
    "word": (identity, "word", (1, 2), 40_000, 0.7),
    "shape": (shape_text, "char", (2, 5), 20_000, 0.5),
    "function": (function_text, "word", (1, 3), 20_000, 0.5),
}

VIEW_LABELS = {"char": "文字", "word": "単語", "shape": "形", "function": "機能語"}


class StyleVectorizer:
    """4 つの TF-IDF を横に並べる。どの列がどの見方の何の n-gram かも覚えておく。"""

    def __init__(self, views=None):
        self.views = views or VIEWS
        self.vecs = {}
        self.feature_names = None

    def _make(self, analyzer, ngram, maxf):
        opts = dict(analyzer=analyzer, ngram_range=ngram, lowercase=False, sublinear_tf=True,
                    min_df=2, max_features=maxf, dtype=np.float32)
        if analyzer == "word":
            opts["token_pattern"] = TOKEN
        return TfidfVectorizer(**opts)

    def fit(self, texts):
        names = []
        for name, (prep, analyzer, ngram, maxf, _w) in self.views.items():
            v = self._make(analyzer, ngram, maxf).fit([prep(t) for t in texts])
            self.vecs[name] = v
            names += [(name, f) for f in v.get_feature_names_out()]
        self.feature_names = names
        return self

    def transform(self, texts):
        mats = [self.vecs[name].transform([prep(t) for t in texts]) * w
                for name, (prep, _a, _n, _m, w) in self.views.items()]
        return hstack(mats, format="csr")

    def fit_transform(self, texts):
        return self.fit(texts).transform(texts)


def softmax(scores, temperature=1.0):
    s = np.asarray(scores, dtype=np.float64) / temperature
    s = s - s.max(axis=-1, keepdims=True)
    e = np.exp(s)
    return e / e.sum(axis=-1, keepdims=True)


def family_of(label: str) -> str:
    """クラス名 -> 会社の系列(claude / gemini / glm / gpt / kimi / qwen)。"""
    m = re.match(r"[a-z]+", label.lower())
    return m.group(0) if m else label


# コンペ「Name That LLM」のレギュレーションの 18 モデル(ラベル → 画面に出す名前)
PRETTY = {
    "claude-fable-5": "Claude Fable 5", "claude-opus-4-6": "Claude Opus 4.6", "claude-opus-4-8": "Claude Opus 4.8",
    "claude-opus-5": "Claude Opus 5", "claude-sonnet-5": "Claude Sonnet 5",
    "gemini-3.1-pro-preview": "Gemini 3.1 Pro", "gemini-3.6-flash": "Gemini 3.6 Flash",
    "gemini-3.7-flash": "Gemini 3.7 Flash", "gemini-3.8-flash": "Gemini 3.8 Flash",
    "glm-5.3": "GLM-5.3", "glm-5.3-flash": "GLM-5.3 Flash",
    "gpt-5.5": "GPT-5.5", "gpt-5.6-luna": "GPT-5.6 Luna", "gpt-5.6-sol": "GPT-5.6 Sol",
    "gpt-5.6-terra": "GPT-5.6 Terra", "gpt-6-astra": "GPT-6 Astra",
    "qwen3.8-max": "Qwen3.8 Max", "kimi-k3": "Kimi K3",
}
ALL_CLASSES = tuple(PRETTY)                                             # 18 択(既定)
THREE_CLASSES = ("gemini-3.1-pro-preview", "claude-opus-5", "gpt-5.6-sol")  # 会社の違う 3 択(第 1 回の版)


def pretty(c):
    return PRETTY.get(c, c)
