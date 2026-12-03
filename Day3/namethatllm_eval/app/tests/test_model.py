"""評価をテストにする(スライド 8 の DeepEval と同じ考え方を、pytest だけで)。

モデルを作り直したり特徴を変えたりしたときに、前にできていたことが壊れていないかを、
「指標 ≥ しきい値」の合否で自動で確かめる。DeepEval の assert_test(test_case, [metric]) が、
ここでは assert 指標 >= しきい値 にあたる。

    NTL_HELDOUT=heldout.csv pytest -q tests/     # 学習に使っていない文章(text, model 列)
"""
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import balanced_accuracy_score, recall_score

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
from features import ALL_CLASSES, softmax  # noqa: E402

# しきい値(合格ライン)。「何をできるようにしたいか」を数字で書いたもの
# 18 択なら当てずっぽうは 1/18 ≈ 0.056。3 択(--classes 3)で学習したときは、当てずっぽう 1/3 に合わせて上げる
N_CLASSES = len(joblib.load(APP / "model.joblib")["classes"]) if (APP / "model.joblib").exists() else 18
MIN_BALANCED_ACC = 0.25 if N_CLASSES > 6 else 0.60   # 当てずっぽうの 4 倍以上 / 3 択なら 0.33 を大きく超える
MIN_RECALL_EACH = 0.10 if N_CLASSES > 6 else 0.40    # どのモデルも見捨てない(Accuracy の平均に隠れさせない)
MIN_STABLE = 0.80         # 意味の変わらない書き換えで、予測が変わらない割合


@pytest.fixture(scope="session")
def bundle():
    return joblib.load(APP / "model.joblib")


@pytest.fixture(scope="session")
def heldout(bundle):
    path = os.environ.get("NTL_HELDOUT")
    if not path or not Path(path).exists():
        pytest.skip("NTL_HELDOUT(学習に使っていない文章の CSV)が無い")
    df = pd.read_csv(path)
    return df[df["model"].isin(bundle["classes"])].reset_index(drop=True)


def predict(bundle, texts):
    s = bundle["clf"].decision_function(bundle["vec"].transform(list(texts)))
    return np.asarray(bundle["classes"])[s.argmax(1)], softmax(s, bundle["temperature"])


def test_better_than_chance(bundle, heldout):
    pred, _ = predict(bundle, heldout["text"])
    score = balanced_accuracy_score(heldout["model"], pred)
    assert score >= MIN_BALANCED_ACC, f"balanced accuracy {score:.3f} < {MIN_BALANCED_ACC}"


@pytest.mark.parametrize("target", ALL_CLASSES)
def test_no_model_left_behind(bundle, heldout, target):
    if target not in bundle["classes"]:
        pytest.skip(f"{target} は学習していない")
    pred, _ = predict(bundle, heldout["text"])
    r = recall_score(heldout["model"] == target, pred == target)
    assert r >= MIN_RECALL_EACH, f"{target} の Recall {r:.3f} < {MIN_RECALL_EACH}"


def test_probabilities_are_valid(bundle, heldout):
    _, prob = predict(bundle, heldout["text"].head(50))
    assert np.allclose(prob.sum(1), 1) and (prob >= 0).all()


def _rewrite(t):
    """意味は変えずに、記号の書き方だけ変える(— → -、“” → "")。"""
    return t.replace("—", " - ").replace("“", '"').replace("”", '"').replace("’", "'")


def test_stable_under_punctuation_rewrite(bundle, heldout):
    """記号を書き換えただけで答えが変わるなら、モデルは「記号の種類」に頼っている。落ちたら README の 5. に書く。"""
    sub = heldout[heldout["text"].map(lambda t: _rewrite(t) != t)].head(200)
    if len(sub) < 10:
        pytest.skip("書き換えの対象になる文章が少ない")
    a, _ = predict(bundle, sub["text"])
    b, _ = predict(bundle, sub["text"].map(_rewrite))
    stable = (a == b).mean()
    assert stable >= MIN_STABLE, f"記号を書き換えると {1 - stable:.0%} の予測が変わった({len(sub)} 件中)"


def test_app_warns_on_markdown_and_short_text():
    import app
    *_, note = app.predict("**Sure!**\n\n# Heading\nThis is a short answer with markdown in it.")
    assert "Markdown" in note and "語" in note
