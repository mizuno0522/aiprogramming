"""学習していない LLM に、同じ作者当てを「回答者」として解かせる(第 3 回 ⑩)。

TF-IDF の分類器はこのデータで学習している。LLM はこのデータを一度も学習しておらず、
選択肢だけを見せて「この 18 モデルのどれが書いた?」と聞く(ゼロショット)。同じ文章で正解率を比べ、
「パラメータが多くても、そのタスクを学習していないと外す」ことを確かめる。

答え方のくせは、2 つの数字で見る:
  - 答えの偏り:どのモデル名を何割答えたか(偏りが無ければ、どれも約 1/選択肢の数。18 択なら約 6%)
  - 書いたモデルごとの正解率:どの書き手の文章が当てにくいか

使う LLM の選び方(configure() か環境変数):
  - Claude:CLAUDE_KEY(または ANTHROPIC_API_KEY)があるとき。Anthropic の Python SDK(anthropic)で呼ぶ
  - Gemini:GEMINI_API_KEY があるとき。Gemini API の OpenAI 互換エンドポイントを requests で呼ぶ
  - 両方あれば Claude。LLM_PROVIDER=gemini で Gemini にできる。モデルは LLM_MODEL で変えられる
  - ローカル LLM:API のキーが無いとき、または API が全部だめだったとき。Colab の中で小さな公開モデル
    (Qwen2.5-Instruct。GPU があれば 3B、無ければ 1.5B)を transformers で動かす。パラメータ数が
    公開されているので、大きさの比較に使える
時間切れ・混雑のときは待ってやり直し、それでもだめなら代わりのモデル(LLM_FALLBACKS)、
次の API、最後にローカル LLM の順に切り替える。
"""
from __future__ import annotations

import itertools
import json
import os
import re
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from evaluate import PRETTY, TEMPLATE, family_of, pretty

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
DEFAULTS = {  # 既定のモデルと、混雑したときの代わり(軽いモデルほど混みにくい)
    "claude": ("claude-opus-5-5", ["claude-sonnet-5-5", "claude-haiku-5-5"]),
    "gemini": ("gemini-flash-latest", ["gemini-flash-lite-latest", "gemini-2.5-flash", "gemini-2.5-flash-lite"]),
}

PROVIDER = None     # 最初に使う LLM
ORDER = []          # 試す順(例 ["claude", "gemini", "local"])
MODEL = None
FALLBACKS = []
_KEYS = {}
LOCAL_MODELS = {"gpu": "Qwen/Qwen2.5-3B-Instruct", "cpu": "Qwen/Qwen2.5-1.5B-Instruct"}
NAMES = {"claude": "Claude", "gemini": "Gemini", "local": "ローカル LLM"}


def _env_keys():
    return {"claude": os.environ.get("CLAUDE_KEY") or os.environ.get("ANTHROPIC_API_KEY"),
            "gemini": os.environ.get("GEMINI_API_KEY")}


def configure(provider=None, model=None, fallbacks=None, keys=None, local=True):
    """答えさせる LLM を決める。provider は "claude" / "gemini" / "local" / None(キーがある方。両方あれば Claude)。

    local=True なら、API が全部だめなとき(キーが無いときも)ローカル LLM に切り替える。
    戻り値: 最初に使う provider(何も使えなければ None)。
    """
    global PROVIDER, ORDER, MODEL, FALLBACKS, _KEYS, _client
    _KEYS = {k: v for k, v in (keys or _env_keys()).items() if v}
    want = (provider or os.environ.get("LLM_PROVIDER") or "").strip().lower() or None
    apis = [p for p in ("claude", "gemini") if p in _KEYS]
    if want in apis:
        apis = [want] + [p for p in apis if p != want]
    ORDER = apis + (["local"] if local else [])
    if want == "local" and local:
        ORDER = ["local"]
    PROVIDER = ORDER[0] if ORDER else None
    MODEL, FALLBACKS = None, []
    if PROVIDER in DEFAULTS:
        d_model, d_fb = DEFAULTS[PROVIDER]
        MODEL = model or os.environ.get("LLM_MODEL") or d_model
        fb = fallbacks if fallbacks is not None else [m.strip() for m in os.environ.get("LLM_FALLBACKS", "").split(",") if m.strip()]
        FALLBACKS = [m for m in (fb or d_fb) if m != MODEL]
    _client = None
    reset_failures()
    return PROVIDER


def chain_for(provider):
    """その LLM で試すモデルの順。"""
    if provider == PROVIDER and MODEL:
        return [MODEL] + FALLBACKS
    if provider in DEFAULTS:
        m, fb = DEFAULTS[provider]
        return [m] + fb
    return [os.environ.get("LLM_LOCAL_MODEL") or LOCAL_MODELS["gpu" if _has_gpu() else "cpu"]]


def describe():
    """「どの LLM を、どの順で試すか」を 1 行で。"""
    return " → ".join(f"{NAMES[p]}({chain_for(p)[0]})" for p in ORDER) or "なし"


def available():
    return bool(_env_keys()["claude"] or _env_keys()["gemini"])


_CACHE = {}          # 同じ問い合わせの答え。セルをやり直すと、終わった分は API を呼ばずに使う
_NO_REASONING = set()  # reasoning_effort を受け付けなかった Gemini のモデル
_BUSY = set()        # 混雑で答えなかったモデル。次からは代わりのモデルを先に使う
LAST = None         # 最後に答えたモデル("prov:model")
USED = {}            # 実際に答えたモデルと回数(途中で替わったかを記録する)
_fails = 0           # 続けて失敗した回数
MAX_FAILS = 3        # これだけ続けて失敗したら、残りは呼ばずに飛ばす(途中までの結果で集計する)
_client = None


class Skip(Exception):
    """この 1 件は答えが取れなかった(飛ばして先へ進む)。"""


def _try_gemini(prompt, model, retries, timeout):
    """Gemini で試す。戻り値: (答え, None) か (None, 失敗の理由)。"""
    import requests
    key = _KEYS["gemini"]
    last = ""
    for i in range(retries):
        body = dict(model=model, temperature=0.0, max_tokens=2048, messages=[{"role": "user", "content": prompt}])
        if model not in _NO_REASONING:
            body["reasoning_effort"] = "low"   # 考える時間を短くして、待ち時間と時間切れを減らす
        try:
            r = requests.post(GEMINI_URL, headers={"Authorization": f"Bearer {key}"}, timeout=timeout, json=body)
        except (requests.Timeout, requests.ConnectionError) as e:
            last = type(e).__name__
            time.sleep(min(30, 5 * 2 ** i))
            continue
        if r.status_code == 400 and "reasoning" in r.text.lower() and model not in _NO_REASONING:
            _NO_REASONING.add(model)
            continue
        if r.status_code == 404:
            return None, "HTTP 404(このモデル名は使えない)"
        if r.status_code in (429, 500, 502, 503, 504):
            last = f"HTTP {r.status_code}"
            time.sleep(min(30, 5 * 2 ** i))
            continue
        if r.status_code != 200:
            return None, f"HTTP {r.status_code}: {r.text[:120]}"
        try:
            return r.json()["choices"][0]["message"]["content"] or "", None
        except (KeyError, IndexError, ValueError):
            last = "答えの形が想定外"
    return None, last


def _try_claude(prompt, model, retries, timeout):
    """Claude で試す。SDK が 429・5xx・529(混雑)・通信エラーを待ってやり直す(max_retries)。"""
    import anthropic
    global _client
    if _client is None:
        _client = anthropic.Anthropic(api_key=_KEYS["claude"], max_retries=retries + 1, timeout=timeout)
    kwargs = dict(model=model, max_tokens=4000, messages=[{"role": "user", "content": prompt}],
                  output_config={"effort": "low"})   # 短い判定なので、考える量は少なめでよい
    try:
        if model.startswith(("claude-opus-5", "claude-sonnet-5-5")):
            # 安全のための自動判定で断られたら、別のモデルで自動でやり直す(サーバー側の fallbacks)
            r = _client.beta.messages.create(betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs)
        else:
            r = _client.messages.create(**kwargs)
    except anthropic.AuthenticationError:
        return None, "キーが正しくない(CLAUDE_KEY を確かめてください)"
    except anthropic.PermissionDeniedError:
        return None, "このキーでは使えない(権限・残高を確かめてください)"
    except anthropic.NotFoundError:
        return None, "このモデル名は使えない"
    except anthropic.BadRequestError as e:
        return None, f"リクエストの形が違う: {e.message[:120]}"
    except anthropic.RateLimitError:
        return None, "回数制限(429)"
    except anthropic.APIStatusError as e:
        return None, f"HTTP {e.status_code}"
    except anthropic.APIConnectionError as e:
        return None, type(e).__name__
    if r.stop_reason == "refusal":
        return None, "答えるのを断られた(refusal)"
    text = "".join(b.text for b in r.content if b.type == "text")
    return (text, None) if text else (None, "答えが空")


def _has_gpu():
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


_local = {}


def _try_local(prompt, model, retries, timeout):
    """Colab の中で小さな公開モデルを動かす(初回だけダウンロードと読み込みに 1〜3 分)。"""
    if _local.get(model, 0) is None:
        return None, "前に読み込みに失敗した"
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if model not in _local:
            gpu = _has_gpu()
            print(f"  ローカル LLM {model} を読み込みます({'GPU' if gpu else 'CPU。1 回 10〜30 秒かかります'})")
            tok = AutoTokenizer.from_pretrained(model)
            opts = dict(device_map="auto") if gpu else {}
            dt = torch.float16 if gpu else torch.float32
            try:
                lm = AutoModelForCausalLM.from_pretrained(model, dtype=dt, **opts)        # transformers の新しい版
            except TypeError:
                lm = AutoModelForCausalLM.from_pretrained(model, torch_dtype=dt, **opts)  # 古い版
            lm.eval()
            _local[model] = (tok, lm)
        tok, lm = _local[model]
        enc = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                      return_tensors="pt", return_dict=True).to(lm.device)
        n_in = enc["input_ids"].shape[1]
        with torch.no_grad():
            out = lm.generate(**enc, max_new_tokens=80, do_sample=False, pad_token_id=tok.eos_token_id)
        return tok.decode(out[0, n_in:], skip_special_tokens=True), None
    except Exception as e:   # メモリ不足・ダウンロード失敗など
        if model not in _local:
            _local[model] = None   # 読み込めないモデルは、この後は試さない
        return None, f"{type(e).__name__}: {str(e)[:120]}"


def call(prompt, model=None, retries=2, timeout=60):
    """LLM を 1 回呼ぶ。だめなら代わりのモデル(FALLBACKS)に切り替える。

    全部だめなら Skip を投げる(呼び出し側で 1 件飛ばす)。答えはキャッシュするので、
    セルをもう一度実行すると、終わった分はすぐ返り、残りだけ API を呼ぶ。
    """
    global _fails
    if not ORDER:
        configure()
    if not ORDER:
        raise RuntimeError("使える LLM がありません(キーも無く、ローカル LLM も使わない設定)")
    ck = (model or "", prompt)
    global LAST
    if ck in _CACHE:
        text, LAST = _CACHE[ck]
        return text
    if _fails >= MAX_FAILS:
        raise Skip(f"続けて {MAX_FAILS} 回失敗したので、残りは呼ばずに飛ばします")
    runners = {"claude": _try_claude, "gemini": _try_gemini, "local": _try_local}
    reasons = []
    for prov in ORDER:   # Claude → Gemini → ローカル LLM の順(キーがあるものだけ)
        chain = [model] if (model and prov == PROVIDER) else chain_for(prov)
        chain = [m for m in chain if m not in _BUSY] + [m for m in chain if m in _BUSY]  # 混んでいたモデルは後回し
        for m in chain:
            text, why = runners[prov](prompt, m, retries, timeout)
            if text is not None:
                _BUSY.discard(m)
                _fails = 0
                USED[f"{prov}:{m}"] = USED.get(f"{prov}:{m}", 0) + 1
                LAST = f"{prov}:{m}"
                _CACHE[ck] = (text, LAST)
                return text
            _BUSY.add(m)
            reasons.append(f"{m}: {why}")
            if "キー" in why:   # キーの問題は、同じ会社のモデルを替えても直らない
                break
    _fails += 1
    raise Skip("どの LLM も答えませんでした(" + " / ".join(reasons) + ")")


def reset_failures():
    global _fails
    _fails = 0
    _BUSY.clear()


def _json(text):
    """答えから JSON を取り出す。小さなローカル LLM は形が崩れやすいので、崩れていたら中身を拾う。"""
    m = re.search(r"\{.*?\}", text, re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass
    w = re.search(r'winner"?\s*[:=]\s*"?(A|B|tie)\b', text, re.I)
    if w:
        return {"winner": w.group(1)}
    md = re.search(r'model"?\s*[:=]\s*"([^"]+)"', text)
    if md:
        return {"model": md.group(1)}
    return {"raw": text}


# ---------------------------------------------------------------- A. 作者当て
AUTHOR_PROMPT = """You are an expert in the writing styles of large language models.
The following paragraph was written by exactly one of these models: {options}.
Guess which one wrote it, judging only from writing style.

Paragraph:
\"\"\"{text}\"\"\"

Answer only with JSON: {{"model": "<one of the options exactly>", "reason": "<one short sentence>"}}"""


def guess_authors(items: pd.DataFrame, classes, model=None, log=print):
    """items: text・model 列。LLM の答え(pred_llm)を付けて返す。選択肢の並び順は毎回入れ替える(位置の偏り対策)。"""
    rng = np.random.default_rng(0)
    names = [pretty(c) for c in classes]
    back = {pretty(c).lower(): c for c in classes}
    out, who = [], []
    for i, row in enumerate(items.itertuples()):
        opts = list(rng.permutation(names))
        try:
            ans = _json(call(AUTHOR_PROMPT.format(options=", ".join(opts), text=row.text), model))
            got = back.get(str(ans.get("model", "")).strip().lower())
            if got is None:   # JSON が崩れていたら、選択肢の名前が 1 つだけ出ているかを見る
                hit = [c for n, c in back.items() if n in str(ans.get("raw", ans.get("model", ""))).lower()]
                got = hit[0] if len(hit) == 1 else "(答えなし)"
            out.append(got)
            who.append(LAST)
        except Skip as e:
            out.append(None)
            who.append(None)
            log(f"  {i + 1} 件目を飛ばしました: {e}")
        log(f"  {i + 1}/{len(items)}", end="\r")
    log("")
    res = items.copy()
    res["pred_llm"] = out
    res["answered_by"] = who
    n_skip = res["pred_llm"].isna().sum()
    if n_skip:
        log(f"  答えが取れなかった {n_skip} 件は除いて集計します(セルをもう一度実行すると、その分だけやり直します)")
    return res[res["pred_llm"].notna()]


# ---------------------------------------------------------------- 集計
def author_report(a: pd.DataFrame):
    """作者当ての結果(model・pred_llm・pred 列)から、正解率・書いたモデルごとの正解率・答えの偏りを出す。"""
    acc = {"LLM(学習なし)": float((a["pred_llm"] == a["model"]).mean())}
    if "pred" in a:
        acc["TF-IDF 分類器(このデータで学習)"] = float((a["pred"] == a["model"]).mean())
    by_model = (a.assign(当たり=a["pred_llm"] == a["model"]).groupby(a["model"].map(pretty))["当たり"]
                .mean().round(3).rename("LLM の正解率").to_frame())
    share = (a["pred_llm"].map(lambda c: pretty(c) if c in PRETTY else c).value_counts(normalize=True)
             .round(3).rename("答えた割合").to_frame())
    return acc, by_model, share


# ---------------------------------------------------------------- パラメータの大きさ
# 公開されている数だけ書く。Claude・Gemini は会社が公表していないので「非公開」とする(推測の数字は書かない)。
KNOWN_PARAMS = {
    "Qwen/Qwen2.5-1.5B-Instruct": "約 15 億(1.5B)",
    "Qwen/Qwen2.5-3B-Instruct": "約 31 億(3B)",
}


def label(key):
    """"claude:claude-opus-5-5" → "Claude claude-opus-5-5"。"""
    prov, m = key.split(":", 1)
    return f"{NAMES.get(prov, prov)} {m}"


def params_of(key):
    prov, m = key.split(":", 1)
    if m in KNOWN_PARAMS:
        return KNOWN_PARAMS[m]
    if prov in ("claude", "gemini"):
        return "非公開(大規模)" if "lite" not in m and "haiku" not in m else "非公開(軽量版)"
    return "不明"


def params_table(a: pd.DataFrame, clf_params: int):
    """学習した小さな分類器と、学習していない LLM を、パラメータの大きさ・学習の有無・正解率で並べる。"""
    def fam_acc(pred, true):
        return round(float(np.mean([family_of(str(p)) == family_of(t) for p, t in zip(pred, true)])), 3)

    rows = [{"答えた人": "TF-IDF + LinearSVC", "パラメータ数": f"{clf_params:,}(約 {clf_params / 1e4:,.0f} 万)",
             "このデータで学習": "した", "正解率": round(float((a["pred"] == a["model"]).mean()), 3),
             "会社まで正解": fam_acc(a["pred"], a["model"]), "件数": len(a)}]
    for key, g in a.groupby("answered_by", sort=False):
        rows.append({"答えた人": label(key), "パラメータ数": params_of(key), "このデータで学習": "していない(ゼロショット)",
                     "正解率": round(float((g["pred_llm"] == g["model"]).mean()), 3),
                     "会社まで正解": fam_acc(g["pred_llm"], g["model"]), "件数": len(g)})
    n_cls = a["model"].nunique()
    rows.append({"答えた人": "当てずっぽう", "パラメータ数": "0", "このデータで学習": "—",
                 "正解率": round(1 / n_cls, 3), "会社まで正解": None, "件数": len(a)})
    return pd.DataFrame(rows)


__all__ = ["configure", "available", "guess_authors", "author_report", "params_table", "PRETTY"]
