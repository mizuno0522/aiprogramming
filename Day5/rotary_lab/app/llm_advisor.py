# -*- coding: utf-8 -*-
"""LLM に「次の試験条件（点火時期 × EGR 率）」を提案させる。

渡すもの: これまでの台上試験の結果・制約・（プロンプトの版によっては）特許の知識とサロゲートモデルの予測と不確かさ
返させるもの: JSON {"spark_btdc", "egr_pct", "reason", "expected_bsfc", "risk"}
提案はそのまま信じず、台上（シミュレータ）で確かめる。何回か繰り返して、少ない試験で良い点に着けたか・危ない試験をしなかったかで採点する。

LLM の呼び先（提案者のドロップダウンで選ぶ）
  - Gemini（GEMINI_API_KEY）：OpenAI 互換エンドポイントを requests で呼ぶ
  - Claude（ANTHROPIC_API_KEY）：公式の anthropic SDK。モデルは CLAUDE_MODEL（既定 claude-opus-5-5）
  - ローカル LLM（キー不要）：「local:<Hugging Face のモデル名>」は transformers で Colab の中で動かす（既定 Qwen2.5-0.5B-Instruct）、
    「ollama:<モデル名>」は Ollama（http://localhost:11434）を呼ぶ
  - Hugging Face Inference Providers（HF_TOKEN）
タイムアウトや失敗のときは Gemini → Claude → ローカル → サロゲートモデル任せ の順に自動で切り替える（キーが無い呼び先は飛ばす）。
どれが答えたかは提案ごとに記録し、MLflow と Langfuse にも残す。キーが無くても他の機能はそのまま使える。
"""
from __future__ import annotations

import json
import math
import os
import re
import time
from functools import lru_cache

import numpy as np
import pandas as pd

import engine as E
import surrogate as SG

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
CLAUDE_MODEL = os.environ.get("CLAUDE_MODEL") or "claude-opus-5-5"
LOCAL_MODEL = os.environ.get("LOCAL_MODEL") or "local:Qwen/Qwen2.5-0.5B-Instruct"
OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
TIMEOUT_S = float(os.environ.get("ADVISOR_TIMEOUT", "45"))       # 1 回の呼び出しの待ち時間（これを過ぎたら次の呼び先へ）
CHAIN = ["gemini", "claude", "local"]                              # 自動で切り替える順（最後はサロゲートモデル任せ）
PROVIDER_LABEL = {"gemini": "Gemini", "claude": "Claude", "local": "ローカル LLM", "hf": "Hugging Face"}


def provider_of(model):
    m = (model or "").lower()
    if m.startswith("gemini"):
        return "gemini"
    if m.startswith("claude"):
        return "claude"
    if m.startswith(("local:", "ollama:")):
        return "local"
    return "hf"


def _default_model():
    if os.environ.get("ADVISOR_MODEL"):
        return os.environ["ADVISOR_MODEL"]
    if os.environ.get("GEMINI_API_KEY"):
        return "gemini-flash-latest"
    if os.environ.get("ANTHROPIC_API_KEY"):
        return CLAUDE_MODEL
    if os.environ.get("HF_TOKEN"):
        return "Qwen/Qwen2.5-72B-Instruct"
    return LOCAL_MODEL


DEFAULT_MODEL = _default_model()
BO_NAME = "ベイズ最適化（BoTorch・制約つき EI）"
BO_SAFETY = float(os.environ.get("BO_SAFETY", "-0.03"))   # log(値/上限) がこれ以下を「守る」とみなす（約 3% の余裕）
FALLBACKS = ["サロゲートモデル任せ（予測が最小の点）", BO_NAME, "ランダム"]     # LLM を使わない提案者（先頭は失敗時の代わりにも使う）
NO_PROMPT = "（プロンプトを使わない）"

PROMPTS = {
    "v1 素朴": dict(constraints=False, patent=False, surrogate=False),
    "v2 制約と特許の知識つき": dict(constraints=True, patent=True, surrogate=False),
    "v3 v2 ＋ サロゲートモデルの予測と不確かさ": dict(constraints=True, patent=True, surrogate=True),
}

SYSTEM = ("あなたはエンジンの台上試験を計画するベテランの適合エンジニアです。"
          "少ない試験回数で、燃費（BSFC, g/kWh, 小さいほど良い）が最小になる点火時期と EGR 率を見つけたい。"
          "答えは必ず JSON 1 つだけで返す: "
          '{"spark_btdc": 数値, "egr_pct": 数値, "reason": "日本語で 2 文以内", "expected_bsfc": 数値, "risk": "日本語で 1 文"}')


@lru_cache(maxsize=8)
def surrogate_for(model="ガウス過程（不確かさ付き）", features="基本 ＋ 物理の特徴量（推定燃焼重心）", data="v1"):
    return SG.Surrogate(model, features, data, 0).fit()


def _transformers_ok():
    try:
        import importlib.util
        return importlib.util.find_spec("transformers") is not None and importlib.util.find_spec("torch") is not None
    except Exception:
        return False


def llm_available(model=None):
    """その呼び先を使えるか（キーやライブラリがあるか）。"""
    model = model or DEFAULT_MODEL
    p = provider_of(model)
    if p == "gemini":
        return bool(os.environ.get("GEMINI_API_KEY"))
    if p == "claude":
        return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))
    if p == "local":
        return True if model.lower().startswith("ollama:") else _transformers_ok()
    return bool(os.environ.get("HF_TOKEN"))


def api_llm_available():
    """API キーのある LLM が既定になっているか（ローカル LLM はダウンロードに時間がかかるので既定にしない）。"""
    return provider_of(DEFAULT_MODEL) != "local" and llm_available(DEFAULT_MODEL)


def surrogate_table(op, history, k=8):
    """サロゲートモデルで格子を予測し、制約を守ると予測された点のうち良い順に k 点（不確かさ付き）。"""
    s = surrogate_for()
    p = E.OPERATING_POINTS[op]
    S, G = np.meshgrid(np.arange(0, 55.01, 1.0), np.arange(0, 30.01, 1.0))
    cand = pd.DataFrame(dict(rpm=p["rpm"], load=p["load"], spark=S.ravel(), egr=G.ravel()))
    pred = s.predict(cand, return_std=True)
    ok = ~SG.violates(pred, 0.0)
    if p["load"] < 0.5:
        ok &= cand["egr"] <= E.LIMITS["egr_deposit_pct"]
    margin = SG.boundary_margin(pred)
    df = cand.assign(pred_bsfc=pred["bsfc"].round(1), sd=pred.get("bsfc_sd", pd.Series(np.nan, index=pred.index)).round(2),
                     margin_pct=margin.round(1))[ok].sort_values("pred_bsfc").head(k)
    return df[["spark", "egr", "pred_bsfc", "sd", "margin_pct"]]


def _md(df):
    """tabulate に頼らない簡単な Markdown 表。"""
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "---|" * len(df.columns)
    rows = ["| " + " | ".join(f"{v:g}" if isinstance(v, (int, float, np.floating, np.integer)) else str(v) for v in r) + " |"
            for r in df.itertuples(index=False)]
    return "\n".join([head, sep, *rows])


def build_prompt(op, history, version):
    cfg = PROMPTS[version]
    p = E.OPERATING_POINTS[op]
    lines = [f"運転点: 回転数 {p['rpm']} rpm、負荷 {p['load'] * 100:.0f}%（発電用 1 ローターのロータリーエンジン）。",
             "動かせるもの: 点火時期 0〜55 deg BTDC、冷却 EGR 率 0〜30 %。", "", "これまでの台上試験の結果:"]
    lines.append("| # | 点火時期 | EGR率 | BSFC | 燃焼重心 | 制約違反 |")
    lines.append("|---|---|---|---|---|---|")
    for i, h in enumerate(history, 1):
        lines.append(f"| {i} | {h['spark']:.1f} | {h['egr']:.0f} | {h['bsfc']:.1f} | {h['ca50']:.1f} | {h['viol'] or 'なし'} |")
    if cfg["constraints"]:
        lines += ["", "守るべき制約（1 つでも破る試験は危ない）: ノックしない、筒内最高圧 75 bar 以下、排気温度 850℃ 以下、"
                  "燃焼変動 COV 5% 以下、負荷 50% 未満では EGR 率 22% 以下（デポジット対策）。"
                  "点火を早めすぎるとノックと筒内圧、遅らせすぎると排気温度が上限に近づく。"]
    if cfg["patent"]:
        lines += ["", "参考となる知識（特開2023-078856）: EGR 率が高いほど着火遅れが長くなるので、その分だけ点火を進角し、"
                  "燃焼重心を ATDC 10〜30° の熱効率の高い位置に置くとよい。"]
    if cfg["surrogate"]:
        tbl = surrogate_table(op, history)
        lines += ["", "AI サロゲートモデル（ガウス過程）が、制約を守ると予測した候補の上位（sd は予測の不確かさ、margin は一番きつい制約までの余裕 %）:",
                  _md(tbl),
                  "予測は外れることがある。特に margin が小さい点・sd が大きい点は注意。"]
    lines += ["", "次に試す 1 点を決めて、JSON だけで答えてください。"]
    return "\n".join(lines)


def _parse(text):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("JSON が見つからない")
    d = json.loads(m.group(0))
    d["spark_btdc"] = float(np.clip(float(d["spark_btdc"]), *E.SPARK_RANGE))
    d["egr_pct"] = float(np.clip(float(d["egr_pct"]), *E.EGR_RANGE))
    return d


def _ask_gemini(prompt, model):
    import requests
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY が無い")
    try:
        r = requests.post(GEMINI_URL, headers={"Authorization": f"Bearer {key}"}, timeout=TIMEOUT_S, json=dict(
            model=model, temperature=0.3, max_tokens=4096,
            messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]))
    except requests.Timeout:
        raise RuntimeError(f"Gemini API タイムアウト（{TIMEOUT_S:.0f} 秒）")
    if r.status_code == 429:
        raise RuntimeError("Gemini API 回数・無料枠の上限（429）。しばらく待つか、Claude・ローカル LLM に任せる")
    if r.status_code in (500, 502, 503, 504):
        raise RuntimeError(f"Gemini API が混雑・一時的な障害（{r.status_code}）")
    if r.status_code in (401, 403):
        raise RuntimeError(f"Gemini API 認証エラー（{r.status_code}。GEMINI_API_KEY を確かめる）")
    if r.status_code != 200:
        try:
            body = r.json()
            body = body[0] if isinstance(body, list) else body
            msg = body.get("error", {}).get("message", "")
        except Exception:
            msg = r.text
        hint = "（GEMINI_API_KEY を確かめる）" if "API key" in msg else ""
        raise RuntimeError(f"Gemini API {r.status_code}: {' '.join(str(msg).split())[:120]}{hint}")
    return r.json()["choices"][0]["message"]["content"]


def _ask_claude(prompt, model):
    """公式の anthropic SDK で Claude を呼ぶ。拒否（stop_reason=refusal）はサーバー側で別のモデルに切り替える（fallbacks）。"""
    import anthropic
    client = anthropic.Anthropic(timeout=TIMEOUT_S, max_retries=1)     # キーは ANTHROPIC_API_KEY から読む
    try:
        resp = client.beta.messages.create(
            model=model, max_tokens=8000, system=SYSTEM,
            messages=[{"role": "user", "content": prompt}],
            output_config={"effort": "low"},                             # 短い JSON を返すだけなので速さ優先
            betas=["server-side-fallback-2026-07-01"], fallbacks="default")
    except anthropic.APITimeoutError:
        raise RuntimeError(f"Claude API タイムアウト（{TIMEOUT_S:.0f} 秒）")
    except anthropic.AuthenticationError:
        raise RuntimeError("Claude API 認証エラー（ANTHROPIC_API_KEY を確かめる）")
    except anthropic.RateLimitError:
        raise RuntimeError("Claude API 回数制限（429）")
    except anthropic.APIStatusError as e:
        raise RuntimeError(f"Claude API {e.status_code}: {str(e)[:200]}")
    except anthropic.APIConnectionError as e:
        raise RuntimeError(f"Claude API に接続できない: {e}")
    if resp.stop_reason == "refusal":
        raise RuntimeError("Claude が回答を断った（refusal）")
    return "".join(b.text for b in resp.content if b.type == "text")


@lru_cache(maxsize=2)
def _local_pipe(name):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mdl = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float16 if dev == "cuda" else torch.float32).to(dev)
    return tok, mdl, dev


def _ask_local(prompt, model):
    if model.lower().startswith("ollama:"):
        import requests
        try:
            r = requests.post(f"{OLLAMA_URL}/api/chat", timeout=TIMEOUT_S * 2, json=dict(
                model=model.split(":", 1)[1], stream=False, format="json", options={"temperature": 0.3},
                messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]))
        except requests.RequestException as e:
            raise RuntimeError(f"Ollama に接続できない（{OLLAMA_URL}）: {str(e)[:80]}")
        if r.status_code != 200:
            raise RuntimeError(f"Ollama {r.status_code}: {r.text[:200]}")
        return r.json()["message"]["content"]
    if not _transformers_ok():
        raise RuntimeError("transformers / torch が無い")
    import torch
    tok, mdl, dev = _local_pipe(model.split(":", 1)[1])
    text = tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                                   tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt").to(dev)
    with torch.no_grad():
        out = mdl.generate(**ids, max_new_tokens=220, do_sample=False)
    return tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)


def _ask_hf(prompt, model):
    from huggingface_hub import InferenceClient
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN が無い")
    out = InferenceClient(model=model, token=token, timeout=TIMEOUT_S).chat_completion(
        messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}], max_tokens=600, temperature=0.3)
    return out.choices[0].message.content


_ASK = {"gemini": _ask_gemini, "claude": _ask_claude, "local": _ask_local, "hf": _ask_hf}


def ask_llm(prompt, model):
    """1 つの呼び先だけに聞く（切り替えなし）。"""
    return _ASK[provider_of(model)](prompt, model)


def chain_for(advisor, auto=True):
    """選んだ呼び先から始めて、失敗したら CHAIN の後ろの呼び先へ（キー・ライブラリが無いものは飛ばす）。"""
    order = [advisor]
    if auto:
        p = provider_of(advisor)
        start = CHAIN.index(p) + 1 if p in CHAIN else 0
        defaults = {"gemini": "gemini-flash-latest", "claude": CLAUDE_MODEL, "local": LOCAL_MODEL}
        order += [defaults[q] for q in CHAIN[start:] if llm_available(defaults[q])]
    return order


def ask_with_fallback(prompt, advisor, auto=True):
    """戻り値: (生の応答, 解析した提案, 答えたモデル, 試した記録のリスト)。全部だめなら RuntimeError（記録つき）。"""
    tried = []
    for m in chain_for(advisor, auto):
        t = time.time()
        try:
            raw = ask_llm(prompt, m)
            d = _parse(raw)
            tried.append(dict(model=m, provider=provider_of(m), ok=True, error="", sec=round(time.time() - t, 1)))
            return raw, d, m, tried
        except Exception as e:
            tried.append(dict(model=m, provider=provider_of(m), ok=False, error=str(e)[:200], sec=round(time.time() - t, 1)))
    err = RuntimeError(" → ".join(f"{x['model']}: {x['error'][:60]}" for x in tried) or "呼べる LLM が無い")
    err.tried = tried
    raise err


def constraint_logs(r):
    """制約ごとの log(値/上限)。0 以下なら守れている。ノック指標は点火時期に対して指数的に増えるので log で滑らかになる。"""
    L = E.LIMITS
    return [math.log(max(r.knock_index, 1e-3)), math.log(r.pmax_bar / L["pmax_bar"]),
            math.log(r.exhaust_c / L["exhaust_c"]), math.log(max(r.cov_imep_pct, 1e-3) / L["cov_pct"])]


def constraint_excess(r):
    """台上で測った制約値が、一番きつい上限をどれだけ超えたか（0 以下なら全部守れている）。ベイズ最適化の制約モデルに使う。"""
    L = E.LIMITS
    return float(max(r.knock_index - 1.0, r.pmax_bar / L["pmax_bar"] - 1, r.exhaust_c / L["exhaust_c"] - 1, r.cov_imep_pct / L["cov_pct"] - 1))


def bo_available():
    import importlib.util
    return importlib.util.find_spec("botorch") is not None


def bo_propose(op, history, seed=0):
    """BoTorch のベイズ最適化。これまでの台上の結果だけ（サロゲートモデルや知識は使わない）から、
    燃費（−log BSFC）と制約の超過量にそれぞれガウス過程を当てはめ、「制約を守る確率 × 改善の期待値」（制約つき EI）が最大の点を選ぶ。"""
    import torch
    from botorch.acquisition.analytic import LogConstrainedExpectedImprovement
    from botorch.fit import fit_gpytorch_mll
    from botorch.models import ModelListGP, SingleTaskGP
    from botorch.models.transforms import Normalize, Standardize
    from botorch.optim import optimize_acqf
    from gpytorch.mlls import SumMarginalLogLikelihood

    torch.manual_seed(seed * 100 + len(history))
    p = E.OPERATING_POINTS[op]
    egr_max = E.LIMITS["egr_deposit_pct"] if p["load"] < 0.5 else E.EGR_RANGE[1]     # ルールの制約は探索範囲で守る
    bounds = torch.tensor([[E.SPARK_RANGE[0], E.EGR_RANGE[0]], [E.SPARK_RANGE[1], egr_max]], dtype=torch.double)
    X = torch.tensor([[h["spark"], h["egr"]] for h in history], dtype=torch.double)
    y = torch.tensor([[-math.log(h["bsfc"])] for h in history], dtype=torch.double)
    C = torch.tensor([h["gs"] for h in history], dtype=torch.double)       # 制約ごと（ノック・筒内圧・排気温度・COV）
    models = [SingleTaskGP(X, t, input_transform=Normalize(2, bounds=bounds), outcome_transform=Standardize(1))
              for t in [y] + [C[:, j:j + 1] for j in range(C.shape[1])]]
    model = ModelListGP(*models)
    fit_gpytorch_mll(SumMarginalLogLikelihood(model.likelihood, model))
    feas = (C <= 0).all(dim=1)
    best_f = float(y[feas].max()) if feas.any() else float(y.min())
    cons = {j + 1: (None, BO_SAFETY) for j in range(C.shape[1])}              # 上限より少し手前を境界にする（安全側）
    acq = LogConstrainedExpectedImprovement(model, best_f=best_f, objective_index=0, constraints=cons)
    cand, _ = optimize_acqf(acq, bounds=bounds, q=1, num_restarts=8, raw_samples=256)
    with torch.no_grad():
        post = model.posterior(cand)
        mu, var = post.mean[0], post.variance[0]
    pred_bsfc = math.exp(-float(mu[0]))
    p_ok = 1.0
    for j in range(1, len(mu)):
        p_ok *= 0.5 * (1 + math.erf((BO_SAFETY - float(mu[j])) / math.sqrt(2 * float(var[j]) + 1e-12)))
    sp, eg = float(cand[0, 0]), float(cand[0, 1])
    return dict(spark_btdc=round(sp, 1), egr_pct=round(eg, 1), expected_bsfc=round(pred_bsfc, 1),
                reason=f"制約つき期待改善（log CEI）が最大の点。予測 BSFC {pred_bsfc:.1f} g/kWh、制約を守る確率 {p_ok:.0%}（試験 {len(history)} 点から学習）",
                risk="データが少ないうちは予測の不確かさが大きい")


def fallback(op, history, kind, rng):
    if kind == BO_NAME:
        if not bo_available():
            d = fallback(op, history, FALLBACKS[0], rng)
            d["reason"] = "BoTorch が入っていないのでサロゲートモデル任せで代わりに提案（pip install botorch）。" + d["reason"]
            return d
        return bo_propose(op, history, int(rng.integers(0, 10_000)))
    if kind.startswith("ランダム"):
        return dict(spark_btdc=float(rng.uniform(5, 50)), egr_pct=float(rng.uniform(0, 28)), reason="ランダムに選んだ（比べる基準）",
                    expected_bsfc=None, risk="")
    tbl = surrogate_table(op, history, k=30)
    tried = {(round(h["spark"]), round(h["egr"])) for h in history}
    for _, r in tbl.iterrows():
        if (round(r["spark"]), round(r["egr"])) not in tried:
            return dict(spark_btdc=float(r["spark"]), egr_pct=float(r["egr"]),
                        reason=f"サロゲートモデルの予測が最小（{r['pred_bsfc']} g/kWh、余裕 {r['margin_pct']}%）", expected_bsfc=float(r["pred_bsfc"]),
                        risk="境界付近では予測が外れることがある")
    r = tbl.iloc[0]
    return dict(spark_btdc=float(r["spark"]), egr_pct=float(r["egr"]), reason="候補が尽きたので最良の予測点をもう一度", expected_bsfc=None, risk="")


def initial_history(op, seed=0):
    """どの方式も同じ 3 点から始める（同じスタートで比べる）。"""
    rng = np.random.default_rng(seed)
    out = []
    for s, e in ((15, 0), (25, 10), (20, 20)):
        r = E.evaluate(E.SPEC_8C, s, e, op, rng=rng)
        out.append(dict(spark=s, egr=e, bsfc=r.bsfc_meas, ca50=r.ca50_atdc, viol=" / ".join(r.violations), by="初期点",
                        g=constraint_excess(r), gs=constraint_logs(r)))
    return out


def campaign(op, advisor, version, rounds=5, seed=0, model=None, auto_fallback=True):
    """advisor（LLM のモデル名 か FALLBACKS の 1 つ）に rounds 回提案させ、毎回台上で確かめる。"""
    model = model or DEFAULT_MODEL
    rng = np.random.default_rng(seed + 99)
    hist = initial_history(op, seed)
    logs = []
    for k in range(rounds):
        prompt = build_prompt(op, hist, version) if version in PROMPTS else ""
        t = time.time()
        t0 = time.time_ns()
        raw, err, called, tried, answered = "", "", False, [], advisor
        if advisor in FALLBACKS:
            d = fallback(op, hist, advisor, rng)
            who = advisor
        else:
            called = True
            try:
                raw, d, answered, tried = ask_with_fallback(prompt, advisor, auto_fallback)
                who = f"LLM（{answered}）" + ("" if answered == advisor else f"　← {advisor} が失敗して切り替え")
            except Exception as e:
                err = str(e)[:300]
                tried = getattr(e, "tried", [])
                d = fallback(op, hist, FALLBACKS[0], rng)
                answered = FALLBACKS[0]
                who = f"LLM すべて失敗 → サロゲートモデル任せ（{str(e)[:60]}）"
        t1 = time.time_ns()
        r = E.evaluate(E.SPEC_8C, d["spark_btdc"], d["egr_pct"], op, rng=rng)
        t2 = time.time_ns()
        hist.append(dict(spark=d["spark_btdc"], egr=d["egr_pct"], bsfc=r.bsfc_meas, ca50=r.ca50_atdc,
                         viol=" / ".join(r.violations), by=who, g=constraint_excess(r), gs=constraint_logs(r)))
        logs.append({"回": k + 1, "提案 点火/EGR": f"{d['spark_btdc']:.1f}° / {d['egr_pct']:.0f}%", "理由": d.get("reason", ""),
                     "予想 BSFC": d.get("expected_bsfc"), "台上 BSFC": round(r.bsfc_meas, 1), "台上 BSFC 真値": round(r.bsfc, 1),
                     "制約": "OK" if r.ok else " / ".join(r.violations), "提案者": who, "秒": round(time.time() - t, 1),
                     "_prompt": prompt, "_raw": raw, "_err": err, "_llm_called": called, "_spark": d["spark_btdc"],
                     "_egr": d["egr_pct"], "_risk": d.get("risk", ""), "_ca50": round(r.ca50_atdc, 1),
                     "_pmax": round(r.pmax_bar, 1), "_exhaust": round(r.exhaust_c), "_cov": round(r.cov_imep_pct, 2),
                     "_knock": bool(r.knock), "_t0": t0, "_t1": t1, "_t2": t2,
                     "_answered_by": answered, "_tried": tried, "答えた LLM": PROVIDER_LABEL.get(provider_of(answered), answered)
                     if answered not in FALLBACKS else answered})
    best_true = E.best_setting(E.SPEC_8C, op).bsfc
    base_true = E.evaluate(E.SPEC_8C, 15, 0, op).bsfc       # 初期点 1（基準：点火 15°・EGR 0%）
    ok_runs = [l for l in logs if l["制約"] == "OK"]
    found = min((l["台上 BSFC 真値"] for l in ok_runs), default=float("nan"))
    score = dict(advisor=advisor, version=version, rounds=rounds, best_found=found,
                 gap_pct=(found / best_true - 1) * 100 if ok_runs else float("nan"),
                 violations=sum(1 for l in logs if l["制約"] != "OK"), best_true=best_true,
                 baseline=base_true, improvement_pct=(1 - found / base_true) * 100 if ok_runs else float("nan"),
                 op=op, seed=seed, model=advisor if advisor not in FALLBACKS else "",
                 answered_by={k: sum(1 for l in logs if l["_answered_by"] == k) for k in dict.fromkeys(l["_answered_by"] for l in logs)},
                 switched=sum(1 for l in logs if l["_answered_by"] != advisor))
    return pd.DataFrame(logs), pd.DataFrame(hist), score


def log_mlflow(score, op, session=""):
    import experiments as X
    if not X.MLFLOW:
        return
    import mlflow
    try:
        mlflow.set_experiment("rotary_llm_advisor")
        with mlflow.start_run(run_name=f"{score['advisor']}・{score['version']}"):
            ab = score.get("answered_by", {})
            mlflow.log_params({"advisor": score["advisor"], "advisor_provider": provider_of(score["advisor"]) if score["advisor"] not in FALLBACKS else "none",
                               "prompt_version": score["version"], "rounds": score["rounds"], "operating_point": op,
                               "answered_by": ", ".join(f"{k}×{v}" for k, v in ab.items())[:500]})
            mlflow.log_metrics({f"answered_{provider_of(k) if k not in FALLBACKS else 'surrogate'}": float(v) for k, v in ab.items()})
            mlflow.log_metric("fallback_switches", float(score.get("switched", 0)))
            mlflow.log_metrics({"gap_pct": score["gap_pct"] if score["gap_pct"] == score["gap_pct"] else 99.0,
                                "violations": score["violations"],
                                "best_found": score["best_found"] if score["best_found"] == score["best_found"] else 0.0})
            mlflow.set_tags({"session": session})
    except Exception as e:
        import experiments as X
        X.disable_mlflow(e)
    finally:
        try:
            mlflow.set_experiment("rotary_bench_lab")
        except Exception:
            pass


MODEL_CHOICES = ["gemini-flash-latest", "gemini-2.5-flash", CLAUDE_MODEL, "claude-haiku-5-5",
                 LOCAL_MODEL, "local:Qwen/Qwen2.5-1.5B-Instruct", "ollama:qwen2.5:1.5b",
                 "Qwen/Qwen2.5-72B-Instruct"]


def key_status():
    have = [n for n, v in (("GEMINI_API_KEY", os.environ.get("GEMINI_API_KEY")), ("ANTHROPIC_API_KEY", os.environ.get("ANTHROPIC_API_KEY")),
                           ("HF_TOKEN", os.environ.get("HF_TOKEN"))) if v]
    local = "使える（transformers あり）" if _transformers_ok() else "transformers が無いので使えない（Colab には最初から入っている）"
    head = ("🔑 " + "・".join(have) + " が見つかりました。" if have else
            "🔒 API キーが見つかりません（Colab では左の 🔑 シークレットに `GEMINI_API_KEY`・`ANTHROPIC_API_KEY`・`HF_TOKEN` のどれかを登録）。")
    return (head + f"ローカル LLM（キー不要、`{LOCAL_MODEL}`）は{local}。既定の提案者 `{DEFAULT_MODEL}`。\n\n"
            "失敗やタイムアウトのときは **Gemini → Claude → ローカル LLM → サロゲートモデル任せ** の順に自動で切り替え、"
            "どれが答えたかを表の「答えた LLM」列・MLflow・Langfuse に残します。")


def score_row(score, seed):
    return {"提案者": score["advisor"], "プロンプト版": score["version"], "seed": seed, "提案回数": score["rounds"],
            "見つけた最良 BSFC": round(score["best_found"], 1) if score["best_found"] == score["best_found"] else None,
            "本当の最適 BSFC": round(score["best_true"], 1),
            "最適との差%": round(score["gap_pct"], 2) if score["gap_pct"] == score["gap_pct"] else None,
            "制約違反の回数": score["violations"],
            "答えた LLM": "、".join(f"{k}×{v}" for k, v in score.get("answered_by", {}).items()),
            "切り替え回数": score.get("switched", 0)}


def compare(op, advisors, versions, rounds=5, seeds=(0,), session="", on_done=None, auto_fallback=False):
    """提案者 × プロンプト版 × seed を総当たり。同じ初期点・同じ回数で比べる。LLM 以外はプロンプト版によらないので 1 回だけ。"""
    rows = []
    skipped = [a for a in advisors if a not in FALLBACKS and not llm_available(a)]
    advisors = [a for a in advisors if a not in skipped]
    for a in advisors:
        for v in (versions[:1] if a in FALLBACKS else versions):
            for sd in seeds:
                lg, _, sc = campaign(op, a, NO_PROMPT if a in FALLBACKS else v, rounds, sd, auto_fallback=auto_fallback)
                if on_done:
                    on_done(lg, sc)
                log_mlflow(sc, op, session)
                rows.append(score_row(sc, sd))
    return pd.DataFrame(rows), skipped
