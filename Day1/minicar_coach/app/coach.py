# -*- coding: utf-8 -*-
"""AI コーチ: 走行の要約 (track.analyze の結果) から改善案を作る。

- LLM: 次のどちらか (モデル名が gemini で始まれば Gemini、それ以外は Hugging Face)。
  - Google Gemini API (環境変数 GEMINI_API_KEY があるとき。Google AI Studio の無料枠で使える。Colab 向け)
  - Hugging Face Inference Providers (環境変数 HF_TOKEN があるとき)
  モデルは COACH_MODEL で変えられる (既定: Gemini キーがあれば gemini-flash-latest、無ければ Qwen/Qwen2.5-72B-Instruct)。
- ルール: トークンが無い・LLM が失敗したときの代わり。同じ形の JSON を返すので、図解とsimでの検証は同じ道を通る。
"""
import json
import os
import re
from dataclasses import asdict

from track import A_LAT_PHYS, PARAM_DOC, Params

DEFAULT_MODEL = os.environ.get("COACH_MODEL") or (
    "gemini-flash-latest" if os.environ.get("GEMINI_API_KEY") else "Qwen/Qwen2.5-72B-Instruct")
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"


def _is_gemini(model):
    return (model or DEFAULT_MODEL).lower().startswith("gemini")


def llm_available(model=None):
    return bool(os.environ.get("GEMINI_API_KEY") if _is_gemini(model) else os.environ.get("HF_TOKEN"))

SYSTEM = f"""あなたは自動運転ミニカー (1/10 スケール、ホイールベース 0.257 m) のレースエンジニアです。
走行ログの要約 (JSON) を読んで、ラップタイムを縮めつつ壁接触を 0 にするための改善案を出します。

制御は「参照線を Pure Pursuit で追う + 曲率から速度計画」です。調整できるパラメータと意味:
{json.dumps(PARAM_DOC, ensure_ascii=False, indent=1)}
値の範囲: {json.dumps({k: v[:2] for k, v in Params.ranges().items()})}
タイヤが出せる横加速度の上限は約 {A_LAT_PHYS} m/s^2。コーナーごとの ideal_speed はこの上限で回れる速度の目安です。
max_wide_m は「コーナーの外側へ参照線から何 m 膨らんだか」(負ならインに入っている)、min_clear_m は壁までの最小余裕 (負なら接触) です。

必ず次の JSON だけを出力してください (前後に文章を付けない、日本語で書く):
{{"summary": "総評を 1〜2 文",
  "issues": [{{"corner": "C2 など (全体なら ALL)", "problem": "何が起きているか", "evidence": "根拠の数値", "fix": "具体的な対策"}}],
  "params": {{"変えるパラメータ名": 新しい値}},
  "expected": "変えた結果どうなるはずか (数値の予想があれば)",
  "next_experiment": "次に試すとよいこと"}}
issues は重要な順に最大 3 件。params は変えるものだけ、1 回に大きく変えすぎない (1 つあたり ±30% 以内)。"""


def _user_prompt(summary, current: Params, history=None):
    s = dict(summary)
    s["corners"] = [{k: v for k, v in c.items() if k not in ("x", "y")} for c in s["corners"]]
    msg = f"現在のパラメータ: {json.dumps(asdict(current))}\n\n走行の要約:\n{json.dumps(s, ensure_ascii=False)}"
    if history:
        msg += "\n\nこれまでの試行 (古い順):\n" + "\n".join(
            f"- {json.dumps(h['params'])} → ベスト {h['best_lap_s']} s・接触 {h['wall_contacts']} 回" for h in history)
    return msg


def _parse(text):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("JSON が見つからない")
    d = json.loads(m.group(0))
    d.setdefault("issues", [])
    d.setdefault("params", {})
    rng = Params.ranges()
    d["params"] = {k: float(v) for k, v in d["params"].items() if k in rng and isinstance(v, (int, float))}
    return d


def gemini_coach(summary, current: Params, history=None, model=None):
    """Gemini API の OpenAI 互換エンドポイントを requests で呼ぶ (追加ライブラリ不要)。"""
    import requests
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY が無い")
    model = model or DEFAULT_MODEL
    r = requests.post(GEMINI_URL, headers={"Authorization": f"Bearer {key}"}, timeout=90, json=dict(
        model=model, temperature=0.3, max_tokens=4096,
        messages=[{"role": "system", "content": SYSTEM},
                  {"role": "user", "content": _user_prompt(summary, current, history)}]))
    if r.status_code != 200:
        raise RuntimeError(f"Gemini API {r.status_code}: {r.text[:200]}")
    text = r.json()["choices"][0]["message"]["content"]
    d = _parse(text)
    d["engine"] = f"LLM（{model}・Gemini API）"
    d["raw"] = text
    return d


def llm_coach(summary, current: Params, history=None, model=None, token=None):
    if _is_gemini(model):
        return gemini_coach(summary, current, history, model)
    from huggingface_hub import InferenceClient
    token = token or os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN が無い")
    client = InferenceClient(model=model or DEFAULT_MODEL, token=token, timeout=60)
    out = client.chat_completion(
        messages=[{"role": "system", "content": SYSTEM},
                  {"role": "user", "content": _user_prompt(summary, current, history)}],
        max_tokens=900, temperature=0.3)
    text = out.choices[0].message.content
    d = _parse(text)
    d["engine"] = f"LLM（{model or DEFAULT_MODEL}）"
    d["raw"] = text
    return d


def rule_coach(summary, current: Params, history=None):
    """LLM が使えないときの代わり。指標を見て、原因の当たりを付けてパラメータを動かす。"""
    p = asdict(current)
    new, issues = {}, []
    corners = summary["corners"]
    bad = [c for c in corners if c["contacts"] > 0 or c["min_clear_m"] < 0.05]
    bad.sort(key=lambda c: (-c["contacts"], c["min_clear_m"]))
    over = [c for c in bad if c["min_speed"] and c["min_speed"] > c["ideal_speed"] * 1.03]
    wide = [c for c in bad if c["max_wide_m"] > 0.08]
    sat = summary.get("steer_saturation_pct")

    if over:
        c = over[0]
        new["a_lat_target"] = round(max(2.0, min(p["a_lat_target"] * 0.8, A_LAT_PHYS * 0.9)), 2)
        new["brake_decel"] = round(max(1.5, p["brake_decel"] * 0.8), 2)
        issues.append(dict(corner=c["id"], problem=f"{c['name']}で速すぎてタイヤが滑り、外へ膨らんでいる",
                           evidence=f"最低速度 {c['min_speed']} m/s > 限界の目安 {c['ideal_speed']} m/s、膨らみ {c['max_wide_m']} m、接触 {c['contacts']} 回",
                           fix=f"コーナーで狙う横加速度を {p['a_lat_target']} → {new['a_lat_target']}、ブレーキを早めに"))
    wide_only = [c for c in wide if c not in over]
    if wide_only:
        c = wide_only[0]
        if p["steer_realization"] < 0.95:
            new["steer_realization"] = round(min(1.0, p["steer_realization"] * 1.25), 2)
            fix = f"舵の効き (steer_realization) を {p['steer_realization']} → {new['steer_realization']}。実機ならサーボのトリム・リンケージの遊びを確認"
        else:
            new["lookahead_m"] = round(max(0.25, p["lookahead_m"] * 0.8), 2)
            fix = f"注視距離を {p['lookahead_m']} → {new['lookahead_m']} m に縮めて切り遅れを減らす"
        issues.append(dict(corner=c["id"], problem=f"{c['name']}で速度は限界内なのに外へ膨らむ (舵が足りない)",
                           evidence=f"膨らみ {c['max_wide_m']} m、壁余裕 {c['min_clear_m']} m、最低速度 {c['min_speed']} m/s ≤ 目安 {c['ideal_speed']}"
                                    + (f"、舵の飽和 {sat}%" if sat is not None else ""),
                           fix=fix))
    if not bad:
        slow = [c for c in corners if c["min_speed"] and c["min_speed"] < c["ideal_speed"] * 0.9]
        if slow and summary["min_wall_clear_m"] > 0.1:
            c = min(slow, key=lambda c: c["min_speed"] / c["ideal_speed"])
            new["a_lat_target"] = round(min(A_LAT_PHYS * 0.95, p["a_lat_target"] * 1.15), 2)
            issues.append(dict(corner=c["id"], problem=f"{c['name']}で限界よりかなり遅い (余裕を残しすぎ)",
                               evidence=f"最低速度 {c['min_speed']} m/s < 目安 {c['ideal_speed']} m/s の 90%、壁余裕は最小でも {summary['min_wall_clear_m']} m",
                               fix=f"コーナーで狙う横加速度を {p['a_lat_target']} → {new['a_lat_target']}"))
        if summary["max_speed"] < p["v_max"] * 0.9 or p["v_max"] < 2.4:
            new["v_max"] = round(min(3.0, p["v_max"] + 0.3), 2)
            issues.append(dict(corner="ALL", problem="直線で速度が伸びていない",
                               evidence=f"最高速度 {summary['max_speed']} m/s", fix=f"v_max を {p['v_max']} → {new['v_max']}"))
    if not issues:
        issues.append(dict(corner="ALL", problem="大きな問題は見当たらない",
                           evidence=f"接触 {summary['wall_contacts']} 回、ベスト {summary['best_lap_s']} s",
                           fix="ブレーキを少し遅らせて詰める"))
        new["brake_decel"] = round(min(6.0, p["brake_decel"] * 1.15), 2)
    first = issues[0]
    return dict(
        summary=f"一番の課題は {first['corner']}：{first['problem']}。" +
                (f"壁接触 {summary['wall_contacts']} 回を 0 にするのが先決です。" if summary["wall_contacts"] else "接触は無いので、タイムを詰める段階です。"),
        issues=issues[:3], params=new,
        expected="接触が減り、コーナー出口の速度が上がってラップが縮むはず" if summary["wall_contacts"] else "ラップが 0.2〜0.5 s 縮むはず",
        next_experiment="同じ変更を実機で 3 周ずつ走らせ、ばらつきを見る。効いたら次はコーナーごとに速度上限を分ける",
        engine="ルールベース（GEMINI_API_KEY / HF_TOKEN が無いので LLM の代わり）",
    )


def coach(summary, current: Params, history=None, use_llm=True, model=None):
    if use_llm and llm_available(model):
        try:
            return llm_coach(summary, current, history, model)
        except Exception as e:  # LLM が落ちてもデモは止めない
            d = rule_coach(summary, current, history)
            d["engine"] = f"ルールベース（LLM が失敗: {type(e).__name__}: {str(e)[:120]}）"
            return d
    return rule_coach(summary, current, history)


def apply(current: Params, advice) -> Params:
    d = asdict(current)
    d.update(advice.get("params", {}))
    return Params(**d).clipped()
