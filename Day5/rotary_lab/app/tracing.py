# -*- coding: utf-8 -*-
"""⑥ の LLM 提案ループを Langfuse で見る（第 4 回の Tracing の実装を流用）。

  1 回の探索（同じ初期 3 点から N 回提案させる）= 1 Trace
  提案 1 回 = 1 Span「提案 k」（プロンプト版・LLM の回答と理由・台上の結果）
      └ 子 Span「LLM」（generation：モデル名・プロンプト・生の応答。LLM を呼んだ回だけ）
      └ 子 Span「台上で確かめる」（シミュレータの結果。制約違反なら status=ERROR）
  Trace に付ける score：燃費改善幅（基準からの %）・最適との差（%）・制約違反回数
  Trace の tags と metadata にプロンプト版・提案者を入れるので、Langfuse の画面でプロンプト版ごとに絞り込み・比べられる。

第 4 回の教訓
  - 送り先は LANGFUSE_BASE_URL（日本は https://jp.cloud.langfuse.com）。無ければ EU・US・日本を順に試す
  - 送信は公式の OpenTelemetry SDK ＋ OTLP/HTTP（protobuf）の exporter
  - Span の時刻は「送る時刻」を終わりにそろえる（古い時刻だと画面の期間フィルタの外に出て見えない）
  - 入ったかの確認は後継の GET /api/public/v2/observations（旧 GET /api/public/traces/{id} は廃止）。確認でエラーでも止めない
  - キーはコードに書かず、環境変数（Colab ではシークレット）LANGFUSE_PUBLIC_KEY・LANGFUSE_SECRET_KEY から読む。無くても他は動く
サロゲートモデルの比較は MLflow のまま（surrogate.py）。
"""
from __future__ import annotations

import base64
import json
import math
import os
import random
import time
import urllib.error
import urllib.request

SERVICE = "rotary-bench-lab"


# ---------------------------------------------------------------- OTLP/JSON を組み立てる
def _id(n):
    return "".join(random.choice("0123456789abcdef") for _ in range(n))


def _attr(k, v):
    if isinstance(v, bool):
        return {"key": k, "value": {"boolValue": v}}
    if isinstance(v, int):
        return {"key": k, "value": {"intValue": str(v)}}
    if isinstance(v, float):
        return {"key": k, "value": {"doubleValue": round(v, 5) if math.isfinite(v) else -1.0}}
    if isinstance(v, (list, tuple)):
        return {"key": k, "value": {"arrayValue": {"values": [{"stringValue": str(x)} for x in v]}}}
    return {"key": k, "value": {"stringValue": str(v)}}


def _js(d):
    return json.dumps(d, ensure_ascii=False, default=str)


def _num(v):
    try:
        v = float(v)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def to_otel(logs, score, session=""):
    """campaign() の結果（logs の DataFrame と score）を OTLP/JSON の dict にする。
    時刻は実際にかかった長さを保ったまま、「今」（送る時刻）を終わりにそろえる。"""
    rows = logs.to_dict("records") if hasattr(logs, "to_dict") else list(logs)
    if not rows:
        raise ValueError("提案がありません")
    shift = time.time_ns() - rows[-1]["_t2"]
    ns = lambda t: str(int(t + shift))
    trace_id, root = _id(32), _id(16)
    who = score["advisor"]
    ver = score["version"]
    op = score.get("op", "")
    ab = score.get("answered_by", {})
    tags = [ver.split(" ")[0] if ver.startswith("v") else "プロンプト無し", who, op.split(" (")[0]] + \
        [f"answered:{k}" for k in ab] + (["fallback_switched"] if score.get("switched") else [])
    spans = []
    for r in rows:
        k = r["回"]
        sid = _id(16)
        viol = r["制約"] != "OK"
        proposal = {"spark_btdc": r["_spark"], "egr_pct": r["_egr"], "reason": r["理由"],
                    "expected_bsfc": _num(r["予想 BSFC"]), "risk": r["_risk"], "proposer": r["提案者"]}
        bench = {"bsfc_meas": r["台上 BSFC"], "bsfc_true": r["台上 BSFC 真値"], "ca50_atdc": r["_ca50"], "pmax_bar": r["_pmax"],
                 "exhaust_c": r["_exhaust"], "cov_pct": r["_cov"], "knock": r["_knock"], "constraints": r["制約"]}
        spans.append(dict(traceId=trace_id, spanId=sid, parentSpanId=root, name=f"提案 {k}", kind=1,
                          startTimeUnixNano=ns(r["_t0"]), endTimeUnixNano=ns(r["_t2"]),
                          attributes=[_attr("round", int(k)), _attr("prompt_version", ver), _attr("advisor", who),
                                      _attr("proposal.spark_btdc", float(r["_spark"])), _attr("proposal.egr_pct", float(r["_egr"])),
                                      _attr("proposal.reason", r["理由"]), _attr("bench.bsfc_meas", float(r["台上 BSFC"])),
                                      _attr("bench.constraints", r["制約"]),
                                      _attr("langfuse.observation.metadata.prompt_version", ver),
                                      _attr("langfuse.observation.metadata.answered_by", r.get("_answered_by", who)),
                                      _attr("answered_by", r.get("_answered_by", who)),
                                      _attr("fallback.chain", " → ".join(f"{a['model']}({'OK' if a['ok'] else 'NG'})" for a in (r.get("_tried") or []))),
                                      _attr("langfuse.observation.input", _js({"prompt_version": ver, "prompt": r["_prompt"] or "（プロンプトを使わない提案者）"})),
                                      _attr("langfuse.observation.output", _js({"proposal": proposal, "bench": bench})),
                                      _attr("langfuse.observation.level", "WARNING" if viol else "DEFAULT")]
                          + ([_attr("langfuse.observation.status_message", "制約違反: " + r["制約"])] if viol else []),
                          status={"code": 2 if viol else 1}))
        if r["_llm_called"]:
            # 呼び先ごとに 1 つずつ（タイムアウト・失敗した呼び先も ERROR の generation として残す）
            tried = r.get("_tried") or []
            t_a = r["_t0"]
            for j, a in enumerate(tried):
                t_b = t_a + int(a.get("sec", 0) * 1e9) if j < len(tried) - 1 else r["_t1"]
                ok = a["ok"]
                spans.append(dict(traceId=trace_id, spanId=_id(16), parentSpanId=sid,
                                  name=f"LLM（{a['model']}）" + ("" if ok else " 失敗"), kind=3,
                                  startTimeUnixNano=ns(t_a), endTimeUnixNano=ns(max(t_b, t_a + 1_000_000)),
                                  attributes=[_attr("langfuse.observation.type", "generation"),
                                              _attr("gen_ai.request.model", a["model"]),
                                              _attr("langfuse.observation.model.name", a["model"]),
                                              _attr("langfuse.observation.input", r["_prompt"]),
                                              _attr("langfuse.observation.output", r["_raw"] if ok else a["error"]),
                                              _attr("langfuse.observation.metadata.provider", a["provider"]),
                                              _attr("langfuse.observation.metadata.attempt", str(j + 1)),
                                              _attr("langfuse.observation.metadata.prompt_version", ver)]
                                  + ([] if ok else [_attr("langfuse.observation.level", "ERROR"),
                                                    _attr("langfuse.observation.status_message", a["error"])]),
                                  status={"code": 1 if ok else 2}))
                t_a = t_b
        spans.append(dict(traceId=trace_id, spanId=_id(16), parentSpanId=sid, name="台上で確かめる（シミュレータ）", kind=1,
                          startTimeUnixNano=ns(r["_t1"]), endTimeUnixNano=ns(max(r["_t2"], r["_t1"] + 1_000_000)),
                          attributes=[_attr("langfuse.observation.input", _js({"spark_btdc": r["_spark"], "egr_pct": r["_egr"], "operating_point": op})),
                                      _attr("langfuse.observation.output", _js(bench))]
                          + ([_attr("langfuse.observation.level", "WARNING"),
                              _attr("langfuse.observation.status_message", "制約違反: " + r["制約"])] if viol else []),
                          status={"code": 2 if viol else 1}))
    summary = {"best_found_bsfc": _num(score["best_found"]), "best_true_bsfc": round(score["best_true"], 1),
               "baseline_bsfc": round(score["baseline"], 1), "improvement_pct": _num(score["improvement_pct"]),
               "gap_to_optimum_pct": _num(score["gap_pct"]), "violations": score["violations"],
               "answered_by": ab, "fallback_switches": score.get("switched", 0)}
    spans.insert(0, dict(traceId=trace_id, spanId=root, name=f"次の試験を提案（{who}・{ver}）", kind=1,
                         startTimeUnixNano=ns(rows[0]["_t0"]), endTimeUnixNano=ns(rows[-1]["_t2"]),
                         attributes=[_attr("langfuse.trace.name", f"rotary advisor {tags[0]}"),
                                     _attr("langfuse.trace.tags", tags),
                                     _attr("langfuse.trace.metadata.prompt_version", ver),
                                     _attr("langfuse.trace.metadata.advisor", who),
                                     _attr("langfuse.trace.metadata.operating_point", op),
                                     _attr("langfuse.trace.metadata.seed", str(score.get("seed", ""))),
                                     _attr("langfuse.trace.metadata.answered_by", ", ".join(f"{k}×{v}" for k, v in ab.items())),
                                     _attr("langfuse.trace.metadata.fallback_switches", str(score.get("switched", 0))),
                                     _attr("langfuse.session.id", session or "rotary"),
                                     _attr("langfuse.version", ver),
                                     _attr("langfuse.trace.input", _js({"operating_point": op, "advisor": who, "prompt_version": ver,
                                                                        "rounds": score["rounds"], "seed": score.get("seed")})),
                                     _attr("langfuse.trace.output", _js(summary))],
                         status={"code": 2 if score["violations"] else 1}))
    return {"resourceSpans": [{
        "resource": {"attributes": [_attr("service.name", SERVICE)]},
        "scopeSpans": [{"scope": {"name": "rotary.advisor", "version": "1.0"}, "spans": spans}]}],
        "_scores": scores_of(score)}


def scores_of(score):
    """Trace に付ける score（NUMERIC）。名前は英語（燃費改善幅・最適との差・制約違反回数）、説明は comment に日本語で。制約を守れた提案が無い回は燃費の 2 つを付けない。"""
    out = [("constraint_violations", float(score["violations"]), "提案した試験のうち、台上で制約を 1 つでも破った回数（少ないほど良い）"),
           ("fallback_switches", float(score.get("switched", 0)), "選んだ提案者が失敗・タイムアウトして、別の LLM かサロゲートモデルに切り替えた回数")]
    if _num(score["improvement_pct"]) is not None:
        out.insert(0, ("fuel_improvement_pct", round(score["improvement_pct"], 3),
                       f"基準（点火 15°・EGR 0%、{score['baseline']:.1f} g/kWh）から、制約を守った最良点で燃費が何 % 良くなったか（大きいほど良い）"))
        out.insert(1, ("gap_to_optimum_pct", round(score["gap_pct"], 3), "見つけた最良点と本当の最適との燃費の差（小さいほど良い）"))
    return [dict(name=n, value=v, comment=c) for n, v, c in out]


# ---------------------------------------------------------------- Langfuse に送る（第 4 回の analysis.py と同じ）
LANGFUSE_HOSTS = {"EU": "https://cloud.langfuse.com", "US": "https://us.cloud.langfuse.com",
                  "JP": "https://jp.cloud.langfuse.com"}


def available():
    return bool(os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY"))


def status_md():
    if available():
        base = os.environ.get("LANGFUSE_BASE_URL") or os.environ.get("LANGFUSE_HOST") or "（未指定：EU・US・日本を順に試す）"
        return f"🔭 Langfuse のキーがあります。送り先 `{base}`。"
    return ("🔭 Langfuse のキーがありません（Colab の 🔑 に `LANGFUSE_PUBLIC_KEY`・`LANGFUSE_SECRET_KEY`・"
            "`LANGFUSE_BASE_URL`＝`https://jp.cloud.langfuse.com`）。無くても Trace は JSON で保存でき、他はすべて動きます。")


def langfuse_endpoint(host=None):
    host = (host or os.environ.get("LANGFUSE_BASE_URL") or os.environ.get("LANGFUSE_HOST") or "EU").strip().strip("'\"")
    host = LANGFUSE_HOSTS.get(host.upper(), host)
    if not host.startswith("http"):
        host = "https://" + host
    host = host.rstrip("/")
    if "/api/public/otel" in host:
        return host if host.endswith("/v1/traces") else host + "/v1/traces"
    return host + "/api/public/otel/v1/traces"


def _auth(pk, sk):
    return "Basic " + base64.b64encode(f"{pk}:{sk}".encode()).decode()


def _get_json(url, pk, sk, timeout=20):
    req = urllib.request.Request(url, headers={"Authorization": _auth(pk, sk)})
    with urllib.request.urlopen(req, timeout=timeout) as res:
        return json.loads(res.read().decode())


def _clean_keys(public_key=None, secret_key=None):
    pk = (public_key or os.environ.get("LANGFUSE_PUBLIC_KEY") or "").strip().strip("'\"")
    sk = (secret_key or os.environ.get("LANGFUSE_SECRET_KEY") or "").strip().strip("'\"")
    if pk.startswith("sk-lf-") and sk.startswith("pk-lf-"):
        pk, sk = sk, pk                      # 入れ違いは直して送る
    return pk, sk


def langfuse_whoami(public_key=None, secret_key=None, host=None):
    """キーがどのリージョンの、どのプロジェクトのものかを GET /api/public/projects で調べる。"""
    pk, sk = _clean_keys(public_key, secret_key)
    if not (pk and sk):
        raise RuntimeError("Langfuse のキーがありません（LANGFUSE_PUBLIC_KEY・LANGFUSE_SECRET_KEY）。")
    given = host or os.environ.get("LANGFUSE_BASE_URL") or os.environ.get("LANGFUSE_HOST")
    cands = [langfuse_endpoint(given)] if given else [langfuse_endpoint(r) for r in ("EU", "US", "JP")]
    errors = []
    for ep in cands:
        base = ep.split("/api/")[0]
        try:
            d = _get_json(base + "/api/public/projects", pk, sk)
            return base, d.get("data", [])
        except urllib.error.HTTPError as e:
            errors.append(f"{base}: HTTP {e.code}")
        except Exception as e:
            errors.append(f"{base}: {e}")
    raise RuntimeError("キーを受け付けるリージョンが見つかりませんでした（" + "、".join(errors) + "）。\n"
                       "公開キー pk-lf-… と秘密キー sk-lf-… が同じプロジェクトの組か、LANGFUSE_BASE_URL が画面の URL"
                       "（日本なら https://jp.cloud.langfuse.com）と同じかを確かめてください。")


def send_langfuse_otel(otel, public_key=None, secret_key=None, host=None):
    """公式の OpenTelemetry SDK と OTLP/HTTP（protobuf）の exporter で送り、Trace に score を付ける。"""
    from opentelemetry import trace as ot
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor
    from opentelemetry.trace import SpanKind, Status, StatusCode

    pk, sk = _clean_keys(public_key, secret_key)
    base, projects = langfuse_whoami(pk, sk, host)
    exporter = OTLPSpanExporter(endpoint=base + "/api/public/otel/v1/traces",
                                headers={"Authorization": _auth(pk, sk), "x-langfuse-ingestion-version": "4"})
    provider = TracerProvider(resource=Resource.create({"service.name": SERVICE}))
    provider.add_span_processor(BatchSpanProcessor(exporter))
    tracer = provider.get_tracer("rotary.advisor", "1.0")

    def attrs(a):
        out = {}
        for kv in a or []:
            v = kv["value"]
            if "arrayValue" in v:
                out[kv["key"]] = [next(iter(x.values())) for x in v["arrayValue"]["values"]]
            elif "intValue" in v:
                out[kv["key"]] = int(v["intValue"])
            else:
                out[kv["key"]] = next(iter(v.values()))
        return out

    spans = otel["resourceSpans"][0]["scopeSpans"][0]["spans"]
    children = {}
    for sp in spans:
        children.setdefault(sp.get("parentSpanId"), []).append(sp)
    made = 0
    shift = time.time_ns() - int(spans[0]["endTimeUnixNano"])   # 送る時刻を終わりにそろえ直す（後から送っても直近に並ぶ）

    def emit(sp, parent_ctx):
        nonlocal made
        span = tracer.start_span(sp["name"], context=parent_ctx, start_time=int(sp["startTimeUnixNano"]) + shift,
                                 kind=SpanKind.CLIENT if sp.get("kind") == 3 else SpanKind.INTERNAL,
                                 attributes=attrs(sp.get("attributes")))
        code = sp.get("status", {}).get("code", 0)
        if code == 2:
            span.set_status(Status(StatusCode.ERROR))
        elif code == 1:
            span.set_status(Status(StatusCode.OK))
        ctx = ot.set_span_in_context(span)
        for ch in children.get(sp["spanId"], []):
            emit(ch, ctx)
        span.end(end_time=int(sp["endTimeUnixNano"]) + shift)
        made += 1
        return span

    root_span = emit(spans[0], None)
    provider.force_flush()
    provider.shutdown()
    trace_id = format(root_span.get_span_context().trace_id, "032x")
    sent, errs = send_scores(trace_id, otel.get("_scores", []), pk, sk, base)
    proj = projects[0] if projects else {}
    return dict(base=base, project_name=proj.get("name", "?"), project_id=proj.get("id", ""), trace_id=trace_id,
                n_spans=made, n_scores=sent, score_errors=errs,
                url=f"{base}/project/{proj.get('id', '')}/traces/{trace_id}",
                project_url=f"{base}/project/{proj.get('id', '')}")


def send_scores(trace_id, scores, pk, sk, base):
    """POST /api/public/scores（score の書き込みは v4 でも使える）。失敗しても止めずに理由を返す。"""
    sent, errs = 0, []
    for s in scores:
        body = dict(traceId=trace_id, name=s["name"], value=s["value"], dataType="NUMERIC", comment=s.get("comment", ""))
        req = urllib.request.Request(base + "/api/public/scores", data=json.dumps(body).encode(), method="POST",
                                     headers={"Authorization": _auth(pk, sk), "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=20):
                sent += 1
        except urllib.error.HTTPError as e:
            errs.append(f"{s['name']}: HTTP {e.code}")
        except Exception as e:
            errs.append(f"{s['name']}: {e}")
    return sent, errs


def langfuse_find_trace(trace_id, public_key=None, secret_key=None, base=None, wait_s=60):
    """送った Trace が入ったかを、後継の GET /api/public/v2/observations?traceId=… で数える。
    （旧 GET /api/public/traces/{id} は Langfuse v4 で廃止。）エラーでも例外は投げず ok=False と理由を返す。"""
    import datetime as _dt
    import urllib.parse as _up
    pk, sk = _clean_keys(public_key, secret_key)
    base = base or langfuse_endpoint().split("/api/")[0]
    now = _dt.datetime.now(_dt.timezone.utc)
    q = _up.urlencode({"traceId": trace_id, "fields": "core,basic", "limit": 1000,
                       "fromStartTime": (now - _dt.timedelta(hours=6)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                       "toStartTime": (now + _dt.timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ")})
    url = f"{base}/api/public/v2/observations?{q}"
    t_end = time.time() + wait_s
    last = ""
    while True:
        try:
            rows = _get_json(url, pk, sk).get("data", [])
            if rows:
                return dict(ok=True, count=len(rows), message=f"observation {len(rows)} 個が入っています")
            last = "まだ 0 個"
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code} {e.reason}"
            if e.code in (401, 403, 404, 410):
                return dict(ok=False, count=0, message=f"確認用 API が使えませんでした（{last}）")
        except Exception as e:
            last = str(e)
        if time.time() > t_end:
            return dict(ok=False, count=0, message=f"{wait_s} 秒待っても見つかりませんでした（{last}）")
        time.sleep(5)


def send_and_check(otel, wait_s=60):
    """送る → 確かめる、を 1 つに。どこで失敗しても例外は投げず、Markdown の報告を返す。"""
    if not available():
        return "Langfuse のキーが無いので送りませんでした（Trace は JSON で保存済み）。"
    try:
        r = send_langfuse_otel(otel)
    except Exception as e:
        return f"⚠️ 送れませんでした：{e}"
    md = (f"送りました：プロジェクト **{r['project_name']}**（{r['base']}）、Span {r['n_spans']} 個、score {r['n_scores']} 個。"
          + (f" score で失敗：{'、'.join(r['score_errors'])}。" if r["score_errors"] else ""))
    found = langfuse_find_trace(r["trace_id"], base=r["base"], wait_s=wait_s) if wait_s else None
    if found is not None:
        md += (f"\n\n✅ 入ったことを確かめました（{found['message']}）。" if found["ok"] else
               f"\n\n⚠️ 送信は済んでいます。確認用 API だけ結果が取れませんでした（{found['message']}）。")
    return md + f"\n\n[この Trace を開く]({r['url']})　一覧：{r['project_url']} の Traces を tags（v1・v2・v3）で絞り込み、Scores で比べる"
