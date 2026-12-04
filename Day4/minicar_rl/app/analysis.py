# -*- coding: utf-8 -*-
"""第 4 回の道具：Error Analysis（失敗に原因を付けて数える）・Tracing（OpenTelemetry 形式）・Model Card の限界欄。"""
import base64
import json
import math
import os
import random
import urllib.error
import urllib.request

import numpy as np

import env as E
import track as T

TAGS = {
    "速度超過で横滑り": "タイヤの限界を超えて曲がり切れなかった（直前 0.6 s の半分以上で横滑り）",
    "舵を切り切っても足りない": "舵が上限（27°）に張り付いたまま膨らんだ",
    "蛇行（舵が行ったり来たり）": "直前 1.2 s で舵の向きが 3 回以上入れ替わった",
    "イン側の壁に寄りすぎ": "コーナーの内側の壁に当たった（ラインを攻めすぎ・切りすぎ）",
    "外に膨らんだ": "上のどれでもなく、コーナーの外側／直線で壁に当たった",
}
FIX = {
    "速度超過で横滑り": "速度計画を下げる／路面に合わせて横Gの上限を学習・推定する",
    "舵を切り切っても足りない": "手前で減速する／舵の効き（実現率）をモデルに入れる",
    "蛇行（舵が行ったり来たり）": "遅れを考えた予測（MPC にむだ時間を入れる）／ゲインを下げる",
    "イン側の壁に寄りすぎ": "壁までの余裕を報酬・コストに入れる",
    "外に膨らんだ": "ライン取りと減速点を見直す",
}


def corner_at(s):
    for c in T.CORNERS:
        a, b = c["s0"] - 0.6, c["s1"] + 0.3
        if a <= s % T.REF_LEN <= b:
            return c["id"]
    return "直線"


def tag_contacts(log):
    """壁に触れ始めた瞬間ごとに、直前の様子から原因を 1 つ付ける。"""
    out = []
    for i, r in enumerate(log):
        if not r["touch"]:
            continue
        w06 = log[max(0, i - 10):i + 1]
        w12 = log[max(0, i - 20):i + 1]
        slip = np.mean([q["slip"] for q in w06])
        sat = np.mean([abs(q["steer_cmd"]) > 0.95 * T.DELTA_MAX for q in w06])
        sg = np.sign([q["steer_cmd"] for q in w12 if abs(q["steer_cmd"]) > math.radians(3)])
        flips = int(np.sum(sg[1:] != sg[:-1])) if len(sg) > 1 else 0
        s = r["prog"]
        k = T.REF_K[E.idx_at(T.REF_S[r["near"]])]
        inside = abs(k) > 0.3 and np.sign(r["lat"]) == np.sign(k)
        if slip > 0.5:
            tag = "速度超過で横滑り"
        elif sat > 0.5 and not inside:
            tag = "舵を切り切っても足りない"
        elif flips >= 3:
            tag = "蛇行（舵が行ったり来たり）"
        elif inside:
            tag = "イン側の壁に寄りすぎ"
        else:
            tag = "外に膨らんだ"
        out.append(dict(t=r["t"], x=r["x"], y=r["y"], v=round(r["v"], 2), tag=tag,
                        where=corner_at(T.REF_S[r["near"]]), k=i))
    return out


def count_tags(events):
    c = {t: 0 for t in TAGS}
    for e in events:
        c[e["tag"]] += 1
    return dict(sorted(c.items(), key=lambda kv: -kv[1]))


# ---------------------------------------------------------------- Tracing（OpenTelemetry の OTLP/JSON）
def _laps(log):
    import learn as L
    return L.lap_times(log)


def _id(n):
    return "".join(random.choice("0123456789abcdef") for _ in range(n))


def _attr(k, v):
    if isinstance(v, bool):
        return {"key": k, "value": {"boolValue": v}}
    if isinstance(v, int):
        return {"key": k, "value": {"intValue": str(v)}}
    if isinstance(v, float):
        return {"key": k, "value": {"doubleValue": round(v, 5)}}
    return {"key": k, "value": {"stringValue": str(v)}}


def to_otel(log, controller, cond_name, t0_ns=None, every=1):
    """1 回の走行 = 1 Trace。周回ごとに Span、その下に「判断」1 回ごとの Span を置く。
    壁に触れた判断は status=ERROR にして、原因のタグを event として付ける。"""
    import time as _time
    dur_ns = int((log[-1]["t"] + E.DT * E.SUB) * 1e9)
    # 時刻は「今」を終わりにそろえる（sim の時刻 0 をそのまま使うと 1970 年や過去の日付になり、
    # Langfuse の画面の期間フィルタ（既定は直近 24 時間など）の外に出て見えない）
    t0 = t0_ns or (_time.time_ns() - dur_ns)
    ns = lambda t: str(int(t0 + t * 1e9))
    trace_id = _id(32)
    root = _id(16)
    tags = {e["k"]: e for e in tag_contacts(log)}
    spans = []
    dur = log[-1]["t"] + E.DT * E.SUB
    summary_laps = []
    # 周回の Span
    lap_spans, cur, start_t = [], None, 0.0
    lap_of = []
    lap_no = 0
    for r in log:
        if r["line_e"]:
            lap_no += 1
        lap_of.append(lap_no)
    for L in sorted(set(lap_of)):
        rows = [r for r, l in zip(log, lap_of) if l == L]
        sid = _id(16)
        name = "スタートまで" if L == 0 else f"周回 {L}"
        n_touch = sum(r["touch"] for r in rows)
        spans.append(dict(traceId=trace_id, spanId=sid, parentSpanId=root, name=name, kind=1,
                          startTimeUnixNano=ns(rows[0]["t"]), endTimeUnixNano=ns(rows[-1]["t"] + E.DT * E.SUB),
                          attributes=[_attr("controller", controller), _attr("condition", cond_name),
                                      _attr("lap.index", L), _attr("lap.wall_contacts", n_touch),
                                      _attr("lap.duration_s", round(rows[-1]["t"] - rows[0]["t"] + E.DT * E.SUB, 2))],
                          status={"code": 2 if n_touch else 1}))
        lap_spans.append((L, sid))
    lap_sid = dict(lap_spans)
    for i, r in enumerate(log):
        if i % every and i not in tags:
            continue
        o = r["obs"]
        attrs = [_attr("obs.lateral_m", o[0]), _attr("obs.heading_err_deg", math.degrees(o[1])),
                 _attr("obs.speed_mps", o[2])] + [_attr(f"obs.curvature_{a}m", o[3 + k]) for k, a in enumerate(E.AHEAD)] + \
                [_attr("action.steer_deg", math.degrees(r["steer_cmd"])), _attr("action.target_speed_mps", r["v_cmd"]),
                 _attr("expert.steer_deg", r["expert"][0] * math.degrees(T.DELTA_MAX)),
                 _attr("car.x", r["x"]), _attr("car.y", r["y"]), _attr("car.slip", r["slip"]),
                 _attr("decide.latency_ms", float(r["infer_ms"])), _attr("where", corner_at(T.REF_S[r["near"]])),
                 _attr("controller", controller), _attr("condition", cond_name)]
        events = []
        if i in tags:
            e = tags[i]
            events.append(dict(name="wall_contact", timeUnixNano=ns(r["t"]),
                               attributes=[_attr("error.tag", e["tag"]), _attr("where", e["where"]),
                                           _attr("speed_mps", e["v"])]))
        spans.append(dict(traceId=trace_id, spanId=_id(16), parentSpanId=lap_sid[lap_of[i]], name="decide",
                          kind=1, startTimeUnixNano=ns(r["t"]),
                          endTimeUnixNano=ns(r["t"] + r["infer_ms"] / 1000), attributes=attrs, events=events,
                          status={"code": 2 if r["touch"] else 0}))
    n_touch = sum(r["touch"] for r in log)
    spans.insert(0, dict(traceId=trace_id, spanId=root, name=f"time_attack {controller}", kind=1,
                         startTimeUnixNano=ns(0), endTimeUnixNano=ns(dur),
                         attributes=[_attr("controller", controller), _attr("condition", cond_name),
                                     _attr("course", E.COURSE), _attr("wall_contacts", n_touch),
                                     _attr("langfuse.trace.name", f"minicar {controller}"),
                                     _attr("langfuse.observation.input", json.dumps(
                                         {"controller": controller, "condition": cond_name, "course": E.COURSE}, ensure_ascii=False)),
                                     _attr("langfuse.observation.output", json.dumps(
                                         {"lap_times_s": _laps(log), "wall_contacts": n_touch,
                                          "contact_tags": count_tags(list(tags.values()))}, ensure_ascii=False))],
                         status={"code": 2 if n_touch else 1}))
    return {"resourceSpans": [{
        "resource": {"attributes": [_attr("service.name", "minicar-rl-lab")]},
        "scopeSpans": [{"scope": {"name": "minicar.sim", "version": "1.0"}, "spans": spans}]}]}


LANGFUSE_HOSTS = {"EU": "https://cloud.langfuse.com", "US": "https://us.cloud.langfuse.com",
                  "JP": "https://jp.cloud.langfuse.com"}


def langfuse_endpoint(host=None):
    """Langfuse の OTLP の送り先。host は「https://cloud.langfuse.com」（EU、既定）・「https://us.cloud.langfuse.com」（US）
    ・「https://jp.cloud.langfuse.com」（日本）・自前のサーバーの URL・「EU」「US」「JP」のどれでもよい。
    未指定ならシークレット／環境変数 LANGFUSE_BASE_URL（Langfuse 公式の名前）→ LANGFUSE_HOST の順に読む。"""
    host = (host or os.environ.get("LANGFUSE_BASE_URL") or os.environ.get("LANGFUSE_HOST") or "EU").strip().strip("'\"")
    host = LANGFUSE_HOSTS.get(host.upper(), host)
    if not host.startswith("http"):
        host = "https://" + host
    host = host.rstrip("/")
    if "/api/public/otel" in host:
        return host if host.endswith("/v1/traces") else host + "/v1/traces"
    return host + "/api/public/otel/v1/traces"


def send_otlp(otel, endpoint, public_key=None, secret_key=None, headers=None):
    """OTLP/HTTP(JSON) で送る。Basic 認証は「公開キー:秘密キー」を base64 にしたもの。"""
    h = {"Content-Type": "application/json", "x-langfuse-ingestion-version": "4"}
    if public_key and secret_key:
        h["Authorization"] = "Basic " + base64.b64encode(f"{public_key}:{secret_key}".encode()).decode()
    h.update(headers or {})
    req = urllib.request.Request(endpoint, data=json.dumps(otel).encode(), headers=h, method="POST")
    with urllib.request.urlopen(req, timeout=20) as res:
        return res.status


def send_langfuse(otel, public_key=None, secret_key=None, host=None):
    """Langfuse に送る。キーの前後の空白・改行は取り除く。
    401（認証エラー）のときは、ホストを指定していなければほかのリージョン（EU・US・JP）でも試す。
    戻り値: (HTTP ステータス, 送った先, メッセージ)。送れなかったら RuntimeError（日本語の説明つき）。"""
    pk = (public_key or os.environ.get("LANGFUSE_PUBLIC_KEY") or "").strip().strip("'\"")
    sk = (secret_key or os.environ.get("LANGFUSE_SECRET_KEY") or "").strip().strip("'\"")
    if not (pk and sk):
        raise RuntimeError("Langfuse のキーがありません。Colab の 🔑 に LANGFUSE_PUBLIC_KEY（pk-lf-…）と "
                           "LANGFUSE_SECRET_KEY（sk-lf-…）を登録し、「ノートブックからのアクセス」をオンにしてください。")
    if pk.startswith("sk-lf-") and sk.startswith("pk-lf-"):
        pk, sk = sk, pk                      # 入れ違いは直して送る
    hint = []
    if not pk.startswith("pk-lf-"):
        hint.append("公開キーが pk-lf- で始まっていません")
    if not sk.startswith("sk-lf-"):
        hint.append("秘密キーが sk-lf- で始まっていません")
    host_given = bool(host or os.environ.get("LANGFUSE_BASE_URL") or os.environ.get("LANGFUSE_HOST"))
    first = langfuse_endpoint(host)
    tries = [first]
    if not host_given:
        tries += [langfuse_endpoint(r) for r in ("US", "JP") if langfuse_endpoint(r) != first]
    last = None
    for ep in tries:
        try:
            st = send_otlp(otel, ep, pk, sk)
            msg = f"送信しました（HTTP {st}、送り先 {ep.split('/api/')[0]}）。"
            if ep != first:
                msg += f"\n最初の送り先 {first.split('/api/')[0]} では認証エラーだったので、こちらのリージョンで送りました。" \
                       f"次からはシークレット LANGFUSE_BASE_URL に {ep.split('/api/')[0]} を入れておくと速いです。"
            return st, ep, msg
        except urllib.error.HTTPError as e:
            last = e
            if e.code != 401:
                break
    if last is not None and last.code == 401:
        raise RuntimeError(
            "HTTP 401（認証エラー）：Langfuse がキーを受け付けませんでした。\n"
            f"試した送り先：{', '.join(t.split('/api/')[0] for t in tries)}\n"
            "確かめること：\n"
            "1. キーは同じプロジェクトの「公開キー pk-lf-… と秘密キー sk-lf-… の組」か（別のプロジェクトのキーを混ぜると 401）\n"
            "2. リージョン：Langfuse の画面の URL（cloud.langfuse.com＝EU、us.cloud.langfuse.com＝US、jp.cloud.langfuse.com＝日本）を、"
            "シークレット LANGFUSE_BASE_URL に入れる（例 https://jp.cloud.langfuse.com。自前のサーバーならその URL）\n"
            "3. キーを作り直した・削除したなら、新しいキーに入れ替える\n"
            "4. シークレットの「ノートブックからのアクセス」がオンか"
            + (f"\n気になる点：{'、'.join(hint)}" if hint else ""))
    raise RuntimeError(f"送れませんでした：HTTP {getattr(last, 'code', '?')} {getattr(last, 'reason', '')}（送り先 {tries[0]}）")


def _auth(pk, sk):
    return "Basic " + base64.b64encode(f"{pk}:{sk}".encode()).decode()


def _get_json(url, pk, sk, timeout=20):
    req = urllib.request.Request(url, headers={"Authorization": _auth(pk, sk)})
    with urllib.request.urlopen(req, timeout=timeout) as res:
        return json.loads(res.read().decode())


def _clean_keys(public_key, secret_key):
    pk = (public_key or os.environ.get("LANGFUSE_PUBLIC_KEY") or "").strip().strip("'\"")
    sk = (secret_key or os.environ.get("LANGFUSE_SECRET_KEY") or "").strip().strip("'\"")
    if pk.startswith("sk-lf-") and sk.startswith("pk-lf-"):
        pk, sk = sk, pk
    return pk, sk


def langfuse_whoami(public_key=None, secret_key=None, host=None):
    """キーがどのリージョンの、どのプロジェクトのものかを Langfuse の公開 API（GET /api/public/projects）で調べる。
    ホストを指定していなければ EU・US・日本を順に試す。戻り値: (ベース URL, プロジェクトの一覧)。"""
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
                       "公開キー pk-lf-… と秘密キー sk-lf-… が同じプロジェクトの組か、LANGFUSE_BASE_URL が画面の URL と同じかを確かめてください。")


def send_langfuse_otel(otel, public_key=None, secret_key=None, host=None):
    """公式の OpenTelemetry SDK と OTLP/HTTP（protobuf）の exporter で Langfuse に送る（確実な方法）。
    otel は to_otel() の dict。中の Span を、時刻・親子関係・属性・event・status をそのままにして作り直して送る。
    戻り値: dict（base・project_name・project_id・trace_id・n_spans・url＝Langfuse の画面でその Trace を開く URL）。"""
    from opentelemetry import trace as ot
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor
    from opentelemetry.trace import Status, StatusCode

    pk, sk = _clean_keys(public_key, secret_key)
    base, projects = langfuse_whoami(pk, sk, host)
    exporter = OTLPSpanExporter(endpoint=base + "/api/public/otel/v1/traces",
                                headers={"Authorization": _auth(pk, sk), "x-langfuse-ingestion-version": "4"})
    provider = TracerProvider(resource=Resource.create({"service.name": "minicar-rl-lab"}))
    provider.add_span_processor(BatchSpanProcessor(exporter, max_queue_size=4096, max_export_batch_size=512))
    tracer = provider.get_tracer("minicar.sim", "1.0")

    def val(v):
        return next(iter(v.values())) if v else None

    def attrs(a):
        out = {}
        for kv in a or []:
            x = val(kv["value"])
            out[kv["key"]] = int(x) if "intValue" in kv["value"] else x
        return out

    spans = otel["resourceSpans"][0]["scopeSpans"][0]["spans"]
    by_id, children = {}, {}
    for sp in spans:
        children.setdefault(sp.get("parentSpanId"), []).append(sp)
    root = spans[0]
    made = 0

    def emit(sp, parent_ctx):
        nonlocal made
        span = tracer.start_span(sp["name"], context=parent_ctx, start_time=int(sp["startTimeUnixNano"]),
                                 attributes=attrs(sp.get("attributes")))
        for ev in sp.get("events", []):
            span.add_event(ev["name"], attributes=attrs(ev.get("attributes")), timestamp=int(ev["timeUnixNano"]))
        code = sp.get("status", {}).get("code", 0)
        if code == 2:
            span.set_status(Status(StatusCode.ERROR))
        elif code == 1:
            span.set_status(Status(StatusCode.OK))
        ctx = ot.set_span_in_context(span)
        for ch in children.get(sp["spanId"], []):
            emit(ch, ctx)
        span.end(end_time=int(sp["endTimeUnixNano"]))
        made += 1
        return span

    root_span = emit(root, None)
    provider.force_flush()
    provider.shutdown()
    trace_id = format(root_span.get_span_context().trace_id, "032x")
    proj = projects[0] if projects else {}
    return dict(base=base, project_name=proj.get("name", "?"), project_id=proj.get("id", ""), trace_id=trace_id,
                n_spans=made, url=f"{base}/project/{proj.get('id', '')}/traces/{trace_id}",
                project_url=f"{base}/project/{proj.get('id', '')}")


def langfuse_find_trace(trace_id, public_key=None, secret_key=None, base=None, wait_s=60):
    """送った Trace が Langfuse に入ったかを確かめる。
    Langfuse v4（Cloud は 2026-11-16 から）では GET /api/public/traces/{id} が廃止されたので、
    後継の GET /api/public/v2/observations?traceId=… で、その Trace の observation（Span）を数える。
    取り込みには少し時間がかかるので、最大 wait_s 秒まで 5 秒おきに聞き直す。
    戻り値: dict（ok・count・root_name・message）。エラーでも例外は投げず、ok=False と理由を返す。"""
    import datetime as _dt
    import time as _time
    import urllib.parse as _up
    pk, sk = _clean_keys(public_key, secret_key)
    base = base or langfuse_endpoint().split("/api/")[0]
    now = _dt.datetime.now(_dt.timezone.utc)
    q = _up.urlencode({"traceId": trace_id, "fields": "core,basic", "limit": 1000,
                       "fromStartTime": (now - _dt.timedelta(hours=6)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                       "toStartTime": (now + _dt.timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ")})
    url = f"{base}/api/public/v2/observations?{q}"
    t_end = _time.time() + wait_s
    last = ""
    while True:
        try:
            d = _get_json(url, pk, sk)
            rows = d.get("data", [])
            if rows:
                root = [r for r in rows if not r.get("parentObservationId")]
                return dict(ok=True, count=len(rows), root_name=(root[0].get("name") if root else None),
                            message=f"observation {len(rows)} 個が入っています")
            last = "まだ 0 個"
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code} {e.reason}"
            if e.code in (401, 403, 404, 410):
                return dict(ok=False, count=0, root_name=None, message=f"確認用 API が使えませんでした（{last}）")
        except Exception as e:
            last = str(e)
        if _time.time() > t_end:
            return dict(ok=False, count=0, root_name=None, message=f"{wait_s} 秒待っても見つかりませんでした（{last}）")
        _time.sleep(5)


# ---------------------------------------------------------------- Model Card の限界欄
def limitations(bench, name="RL（PPO）"):  # noqa: C901
    """ベンチの結果（条件 × 方式）から、その方式の「限界」の欄を書く。"""
    base = bench["学習時と同じ"][name]
    lines = []
    for cond, rows in bench.items():
        r = rows.get(name)
        if not r or cond == "学習時と同じ":
            continue
        if r["best_lap"] is None:
            lines.append(f"- **{cond}**：1 周もできなかった（壁接触 {r['contacts']} 回）")
        elif base["best_lap"] and (r["best_lap"] > base["best_lap"] * 1.15 or r["contacts"] > base["contacts"] + 2):
            best_other = min((v["best_lap"] for k, v in rows.items() if v["best_lap"]), default=None)
            lines.append(f"- **{cond}**：ラップ {base['best_lap']:.2f} → {r['best_lap']:.2f} s、壁接触 {r['contacts']} 回"
                         + (f"（この条件の最速は {best_other:.2f} s）" if best_other else ""))
    if not lines:
        lines.append("- 試した条件では大きな崩れは見つからなかった（ほかの条件では未確認）")
    fixed = ["- 簡易 sim（運動学モデル・タイヤは横 G の上限だけ）でしか評価していない。実機では未確認"]
    if name in ("MPC", "MPPI", "手本（Pure Pursuit）"):
        fixed += ["- 中の車のモデル（または速度計画）は「標準の車・舵 100%・横 G 4.41・遅れなし」を想定。実際の車と合わないぶんは毎回の計算し直し（フィードバック）で吸収するだけ",
                  "- 参照線（コースの中心線）とコースの形が分かっている前提"]
        if name != "手本（Pure Pursuit）":
            fixed.append("- 1 回の判断に時間がかかる（" + ("約 1.5 ms" if name == "MPC" else "約 50 ms、128 本 × 1.5 s 先まで先読み") + "）")
    else:
        fixed += ["- 学習は M-05 コース・標準の車・遅れなしの条件だけ。路面や車の個体差・指令の遅れは学習データにない",
                  "- 観測は参照線からの横ずれ・向き・曲率だけ。壁までの距離やほかの車は見ていない",
                  "- 条件が変わったら、データを集め直す／学習し直す必要がある（モデルの数字を 1 つ直す、ができない）"]
    return "\n".join(["**条件を変えたときに崩れたもの（実測）**"] + lines + ["", "**前提（作った側が分かっている限界）**"] + fixed)
