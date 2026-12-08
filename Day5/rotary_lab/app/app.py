# -*- coding: utf-8 -*-
"""ロータリー発電エンジンの台上試験ラボ — 第 5 回「試して、比べる」のデモ。

  pip install -r requirements.txt
  python app.py                 # http://127.0.0.1:7860

一つだけ変える → 記録に残す（MLflow）→ どれが効いた？ → その差は本物か、を
MX-30 Rotary-EV の 8C 型をモデルにした簡易シミュレータで体験します。数値はすべて合成です。
"""
from __future__ import annotations

import html
import json
import uuid
from dataclasses import replace

import gradio as gr
import pandas as pd

import anim
import engine as E
import experiments as X
import glossary as GL
import llm_advisor as LA
import tracing as TR
import surrogate as SG
import viz

OPS = list(E.OPERATING_POINTS)
VERSIONS = E.map_versions()


# ---------------------------------------------------------------- 表示の部品
TIPS = {"燃料消費率 BSFC": "BSFC: " + GL.short("BSFC"), "燃焼重心 CA50": "CA50: " + GL.short("CA50"),
        "制約": "ノック: " + GL.short("ノック") + "\nCOV: " + GL.short("COV") + "\nデポジット: " + GL.short("デポジット"),
        "排気温度・筒内最高圧": "排気温度: " + GL.short("排気温度") + "\n筒内最高圧: " + GL.short("Pmax")}


def cards(r: E.Result | None, base: E.Result | None = None):
    def card(label, value, sub="", tone="", tip=""):
        tip = html.escape(tip or TIPS.get(label.split("（")[0], ""), quote=True)
        return f"<div class='card {tone}' title='{tip}'><div class='lbl'>{label} {'ⓘ' if tip else ''}</div><div class='val'>{value}</div><div class='sub'>{sub}</div></div>"
    if r is None:
        return "<div class='cards'>" + "".join(card(x, "—") for x in ("燃料消費率 BSFC", "燃焼重心 CA50", "制約", "排気温度・筒内圧")) + "</div>"
    d = ""
    if base is not None:
        diff = (base.bsfc_meas - r.bsfc_meas) / base.bsfc_meas * 100
        d = f"基準より {diff:+.2f}%（測定値）"
    good = E.CA50_GOOD[0] <= r.ca50_atdc <= E.CA50_GOOD[1]
    return "<div class='cards'>" + "".join([
        card("燃料消費率 BSFC（測定）", f"{r.bsfc_meas:.1f}", f"g/kWh　{d}"),
        card("燃焼重心 CA50", f"{r.ca50_atdc:.1f}°", "ATDC（特許の目安 10〜30°）", "good" if good else "bad"),
        card("制約", "OK" if r.ok else f"{len(r.violations)} 件違反", " / ".join(r.violations) or "ノック・筒内圧・排気温度・燃焼変動・デポジット",
             "good" if r.ok else "bad"),
        card("排気温度・筒内最高圧", f"{r.exhaust_c:.0f}℃", f"{r.pmax_bar:.0f} bar・COV {r.cov_imep_pct:.1f}%"),
    ]) + "</div>"


def log_df(log):
    if not log:
        return pd.DataFrame(columns=["試験", "変えたもの"])
    cols = ["試験", "変えたもの", "運転点", "点火時期_BTDC", "EGR率_%", "マップ版", "マップrev", "燃焼重心_ATDC", "BSFC_測定",
            "排気温度_C", "筒内最高圧_bar", "COV_%", "制約違反", "seed", "メモ", "時刻"]
    return pd.DataFrame(log)[cols]


# ---------------------------------------------------------------- ① 一つだけ変える
def run_test(op, spark, egr, seed, log, prev, session):
    cur = dict(op=op, spark_btdc=float(spark), egr_pct=float(egr))
    log = list(log or [])
    prev = prev or X.BASELINE
    if not log:
        ch, warn = ["（基準）"], ""
    else:
        ch = X.changed_knobs(prev, cur)
        warn = ""
        if len(ch) >= 2:
            warn = (f"⚠️ 前の試験から **{len(ch)} つ同時に** 変えました（{'・'.join(X.KNOB_LABEL[k] for k in ch)}）。"
                    "燃費が変わっても、どれが効いたのか分かりません。")
        elif not ch:
            warn = "前の試験と同じ条件です。seed だけ違うので、**同じ条件でも測るたびに値が揺れる** ことが分かります。"
        ch = [X.KNOB_LABEL[k] for k in ch] or ["（同じ条件）"]
    r = X.bench_test(cur, int(seed))
    row = X.result_row(len(log) + 1, cur, r, int(seed), "・".join(ch))
    X.mlflow_log(row, session)
    log.append(row)
    base = X.bench_test(X.BASELINE, 0) if log else None
    gif = anim.engine_gif(round(float(spark), 1), round(float(egr), 1), op)
    hl = [k for k in X.KNOBS if k in (X.changed_knobs(prev, cur) if len(log) > 1 else [])]
    md = warn or "✅ 一つだけ変えました。差が出たら、変えたものが原因の候補です。"
    return (log, cur, cards(r, base), gif, anim.parts_figure(E.SPEC_8C, hl), md, log_df(log), viz.log_chart(log),
            int(seed) + 1)


def reset_base():
    b = X.BASELINE
    return b["op"], b["spark_btdc"], b["egr_pct"]


def preview(op, spark, egr):
    """スライダーを動かしたら、試験する前に回転イメージだけ更新する。"""
    return anim.engine_gif(round(float(spark), 1), round(float(egr), 1), op)


def do_sweep(op, spark, egr, seed):
    return viz.sweep_chart(E.SPEC_8C, op, float(egr), X.BASELINE["egr_pct"], float(spark), int(seed))


# ---------------------------------------------------------------- ② どれが効いた？
def which(geo, cr, di, egr, plug):
    df = X.which_helped()
    loo = X.leave_one_out()
    naive = X.naive_singles()
    spec = replace(E.SPEC_13B, geometry="8C" if geo else "13B", compression=11.9 if cr else 10.0, direct_injection=di,
                   cooled_egr=egr, single_plug=plug, name="選んだ仕様")
    b13, bs = E.unit_bsfc(E.SPEC_13B), E.unit_bsfc(spec)
    hl = [k for k, on in (("geometry", geo), ("compression", cr), ("direct_injection", di), ("cooled_egr", egr), ("single_plug", plug)) if on]
    g = lambda k: float(df[df["区分"] == k]["燃費向上_%"].iloc[0])
    spec_d, impr, total = g("仕様差"), g("改良まとめ"), g("全体")
    singles = df[df["区分"] == "改良"]
    s = singles["燃費向上_%"].sum()
    nv = "、".join(f"{k.split(' ')[0]} +{v:.1f}%" for k, v in naive.items())
    md = (f"**選んだ仕様のユニット燃費**: {bs:.1f} g/kWh（13B 相当より **{(b13 / bs - 1) * 100:+.1f}%**）\n\n"
          f"**13B と 8C はそもそもの仕様が違います**（寸法 R・e・幅、排気量 1308 cc と 830 cc）。13B 相当 → 8C 相当の **+{total:.1f}%** のうち、"
          f"**+{spec_d:.1f}%** は改良ではなく **仕様差** によるものです。大きい燃焼室ほど表面積/体積（S/V）が小さく熱が逃げにくいこと、"
          "排気量が大きい 13B は同じ発電出力だと負荷が下がり、ポンプ損失・機械損失の割合が増えることが効いています。"
          f"**仕様差をそろえた基準（8C の寸法に 13B の技術）から比べると、改良 4 つの効果は +{impr:.1f}%** です。\n\n"
          f"改良を 1 つずつ入れた効果の合計は +{s:.1f}%、4 つまとめると +{impr:.1f}% で一致しません。圧縮比を上げるとノックしやすくなり、"
          "直噴や冷却 EGR がそれを抑えるので、**組み合わせて初めて効く** 部分があるからです（交互作用）。\n\n"
          f"仕様差を差し引かずに 13B の寸法のまま改良を 1 つずつ入れると {nv} となり、上の値と違います。"
          "**何を基準にそろえたかで「改良の効果」の数字は変わる** ので、比べるときは基準を書いておきます。\n\n"
          "技報の「ユニット燃費は 13B 型比で最大 25% 向上」は **13B 型と 8C 型というエンジン同士の比較** なので、"
          "寸法・排気量の違い（仕様差）と 4 つの改良の **合計** です。改良だけの効果ではありません。"
          "このシミュレータの数値は合成なので、内訳の % は考え方の例として見てください。")
    best = E.best_setting(spec, E.DEFAULT_OP)          # その仕様で制約を守る最良の点火時期・EGR 率で回す
    gif = anim.engine_gif(round(best.spark_btdc, 1), round(best.egr_pct, 1), E.DEFAULT_OP, spec)
    return viz.which_chart(df), df, loo, md, anim.parts_figure(spec, hl), gif


# ---------------------------------------------------------------- ③ その差は本物か
def compare(a, b, n, seed, sep, log, session):
    if a == b:
        raise gr.Error("違う版を 2 つ選んでください")
    df, st = X.compare_maps(a, b, int(n), int(seed), bool(sep))
    truth = X.true_diff(a, b)
    log = list(log or [])
    rows = X.compare_rows(df, st, a, b, int(seed), bool(sep), len(log) + 1)
    for row in rows:
        X.mlflow_log(row, session)
    log.extend(rows)
    revs = f"`{a}` = rev `{E.map_revision(a)}`、`{b}` = rev `{E.map_revision(b)}`"
    md = (f"### {st['verdict']}\n\n{b} は {a} より **{st['mean']:+.2f}%** 燃費が良い（95% 信頼区間 {st['lo']:+.2f}〜{st['hi']:+.2f}%）。"
          f"　{'同じ日に交互に測った（日の差が打ち消される）' if not sep else '別の日にまとめて測った（日の差が版の差に混ざる）'}\n\n"
          f"比べた版: {revs}（マップファイルの中身のハッシュ。中身が 1 文字でも変われば別の値になる）")
    for v in (a, b):
        bad = X.map_violations(v)
        if bad:
            md += f"\n\n⚠️ **{v} は制約を破っています**（{bad}）。燃費が良くても、このままでは使えません。下の表を見てください。"
    return viz.compare_chart(df, st, a, b), viz.ci_chart(st, truth, a, b), md, log, log_df(log), int(seed) + 1


def redo(a, b, n, sep):
    r = X.redo_many(a, b, int(n), bool(sep), trials=200)
    truth = X.true_diff(a, b)
    c = r["判定"].value_counts()
    md = (f"同じ計画（{int(n)} 回ずつ・{'別の日' if sep else '同じ日に交互'}）の実験を 200 回やり直すと、"
          f"「{b} が良い」と言えたのは **{c.get('b が良い', 0)} 回**、「言えない」は **{c.get('言えない', 0)} 回**、"
          f"逆の結論は **{c.get('a が良い', 0)} 回** でした。1 回の実験の結果は、この山のどこか 1 点にすぎません。")
    return viz.redo_chart(r, truth, a, b), md


def power(a, b):
    return viz.power_chart(X.power_curve(a, b, separate_days=False), X.power_curve(a, b, separate_days=True))


def constraints():
    return pd.concat([X.map_check(v) for v in VERSIONS], ignore_index=True)


# ---------------------------------------------------------------- ⑤ AI サロゲートモデル
SG_KEYS = ("model", "features", "data", "seed")
SG_LABEL = {"model": "モデル", "features": "特徴量", "data": "学習データの版", "seed": "seed"}


def sg_train(model, features, data, seed, margin, op, runs, prev, session):
    cur = dict(model=model, features=features, data=data, seed=int(seed))
    runs = list(runs or [])
    s, row, m, detail, opt = SG.run(model, features, data, int(seed), float(margin) / 100, session)
    runs.append(row)
    if prev:
        ch = [k for k in SG_KEYS if prev[k] != cur[k]]
        if len(ch) >= 2:
            note = (f"⚠️ 前の学習から **{len(ch)} つ同時に** 変えました（{'・'.join(SG_LABEL[k] for k in ch)}）。"
                    "精度が変わっても、どれが効いたのか分かりません。")
        elif not ch:
            note = "前の学習と同じ条件です。"
        else:
            note = f"✅ **{SG_LABEL[ch[0]]}** だけ変えました。"
    else:
        note = "最初の学習が基準になります。次は モデル・特徴量・データの版・seed のどれか一つだけ変えてください。"
    md = (f"{note}\n\n**燃費の予測誤差** RMSE {m['rmse_bsfc']:.2f} g/kWh（平均 {m['mape_bsfc']:.2f}%）。"
          f"台上の計測ばらつきだけで {m['noise_floor']:.2f} g/kWh あるので、これより小さくはなりません。\n\n"
          f"**制約の当たり外れ**: 全体 {m['acc_all']:.1f}%、境界付近（±10%、{m['n_near']} 点）{m['acc_near']:.1f}%。"
          f"本当は違反なのに OK と予測した **見逃し {m['missed']} 点**、空振り {m['false_alarm']} 点。\n\n"
          f"学習データ `{data}` = rev `{SG.data_revision('bench_' + data)}`（{row['学習点数']} 点）、テストデータ rev `{SG.data_revision('test')}`（版によらず同じ）。")
    sp, eg, pb, pv, tb, tv = SG.map_grid(s, op)
    r_opt = opt[opt["運転点"] == op.split(" (")[0]]
    opt_pt = None
    if len(r_opt) and "サロゲートモデルの提案 点火/EGR" in r_opt:
        a_, b_ = r_opt.iloc[0]["サロゲートモデルの提案 点火/EGR"].replace("°", "").replace("%", "").split(" / ")
        opt_pt = (float(a_), float(b_))
    best = E.best_setting(E.SPEC_8C, op)
    fig_map = viz.surrogate_map(sp, eg, pb, pv, tb, tv, opt_pt, (best.spark_btdc, best.egr_pct),
                                f"{op.split(' (')[0]}：AI の燃費予測と制約の境界（余裕 {margin:.0f}%）")
    verdict = ("✅ AI が選んだ点火時期・EGR 率は、台上で確かめても **全運転点で制約 OK**。"
               if row["最適化→台上で制約OK"] == "OK" else
               "❌ AI が選んだ点を台上で確かめたら **制約違反** がありました。最適点は制約の境界ぎりぎりにあるので、"
               "境界付近で予測が外れると違反します。制約の余裕（%）を増やすか、境界付近のデータを増やしてください。")
    verdict += f"　本当の最適との燃費の差（重み付き平均）: **{row['最適との差%']:+.2f}%**"
    return (runs, cur, md, viz.parity_chart(detail, f"{model}・{row['特徴量']}・{data}"), fig_map, opt, verdict,
            pd.DataFrame(runs), viz.runs_chart(runs))


def sg_scen(models, nseeds, session, progress=gr.Progress()):
    if not models:
        return None, "モデルを 1 つ以上選んでください。", None
    lb, runs = SG.scenario_board(list(models), seeds=tuple(range(int(nseeds))), session=session, progress=progress)
    base = lb.iloc[0]["モデル"]
    md = (f"3 つの場面で、seed を {int(nseeds)} 個変えて（毎回学習データも選び直して）比べました。判定は **先頭の {base} を基準に** した差の 95% 区間です"
          "（MLflow の実験 `rotary_surrogate` に `kind=scenario` で記録）。\n\n"
          "見るところ：**物理式だけ** は大筋しか合わず、**ML だけ** は学習していない範囲（外挿）や少ないデータで崩れます。"
          "**物理＋ML** は式で大筋を持っているので、ML が苦手な場面ほど差が出ます。赤い点線（台上のばらつき）より下には、どのモデルも行けません。"
          "なぜこの構成にしたかは `docs/ADR-001_物理＋MLサロゲート.md`。")
    return viz.scenario_chart(lb, runs), md, lb


def sg_board(models, features, data, nseeds, session, progress=gr.Progress()):
    if not models:
        return gr.update(), "モデルを 1 つ以上選んでください。", None
    lb, runs = SG.leaderboard(list(models), features, data, tuple(range(int(nseeds))), session, progress)
    base = lb.iloc[0]["モデル"]
    md = (f"同じ学習データ（`{data}`）・同じ特徴量・同じテストデータで、seed を {int(nseeds)} 個変えて学習し直しました。"
          f"判定は **先頭の {base} を基準に**、差の 95% 区間が 0 をまたがなければ「本物の差」です（MLflow の実験 `rotary_surrogate` にも全部記録）。\n\n"
          "見るところ：アンサンブルは **いつも単体より良いとは限りません**。弱いメンバーを等しく平均すると、一番良い単体に引っ張られずに平均に寄ります。"
          "精度（RMSE）だけでなく、**見逃し（本当は違反なのに OK と予測）** と学習時間も一緒に比べてください。")
    skipped = [f"{m}（{SG.model_available(m)[1]}）" for m in models if not SG.model_available(m)[0]]
    if skipped:
        md += "\n\n⚠️ 使えないので飛ばしたモデル：" + "、".join(skipped)
    return viz.leaderboard_chart(lb, runs), md, lb


def sg_seeds(ma, mb, features, data, session):
    df, st = SG.seed_compare(ma, mb, features, data, session=session)
    md = (f"{ma} − {mb} の RMSE の差: **{st['mean']:+.2f}** g/kWh（95% 信頼区間 {st['lo']:+.2f}〜{st['hi']:+.2f}、seed {st['n']} 個）。"
          f"seed による揺れ（標準偏差）は {ma} が {st['sd_a']:.2f}、{mb} が {st['sd_b']:.2f}。\n\n" +
          ("区間が 0 をまたがないので、**差は seed の揺れより大きい**（本物の差と言ってよさそう）。" if st["lo"] > 0 or st["hi"] < 0
           else "区間が 0 をまたぐので、**この差は seed の揺れの範囲かもしれない**。"))
    return viz.seed_chart(df, ma, mb), md, df


# ---------------------------------------------------------------- ⑥ LLM に次の試験を提案させる
def _save_trace(otel, name="rotary_trace.json"):
    path = f"/tmp/{name}"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(otel, f, ensure_ascii=False, indent=1)
    return path


ADV_KEYS = {"op": "運転点", "advisor": "提案者", "version": "プロンプトの版", "rounds": "提案回数", "seed": "seed"}


def adv_run(op, advisor, version, rounds, seed, send_lf, auto_fb, prev, session):
    cur = dict(op=op, advisor=advisor, version=version if advisor not in LA.FALLBACKS else LA.NO_PROMPT, rounds=int(rounds), seed=int(seed))
    if prev:
        ch = [k for k in ADV_KEYS if prev.get(k) != cur[k]]
        note = (f"⚠️ 前の探索から **{len(ch)} つ同時に** 変えました（{'・'.join(ADV_KEYS[k] for k in ch)}）。結果が変わっても、どれが効いたのか分かりません。\n\n"
                if len(ch) >= 2 else f"✅ **{ADV_KEYS[ch[0]]}** だけ変えました。\n\n" if ch else "前の探索と同じ条件です（LLM の答えの揺れを見られます）。\n\n")
    else:
        note = "最初の探索が基準です。次は 提案者・プロンプトの版・seed などの **どれか一つだけ** 変えてください（提案者の違いも比べる対象です）。\n\n"
    if advisor not in LA.FALLBACKS and not LA.llm_available(advisor):
        note += (f"⚠️ `{advisor}` は呼べません（キーやライブラリが無い）。"
                 + ("自動切り替えで次の呼び先 → 最後はサロゲートモデル任せで提案します。" if auto_fb else "各回サロゲートモデル任せで代わりに提案します。")
                 + "表の「答えた LLM」列を見てください。\n\n")
    ver = LA.NO_PROMPT if advisor in LA.FALLBACKS else version
    logs, hist, sc = LA.campaign(op, advisor, ver, int(rounds), int(seed), auto_fallback=bool(auto_fb))
    LA.log_mlflow(sc, op, session)
    gap = "—（制約を守れた提案が無い）" if sc["gap_pct"] != sc["gap_pct"] else f"**{sc['gap_pct']:+.2f}%**"
    ab = "、".join(f"{k}×{v}" for k, v in sc["answered_by"].items())
    md = (note + f"答えたのは {ab}（切り替え {sc['switched']} 回）。提案 {int(rounds)} 回のうち、台上で **制約違反 {sc['violations']} 回**。"
          f"見つけた最良点と本当の最適（{sc['best_true']:.1f} g/kWh）との燃費の差 {gap}。\n\n"
          "LLM の「予想 BSFC」と「台上 BSFC」がどれだけ違うかも見てください。提案は **必ず台上で確かめる** のが前提です。")
    last = logs.iloc[-1] if len(logs) else None
    prompt = last["_prompt"] if last is not None else ""
    raw = last["_raw"] if last is not None and last["_raw"] else "（LLM を呼んでいないので応答はありません）"
    fig = viz.advisor_path(hist.to_dict("records"), op, f"{op.split(' (')[0]}：{advisor}・{ver} の提案の足跡")
    otel = TR.to_otel(logs, sc, session)
    lf = TR.send_and_check(otel, wait_s=30) if send_lf else "Trace を JSON で保存しました（「🔭 Langfuse に送る」で送れます）。"
    return (md, fig, logs[[c for c in logs.columns if not c.startswith("_")]], prompt or "（LLM 以外の提案者はプロンプトを使いません）", raw,
            otel, _save_trace(otel), lf, cur)


def adv_send(otel):
    if not otel:
        return "先に「💡 提案させる」を実行してください。"
    return TR.send_and_check(otel, wait_s=30)


def adv_compare(op, advisors, versions, rounds, nseeds, table, send_lf, session):
    if not advisors or not versions:
        return gr.update(), "提案者とプロンプト版を 1 つ以上選んでください。", table
    otels = []
    df, skipped = LA.compare(op, list(advisors), list(versions), int(rounds), tuple(range(int(nseeds))), session,
                             on_done=lambda lg, sc: otels.append(TR.to_otel(lg, sc, session)) if send_lf else None)
    if not len(df):
        return gr.update(), f"API キーが無いので {'・'.join(skipped)} は比べられません。「サロゲートモデル任せ」「ランダム」も選んでください。", table
    df.insert(0, "運転点", op.split(" (")[0])
    table = pd.concat([table, df], ignore_index=True) if isinstance(table, pd.DataFrame) and len(table) else df
    md = ("同じ初期 3 点・同じ提案回数で比べています。**変えたのは提案者かプロンプト版のどちらか一つだけ** になるように見比べてください。"
          f"seed {int(nseeds)} 個の平均です。1 回だけの勝ち負けは台上のばらつきや LLM の気まぐれかもしれないので、seed を増やして確かめます。"
          "比べるときは自動切り替えを止めているので、失敗した回はサロゲートモデル任せになり「切り替え回数」に出ます（切り替えが多い行は、その提案者の実力ではありません）。"
          "（MLflow の実験 `rotary_llm_advisor` にも記録）")
    if skipped:
        md = f"⚠️ API キーが無いので {'・'.join(skipped)} は外しました。\n\n" + md
    if send_lf and otels:
        rep = [TR.send_and_check(o, wait_s=0) for o in otels[:-1]] + [TR.send_and_check(otels[-1], wait_s=30)]
        ok = sum(r.startswith("送りました") for r in rep)
        md += f"\n\n🔭 Langfuse：探索 {len(otels)} 本のうち {ok} 本を Trace として送りました（score：燃費改善幅・最適との差・制約違反回数）。\n\n" + rep[-1]
    return viz.advisor_compare_chart(df), md, table


# ---------------------------------------------------------------- ④ 実験ノート
def notebook(log, session):
    df = log_df(log)
    path = "/tmp/rotary_experiments.csv"
    df.to_csv(path, index=False, encoding="utf-8-sig")
    ml = X.mlflow_runs(session)
    st = (f"MLflow に **{len(ml)} 件** 記録されています（実験名 `rotary_bench_lab`、このセッションの分）。"
          if X.MLFLOW else "MLflow が入っていないので、画面の表だけに残しています（`pip install mlflow` で有効）。")
    return df, path, ml, st


SG_AVAIL = ("TabPFN は表データ用の基盤モデルで、学習せずに少ないデータから予測し、不確かさも出せます。重みのダウンロードに Prior Labs のトークン "
            "`TABPFN_TOKEN` が要り、CPU では重いので **GPU ランタイム推奨**（CPU では推定器の数を 2 に減らして動かします）。"
            + ("" if SG.model_available("TabPFN（表データの基盤モデル・不確かさ付き）")[0] else
               f"今は使えないので一覧から外しています（{SG.model_available('TabPFN（表データの基盤モデル・不確かさ付き）')[1]}）。")
            + "スタッキングは 5 分割で学習し直すので 1 回 1 分ほどかかります。")


# ---------------------------------------------------------------- 画面
CSS = """
.gradio-container {max-width: 1320px !important}
#hero {padding: 22px 26px; border-radius: 18px; background: linear-gradient(120deg,#1b1f2b 0%,#1f2a3a 55%,#3a1f1a 100%);
       border: 1px solid #2f3445}
#hero h1 {margin: 0; font-size: 30px; color: #fff}
#hero p {margin: 6px 0 0; color: #c9cdd8}
#hero .tag {display:inline-block; margin-right:6px; padding:2px 10px; border-radius:99px; background:#ff8a3d22;
            color:#ffb07a; font-size:12px; border:1px solid #ff8a3d55}
.cards {display:grid; grid-template-columns: repeat(4, 1fr); gap:10px}
@media (max-width: 800px) {.cards {grid-template-columns: repeat(2, 1fr)}}
.card {padding:12px 14px; border-radius:14px; background:#171a23; border:1px solid #2a2f3d}
.card .lbl {font-size:12px; color:#8a90a2} .card .val {font-size:24px; font-weight:700; color:#fff}
.card .sub {font-size:12px; color:#8a90a2} .card.bad {border-color:#ff4d6d88} .card.bad .val {color:#ff6f8a}
.card.good .val {color:#3ddc97}
"""
FORCE_DARK = """() => { document.body.classList.add("dark"); document.documentElement.style.colorScheme = "dark"; }"""

HERO = """<div id='hero'><span class='tag'>一つだけ変える</span><span class='tag'>記録に残す（MLflow）</span>
<span class='tag'>版を固定</span><span class='tag'>その差は本物か</span><span class='tag'>制約を守って比べる</span><span class='tag'>AI サロゲートモデル</span><span class='tag'>LLM が次の試験を提案</span>
<h1>🔺 ロータリー発電エンジンの台上試験ラボ</h1>
<p>MX-30 Rotary-EV の 8C 型をモデルにした簡易シミュレータで、点火時期・EGR 率・点火マップの版を変えて燃費を比べます。
考え方は特開2023-078856（EGR 率に応じて点火を進角し、燃焼重心を ATDC 10〜30° に置く）とマツダ技報 No.40 から。数値はすべて合成です。</p></div>"""

SOURCES = """
### 出典と、このデモでの使い方

| 資料 | 使ったところ |
|---|---|
| [マツダ技報 No.40（2023）新型ロータリーエンジン 8C 型の燃焼技術](https://origin.wwwmazdacom.mazda.com/globalassets/en/assets/innovation/technology/gihou/2023/files/2023_no010.pdf) | 13B → 8C の 4 つの違い（圧縮比 10.0→11.9・直噴・冷却 EGR・点火プラグ L 側 1 本）、「ユニット燃費は 13B 型比で最大 25% 向上」 |
| [マツダ技報 No.40（2023）新型ロータリーエンジン 8C 型の開発（構造系技術）](https://www.mazda.com/globalassets/ja/assets/innovation/technology/gihou/2023/files/2023_no011.pdf) | 寸法（13B: R=105, e=15 / 8C: R=120, e=17.5 mm）を回転アニメーションに使用。発電専用の運転マップ |
| [特開2023-078856（特許7750057）ロータリーエンジン](https://patents.google.com/patent/JP2023078856A/ja) | 点火は BTDC 55° 以内、EGR 率が高いほど点火を進角して燃焼重心を ATDC 10〜30° に置く。L 側を長くしたリセス |
| [国交省 リコール届出 RX-8（平成28年10月27日、燃料タンクのポンプリング）](https://www.mlit.go.jp/common/001150190.pdf)・[同（平成29年6月1日、燃料ポンプ）](https://www.mlit.go.jp/common/001186891.pdf) | エンジンや排気管の熱で樹脂部品が劣化 → **排気温度の上限** を制約にした |
| [ディーゼル車のリコール（2018年2月1日届出、Car Watch）](https://car.watch.impress.co.jp/docs/news/1104339.html) | 燃焼異常で燃焼圧力が上がりエンジン破損のおそれ／低速走行で煤が堆積 → **筒内最高圧の上限** と **低負荷での EGR 上限（デポジット）** を制約にした |

制約の値（筒内最高圧 75 bar・排気温度 850℃・COV 5%・低負荷 EGR 22%）はこのデモ用に決めた架空の値です。リコールは「なぜこういう制約があるのか」の例として挙げています。
"""

PARTS_MD = """**図の見かた**　ローターは反時計回り。シャフトが 3 回転するとローターが 1 回転し、3 つの燃焼室がそれぞれ
吸気（青）→ 圧縮（水色）→ 燃焼・膨張（黄〜赤）→ 排気（灰）を 1 回ずつ行います。アニメは水色の 1 室を追いかけます。

| さわるもの | エンジンのどこ？ |
|---|---|
| 点火時期 | 下の **点火プラグ（L 側）** が火花を飛ばすタイミング。早いほど燃焼重心が上死点に近づく |
| EGR 率 | 排気ポートから吸気ポートへ戻す **冷却 EGR**（紫の通路と粒）。増やすと着火遅れが長くなる |
| 運転点 | **エキセントリックシャフト** の回転数と負荷（発電機が要求する出力） |
| マップの版 | 運転点・EGR 率ごとに点火時期を決める表（ECU の中のデータ） |
"""

with gr.Blocks(title="ロータリー発電エンジンの台上試験ラボ") as demo:
    log_state = gr.State([])
    prev_state = gr.State(None)
    session = gr.State(lambda: uuid.uuid4().hex[:8])
    sg_runs_state = gr.State([])
    sg_prev = gr.State(None)
    gr.HTML(HERO)
    gr.Markdown(GL.QUICK)
    with gr.Tabs():
        # ------------------------------------------------ ①
        with gr.Tab("① 一つだけ変える"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=1, min_width=300):
                    gr.Markdown("#### 条件（どれか一つだけ変えて「試験する」）")
                    op = gr.Radio(OPS, value=E.DEFAULT_OP, label="運転点", info=GL.short("運転点"))
                    spark = gr.Slider(0, 55, value=X.BASELINE["spark_btdc"], step=0.5, label="点火時期 [deg BTDC]（特許: 55° 以内）", info="火花を飛ばすタイミング。BTDC＝圧縮がいちばん高まる瞬間（上死点）より何度前か。大きいほど早い")
                    egr = gr.Slider(0, 30, value=X.BASELINE["egr_pct"], step=1, label="冷却 EGR 率 [%]", info="EGR＝排気を冷やして吸気に戻すこと。燃費は良くなるが着火が遅れ、燃焼が不安定になりやすい")
                    seed = gr.Number(value=1, precision=0, label="seed（計測のばらつき。試験ごとに自動で +1）")
                    with gr.Row():
                        test_btn = gr.Button("🧪 試験する", variant="primary")
                        base_btn = gr.Button("↩ 基準に戻す", size="sm")
                    warn = gr.Markdown("最初の試験が **基準（ベースライン）** になります。まず何も変えずに 1 回試験してください。")
                    gr.Markdown(PARTS_MD)
                with gr.Column(scale=2):
                    card_html = gr.HTML(cards(None))
                    gif = gr.HTML(anim.engine_gif(X.BASELINE["spark_btdc"], X.BASELINE["egr_pct"], E.DEFAULT_OP))
                    parts = gr.Plot(anim.parts_figure(E.SPEC_8C), label="部位の説明図（黄色＝前の試験から変えたところ）")
            with gr.Row():
                sweep_btn = gr.Button("📈 点火時期を振ってみる（今の EGR 率 と 基準の EGR 率）")
            sweep_plot = gr.Plot()
            gr.Markdown("EGR 率を上げると、燃費が一番良くなる点火時期が **右（早い側）にずれます**。特許の「EGR 率が高いほど点火を進角する」"
                        "はこれのこと。点火時期と EGR 率は **交互作用** があるので、片方だけ最適化しても最良にはなりません。"
                        "点線は制約違反（早すぎ＝ノック・筒内圧、遅すぎ＝排気温度）。")
            log_plot = gr.Plot()
            log_table = gr.Dataframe(interactive=False, wrap=True)
        # ------------------------------------------------ ②
        with gr.Tab("② どれが効いた？（13B → 8C）"):
            gr.Markdown("技報では 8C 型のユニット燃費は 13B 型比で最大 25% 向上しました。ただし 13B と 8C は **そもそもの仕様（寸法・排気量）が違う** ので、"
                        "この差は「仕様差」と「4 つの改良」の合計です。**まず仕様差を差し引き**（8C の寸法に 13B の技術をのせた基準をつくる）、"
                        "そこから改良を一つずつ入れて、どれが効いたのかを確かめます。\n\n"
                        "そろえる条件：どの仕様も **同じ発電出力**（同じ回転数・同じ kW）の 3 運転点で比べます（使われ方の違いを差し引く）。"
                        "点火時期と EGR 率は各仕様で **制約を守る範囲で最適に合わせてから** 比べます（合わせずに比べると、仕様の差ではなく合わせ方の差を見てしまう）。")
            with gr.Row():
                geo = gr.Checkbox(True, label="寸法・排気量 13B → 8C（仕様差）", info="R105・e15・幅80・2 ローター 1308 cc → R120・e17.5・幅76・1 ローター 830 cc。改良ではない")
                cr = gr.Checkbox(True, label="圧縮比 10.0 → 11.9", info="高いほど効率が上がるがノックしやすい")
                di = gr.Checkbox(True, label="ポート噴射 → 直噴", info="燃焼室に直接噴いて中を冷やし、ノックを抑える")
                ce = gr.Checkbox(True, label="冷却 EGR を追加", info="排気を冷やして戻し、燃焼温度と損失を下げる")
                sp1 = gr.Checkbox(True, label="点火プラグ 2 本 → L 側 1 本", info="燃え広がりを 1 段にして燃焼期間を短くする")
                which_btn = gr.Button("🔍 比べる", variant="primary")
            which_md = gr.Markdown()
            with gr.Row():
                which_plot = gr.Plot()
                which_parts = gr.Plot(label="選んだ仕様の断面（黄色＝13B から変えたところ）")
            which_gif = gr.HTML()
            with gr.Row():
                which_tbl = gr.Dataframe(interactive=False, wrap=True, label="仕様差と改良に分けた内訳（「比べる相手」からの燃費向上）")
                loo_tbl = gr.Dataframe(interactive=False, label="8C 相当から 1 つずつ戻した")
        # ------------------------------------------------ ③
        with gr.Tab("③ その差は本物か（マップの版）"):
            gr.Markdown("点火マップ v1.1 は v1.0 より燃費が良い…と言われています。台上試験には計測のばらつき（約 0.5%）と、"
                        "日による差（約 0.8%）があります。**何回、どう測れば「良くなった」と言えるか** を試します。")
            with gr.Row():
                va = gr.Dropdown(VERSIONS, value="v1.0", label="比べる版 a（基準）")
                vb = gr.Dropdown(VERSIONS, value="v1.1", label="比べる版 b（新しい版）")
                nrep = gr.Slider(1, 12, value=3, step=1, label="1 つの版あたりの試験回数")
                cseed = gr.Number(value=1, precision=0, label="seed")
                sep = gr.Checkbox(False, label="別の日にまとめて測る（a は 1 日目、b は 2 日目）")
            with gr.Row():
                cmp_btn = gr.Button("🧪 測って比べる", variant="primary")
                redo_btn = gr.Button("🔁 同じ実験を 200 回やり直す")
                pow_btn = gr.Button("📈 回数を変えると？")
            cmp_md = gr.Markdown()
            with gr.Row():
                cmp_plot = gr.Plot()
                ci_plot = gr.Plot()
            redo_md = gr.Markdown()
            redo_plot = gr.Plot()
            pow_plot = gr.Plot()
            gr.Markdown("#### 燃費だけで比べていい？ 版ごとの制約チェック（真値）\n"
                        "v1.2 は燃費だけ見ると一番良いのに、高出力でノックと筒内圧、低出力で EGR のデポジット制約を破っています。"
                        "**制約を守ったうえで** 比べないと、量産では使えない版を選んでしまいます。")
            cons_tbl = gr.Dataframe(constraints(), interactive=False, wrap=True)
        # ------------------------------------------------ ④
        with gr.Tab("④ 実験ノート（MLflow）"):
            gr.Markdown("①・③ の試験は 1 回ずつ、**条件・マップの版と revision・seed・コードの版・指標・制約違反** を残しています。"
                        "「何を変えて、何が変わったか」を後から並べて見られます。")
            nb_btn = gr.Button("🔄 最新にする", variant="primary")
            nb_status = gr.Markdown()
            nb_tbl = gr.Dataframe(interactive=False, wrap=True, label="このセッションの試験")
            nb_file = gr.File(label="CSV でダウンロード")
            ml_tbl = gr.Dataframe(interactive=False, wrap=True, label="MLflow の記録（mlflow.search_runs）")
        # ------------------------------------------------ ⑤
        with gr.Tab("⑤ AI サロゲートモデル"):
            gr.Markdown("台上試験のデータから、**燃費と制約値（ノック・筒内最高圧・排気温度・燃焼変動）を予測する AI（サロゲートモデル）** を作ります。"
                        "台上試験は 1 点に何十分もかかりますが、サロゲートモデルなら一瞬で何千点も予測できるので、点火時期 × EGR 率の最適値を探すのに使えます。"
                        "ただし **最後は台上で確かめる**。ここでも、モデル・特徴量・学習データの版・seed のうち **一つだけ** 変えて比べます。")
            with gr.Row(equal_height=False):
                with gr.Column(scale=1, min_width=300):
                    sg_model = gr.Dropdown(SG.available_models(), value="ランダムフォレスト", label="モデル",
                                           info="灰＝従来（比べる基準）、LightGBM・CatBoost・TabPFN＝新しいライブラリ、アンサンブル＝複数を組み合わせ")
                    sg_feat = gr.Radio(list(SG.FEATURES), value=list(SG.FEATURES)[0], label="特徴量")
                    sg_data = gr.Radio(SG.DATA_VERSIONS, value="v1", label="学習データの版（v1: ランダム 240 点 / v2: v1 ＋ 運転点まわり 160 点）")
                    sg_seed = gr.Number(value=0, precision=0, label="seed（モデルの乱数）")
                    sg_margin = gr.Slider(0, 15, value=0, step=1, label="最適化で制約に持たせる余裕 [%]")
                    sg_op = gr.Radio(OPS, value=E.DEFAULT_OP, label="地図を描く運転点")
                    sg_btn = gr.Button("🤖 学習して評価 → AI で最適化 → 台上で確かめる", variant="primary")
                    sg_md = gr.Markdown()
                with gr.Column(scale=2):
                    sg_verdict = gr.Markdown()
                    sg_map = gr.Plot()
                    sg_opt = gr.Dataframe(interactive=False, wrap=True, label="AI の提案を台上で確かめた結果")
            sg_parity = gr.Plot()
            sg_runs_plot = gr.Plot()
            sg_runs = gr.Dataframe(interactive=False, wrap=True, label="学習の記録（MLflow の実験 rotary_surrogate にも残る）")
            gr.Markdown("#### 単体 vs アンサンブル：seed を変えても差は本物か（MLflow に記録）\n" + SG_AVAIL)
            with gr.Row():
                sg_board_models = gr.CheckboxGroup(SG.available_models(), value=[m for m in SG.BOARD_DEFAULT if m in SG.available_models()],
                                                   label="比べるモデル（先頭が基準）")
                with gr.Column(scale=0, min_width=220):
                    sg_board_seeds = gr.Slider(2, 5, value=3, step=1, label="seed の数")
                    sg_board_btn = gr.Button("🏁 まとめて比べる（数分）", variant="primary")
            sg_board_md = gr.Markdown()
            sg_board_plot = gr.Plot()
            sg_board_tbl = gr.Dataframe(interactive=False, wrap=True)
            gr.Markdown("#### 物理＋ML（グレーボックス）：物理の式で大筋、ML はずれだけ\n"
                        "教科書レベルの式（オットーサイクル効率・燃焼重心のずれ・冷却／ポンプ／機械損失、ノック・筒内圧・排気温度・COV のざっくり式。"
                        "`physics.py`）で大筋を出し、ML は台上とのずれだけを学びます。**通常・少データ（40 点）・外挿（高出力を学習しない）** の 3 つの場面で比べます。")
            with gr.Row():
                sg_scen_models = gr.CheckboxGroup([m for m in SG.SCENARIO_DEFAULT + ["ランダムフォレスト", "LightGBM"] if m in SG.available_models()],
                                                  value=[m for m in SG.SCENARIO_DEFAULT if m in SG.available_models()], label="比べるモデル（先頭が基準）")
                with gr.Column(scale=0, min_width=220):
                    sg_scen_seeds = gr.Slider(2, 5, value=5, step=1, label="seed の数")
                    sg_scen_btn = gr.Button("🧩 場面ごとに比べる（1〜2 分）", variant="primary")
            sg_scen_md = gr.Markdown()
            sg_scen_plot = gr.Plot()
            sg_scen_tbl = gr.Dataframe(interactive=False, wrap=True)
            gr.Markdown("#### その精度差は本物か（seed を 5 つ変えて学習し直す）")
            with gr.Row():
                sg_ma = gr.Dropdown(SG.available_models(), value="ランダムフォレスト", label="モデル a")
                sg_mb = gr.Dropdown(SG.available_models(), value="勾配ブースティング", label="モデル b")
                sg_seed_btn = gr.Button("🎲 seed を変えて比べる（1 分ほど）")
            sg_seed_md = gr.Markdown()
            with gr.Row():
                sg_seed_plot = gr.Plot()
                sg_seed_tbl = gr.Dataframe(interactive=False, wrap=True)
        # ------------------------------------------------ ⑥
        with gr.Tab("⑥ LLM に次の試験を提案させる"):
            gr.Markdown("これまでの台上試験の結果（と、プロンプトの版によっては制約・特許の知識・⑤ のサロゲートモデルの予測と不確かさ）を LLM に渡し、"
                        "**次に試す点火時期 × EGR 率と、その理由** を提案させます。提案は台上（シミュレータ）で確かめ、結果を足してまた提案させます。"
                        "どの提案者も **同じ初期 3 点から、同じ回数** だけ提案させて、少ない試験で最適に近づけたか・危ない試験をしなかったかで比べます。")
            adv_key = gr.Markdown(LA.key_status())
            with gr.Row(equal_height=False):
                with gr.Column(scale=1, min_width=300):
                    adv_op = gr.Radio(OPS, value=E.DEFAULT_OP, label="運転点", info=GL.short("運転点"))
                    adv_who = gr.Dropdown(LA.MODEL_CHOICES + LA.FALLBACKS, allow_custom_value=True,
                                          value=LA.DEFAULT_MODEL if LA.api_llm_available() else LA.FALLBACKS[0],
                                          label="提案者（Gemini・Claude・ローカル LLM・Hugging Face・LLM を使わない基準。モデル名は書き換え可）",
                                          info="local:〜 は Colab の中で transformers で動かす小さなモデル（キー不要・初回はダウンロードに数分）。ollama:〜 は Ollama を呼ぶ")
                    adv_ver = gr.Radio(list(LA.PROMPTS), value=list(LA.PROMPTS)[2], label="プロンプトの版（LLM のときだけ効く）")
                    adv_rounds = gr.Slider(1, 8, value=5, step=1, label="提案させる回数")
                    adv_auto = gr.Checkbox(True, label="失敗・タイムアウトなら自動で切り替える（Gemini → Claude → ローカル → サロゲートモデル任せ）")
                    adv_seed = gr.Number(value=0, precision=0, label="seed（台上のばらつき）")
                    adv_btn = gr.Button("💡 提案させる → 台上で確かめる、を繰り返す", variant="primary")
                    adv_md = gr.Markdown()
                with gr.Column(scale=2):
                    adv_plot = gr.Plot()
            adv_tbl = gr.Dataframe(interactive=False, wrap=True, label="提案と台上の結果")
            with gr.Accordion("🔭 Langfuse で見る（任意）：1 回の探索 = 1 Trace、提案 1 回 = 1 Span、score＝燃費改善幅・最適との差・制約違反回数", open=False):
                gr.Markdown(TR.status_md() + "\n\nTrace の tags にプロンプト版（v1・v2・v3）と提案者が入るので、Langfuse の画面で版ごとに絞り込んで score を比べられます。"
                            "サロゲートモデルの比較は ⑤ の MLflow に残します。")
                with gr.Row():
                    adv_lf_auto = gr.Checkbox(TR.available(), label="提案させるたびに自動で送る")
                    adv_lf_btn = gr.Button("🔭 いまの探索を Langfuse に送る")
                adv_lf_md = gr.Markdown()
                adv_trace_file = gr.File(label="Trace（OpenTelemetry の JSON）")
            adv_otel = gr.State(None)
            adv_prev = gr.State(None)
            with gr.Accordion("最後の回に LLM へ渡したプロンプトと、LLM の生の応答", open=False):
                with gr.Row():
                    adv_prompt = gr.Textbox(lines=18, label="プロンプト", buttons=["copy"])
                    adv_raw = gr.Textbox(lines=18, label="LLM の応答", buttons=["copy"])
            gr.Markdown("#### プロンプトの版・モデルを変えたときの提案の良し悪しを比べる")
            with gr.Row():
                adv_whos = gr.Dropdown(LA.MODEL_CHOICES + LA.FALLBACKS, multiselect=True, allow_custom_value=True,
                                       value=([LA.DEFAULT_MODEL] if LA.api_llm_available() else []) + LA.FALLBACKS, label="提案者（複数可）")
                adv_vers = gr.CheckboxGroup(list(LA.PROMPTS), value=list(LA.PROMPTS), label="プロンプトの版（複数可）")
                adv_nseed = gr.Slider(1, 5, value=2, step=1, label="seed の数")
            adv_lf_cmp = gr.Checkbox(TR.available(), label="比べた探索も 1 本ずつ Langfuse に送る（キーがあるときだけ）")
            adv_cmp_btn = gr.Button("⚖️ 総当たりで比べる（LLM は 版 × seed × 回数 だけ呼ぶので数分かかることがあります）")
            adv_cmp_md = gr.Markdown()
            adv_cmp_plot = gr.Plot()
            adv_cmp_tbl = gr.Dataframe(interactive=False, wrap=True, label="比べた記録（このセッション）")
        with gr.Tab("📖 用語集"):
            gr.Markdown("パワートレイン以外の方向けに、このデモに出てくる用語をまとめました。右端は他の分野にたとえた言い方です。"
                        "結果カードの ⓘ にマウスを載せても説明が出ます。\n\n" + GL.markdown())
        with gr.Tab("出典・制約の由来"):
            gr.Markdown(SOURCES)

    test_btn.click(run_test, [op, spark, egr, seed, log_state, prev_state, session],
                   [log_state, prev_state, card_html, gif, parts, warn, log_table, log_plot, seed])
    base_btn.click(reset_base, None, [op, spark, egr])
    for comp in (spark, egr):
        comp.release(preview, [op, spark, egr], gif)
    op.change(preview, [op, spark, egr], gif)
    sweep_btn.click(do_sweep, [op, spark, egr, seed], sweep_plot)
    which_btn.click(which, [geo, cr, di, ce, sp1], [which_plot, which_tbl, loo_tbl, which_md, which_parts, which_gif])
    cmp_btn.click(compare, [va, vb, nrep, cseed, sep, log_state, session], [cmp_plot, ci_plot, cmp_md, log_state, log_table, cseed])
    redo_btn.click(redo, [va, vb, nrep, sep], [redo_plot, redo_md])
    pow_btn.click(power, [va, vb], pow_plot)
    sg_btn.click(sg_train, [sg_model, sg_feat, sg_data, sg_seed, sg_margin, sg_op, sg_runs_state, sg_prev, session],
                 [sg_runs_state, sg_prev, sg_md, sg_parity, sg_map, sg_opt, sg_verdict, sg_runs, sg_runs_plot])
    sg_board_btn.click(sg_board, [sg_board_models, sg_feat, sg_data, sg_board_seeds, session], [sg_board_plot, sg_board_md, sg_board_tbl])
    sg_scen_btn.click(sg_scen, [sg_scen_models, sg_scen_seeds, session], [sg_scen_plot, sg_scen_md, sg_scen_tbl])
    sg_seed_btn.click(sg_seeds, [sg_ma, sg_mb, sg_feat, sg_data, session], [sg_seed_plot, sg_seed_md, sg_seed_tbl])
    adv_btn.click(adv_run, [adv_op, adv_who, adv_ver, adv_rounds, adv_seed, adv_lf_auto, adv_auto, adv_prev, session],
                  [adv_md, adv_plot, adv_tbl, adv_prompt, adv_raw, adv_otel, adv_trace_file, adv_lf_md, adv_prev])
    adv_lf_btn.click(adv_send, adv_otel, adv_lf_md)
    adv_cmp_btn.click(adv_compare, [adv_op, adv_whos, adv_vers, adv_rounds, adv_nseed, adv_cmp_tbl, adv_lf_cmp, session],
                      [adv_cmp_plot, adv_cmp_md, adv_cmp_tbl])
    nb_btn.click(notebook, [log_state, session], [nb_tbl, nb_file, ml_tbl, nb_status])

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft(primary_hue="orange", neutral_hue="slate"), css=CSS, js=FORCE_DARK)
