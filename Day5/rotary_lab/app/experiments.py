# -*- coding: utf-8 -*-
"""台上試験の「実験」と「記録」：一つだけ変える・どれが効いた？・その差は本物か・MLflow への記録。"""
from __future__ import annotations

import math
import os
import platform
import time
from dataclasses import asdict, replace

import numpy as np
import pandas as pd

import engine as E

CODE_VERSION = "demo_rotary 1.0"
DAY_SD = 0.008            # 日による差（気温・湿度・燃料ロット・計測器の校正）。別の日に測ると全体が約 0.8% ずれる
KNOBS = ("op", "spark_btdc", "egr_pct")
KNOB_LABEL = {"op": "運転点", "spark_btdc": "点火時期", "egr_pct": "EGR 率"}

# ------------------------------------------------------------------ MLflow（無くても動く）
# 記録の DB はアプリのフォルダの外（Colab では /content/mlflow_rotary/）に置く。アプリのフォルダは最初のセルを
# やり直すと消して展開し直すので、そこに DB があると、開いたままの接続が「attempt to write a readonly database」になる。
def _default_tracking_uri():
    if os.environ.get("MLFLOW_TRACKING_URI"):
        return os.environ["MLFLOW_TRACKING_URI"]
    import tempfile
    for d in ("/content/mlflow_rotary", os.path.join(os.getcwd(), "mlruns_db"), os.path.join(tempfile.gettempdir(), "mlflow_rotary")):
        try:
            os.makedirs(d, exist_ok=True)
            t = os.path.join(d, ".write_test")
            open(t, "w").close()
            os.remove(t)
            return "sqlite:///" + os.path.join(d, "mlflow.db")
        except OSError:
            continue
    return "sqlite:///mlflow.db"


def disable_mlflow(reason):
    """書き込めないなどで MLflow が使えなくなったら、警告を 1 回だけ出して MLflow なしで続ける。"""
    global MLFLOW
    if MLFLOW:
        msg = str(reason)
        why = "記録の DB に書き込めません（attempt to write a readonly database）" if "readonly" in msg else msg.splitlines()[0][:160]
        print(f"⚠️ MLflow に記録できないので、ここからは MLflow なしで続けます（結果の表とグラフはそのまま出ます）: {why}")
        print("   直すには「ランタイム → セッションを再起動」してから、上から実行し直してください。")
    MLFLOW = False


try:
    import logging

    import mlflow

    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    logging.getLogger("mlflow.store.db.utils").setLevel(logging.CRITICAL)   # DB エラーの長いトレースバックを画面に流さない
    TRACKING_URI = _default_tracking_uri()
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment("rotary_bench_lab")
    MLFLOW = True
except Exception as _e:  # pragma: no cover
    MLFLOW = False
    TRACKING_URI = ""


def mlflow_log(row: dict, session: str = ""):
    """1 回の試験を MLflow の 1 run として残す（パラメータ・指標・タグ）。失敗しても画面は止めない。"""
    if not MLFLOW:
        return None
    try:
        with mlflow.start_run(run_name=row.get("試験", "")) as run:
            # MLflow のキーは英数字・記号の一部だけ使えるので、英語名に置き換えて残す
            pmap = {"spec": "仕様", "operating_point": "運転点", "spark_btdc": "点火時期_BTDC", "egr_pct": "EGR率_%",
                    "map_version": "マップ版", "seed": "seed"}
            mlflow.log_params({k: row[v] for k, v in pmap.items() if row.get(v) not in (None, "")})
            mmap = {"bsfc_meas": "BSFC_測定", "ca50_atdc": "燃焼重心_ATDC", "cov_imep_pct": "COV_%", "exhaust_c": "排気温度_C",
                    "pmax_bar": "筒内最高圧_bar"}
            mlflow.log_metrics({k: float(row[v]) for k, v in mmap.items() if row.get(v) is not None})
            mlflow.set_tags({"code_version": CODE_VERSION, "session": session, "python": platform.python_version(),
                             "map_revision": row.get("マップrev", ""), "changed": row.get("変えたもの", ""),
                             "violations": row.get("制約違反", "")})
            return run.info.run_id
    except Exception as e:
        disable_mlflow(e)
        return None


def runs_table(experiment: str, cols=None, hint=""):
    """MLflow の実験の run を表にする。実験が無い・run が 0 件・列が無いときも止めずに、案内を出して空の表を返す。"""
    if not MLFLOW:
        print("MLflow が使えないので表示できません（入っていない、または記録の DB に書き込めない。後者は「ランタイム → セッションを再起動」で直ります）。")
        return pd.DataFrame()
    try:
        df = mlflow.search_runs(experiment_names=[experiment])
    except Exception as e:
        print(f"実験 '{experiment}' を読めませんでした（{e}）。{hint}")
        return pd.DataFrame()
    if df is None or len(df) == 0:
        print(f"実験 '{experiment}' にはまだ記録がありません。{hint}")
        return pd.DataFrame()
    if cols:
        missing = [c for c in cols if c not in df.columns]
        if missing:
            print(f"（この記録には無い列を飛ばしました: {', '.join(missing)}）")
        df = df[[c for c in cols if c in df.columns]]
    return df


def mlflow_runs(session: str = "") -> pd.DataFrame:
    if not MLFLOW:
        return pd.DataFrame()
    try:
        df = mlflow.search_runs(experiment_names=["rotary_bench_lab"],
                                filter_string=f"tags.session = '{session}'" if session else "")
        keep = [c for c in df.columns if c.startswith(("params.", "metrics.", "tags.code", "tags.map")) or c in ("run_id", "start_time")]
        return df[keep]
    except Exception:
        return pd.DataFrame()


# ------------------------------------------------------------------ ① 一つだけ変える
BASELINE = dict(op=E.DEFAULT_OP, spark_btdc=15.0, egr_pct=0.0)


def changed_knobs(prev: dict, cur: dict):
    out = []
    for k in KNOBS:
        a, b = prev[k], cur[k]
        if (isinstance(a, float) or isinstance(b, float)) and abs(float(a) - float(b)) < 1e-9:
            continue
        if a != b:
            out.append(k)
    return out


def bench_test(cur: dict, seed: int, spec: E.Spec = E.SPEC_8C):
    rng = np.random.default_rng(seed)
    return E.evaluate(spec, cur["spark_btdc"], cur["egr_pct"], cur["op"], rng=rng)


def result_row(n: int, cur: dict, r: E.Result, seed: int, changed: str, spec: E.Spec = E.SPEC_8C):
    return {"試験": f"#{n}", "変えたもの": changed, "仕様": spec.name, "運転点": cur["op"].split(" (")[0],
            "点火時期_BTDC": round(cur["spark_btdc"], 1), "EGR率_%": round(cur["egr_pct"], 1),
            "燃焼重心_ATDC": round(r.ca50_atdc, 1), "BSFC_測定": round(r.bsfc_meas, 2), "BSFC_真値": round(r.bsfc, 2),
            "COV_%": round(r.cov_imep_pct, 2), "排気温度_C": round(r.exhaust_c), "筒内最高圧_bar": round(r.pmax_bar),
            "制約違反": " / ".join(r.violations), "seed": seed,
            "マップ版": "", "マップrev": "", "メモ": " / ".join(r.notes), "時刻": time.strftime("%H:%M:%S")}


def spark_sweep(spec: E.Spec, egr_pct: float, op: str, seed: int = 0, step: float = 2.5):
    """点火時期を振って燃費を測る（掃引）。真の曲線と、ばらつき込みの測定点を返す。"""
    rng = np.random.default_rng(seed)
    xs = np.arange(E.SPARK_RANGE[0], E.SPARK_RANGE[1] + 0.01, 0.5)
    true = [E.evaluate(spec, s, egr_pct, op) for s in xs]
    pts = np.arange(5.0, 50.01, step)
    meas = [E.evaluate(spec, s, egr_pct, op, rng=rng) for s in pts]
    return xs, true, pts, meas


# ------------------------------------------------------------------ ② どれが効いた？（13B → 8C）
def which_helped():
    """13B → 8C の燃費向上を「そもそもの仕様差（寸法・排気量）」と「4 つの改良」に分ける。
    どの仕様も、同じ発電出力の 3 運転点で、点火時期・EGR を制約内で最適に合わせた真値で比べる。
    区分: 全体（13B 相当 → 8C 相当）／仕様差（寸法・排気量だけ 8C に）／改良（仕様差をそろえた基準＝8C の寸法に 13B の技術 から 1 つずつ）"""
    b13 = E.unit_bsfc(E.SPEC_13B)
    bt = E.unit_bsfc(E.SPEC_13B_TECH_ON_8C)
    b8 = E.unit_bsfc(E.SPEC_8C)
    pct = lambda a, b: (a / b - 1) * 100
    rows = [{"区分": "基準", "条件": "13B 相当（13B の寸法・排気量・技術）", "比べる相手": "—", "変えた数": 0, "BSFC": b13, "燃費向上_%": 0.0},
            {"区分": "仕様差", "条件": "寸法・排気量だけ 8C に（技術は 13B のまま）", "比べる相手": "13B 相当", "変えた数": 1,
             "BSFC": bt, "燃費向上_%": pct(b13, bt)}]
    for name, ch in E.CHANGES_13B_TO_8C.items():
        b = E.unit_bsfc(replace(E.SPEC_13B_TECH_ON_8C, **ch))
        rows.append({"区分": "改良", "条件": f"{name} だけ", "比べる相手": "8C の寸法に 13B の技術", "変えた数": 1, "BSFC": b,
                     "燃費向上_%": pct(bt, b)})
    rows.append({"区分": "改良まとめ", "条件": "改良 4 つまとめて（＝8C 相当）", "比べる相手": "8C の寸法に 13B の技術", "変えた数": 4,
                 "BSFC": b8, "燃費向上_%": pct(bt, b8)})
    rows.append({"区分": "全体", "条件": "13B 相当 → 8C 相当（仕様差 ＋ 改良）", "比べる相手": "13B 相当", "変えた数": 5,
                 "BSFC": b8, "燃費向上_%": pct(b13, b8)})
    df = pd.DataFrame(rows)
    df["BSFC"] = df["BSFC"].round(1)
    df["燃費向上_%"] = df["燃費向上_%"].round(1)
    return df


def naive_singles():
    """仕様差を差し引かずに、13B 相当（13B の寸法のまま）に改良を 1 つずつ入れた場合（参考：基準で効き方が変わる）。"""
    b13 = E.unit_bsfc(E.SPEC_13B)
    return {name: round((b13 / E.unit_bsfc(replace(E.SPEC_13B, **ch)) - 1) * 100, 1) for name, ch in E.CHANGES_13B_TO_8C.items()}


def leave_one_out():
    """8C 相当から 1 つずつ戻した場合（どれが抜けると一番困るか）。寸法・排気量を 13B に戻した場合も参考に。"""
    b8 = E.unit_bsfc(E.SPEC_8C)
    back = {"圧縮比 10.0 → 11.9": dict(compression=10.0), "ポート噴射 → 直噴": dict(direct_injection=False),
            "冷却 EGR を追加": dict(cooled_egr=False), "点火プラグ 2 本 → L 側 1 本": dict(single_plug=False),
            "寸法・排気量（仕様差）": dict(geometry="13B")}
    rows = []
    for name, ch in back.items():
        b = E.unit_bsfc(replace(E.SPEC_8C, **ch))
        rows.append({"条件": f"8C から「{name}」だけ戻す", "燃費の悪化_%": round((b / b8 - 1) * 100, 1)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ ③ その差は本物か（マップ v1.0 vs v1.1）
def unit_test(version: str, rng, day_offset=0.0):
    """1 回の試験 = 3 つの運転点を測り、重み付きでユニット燃費を出す。"""
    return sum(p["weight"] * E.run_map(version, op, rng=rng, day_offset=day_offset).bsfc_meas
               for op, p in E.OPERATING_POINTS.items())


def compare_maps(a="v1.0", b="v1.1", n=3, seed=0, separate_days=False):
    """a と b を n 回ずつ測る。separate_days=True なら a は 1 日目、b は 2 日目にまとめて測る（よくある失敗）。
    False なら毎日 a・b を 1 回ずつ交互に測る（同じ日の中で比べる）。"""
    rng = np.random.default_rng(seed)
    rows = []
    if separate_days:
        da, db = rng.normal(0, DAY_SD), rng.normal(0, DAY_SD)
        for i in range(n):
            rows.append({"版": a, "回": i + 1, "日": "1 日目", "BSFC": unit_test(a, rng, da)})
        for i in range(n):
            rows.append({"版": b, "回": i + 1, "日": "2 日目", "BSFC": unit_test(b, rng, db)})
    else:
        for i in range(n):
            d = rng.normal(0, DAY_SD)
            rows.append({"版": a, "回": i + 1, "日": f"{i + 1} 日目", "BSFC": unit_test(a, rng, d)})
            rows.append({"版": b, "回": i + 1, "日": f"{i + 1} 日目", "BSFC": unit_test(b, rng, d)})
    df = pd.DataFrame(rows)
    return df, diff_stats(df, a, b, paired=not separate_days)


def diff_stats(df, a, b, paired):
    """b が a より何 % 燃費が良いか（BSFC が小さいほど良い）と、その 95% 信頼区間。"""
    xa = df[df["版"] == a].sort_values("回")["BSFC"].to_numpy()
    xb = df[df["版"] == b].sort_values("回")["BSFC"].to_numpy()
    n = len(xa)
    if paired:
        d = (xa - xb) / xa * 100
        mean, sd = d.mean(), (d.std(ddof=1) if n > 1 else float("nan"))
        se, dof = sd / math.sqrt(n), n - 1
    else:
        mean = (xa.mean() - xb.mean()) / xa.mean() * 100
        va, vb = (xa.var(ddof=1), xb.var(ddof=1)) if n > 1 else (float("nan"),) * 2
        se = math.sqrt(va / n + vb / n) / xa.mean() * 100
        dof = 2 * n - 2
    t = _t95(dof)
    lo, hi = mean - t * se, mean + t * se
    if not np.isfinite(se):
        verdict = "1 回ずつでは、ばらつきの大きさが分からないので何も言えません"
    elif lo > 0:
        verdict = f"{b} のほうが良い、と言ってよさそう（95% 信頼区間が 0 をまたがない）"
    elif hi < 0:
        verdict = f"{a} のほうが良い、と言ってよさそう（95% 信頼区間が 0 をまたがない）"
    else:
        verdict = "この回数では「差がある」とは言えない（95% 信頼区間が 0 をまたぐ）"
    return dict(mean=mean, lo=lo, hi=hi, se=se, n=n, paired=paired, verdict=verdict)


def _t95(dof):
    table = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26, 10: 2.23,
             12: 2.18, 15: 2.13, 20: 2.09, 25: 2.06, 30: 2.04, 40: 2.02, 60: 2.00}
    if dof < 1:
        return float("nan")
    keys = sorted(table)
    for k in keys:
        if dof <= k:
            return table[k]
    return 1.96


def true_diff(a="v1.0", b="v1.1"):
    ua = sum(p["weight"] * E.run_map(a, op).bsfc for op, p in E.OPERATING_POINTS.items())
    ub = sum(p["weight"] * E.run_map(b, op).bsfc for op, p in E.OPERATING_POINTS.items())
    return (ua - ub) / ua * 100


def redo_many(a="v1.0", b="v1.1", n=3, separate_days=False, trials=200, seed=1000):
    """同じ計画（n 回ずつ）の実験を trials 回やり直したら、毎回の「差」と判定はどう散らばるか。"""
    out = []
    for k in range(trials):
        _, st = compare_maps(a, b, n, seed + k, separate_days)
        out.append({"差_%": st["mean"], "下限": st["lo"], "上限": st["hi"],
                    "判定": "b が良い" if st["lo"] > 0 else ("a が良い" if st["hi"] < 0 else "言えない")})
    return pd.DataFrame(out)


def power_curve(a="v1.0", b="v1.1", ns=(1, 2, 3, 5, 8, 12), separate_days=False, trials=120):
    """回数 n ごとに「b が良いと正しく言えた割合」と「a が良いと誤って言った割合」。"""
    rows = []
    for n in ns:
        r = redo_many(a, b, n, separate_days, trials, seed=5000 + 31 * n)
        rows.append({"回数": n, "正しく言えた_%": (r["判定"] == "b が良い").mean() * 100,
                     "逆の結論_%": (r["判定"] == "a が良い").mean() * 100})
    return pd.DataFrame(rows)


def compare_rows(df, st, a, b, seed, separate_days, start_no):
    """比較実験を実験ノートに残す行（版と revision を一緒に残す）。"""
    rows = []
    for i, r in df.iterrows():
        v = r["版"]
        rows.append({"試験": f"#{start_no + i}", "変えたもの": "マップ版", "仕様": E.SPEC_8C.name, "運転点": "3 点の重み付き",
                     "点火時期_BTDC": None, "EGR率_%": None, "燃焼重心_ATDC": None, "BSFC_測定": round(r["BSFC"], 2),
                     "BSFC_真値": None, "COV_%": None, "排気温度_C": None, "筒内最高圧_bar": None,
                     "制約違反": map_violations(v), "seed": seed, "マップ版": v,
                     "マップrev": E.map_revision(v), "メモ": f"{r['日']}{'（別の日にまとめて）' if separate_days else '（同じ日に交互）'}",
                     "時刻": time.strftime("%H:%M:%S")})
    return rows


def map_check(version: str) -> pd.DataFrame:
    """マップの版ごとに、3 つの運転点で制約を守っているか（真値）。"""
    rows = []
    for op in E.OPERATING_POINTS:
        r = E.run_map(version, op)
        rows.append({"版": version, "運転点": op.split(" (")[0], "点火時期": round(r.spark_btdc, 1), "EGR率_%": r.egr_pct,
                     "燃焼重心": round(r.ca50_atdc, 1), "BSFC": round(r.bsfc, 1), "排気温度_C": round(r.exhaust_c),
                     "筒内最高圧_bar": round(r.pmax_bar), "COV_%": round(r.cov_imep_pct, 1),
                     "制約": "OK" if r.ok else " / ".join(r.violations)})
    return pd.DataFrame(rows)


def map_violations(version: str) -> str:
    v = [f"{op.split(' (')[0]}: {' / '.join(E.run_map(version, op).violations)}" for op in E.OPERATING_POINTS
         if E.run_map(version, op).violations]
    return "; ".join(v)
