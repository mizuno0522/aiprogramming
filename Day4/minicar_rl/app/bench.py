# -*- coding: utf-8 -*-
"""方式の一覧・学習済みモデルの読み書き・「条件 × 方式」のタイムアタック。"""
import gzip
import json
import time
from pathlib import Path

import numpy as np

import controllers as C
import env as E
import learn as L
import nn

HERE = Path(__file__).parent
MODELS = HERE / "models"
RESULTS = HERE / "results"
NAMES = ["手本（Pure Pursuit）", "模倣（BC）", "模倣＋DAgger", "RL（PPO）", "MPC", "MPPI"]
COLORS = {"手本（Pure Pursuit）": "#888888", "模倣（BC）": "#e5a50a", "模倣＋DAgger": "#c061cb",
          "RL（PPO）": "#e01b24", "MPC": "#1c71d8", "MPPI": "#26a269"}
KIND = {"手本（Pure Pursuit）": "ルール", "模倣（BC）": "学習（模倣）", "模倣＋DAgger": "学習（模倣）",
        "RL（PPO）": "学習（強化）", "MPC": "モデル＋最適化", "MPPI": "モデル＋サンプリング"}
STEPS = 440   # 26.4 s ≒ 2 周


def save_policy(net, name, meta=None):
    MODELS.mkdir(exist_ok=True)
    json.dump(dict(net=net.to_dict(), meta=meta or {}), open(MODELS / f"{name}.json", "w"), ensure_ascii=False)


def load_policy(name):
    d = json.load(open(MODELS / f"{name}.json", encoding="utf-8"))
    return nn.from_dict(d["net"]), d.get("meta", {})


def make(name, policies=None):
    """方式の名前から「走らせられるもの」を作る（None は手本）。"""
    policies = policies or {}
    if name == "手本（Pure Pursuit）":
        return None
    if name == "MPC":
        return C.MPC()
    if name == "MPPI":
        return C.MPPI()
    key = {"模倣（BC）": "bc", "模倣＋DAgger": "dagger", "RL（PPO）": "rl_ppo"}[name]
    return policies.get(key) or load_policy(key)[0]


def run_one(name, cond, policies=None, seed=3):
    t0 = time.time()
    p = make(name, policies)
    log = L.rollout(p, cond, steps=STEPS, n=1, seed=seed)[0]
    s = L.summarize(log, name)
    s["wall_s"] = round(time.time() - t0, 1)
    E.set_course(E.Cond().course)
    return s, log


COLS = ["t", "x", "y", "yaw", "v", "steer_cmd", "v_cmd", "lat", "herr", "prog", "infer_ms", "near"]
FLAGS = ["touch", "contact", "slip", "line_e", "line_w"]


def pack(log):
    d = {c: [round(r[c], 4) for r in log] for c in COLS}
    d.update({f: [int(r[f]) for r in log] for f in FLAGS})
    d["obs"] = [[round(v, 4) for v in r["obs"]] for r in log]
    d["expert"] = [[round(v, 4) for v in r["expert"]] for r in log]
    return d


def unpack(d):
    n = len(d["t"])
    out = []
    for i in range(n):
        r = {c: d[c][i] for c in COLS}
        r.update({f: bool(d[f][i]) for f in FLAGS})
        r["near"] = int(r["near"])
        r["obs"], r["expert"] = d["obs"][i], d["expert"][i]
        r["act"] = [r["steer_cmd"], r["v_cmd"]]
        out.append(r)
    return out


def _job(args):
    name, ci = args
    s, log = run_one(name, E.CONDITIONS[ci])
    return E.CONDITIONS[ci].name, name, s, pack(log)


def run_bench(names=NAMES, cond_idx=None, procs=4, on_done=None):
    import multiprocessing as mp
    cond_idx = list(range(len(E.CONDITIONS))) if cond_idx is None else cond_idx
    jobs = [(n, c) for c in cond_idx for n in names]
    jobs.sort(key=lambda j: j[0] != "MPPI")   # 時間のかかる MPPI を先に
    summary, logs = {}, {}
    with mp.get_context("fork").Pool(procs) as pool:
        for k, (cond, name, s, lg) in enumerate(pool.imap_unordered(_job, jobs)):
            summary.setdefault(cond, {})[name] = s
            logs[f"{cond}|{name}"] = lg
            if on_done:
                on_done(k + 1, len(jobs), cond, name, s)
    order = [c.name for c in E.CONDITIONS if c.name in summary]
    summary = {c: {n: summary[c][n] for n in names if n in summary[c]} for c in order}
    return summary, logs


def save_bench(summary, logs):
    RESULTS.mkdir(exist_ok=True)
    json.dump(summary, open(RESULTS / "bench.json", "w"), ensure_ascii=False, indent=1)
    with gzip.open(RESULTS / "bench_logs.json.gz", "wt", encoding="utf-8") as f:
        json.dump(logs, f, ensure_ascii=False)


def load_bench():
    summary = json.load(open(RESULTS / "bench.json", encoding="utf-8"))
    with gzip.open(RESULTS / "bench_logs.json.gz", "rt", encoding="utf-8") as f:
        logs = json.load(f)
    return summary, logs
