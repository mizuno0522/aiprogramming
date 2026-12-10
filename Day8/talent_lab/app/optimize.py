# -*- coding: utf-8 -*-
"""施策の組み合わせ（7 時代 × 7 レバー＝49 個のつまみ）を、AI（Optuna）に探させる。

- optimize()      : 3 つの物差しを人が決めた重みで 1 つにまとめ、その点数を最大にする（TPE / CMA-ES / ランダム）
- pareto()        : 重みを決めずに、3 つの物差しの「どれも他に負けない」案の集まり（パレート解）を NSGA-II で求める
- stress_test()   : 方針を「起こりうる別の歴史」（ショックの時期・大きさを揺らした 30 本）で試す
史実だけに合わせて最適化すると、次の危機で負ける（過学習）ことを robust=True と比べて確かめる。
"""
from __future__ import annotations

import warnings

import numpy as np
import optuna
import pandas as pd

import talent as T

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

METHODS = ["Optuna TPE", "Optuna CMA-ES", "ランダム探索"]
DIM = len(T.ERAS) * len(T.LEVERS)


def _name(i, j):
    return f"{T.ERA_KEYS[i]}_{T.LEVERS[j]}"


def _suggest(trial) -> T.Policy:
    v = [trial.suggest_float(_name(i, j), 0.0, 1.0) for i in range(len(T.ERAS)) for j in range(len(T.LEVERS))]
    return T.Policy.from_flat(v)


def worlds_for(robust: bool, n: int = 6):
    ws = [T.history_world()]
    if robust:
        ws += [T.random_world(100 + k) for k in range(n)]
    return ws


def _sampler(method: str, seed: int):
    if method == "Optuna CMA-ES":
        return optuna.samplers.CmaEsSampler(seed=seed, sigma0=0.25, warn_independent_sampling=False)
    if method == "ランダム探索":
        return optuna.samplers.RandomSampler(seed=seed)
    return optuna.samplers.TPESampler(seed=seed, multivariate=True, n_startup_trials=20)


def optimize(w=(1.0, 1.0, 1.0), n_trials: int = 300, method: str = "Optuna TPE", robust: bool = False,
             seed: int = 0, start_from_history: bool = True, callback=None):
    """戻り値：(最良の Policy, 試行の履歴 DataFrame)"""
    ws = worlds_for(robust)
    study = optuna.create_study(direction="maximize", sampler=_sampler(method, seed))
    if start_from_history and method != "ランダム探索":
        study.enqueue_trial({_name(i, j): float(T.HISTORY[k][j]) for i, k in enumerate(T.ERA_KEYS)
                             for j in range(len(T.LEVERS))})

    def obj(trial):
        return T.eval_policy(_suggest(trial), ws, w)

    cbs = [callback] if callback else None
    study.optimize(obj, n_trials=n_trials, callbacks=cbs)
    best = T.Policy.from_flat([study.best_params[_name(i, j)] for i in range(len(T.ERAS))
                               for j in range(len(T.LEVERS))],
                              name=f"AI の最適化（{method}{'・頑健' if robust else '・史実だけ'}）")
    hist = pd.DataFrame({"試行": [t.number + 1 for t in study.trials], "点数": [t.value for t in study.trials]})
    hist["これまでの最良"] = hist["点数"].cummax()
    return best, hist


def compare_methods(w=(1.0, 1.0, 1.0), n_trials: int = 150, seeds=(0, 1, 2), robust: bool = False) -> pd.DataFrame:
    """同じ試行回数で 3 つの探し方を比べる（seed ごとの最良）。"""
    rows, curves = [], []
    for m in METHODS:
        for s in seeds:
            _, h = optimize(w, n_trials, m, robust, seed=s, start_from_history=False)
            rows.append(dict(方法=m, seed=s, 最良=float(h["これまでの最良"].iloc[-1])))
            c = h[["試行", "これまでの最良"]].copy()
            c["方法"], c["seed"] = m, s
            curves.append(c)
    return pd.DataFrame(rows), pd.concat(curves, ignore_index=True)


def pareto(n_trials: int = 300, seed: int = 0, robust: bool = False) -> pd.DataFrame:
    """NSGA-II：稼ぐ力・人と組織・未来への備え の 3 つを同時に大きくする。パレート解と、その方針を返す。"""
    ws = worlds_for(robust, n=3)
    ref = T.ref()
    study = optuna.create_study(directions=["maximize"] * 3,
                                sampler=optuna.samplers.NSGAIISampler(seed=seed, population_size=40))
    study.enqueue_trial({_name(i, j): float(T.HISTORY[k][j]) for i, k in enumerate(T.ERA_KEYS)
                         for j in range(len(T.LEVERS))})

    def obj(trial):
        pol = _suggest(trial)
        ss = [T.simulate(pol, wd, record=False)["score"] for wd in ws]
        return tuple(float(np.mean([s[k] for s in ss]) / ref[k]) for k in ("value", "people", "future"))

    study.optimize(obj, n_trials=n_trials)
    best = {t.number for t in study.best_trials}
    rows = []
    for t in study.trials:
        if t.values is None:
            continue
        x = np.array([t.params[_name(i, j)] for i in range(len(T.ERAS)) for j in range(len(T.LEVERS))])
        rows.append(dict(試行=t.number, 稼ぐ力=t.values[0], 人と組織=t.values[1], 未来への備え=t.values[2],
                         パレート=t.number in best, x=x))
    return pd.DataFrame(rows)


def pick_from_pareto(df: pd.DataFrame, w=(1.0, 1.0, 1.0)) -> T.Policy:
    """パレート解の中から、人が決めた重みでいちばん良いものを選ぶ（AI は候補を出し、選ぶのは人）。"""
    p = df[df["パレート"]].copy()
    p["点"] = (w[0] * p["稼ぐ力"] + w[1] * p["人と組織"] + w[2] * p["未来への備え"]) / sum(w)
    row = p.sort_values("点", ascending=False).iloc[0]
    return T.Policy.from_flat(row["x"], name="パレート解から人が選んだ方針")


def stress_test(policies: list[T.Policy], n_worlds: int = 30, w=(1.0, 1.0, 1.0), seed0: int = 500) -> pd.DataFrame:
    """起こりうる別の歴史 n 本で、まとめた点数（史実の方針・史実の環境＝1.00）を比べる。"""
    rows = []
    for k in range(n_worlds):
        wd = T.random_world(seed0 + k)
        for p in policies:
            rows.append(dict(方針=p.name, 世界=k, 点数=T.combined(T.simulate(p, wd, record=False)["score"], w)))
    return pd.DataFrame(rows)
