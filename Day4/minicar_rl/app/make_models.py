# -*- coding: utf-8 -*-
"""models/*.json（BC・DAgger・PPO）と results/（タイムアタックの表と記録）を作り直す。CPU 4 コアで約 6 分。
  python make_models.py            # 全部
  python make_models.py --bench    # 表だけ作り直す
"""
import json
import sys
import time

import bench as B
import env as E
import learn as L

if __name__ == "__main__":
    t0 = time.time()
    if "--bench" not in sys.argv:
        X, Y = L.collect(None, n=1, steps=500)              # 手本の 2 周ぶん（第 2 回と同じ「上手な運転」の記録）
        bc = L.fit_bc(X, Y, seed=2)
        B.save_policy(bc, "bc", dict(n_train=len(X), offline_err_deg=L.offline_error_deg(bc, X, Y)))
        hist, (XD, YD) = L.dagger(X, Y, iters=3, seed=2)
        B.save_policy(hist[-1], "dagger", dict(n_train=len(XD), iters=3,
                                                offline_err_deg=L.offline_error_deg(hist[-1], X, Y)))
        print("BC/DAgger", round(time.time() - t0, 1), flush=True)
        preset = "A. よくある合成報酬（穴あり）"
        cfg = L.PPOConfig(iters=400, log_std0=-1.2, seed=3)
        pi, h = L.ppo(hist[-1], L.PRESETS[preset], cfg,
                      on_iter=lambda i, n, hh: print("PPO", i, round(hh["speed"], 2), flush=True) if i % 50 == 0 else None)
        B.save_policy(pi, "rl_ppo", dict(reward=preset, reward_weights=L.PRESETS[preset].__dict__,
                                         config=cfg.__dict__, train_s=round(time.time() - t0, 1)))
        json.dump(h, open(B.MODELS / "rl_ppo_curve.json", "w"), ensure_ascii=False)
        print("PPO", round(time.time() - t0, 1), flush=True)
    summary, logs = B.run_bench(on_done=lambda k, n, c, name, s: print(k, n, c, name, s["best_lap"], s["contacts"], flush=True))
    B.save_bench(summary, logs)
    print("done", round(time.time() - t0, 1))
