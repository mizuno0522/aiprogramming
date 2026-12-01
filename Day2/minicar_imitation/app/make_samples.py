# -*- coding: utf-8 -*-
"""サンプルの rosbag (mcap) を作る。python make_samples.py
  samples/sim_good/         … 既定の設定で上手に走る (模倣の手本向き)
  samples/sim_weak_steer/   … 舵の効きが弱い (steer_realization 0.6) → ヘアピンで膨らんで壁に当たる
  samples/sim_overdrive/    … 突っ込みすぎ (a_lat_target 6.0・brake_decel 5.5) → 滑って外へ
  samples/m05_mppi_ghost/   … jetracer_sim の M-05 MPPI ゴースト (tools/race/ghosts) を bag にしたもの
"""
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import track as T
from bagio import write_bag

HERE = Path(__file__).parent
OUT = HERE / "samples"
OUT.mkdir(exist_ok=True)

for name, p in [("sim_good", T.Params()),
                ("sim_weak_steer", T.Params(steer_realization=0.6)),
                ("sim_overdrive", T.Params(a_lat_target=6.0, brake_decel=5.5, v_max=3.0))]:
    df = T.simulate(p)
    write_bag(df, OUT / name)

g = pd.read_csv(HERE / "data" / "ghost_m05_mppi.csv")
g = g[["t", "x", "y", "yaw", "v"]].copy()
g["t"] -= g["t"].iloc[0]
g["steer_rad"] = 0.0
g["steer_cmd"] = 0.0
g["collision"] = False
g["lap"] = 0
# 10 Hz の記録なので 2 行に 1 行の間引きを避けるため 2 倍に補間してから書く
tt = np.arange(0, g["t"].iloc[-1], 0.05)
gi = pd.DataFrame({c: np.interp(tt, g["t"], np.unwrap(g[c]) if c == "yaw" else g[c].astype(float))
                   for c in ["x", "y", "yaw", "v", "steer_rad", "steer_cmd", "lap"]})
gi["t"] = tt
gi["collision"] = False
gi["yaw"] = np.arctan2(np.sin(gi["yaw"]), np.cos(gi["yaw"]))
write_bag(gi, OUT / "m05_mppi_ghost")

for d in OUT.iterdir():
    if d.is_dir():
        shutil.make_archive(str(d), "zip", OUT, d.name)
        shutil.rmtree(d)  # アプリは zip を読む
print(sorted(p.name for p in OUT.iterdir()))
