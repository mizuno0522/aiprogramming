# -*- coding: utf-8 -*-
"""rosbag (ROS 2 の mcap / db3、ROS 1 の .bag) を読んで t,x,y,yaw,v,steer_rad の表にする。

ROS を入れなくても動くように、純 Python の `rosbags` を使う。
読むトピック (見つかった順に使う):
  1. /sim/ground_truth  (minicar_sim_msgs/GroundTruth)  … jetracer_sim の scripts/record.sh が記録する真値
  2. nav_msgs/Odometry の任意のトピック (/odom など)    … 実機の自己位置
  3. geometry_msgs/PoseStamped (/pose, /amcl_pose など)
舵は /actuator_cmd (minicar_msgs/ActuatorCmd) の steer_rad があれば一緒に読む。
"""
import math
import shutil
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from rosbags.highlevel import AnyReader
from rosbags.rosbag2 import StoragePlugin, Writer
from rosbags.typesys import Stores, get_typestore, get_types_from_msg

HERE = Path(__file__).parent
GT_TYPE = "minicar_sim_msgs/msg/GroundTruth"
ACT_TYPE = "minicar_msgs/msg/ActuatorCmd"


def _typestore():
    ts = get_typestore(Stores.ROS2_HUMBLE)
    types = {}
    types.update(get_types_from_msg((HERE / "data" / "GroundTruth.msg").read_text(encoding="utf-8"), GT_TYPE))
    types.update(get_types_from_msg((HERE / "data" / "ActuatorCmd.msg").read_text(encoding="utf-8"), ACT_TYPE))
    ts.register(types)
    return ts


def _bag_paths(path: Path, workdir: Path):
    """アップロードされたもの (mcap / db3 / bag / zip) を AnyReader に渡せる形にする。"""
    path = Path(path)
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            z.extractall(workdir)
        metas = list(workdir.rglob("metadata.yaml"))
        if metas:
            return [metas[0].parent]
        found = sorted(list(workdir.rglob("*.mcap")) + list(workdir.rglob("*.db3")) + list(workdir.rglob("*.bag")))
        if not found:
            raise ValueError("zip の中に rosbag (metadata.yaml / .mcap / .db3 / .bag) が見つからない")
        path = found[0]
    if path.is_dir():
        return [path]
    if path.suffix in (".mcap", ".db3"):
        # ROS 2 の bag は「ディレクトリ + metadata.yaml」が基本。単体ファイルならディレクトリに入れる
        d = workdir / "bag"
        d.mkdir(exist_ok=True)
        shutil.copy(path, d / path.name)
        return [d / path.name] if path.suffix == ".mcap" else [d]
    if path.suffix == ".bag":
        return [path]
    raise ValueError(f"対応していない形式: {path.name} (.mcap / .db3 / .bag / bag フォルダの .zip / .csv)")


def read_bag(path):
    """bag を読んで (DataFrame, 説明文) を返す。"""
    ts = _typestore()
    with tempfile.TemporaryDirectory() as tmp:
        paths = _bag_paths(Path(path), Path(tmp))
        try:
            reader = AnyReader(paths, default_typestore=ts)
        except Exception:
            if paths[0].is_file() and paths[0].suffix == ".mcap":
                # metadata.yaml の無い mcap 単体: 親ディレクトリで開き直す
                reader = AnyReader([paths[0].parent], default_typestore=ts)
            else:
                raise
        with reader:
            conns = reader.connections
            info = ", ".join(sorted({f"{c.topic} ({c.msgtype.split('/')[-1]})" for c in conns}))
            pose_conn = ([c for c in conns if c.msgtype == GT_TYPE] or
                         [c for c in conns if c.msgtype == "nav_msgs/msg/Odometry"] or
                         [c for c in conns if c.msgtype == "geometry_msgs/msg/PoseStamped"])
            if not pose_conn:
                raise ValueError("位置のトピックが無い: /sim/ground_truth・nav_msgs/Odometry・PoseStamped のどれかが要る。"
                                 f" bag の中身: {info}")
            pc = pose_conn[0]
            act = [c for c in conns if c.msgtype == ACT_TYPE]
            rows, steer = [], []
            for conn, t_ns, raw in reader.messages(connections=[pc] + act):
                m = reader.deserialize(raw, conn.msgtype)
                t = t_ns * 1e-9
                if conn.msgtype == ACT_TYPE:
                    steer.append((t, float(m.steer_rad)))
                elif conn.msgtype == GT_TYPE:
                    rows.append(dict(t=t, x=m.x, y=m.y, yaw=m.yaw, v=float(m.v), steer_rad=float(m.steer_rad),
                                     collision=bool(m.collision)))
                else:
                    pose = m.pose.pose if conn.msgtype == "nav_msgs/msg/Odometry" else m.pose
                    q = pose.orientation
                    yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
                    r = dict(t=t, x=pose.position.x, y=pose.position.y, yaw=yaw)
                    if conn.msgtype == "nav_msgs/msg/Odometry":
                        r["v"] = math.hypot(m.twist.twist.linear.x, m.twist.twist.linear.y)
                    rows.append(r)
    if len(rows) < 20:
        raise ValueError(f"{pc.topic} のメッセージが {len(rows)} 件しかない")
    df = pd.DataFrame(rows).sort_values("t").reset_index(drop=True)
    if steer and "steer_rad" not in df:
        st = np.array(steer)
        df["steer_rad"] = np.interp(df["t"], st[:, 0], st[:, 1])
    if steer:
        st = np.array(steer)
        df["steer_cmd"] = np.interp(df["t"], st[:, 0], st[:, 1])
    desc = f"位置: `{pc.topic}`（{len(df)} 件）" + (f"、舵指令: `/actuator_cmd`（{len(steer)} 件）" if steer else "") + \
           f"\n\nbag の中身: {info}"
    return df, desc


def read_any(path):
    p = Path(path)
    if p.suffix.lower() == ".csv":
        df = pd.read_csv(p)
        need = {"t", "x", "y"}
        if not need <= set(df.columns):
            raise ValueError(f"CSV には {sorted(need)} の列が要る (今ある列: {list(df.columns)})")
        return df, f"CSV（{len(df)} 行、列: {', '.join(df.columns[:8])}）"
    return read_bag(p)


# ---------------------------------------------------------------- サンプル bag を書く
def write_bag(df, out_dir, t0_ns=1_790_000_000_000_000_000):
    """simulate() の結果を /sim/ground_truth と /actuator_cmd の mcap bag に書く (record.sh と同じトピック名)。"""
    ts = _typestore()
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    GT = ts.types[GT_TYPE]
    ACT = ts.types[ACT_TYPE]
    Header = ts.types["std_msgs/msg/Header"]
    Time = ts.types["builtin_interfaces/msg/Time"]
    with Writer(out_dir, version=8, storage_plugin=StoragePlugin.MCAP) as w:
        cg = w.add_connection("/sim/ground_truth", GT_TYPE, typestore=ts)
        has_cmd = float(np.abs(df["steer_cmd"]).max()) > 1e-6
        ca = w.add_connection("/actuator_cmd", ACT_TYPE, typestore=ts) if has_cmd else None
        lap = 0
        for i, r in enumerate(df.itertuples()):
            if i % 2:          # 50 Hz → 25 Hz に間引く
                continue
            ns = t0_ns + int(r.t * 1e9)
            hdr = Header(stamp=Time(sec=ns // 10**9, nanosec=ns % 10**9), frame_id="odom")
            gt = GT(header=hdr, sim_time=float(r.t), step_id=i, x=float(r.x), y=float(r.y), yaw=float(r.yaw),
                    v=float(r.v), vy=0.0, yaw_rate=0.0, steer_rad=float(r.steer_rad), s_m=0.0, progress=0.0,
                    cte_m=0.0, heading_err_rad=0.0, curvature=0.0, zone=0, lap=int(r.lap), lookahead_m=0.0,
                    la_x=0.0, la_y=0.0, u=0.0, v_px=0.0, la_visible=False, min_wall_clear_m=0.0,
                    off_track=False, collision=bool(r.collision))
            w.write(cg, ns, ts.serialize_cdr(gt, GT_TYPE))
            if ca is not None and i % 3 == 0:     # 指令は 30 Hz 前後
                cmd = ACT(header=hdr, steer_rad=float(r.steer_cmd), speed_mps=float(r.v), mode=1)
                w.write(ca, ns, ts.serialize_cdr(cmd, ACT_TYPE))
    return out_dir
