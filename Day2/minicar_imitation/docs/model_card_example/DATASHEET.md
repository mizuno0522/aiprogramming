# Datasheet: Good driver (sim)

Describes the demonstration log following the questions of Gebru et al., "Datasheets for Datasets" (arXiv:1803.09010).
**The recording (bag) itself is not published.** The numbers below are a summary. (日本語は下にあります / Japanese below.)

## Motivation
To collect the "state and action" of a mini-car driving the M-05 course as a demonstration for imitation learning.

## Composition
- Format: ROS 2 bag (topics: /actuator_cmd, /sim/ground_truth)
- One row = one time step (after resampling to 20 Hz): position x, y [m], yaw [rad], speed v [m/s], steering steer_rad [rad] (if logged)
- Size: 827 rows, 41.3 s, 2 laps
- Demonstrator result: best lap 13.60 s, 0 wall contacts, cross-track RMS 1.8 cm
- Personal data: none (only the car's pose and controls)

## Collection process
- Recorded from the jetracer_sim simple simulator (kinematic model + first-order steering lag + lateral-acceleration limit) with default parameters on the M-05 course.
- Created by: Made for the course (regenerate with make_samples.py)

## Preprocessing
- Resampled to 20 Hz; only moving rows (> 0.3 m/s) used (819 samples)
- Steering: logged steering angle (steer_rad)
- Train/validation split: lap 3 held out for validation
- Models with lateral-shift augmentation add synthetic shifted observations to the training rows only (not to validation)

## Uses
- Teaching material for imitation learning and evaluation
- Not intended for direct control of a real car

## Distribution and maintenance
- The bag is not distributed; only the trained models and this sheet are published
- Sample bags can be regenerated with `make_samples.py`

---

## 日本語（Japanese）


Gebru ほか「Datasheets for Datasets」（arXiv:1803.09010）の問いの順に、手本の走行記録を説明します。
**この記録（bag）そのものは公開していません。** 下の数字は要約です。

### 動機（何のために作ったか）
模倣学習の手本として、M-05 コースを走るミニカーの「状態と操作」を集めるため。

### 構成（何が入っているか）
- 形式: ROS 2 bag（位置: `/sim/ground_truth`（1034 件）、舵指令: `/actuator_cmd`（345 件） bag の中身: /actuator_cmd (ActuatorCmd), /sim/ground_truth (GroundTruth)）
- 1 行 = 1 時刻（20 Hz にそろえたあと）: 位置 x・y [m]、向き yaw [rad]、速度 v [m/s]、舵角 steer_rad [rad]（あれば）
- 大きさ: 827 行・41.3 s・2 周
- 手本の成績: ベスト 13.60 s・壁接触 0 回・横ずれ rms 1.8 cm
- 個人情報: 含まない（車の位置と操作だけ）

### 収集方法（どうやって集めたか）
- jetracer_sim の簡易シミュレータ（運動学モデル＋舵の一次遅れ＋横 G 上限）を 既定のパラメータで走らせた記録。M-05 コース。
- 作った人: 講座用に自作（make_samples.py で再生成できる）

### 前処理（学習の前に何をしたか）
- 20 Hz にそろえ、走行中（0.3 m/s 超）の行だけを使用（819 組）
- 舵: ログの舵角 (steer_rad)
- 学習と検証の分け方: 周回 3 を検証用に取り分け
- 横ずらし拡張を使うモデルは、学習用の行から人工的な「ずれた観測」を足している（検証には足さない）

### 用途（何に使ってよいか）
- 講座の教材として、模倣学習と評価の考え方を確かめるため
- 実機の制御に直接使うことは想定していない

### 配布と保守
- bag は配布していない。学習したモデルと、このシートだけを公開
- サンプルの bag は `make_samples.py` で作り直せる