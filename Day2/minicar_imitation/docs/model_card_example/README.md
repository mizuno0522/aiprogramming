---
language:
  - en
  - ja
license: mit
library_name: sklearn
pipeline_tag: tabular-regression
tags:
  - imitation-learning
  - behavior-cloning
  - autonomous-driving
  - robotics
  - minicar
  - skops
model-index:
  - name: minicar-il-mlp-small-aug
    results:
      - task:
          type: tabular-regression
          name: Behavior cloning (7 observations -> steering angle, target speed)
        dataset:
          type: custom
          name: "Good driver (sim)"
        metrics:
          - type: mae
            value: 1.642
            name: "Steering MAE, held-out lap, offline [deg]"
          - type: mae
            value: 0.024
            name: "Target-speed MAE, held-out lap, offline [m/s]"
          - type: lap_time
            value: 13.9
            name: "Best lap, closed-loop sim, up to 3 laps [s] (0 = no lap completed)"
          - type: laps
            value: 2
            name: "Laps completed, closed-loop sim"
          - type: wall_contacts
            value: 0
            name: "Wall contacts, closed-loop sim"
---

# 🧠 minicar-il-mlp-small-aug

A **small driving policy that imitates a demonstrator** (behavior cloning) for an autonomous mini-car, trained on the fly from a
driving rosbag in the "Mini-car Imitation Lab" (AI Programming Lab 2026).
(日本語の説明は下にあります / Japanese version below.)

## 1. What is it for?

- **Use**: choose steering and speed on the M-05 course of jetracer_sim, the way the demonstrator (Good driver (sim)) did.
- **Intended use**: teaching material for imitation learning, covariate shift and model-size comparison in simulation.
- **Out of scope**: driving a real car as-is (evaluated in simulation only), other courses, anywhere with people or obstacles.

## 2. Inputs and outputs

**Input: 7 observations**, computed from pose and the course map (no camera images).

| # | Observation | Unit |
|---|---|---|
| 0 | cross-track error | m (left of reference line is +) |
| 1 | heading error | rad (vs. reference heading) |
| 2 | speed | m/s |
| 3 | curvature +0.3 m | 1/m (left turn is +) |
| 4 | curvature +0.6 m | 1/m (left turn is +) |
| 5 | curvature +1.0 m | 1/m (left turn is +) |
| 6 | curvature +1.5 m | 1/m (left turn is +) |

**Output: 2 actions**: steering angle [rad] (left is +, saturates near ±27°) and target speed 0.3 s ahead [m/s].

```python
from huggingface_hub import hf_hub_download
import skops.io as sio

path = hf_hub_download("mizuno0522/minicar-il-mlp-small-aug", "model.skops")
print(sio.get_untrusted_types(file=path))           # inspect the types before loading
model = sio.load(path, trusted=sio.get_untrusted_types(file=path))
steer_rad, v_target = model.predict([[0.02, 0.05, 1.8, 0.0, 0.3, 0.9, 1.2]])[0]
```

## 3. Training data

- **Demonstration**: Good driver (sim) (`sim_good.zip`). Recorded from the jetracer_sim simple simulator (kinematic model + first-order steering lag + lateral-acceleration limit) with default parameters on the M-05 course.
- **Size**: 827 rows at 20 Hz (41.3 s), 2 laps; 819 moving samples (> 0.3 m/s) used.
- **Demonstrator steering**: logged steering angle (steer_rad)
- **Demonstrator result**: best lap 13.60 s, 0 wall contacts, cross-track RMS 1.8 cm
- **Split**: lap 3 held out for validation (3871 training / 266 validation samples)
- See [DATASHEET.md](DATASHEET.md). The bag itself is not published.

## 4. Training procedure

- **Model**: Neural network (MLP), hidden layers 16-16. scikit-learn; observations are standardized.
- **Size**: 434 weights, 47 KB file (skops format)
- **Lateral-shift augmentation**: yes (observations shifted ±6/±12 cm sideways and ±8° in heading, labelled with a corrective steering term)
- **Training**: 1.19 s on CPU, seed 0 (single run). MLPs use early stopping.

## 5. Evaluation

Evaluated in two stages. **Offline numbers alone are not enough to choose a model**: this is the key caveat.

| Stage | Metric | This model | Demonstrator |
|---|---|---|---|
| Offline (held-out lap) | Steering MAE | 1.64° | — |
| Offline (held-out lap) | Target-speed MAE | 0.024 m/s | — |
| Closed loop (drives itself in sim, up to 3 laps) | Best lap | 13.90 s | 13.60 s |
| Closed loop | Laps completed | 2 | 2 |
| Closed loop | Wall contacts | 0 | 0 |
| Closed loop | Cross-track RMS | 7.1 cm | 1.8 cm |
| Speed | Latency per decision (1 row -> action) | 0.16 ms | — |

- The closed-loop sim is a kinematic model + 80 ms steering lag + 4.41 m/s² lateral-acceleration limit; the policy runs at about 17 Hz.
- Latency was measured on the training machine's CPU (e.g. Colab); a small on-board computer will be slower.

### Same task, different sizes (siblings trained on the same demonstration and split)

| Model | Size | File | Latency | Steering MAE | Best lap | Wall contacts |
|---|---|---|---|---|---|---|
| [Linear + aug](https://huggingface.co/mizuno0522/minicar-il-linear-aug) | 16 weights | 19 KB | 0.14 ms | 3.00° | 15.45 s | 6 |
| [MLP-tiny + aug](https://huggingface.co/mizuno0522/minicar-il-mlp-tiny-aug) | 82 weights | 43 KB | 0.15 ms | 2.46° | 14.00 s | 6 |
| **[MLP-small + aug](https://huggingface.co/mizuno0522/minicar-il-mlp-small-aug)** | 434 weights | 47 KB | 0.16 ms | 1.64° | 13.90 s | 0 |
| [MLP-base + aug](https://huggingface.co/mizuno0522/minicar-il-mlp-base-aug) | 4,802 weights | 81 KB | 0.16 ms | 1.16° | 14.05 s | 2 |
| [MLP-large + aug](https://huggingface.co/mizuno0522/minicar-il-mlp-large-aug) | 134,146 weights | 1093 KB | 0.20 ms | 1.02° | 14.10 s | 3 |
| [Gradient boosting + aug](https://huggingface.co/mizuno0522/minicar-il-gbm-aug) | 24,400 tree nodes | 3226 KB | 2.83 ms | 1.01° | 13.90 s | 0 |

As with Whisper tiny to large-v3, bigger models tend to have lower offline error, but once closed-loop driving, speed and file size are counted, the biggest model is not necessarily the best.

## Limitations

- **Covariate shift**: once the car drifts into states the demonstrator never visited, the policy may not know how to recover and the error grows. Most visible for MLPs without augmentation.
- **Copies the demonstrator's habits**: cloning a poor driver reproduces the same mistakes in the same corners.
- **Back-computed steering** (bags without a steering log) under-estimates steering where the tyres slide.
- **Single seed, simulation only**: variance and real-car performance were not measured (the real car's effective steering is smaller than the sim's).
- **Command delay, weak steering and slippery surfaces break it**: in the lecture-4 mini-car RL lab, an imitation policy of the same kind (imitation + DAgger) could not complete a lap with a 0.12 s command delay, and with 60% steering effectiveness it dropped to 18.42 s with 5 wall contacts (13.62 s, 0 contacts under the training conditions). **Not guaranteed to work with a command delay of 0.12 s or more, or steering effectiveness of 60% or less.**

## Lineage

Demonstration bag (Good driver (sim)) -> observation/action table -> lateral-shift augmentation -> Neural network (MLP) trained -> closed-loop evaluation in sim.
No pre-trained base model (trained from scratch).

## Related papers

Which idea each part of this model comes from. Because the card links to arXiv, the Hub also lists this model on each paper's page (Hugging Face Papers).

| Paper | Link | Where it shows up in this model |
|---|---|---|
| ALVINN: An Autonomous Land Vehicle in a Neural Network (Pomerleau, NIPS 1988) | [NeurIPS proceedings](https://proceedings.neurips.cc/paper/1988/hash/812b4ba287f5ee0bc9d43bbf5bbe87fb-Abstract.html) | The origin of behavior cloning: learning to map observed situations to the driver's actions by regression, i.e. this model's training method |
| End to End Learning for Self-Driving Cars, a.k.a. PilotNet (Bojarski et al., NVIDIA, 2016) | [arXiv:1604.07316](https://arxiv.org/abs/1604.07316) | Lateral-shift augmentation: PilotNet used left/right cameras to create off-centre views labelled with a corrective steer; this model does the same on its numeric observations |
| A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning, a.k.a. DAgger (Ross et al., AISTATS 2011) | [arXiv:1011.0686](https://arxiv.org/abs/1011.0686) | Covariate shift (good offline, drifts when driving) and the planned improvement (relabel states the policy visits) |
| Model Cards for Model Reporting (Mitchell et al., FAT* 2019) | [arXiv:1810.03993](https://arxiv.org/abs/1810.03993) | How this card is written (intended use, evaluation and limitations published with the model) |
| Datasheets for Datasets (Gebru et al., 2018) | [arXiv:1803.09010](https://arxiv.org/abs/1803.09010) | How DATASHEET.md is written (motivation, composition, collection, preprocessing, uses) |

Course and simulator: https://github.com/mizuno0522/jetracer_sim

---

## 日本語（Japanese）

自動運転ミニカーの **手本の運転を真似る小さな方策**（行動クローニング）。
「ミニカー模倣学習ラボ」（AI プログラミングラボ 2026）で、走行 rosbag からその場で学習したものです。

### ① 何をするためのモデルか

- **用途**: jetracer_sim の M-05 コースで、手本（上手な運転（sim））と同じように舵と速度を決める。
- **想定する使い方**: 講座の教材。模倣学習・共変量シフト・モデルの大きさ比べを、シミュレータで確かめる。
- **想定外の使い方**: 実機のミニカーをこのまま走らせること（sim でしか評価していない）、M-05 以外のコース、人や物がいる場所。

### ② どんな入力と出力か

**入力（観測 7 個）** … カメラ画像ではなく、位置と地図から作った数字。

| # | 観測 | 単位 |
|---|---|---|
| 0 | 横ずれ | m（参照線から左が正） |
| 1 | 方位誤差 | rad（参照線の向きとの差） |
| 2 | 車速 | m/s |
| 3 | 曲率+0.3m | 1/m（左カーブが正） |
| 4 | 曲率+0.6m | 1/m（左カーブが正） |
| 5 | 曲率+1.0m | 1/m（左カーブが正） |
| 6 | 曲率+1.5m | 1/m（左カーブが正） |

**出力（行動 2 個）** … 舵角 [rad]（左が正、±27° 程度で頭打ち）・0.3 秒後の目標速度 [m/s]。

```python
from huggingface_hub import hf_hub_download
import skops.io as sio

path = hf_hub_download("mizuno0522/minicar-il-mlp-small-aug", "model.skops")
print(sio.get_untrusted_types(file=path))           # 中身の型を確かめてから読む
model = sio.load(path, trusted=sio.get_untrusted_types(file=path))
steer_rad, v_target = model.predict([[0.02, 0.05, 1.8, 0.0, 0.3, 0.9, 1.2]])[0]
```

### ③ どんなデータから学習したか

- **手本**: 上手な運転（sim）（`sim_good.zip`）… jetracer_sim の簡易シミュレータ（運動学モデル＋舵の一次遅れ＋横 G 上限）を 既定のパラメータで走らせた記録。M-05 コース。
- **大きさ**: 20 Hz で 827 行（41.3 s）・2 周。走行中（0.3 m/s 超）の 819 組を使用。
- **手本の舵**: ログの舵角 (steer_rad)
- **手本の成績**: ベスト 13.60 s・壁接触 0 回・横ずれ rms 1.8 cm
- **分け方**: 周回 3 を検証用に取り分け（学習 3871 組・検証 266 組）
- 詳しくは [DATASHEET.md](DATASHEET.md)。bag そのものは公開していません。

### ④ どのように学習したか

- **モデル**: ニューラルネット（MLP） … 隠れ層 16-16。scikit-learn、観測は標準化してから入力。
- **大きさ**: 434 重み・ファイル 47 KB（skops 形式）
- **横ずらし拡張**: あり（横 ±6/±12 cm・向き ±8° をずらした観測に、戻る向きの舵を足したラベル）
- **学習**: CPU で 1.19 秒・seed 0（1 回だけ）。MLP は early stopping。

### ⑤ どの指標で評価されているか

2 段階で評価しています。**オフラインの数字だけでは選べない** のがこのモデルの一番大事な注意点です。

| 評価 | 指標 | このモデル | 手本 |
|---|---|---|---|
| オフライン（検証周） | 舵の誤差 MAE | 1.64° | — |
| オフライン（検証周） | 目標速度の誤差 MAE | 0.024 m/s | — |
| 閉ループ（sim で自分で走る・最大 3 周） | ベストラップ | 13.90 s | 13.60 s |
| 閉ループ | 周回できた数 | 2 | 2 |
| 閉ループ | 壁接触 | 0 回 | 0 回 |
| 閉ループ | 横ずれ rms | 7.1 cm | 1.8 cm |
| 速さ | 1 回の判断（観測 1 行 → 行動） | 0.16 ms | — |

- 閉ループの sim は運動学モデル＋舵の一次遅れ 80 ms＋横 G 上限 4.41 m/s²。方策は約 17 Hz で回す。
- 判断の時間は、作成した PC（Colab など）の CPU での値。実機の小さな計算機ではこれより遅い。

#### 同じタスク、違う大きさ（同じ手本・同じ分け方で学習した仲間）

| モデル | 大きさ | ファイル | 1 回の判断 | 舵の誤差 | ベストラップ | 壁接触 |
|---|---|---|---|---|---|---|
| [線形回帰＋拡張](https://huggingface.co/mizuno0522/minicar-il-linear-aug) | 16 重み | 19 KB | 0.14 ms | 3.00° | 15.45 s | 6 |
| [MLP-tiny＋拡張](https://huggingface.co/mizuno0522/minicar-il-mlp-tiny-aug) | 82 重み | 43 KB | 0.15 ms | 2.46° | 14.00 s | 6 |
| **[MLP-small＋拡張](https://huggingface.co/mizuno0522/minicar-il-mlp-small-aug)** | 434 重み | 47 KB | 0.16 ms | 1.64° | 13.90 s | 0 |
| [MLP-base＋拡張](https://huggingface.co/mizuno0522/minicar-il-mlp-base-aug) | 4,802 重み | 81 KB | 0.16 ms | 1.16° | 14.05 s | 2 |
| [MLP-large＋拡張](https://huggingface.co/mizuno0522/minicar-il-mlp-large-aug) | 134,146 重み | 1093 KB | 0.20 ms | 1.02° | 14.10 s | 3 |
| [勾配ブースティング＋拡張](https://huggingface.co/mizuno0522/minicar-il-gbm-aug) | 24,400 木のノード | 3226 KB | 2.83 ms | 1.01° | 13.90 s | 0 |

Whisper の tiny〜large と同じく、大きいほどオフラインの誤差は小さくなりやすいが、走らせた成績・速さ・ファイルの大きさまで含めると、一番大きいものが一番とは限らない。

### 限界と注意（わかっている失敗）

- **共変量シフト**: 手本が通らなかった「少しずれた状態」に入ると戻り方を知らず、ずれが広がることがある。横ずらし拡張なしの NN で特に起きやすい。
- **手本の癖も真似る**: 下手な手本から学習すると、同じコーナーで同じように当たる。
- **舵を逆算した手本**（記録に舵が無い bag）では、タイヤが滑っている区間の舵が実際より小さく出る。
- **評価は seed 0 の 1 回・sim だけ**。ばらつきや実機での成績は測っていない（実機の実効舵角は sim より小さい）。
- **指令の遅れ・舵の効きが弱い・滑る路面では崩れる**: 第 4 回のミニカー RL ラボで、同じ模倣学習の方策（模倣＋DAgger）は、指令が 0.12 秒遅れると周回できず、舵の効きが 60% では 18.42 秒・壁接触 5 回に落ちた（学習時の条件では 13.62 秒・接触 0 回）。**遅れ 0.12 秒以上・舵 60% 以下では動作を保証しない。**

### 系譜（どのように作られたか）

手本の bag（上手な運転（sim））→ 観測・行動の表 → 横ずらし拡張 → ニューラルネット（MLP） を学習 → sim で閉ループ評価。
事前学習済みのベースモデルは使っていない（ゼロから学習）。

### 論文とのつながり

このモデルの各部分が、どの論文の考えから来ているか。arXiv のリンクがあるので、Hub ではこのモデルが各論文のページ
（Hugging Face Papers）にも並びます。

| 論文 | リンク | このモデルのどこに効いているか |
|---|---|---|
| ALVINN（Pomerleau, NeurIPS 1988） | [NeurIPS 論文集](https://proceedings.neurips.cc/paper/1988/hash/812b4ba287f5ee0bc9d43bbf5bbe87fb-Abstract.html) | 行動クローニングの元祖。「人の運転の観測と操作の組を、そのまま回帰で覚える」というこのモデルの学習方法そのもの |
| End to End Learning for Self-Driving Cars ＝ PilotNet（Bojarski ほか, NVIDIA, 2016） | [arXiv:1604.07316](https://arxiv.org/abs/1604.07316) | 横ずらし拡張。左右のカメラで「ずれた視点」を作り、戻る向きの舵を付けて学習した方法を、観測の数字で真似ている |
| A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning ＝ DAgger（Ross ほか, AISTATS 2011） | [arXiv:1011.0686](https://arxiv.org/abs/1011.0686) | 共変量シフト（オフラインで上手でも走らせると外れる）の説明。限界の欄と、今後の改善（外れた状態に手本のラベルを足す） |
| Model Cards for Model Reporting（Mitchell ほか, FAT* 2019） | [arXiv:1810.03993](https://arxiv.org/abs/1810.03993) | このカードの書き方（用途・評価・限界を添えて公開する） |
| Datasheets for Datasets（Gebru ほか, 2018） | [arXiv:1803.09010](https://arxiv.org/abs/1803.09010) | DATASHEET.md の書き方（動機・構成・収集・前処理・用途） |

コースと sim: https://github.com/mizuno0522/jetracer_sim

<sub>このカードは「ミニカー模倣学習ラボ」の `modelcard.py` が 2026-12-02 に自動で書きました。</sub>