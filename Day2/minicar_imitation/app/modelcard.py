# -*- coding: utf-8 -*-
"""第 2 回「モデルを探索する」用：学習したモデルに Model Card (講義の 5 つの問い) と Datasheet を付けて保存・Hub に公開する。

  meta = dataset_meta(edf, expert, desc, src, path)          # 手本の bag の Datasheet 用の情報
  d = save_bundle(row, infos[row["aug"]], meta, expert, rows, out_dir, namespace="you")
  push_bundle(d, "you/minicar-il-mlp-small-aug", token)      # Hugging Face Hub へ (トークンがあるときだけ)

フォルダの中身: README.md (Model Card)・DATASHEET.md・model.skops・config.json
bag や軌跡などのデータそのものは入れない (要約の数字だけ)。
"""
import json
import math
from datetime import date
from pathlib import Path

import explore as E
import policy as P
import track as T

REPO_PREFIX = "minicar-il-"
COLLECTION_TITLE = "Mini-car imitation: same task, different sizes"  # 日本語のタイトルは Hub に「Invalid title」で断られる

# サンプル bag の出どころ (Datasheet の「収集方法」)。キーは bag のファイル名。
ORIGIN = {
    "sim_good": dict(title="上手な運転（sim）", how="jetracer_sim の簡易シミュレータ（運動学モデル＋舵の一次遅れ＋横 G 上限）を "
                     "既定のパラメータで走らせた記録。M-05 コース。", who="講座用に自作（make_samples.py で再生成できる）"),
    "sim_weak_steer": dict(title="舵が効かない車（sim）", how="同じ sim で舵の実現率を 0.6 にした「下手な手本」。ヘアピンで膨らんで壁に当たる。",
                           who="講座用に自作"),
    "sim_overdrive": dict(title="突っ込みすぎる車（sim）", how="同じ sim で目標横 G 6.0・減速 5.5・最高速 3.0 m/s にした「下手な手本」。",
                          who="講座用に自作"),
    "m05_mppi_ghost": dict(title="M-05 MPPI ゴースト（記録）", how="jetracer_sim の MPPI 制御で M-05 を走った記録（10 Hz の CSV）を "
                           "20 Hz に補間して bag にしたもの。舵の記録は無い。", who="jetracer_sim（github.com/mizuno0522/jetracer_sim）"),
}
# 論文とのつながり: (論文, arXiv ID or None, このモデルのどこに効いているか)
PAPERS = [
    ("ALVINN（Pomerleau, NeurIPS 1988）", None,
     "行動クローニングの元祖。「人の運転の観測と操作の組を、そのまま回帰で覚える」というこのモデルの学習方法そのもの"),
    ("End to End Learning for Self-Driving Cars ＝ PilotNet（Bojarski ほか, NVIDIA, 2016）", "1604.07316",
     "横ずらし拡張。左右のカメラで「ずれた視点」を作り、戻る向きの舵を付けて学習した方法を、観測の数字で真似ている"),
    ("A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning ＝ DAgger（Ross ほか, AISTATS 2011）",
     "1011.0686", "共変量シフト（オフラインで上手でも走らせると外れる）の説明。限界の欄と、今後の改善（外れた状態に手本のラベルを足す）"),
    ("Model Cards for Model Reporting（Mitchell ほか, FAT* 2019）", "1810.03993", "このカードの書き方（用途・評価・限界を添えて公開する）"),
    ("Datasheets for Datasets（Gebru ほか, 2018）", "1803.09010", "DATASHEET.md の書き方（動機・構成・収集・前処理・用途）"),
]
PAPER_TITLE_EN = [
    "ALVINN: An Autonomous Land Vehicle in a Neural Network (Pomerleau, NIPS 1988)",
    "End to End Learning for Self-Driving Cars, a.k.a. PilotNet (Bojarski et al., NVIDIA, 2016)",
    "A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning, a.k.a. DAgger (Ross et al., AISTATS 2011)",
    "Model Cards for Model Reporting (Mitchell et al., FAT* 2019)",
    "Datasheets for Datasets (Gebru et al., 2018)",
]
PAPER_ROLE_EN = [
    "The origin of behavior cloning: learning to map observed situations to the driver's actions by regression, i.e. this model's training method",
    "Lateral-shift augmentation: PilotNet used left/right cameras to create off-centre views labelled with a corrective steer; this model does the same on its numeric observations",
    "Covariate shift (good offline, drifts when driving) and the planned improvement (relabel states the policy visits)",
    "How this card is written (intended use, evaluation and limitations published with the model)",
    "How DATASHEET.md is written (motivation, composition, collection, preprocessing, uses)",
]
ALVINN_URL = "https://proceedings.neurips.cc/paper/1988/hash/812b4ba287f5ee0bc9d43bbf5bbe87fb-Abstract.html"
ARXIV_IDS = [a for _, a, _ in PAPERS if a]

ORIGIN_EN = {
    "sim_good": dict(title="Good driver (sim)", how="Recorded from the jetracer_sim simple simulator (kinematic model + first-order steering lag + "
                     "lateral-acceleration limit) with default parameters on the M-05 course.", who="Made for the course (regenerate with make_samples.py)"),
    "sim_weak_steer": dict(title="Weak-steering car (sim)", how="Same simulator with steering realization 0.6: a deliberately poor demonstrator that runs wide "
                           "in the hairpin and hits the wall.", who="Made for the course"),
    "sim_overdrive": dict(title="Over-driving car (sim)", how="Same simulator with target lateral acceleration 6.0, braking 5.5 and top speed 3.0 m/s: "
                          "a deliberately poor demonstrator.", who="Made for the course"),
    "m05_mppi_ghost": dict(title="M-05 MPPI ghost (recorded)", how="A jetracer_sim run on M-05 by an MPPI controller (10 Hz CSV) interpolated to 20 Hz "
                           "and written as a bag. No steering was recorded.", who="jetracer_sim (github.com/mizuno0522/jetracer_sim)"),
}
FAMILY_EN = {
    "線形回帰": ("Linear model (Ridge regression)", "weighted sum of the 7 observations + bias, per output"),
    "MLP-tiny": ("Neural network (MLP)", "hidden layer 8"),
    "MLP-small": ("Neural network (MLP)", "hidden layers 16-16"),
    "MLP-base": ("Neural network (MLP)", "hidden layers 64-64"),
    "MLP-large": ("Neural network (MLP)", "hidden layers 256-256-256"),
    "勾配ブースティング": ("Tree ensemble (HistGradientBoosting)", "up to 200 trees x 2 outputs (steering and speed modelled separately)"),
}
NAME_EN = {"線形回帰": "Linear", "勾配ブースティング": "Gradient boosting"}
FEATURES_EN = ["cross-track error", "heading error", "speed"] + [f"curvature +{a} m" for a in P.AHEAD]


def repo_name(row):
    return REPO_PREFIX + row["slug"]


def dataset_meta(edf, expert, desc, steer_src, path=None, label=None):
    stem = Path(str(path)).stem if path else ""
    o = ORIGIN.get(stem, dict(title=label or stem or "利用者がアップロードした bag", how="利用者が用意した走行記録（出どころはこのカードでは不明）",
                              who="利用者"))
    oe = ORIGIN_EN.get(stem, dict(title=label or stem or "User-uploaded bag", how="A driving log supplied by the user (origin unknown to this card).",
                                  who="User"))
    X, Y, lap, _ = P.dataset(edf)
    return dict(title_en=oe["title"], how_en=oe["how"], who_en=oe["who"], title=o["title"], how=o["how"], who=o["who"], file=Path(str(path)).name if path else "",
                desc=" ".join(str(desc).split()), steer_src=steer_src, rows_raw=int(len(edf)), rows_used=int(len(X)),
                laps=int(expert["laps"]), best_lap_s=expert["best_lap_s"], contacts=int(expert["wall_contacts"]),
                cte_rms_cm=round(expert["cte_rms_m"] * 100, 1), duration_s=round(float(edf["t"].iloc[-1] - edf["t"].iloc[0]), 1)
                if "t" in edf else None, is_sample=stem in ORIGIN)


def _f(v, nd=2, unit=""):
    return "—" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{nd}f}{unit}"


def _yaml(row, meta, namespace):
    name = repo_name(row)
    m = [("mae", round(row["steer_mae_deg"], 3), "Steering MAE, held-out lap, offline [deg]"),
         ("mae", round(row["speed_mae"], 3), "Target-speed MAE, held-out lap, offline [m/s]"),
         ("lap_time", row["best_lap_s"] if row["best_lap_s"] else 0, "Best lap, closed-loop sim, up to 3 laps [s] (0 = no lap completed)"),
         ("laps", row["laps"], "Laps completed, closed-loop sim"),
         ("wall_contacts", row["wall_contacts"], "Wall contacts, closed-loop sim")]
    metrics = "\n".join(f"          - type: {t}\n            value: {v}\n            name: \"{n}\"" for t, v, n in m)
    return f"""---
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
  - name: {name}
    results:
      - task:
          type: tabular-regression
          name: Behavior cloning (7 observations -> steering angle, target speed)
        dataset:
          type: custom
          name: "{meta.get('title_en', meta['title'])}"
        metrics:
{metrics}
---
"""


def _card_ja(row, info, meta, expert, siblings=None, namespace=None):
    """Model Card の日本語本文 (講義の 5 つの問いの順)。siblings: 同じ手本で学習した他の大きさの行 (サイズ表に使う)。"""
    fam = E.FAMILY[row["name"]]
    name = repo_name(row)
    aug = "あり（横 ±6/±12 cm・向き ±8° をずらした観測に、戻る向きの舵を足したラベル）" if row["aug"] else "なし"
    lap = f"{row['best_lap_s']:.2f} s" if row["best_lap_s"] else "周回できず"
    e_lap = _f(expert["best_lap_s"], 2, " s")
    feats = "\n".join(f"| {i} | {f} | {u} |" for i, (f, u) in enumerate(zip(
        P.FEATURES, ["m（参照線から左が正）", "rad（参照線の向きとの差）", "m/s"] + ["1/m（左カーブが正）"] * 4)))
    sib = ""
    if siblings:
        same = [s for s in siblings if s["aug"] == row["aug"]]
        link = (lambda s: f"[{s['label']}](https://huggingface.co/{namespace}/{repo_name(s)})") if namespace else (lambda s: s["label"])
        sib = ("\n### 同じタスク、違う大きさ（同じ手本・同じ分け方で学習した仲間）\n\n"
               "| モデル | 大きさ | ファイル | 1 回の判断 | 舵の誤差 | ベストラップ | 壁接触 |\n|---|---|---|---|---|---|---|\n" +
               "\n".join(f"| {'**' if s is row else ''}{link(s)}{'**' if s is row else ''} | {s['params']:,} {s['params_unit']} | "
                         f"{s['file_kb']:.0f} KB | {s['latency_ms']:.2f} ms | {s['steer_mae_deg']:.2f}° | "
                         f"{_f(s['best_lap_s'], 2, ' s') if s['best_lap_s'] else '周回できず'} | {s['wall_contacts']} |" for s in same) +
               "\n\nWhisper の tiny〜large と同じく、大きいほどオフラインの誤差は小さくなりやすいが、"
               "走らせた成績・速さ・ファイルの大きさまで含めると、一番大きいものが一番とは限らない。\n")
    refs = "\n".join(f"| {t} | {f'[arXiv:{a}](https://arxiv.org/abs/{a})' if a else f'[NeurIPS 論文集]({ALVINN_URL})'} | {w} |" for t, a, w in PAPERS)
    data_warn = ("" if meta["is_sample"] else
                 "\n> ⚠️ 利用者がアップロードした bag で学習したモデルです。bag そのものは含みませんが、"
                 "モデルは運転の癖を覚えています。公開してよい記録かを確認してください。\n")
    return f"""自動運転ミニカーの **手本の運転を真似る小さな方策**（行動クローニング）。
「ミニカー模倣学習ラボ」（AI プログラミングラボ 2026）で、走行 rosbag からその場で学習したものです。
{data_warn}
## ① 何をするためのモデルか

- **用途**: jetracer_sim の M-05 コースで、手本（{meta['title']}）と同じように舵と速度を決める。
- **想定する使い方**: 講座の教材。模倣学習・共変量シフト・モデルの大きさ比べを、シミュレータで確かめる。
- **想定外の使い方**: 実機のミニカーをこのまま走らせること（sim でしか評価していない）、M-05 以外のコース、人や物がいる場所。

## ② どんな入力と出力か

**入力（観測 7 個）** … カメラ画像ではなく、位置と地図から作った数字。

| # | 観測 | 単位 |
|---|---|---|
{feats}

**出力（行動 2 個）** … 舵角 [rad]（左が正、±{math.degrees(T.DELTA_MAX):.0f}° 程度で頭打ち）・0.3 秒後の目標速度 [m/s]。

```python
from huggingface_hub import hf_hub_download
import skops.io as sio

path = hf_hub_download("{namespace or '<ユーザー名>'}/{name}", "model.skops")
print(sio.get_untrusted_types(file=path))           # 中身の型を確かめてから読む
model = sio.load(path, trusted=sio.get_untrusted_types(file=path))
steer_rad, v_target = model.predict([[0.02, 0.05, 1.8, 0.0, 0.3, 0.9, 1.2]])[0]
```

## ③ どんなデータから学習したか

- **手本**: {meta['title']}（`{meta['file']}`）… {meta['how']}
- **大きさ**: 20 Hz で {meta['rows_raw']} 行（{_f(meta['duration_s'], 1, ' s')}）・{meta['laps']} 周。走行中（0.3 m/s 超）の {meta['rows_used']} 組を使用。
- **手本の舵**: {meta['steer_src']}
- **手本の成績**: ベスト {e_lap}・壁接触 {meta['contacts']} 回・横ずれ rms {meta['cte_rms_cm']} cm
- **分け方**: {info['split']}（学習 {info['n_train']} 組・検証 {info['n_val']} 組）
- 詳しくは [DATASHEET.md](DATASHEET.md)。bag そのものは公開していません。

## ④ どのように学習したか

- **モデル**: {fam['kind']} … {fam['arch']}。scikit-learn、観測は標準化してから入力。
- **大きさ**: {row['params']:,} {row['params_unit']}・ファイル {row['file_kb']:.0f} KB（skops 形式）
- **横ずらし拡張**: {aug}
- **学習**: CPU で {row['train_s']:.2f} 秒・seed 0（1 回だけ）。MLP は early stopping。

## ⑤ どの指標で評価されているか

2 段階で評価しています。**オフラインの数字だけでは選べない** のがこのモデルの一番大事な注意点です。

| 評価 | 指標 | このモデル | 手本 |
|---|---|---|---|
| オフライン（検証周） | 舵の誤差 MAE | {row['steer_mae_deg']:.2f}° | — |
| オフライン（検証周） | 目標速度の誤差 MAE | {row['speed_mae']:.3f} m/s | — |
| 閉ループ（sim で自分で走る・最大 3 周） | ベストラップ | {lap} | {e_lap} |
| 閉ループ | 周回できた数 | {row['laps']} | {expert['laps']} |
| 閉ループ | 壁接触 | {row['wall_contacts']} 回 | {expert['wall_contacts']} 回 |
| 閉ループ | 横ずれ rms | {row['cte_rms_m'] * 100:.1f} cm | {expert['cte_rms_m'] * 100:.1f} cm |
| 速さ | 1 回の判断（観測 1 行 → 行動） | {row['latency_ms']:.2f} ms | — |

- 閉ループの sim は運動学モデル＋舵の一次遅れ 80 ms＋横 G 上限 4.41 m/s²。方策は約 {E.POLICY_HZ:.0f} Hz で回す。
- 判断の時間は、作成した PC（Colab など）の CPU での値。実機の小さな計算機ではこれより遅い。
{sib}
## 限界と注意（わかっている失敗）

- **共変量シフト**: 手本が通らなかった「少しずれた状態」に入ると戻り方を知らず、ずれが広がることがある。横ずらし拡張なしの NN で特に起きやすい。
- **手本の癖も真似る**: 下手な手本から学習すると、同じコーナーで同じように当たる。
- **舵を逆算した手本**（記録に舵が無い bag）では、タイヤが滑っている区間の舵が実際より小さく出る。
- **評価は seed 0 の 1 回・sim だけ**。ばらつきや実機での成績は測っていない（実機の実効舵角は sim より小さい）。
- **指令の遅れ・舵の効きが弱い・滑る路面では崩れる**: 第 4 回のミニカー RL ラボで、同じ模倣学習の方策（模倣＋DAgger）は、指令が 0.12 秒遅れると周回できず、舵の効きが 60% では 18.42 秒・壁接触 5 回に落ちた（学習時の条件では 13.62 秒・接触 0 回）。**遅れ 0.12 秒以上・舵 60% 以下では動作を保証しない。**

## 系譜（どのように作られたか）

手本の bag（{meta['title']}）→ 観測・行動の表 → {"横ずらし拡張 → " if row['aug'] else ""}{fam['kind']} を学習 → sim で閉ループ評価。
事前学習済みのベースモデルは使っていない（ゼロから学習）。

## 論文とのつながり

このモデルの各部分が、どの論文の考えから来ているか。arXiv のリンクがあるので、Hub ではこのモデルが各論文のページ
（Hugging Face Papers）にも並びます。

| 論文 | リンク | このモデルのどこに効いているか |
|---|---|---|
{refs}

コースと sim: https://github.com/mizuno0522/jetracer_sim

<sub>このカードは「ミニカー模倣学習ラボ」の `modelcard.py` が {date.today().isoformat()} に自動で書きました。</sub>
"""


def _datasheet_ja(meta, info):
    return f"""
Gebru ほか「Datasheets for Datasets」（arXiv:1803.09010）の問いの順に、手本の走行記録を説明します。
**この記録（bag）そのものは公開していません。** 下の数字は要約です。

## 動機（何のために作ったか）
模倣学習の手本として、M-05 コースを走るミニカーの「状態と操作」を集めるため。

## 構成（何が入っているか）
- 形式: ROS 2 bag（{meta['desc']}）
- 1 行 = 1 時刻（20 Hz にそろえたあと）: 位置 x・y [m]、向き yaw [rad]、速度 v [m/s]、舵角 steer_rad [rad]（あれば）
- 大きさ: {meta['rows_raw']} 行・{_f(meta['duration_s'], 1, ' s')}・{meta['laps']} 周
- 手本の成績: ベスト {_f(meta['best_lap_s'], 2, ' s')}・壁接触 {meta['contacts']} 回・横ずれ rms {meta['cte_rms_cm']} cm
- 個人情報: 含まない（車の位置と操作だけ）

## 収集方法（どうやって集めたか）
- {meta['how']}
- 作った人: {meta['who']}

## 前処理（学習の前に何をしたか）
- 20 Hz にそろえ、走行中（0.3 m/s 超）の行だけを使用（{meta['rows_used']} 組）
- 舵: {meta['steer_src']}
- 学習と検証の分け方: {info['split']}
- 横ずらし拡張を使うモデルは、学習用の行から人工的な「ずれた観測」を足している（検証には足さない）

## 用途（何に使ってよいか）
- 講座の教材として、模倣学習と評価の考え方を確かめるため
- 実機の制御に直接使うことは想定していない

## 配布と保守
- bag は配布していない。学習したモデルと、このシートだけを公開
- サンプルの bag は `make_samples.py` で作り直せる
"""


def _demote(md):
    """日本語本文の見出しを 1 段下げる (英語の下に「日本語」節として入れるため)。"""
    out = []
    for line in md.splitlines():
        out.append("#" + line if line.startswith("##") else line)
    return "\n".join(out)


def _steer_en(src):
    return "logged steering angle (steer_rad)" if "ログ" in src else "steering back-computed from yaw rate and speed"


def _split_en(split):
    import re
    m = re.search(r"周回 (\d+)", split)
    return f"lap {m.group(1)} held out for validation" if m else "random 20% held out for validation"


def _label_en(s):
    return NAME_EN.get(s["name"], s["name"]) + (" + aug" if s["aug"] else "")


def card_md(row, info, meta, expert, siblings=None, namespace=None):
    """Model Card: 英語が先、日本語が後。YAML メタデータ・arXiv リンクは英語側にも入る。"""
    kind, arch = FAMILY_EN[row["name"]]
    name = repo_name(row)
    ns = namespace or "<user>"
    lap = f"{row['best_lap_s']:.2f} s" if row["best_lap_s"] else "no lap completed"
    e_lap = _f(expert["best_lap_s"], 2, " s")
    feats = "\n".join(f"| {i} | {f} | {u} |" for i, (f, u) in enumerate(zip(
        FEATURES_EN, ["m (left of reference line is +)", "rad (vs. reference heading)", "m/s"] + ["1/m (left turn is +)"] * 4)))
    sib = ""
    if siblings:
        same = [s for s in siblings if s["aug"] == row["aug"]]
        link = (lambda s: f"[{_label_en(s)}](https://huggingface.co/{namespace}/{repo_name(s)})") if namespace else _label_en
        sib = ("\n### Same task, different sizes (siblings trained on the same demonstration and split)\n\n"
               "| Model | Size | File | Latency | Steering MAE | Best lap | Wall contacts |\n|---|---|---|---|---|---|---|\n" +
               "\n".join(f"| {'**' if s is row else ''}{link(s)}{'**' if s is row else ''} | {s['params']:,} "
                         f"{'weights' if s['params_unit'] == '重み' else 'tree nodes'} | {s['file_kb']:.0f} KB | {s['latency_ms']:.2f} ms | "
                         f"{s['steer_mae_deg']:.2f}° | {_f(s['best_lap_s'], 2, ' s') if s['best_lap_s'] else 'no lap'} | {s['wall_contacts']} |"
                         for s in same) +
               "\n\nAs with Whisper tiny to large-v3, bigger models tend to have lower offline error, but once closed-loop driving, "
               "speed and file size are counted, the biggest model is not necessarily the best.\n")
    refs = "\n".join(f"| {te} | {f'[arXiv:{a}](https://arxiv.org/abs/{a})' if a else f'[NeurIPS proceedings]({ALVINN_URL})'} | {w} |"
                     for (t, a, _), te, w in zip(PAPERS, PAPER_TITLE_EN, PAPER_ROLE_EN))
    warn = ("" if meta["is_sample"] else "\n> ⚠️ Trained on a user-uploaded bag. The bag itself is not included, but the model has learned "
            "that driver's habits. Make sure the recording may be shared.\n")
    unit = "weights" if row["params_unit"] == "重み" else "tree nodes"
    en = f"""
# 🧠 {name}

A **small driving policy that imitates a demonstrator** (behavior cloning) for an autonomous mini-car, trained on the fly from a
driving rosbag in the "Mini-car Imitation Lab" (AI Programming Lab 2026).
(日本語の説明は下にあります / Japanese version below.)
{warn}
## 1. What is it for?

- **Use**: choose steering and speed on the M-05 course of jetracer_sim, the way the demonstrator ({meta.get('title_en', meta['title'])}) did.
- **Intended use**: teaching material for imitation learning, covariate shift and model-size comparison in simulation.
- **Out of scope**: driving a real car as-is (evaluated in simulation only), other courses, anywhere with people or obstacles.

## 2. Inputs and outputs

**Input: 7 observations**, computed from pose and the course map (no camera images).

| # | Observation | Unit |
|---|---|---|
{feats}

**Output: 2 actions**: steering angle [rad] (left is +, saturates near ±{math.degrees(T.DELTA_MAX):.0f}°) and target speed 0.3 s ahead [m/s].

```python
from huggingface_hub import hf_hub_download
import skops.io as sio

path = hf_hub_download("{ns}/{name}", "model.skops")
print(sio.get_untrusted_types(file=path))           # inspect the types before loading
model = sio.load(path, trusted=sio.get_untrusted_types(file=path))
steer_rad, v_target = model.predict([[0.02, 0.05, 1.8, 0.0, 0.3, 0.9, 1.2]])[0]
```

## 3. Training data

- **Demonstration**: {meta.get('title_en', meta['title'])} (`{meta['file']}`). {meta.get('how_en', meta['how'])}
- **Size**: {meta['rows_raw']} rows at 20 Hz ({_f(meta['duration_s'], 1, ' s')}), {meta['laps']} laps; {meta['rows_used']} moving samples (> 0.3 m/s) used.
- **Demonstrator steering**: {_steer_en(meta['steer_src'])}
- **Demonstrator result**: best lap {e_lap}, {meta['contacts']} wall contacts, cross-track RMS {meta['cte_rms_cm']} cm
- **Split**: {_split_en(info['split'])} ({info['n_train']} training / {info['n_val']} validation samples)
- See [DATASHEET.md](DATASHEET.md). The bag itself is not published.

## 4. Training procedure

- **Model**: {kind}, {arch}. scikit-learn; observations are standardized.
- **Size**: {row['params']:,} {unit}, {row['file_kb']:.0f} KB file (skops format)
- **Lateral-shift augmentation**: {"yes (observations shifted ±6/±12 cm sideways and ±8° in heading, labelled with a corrective steering term)" if row['aug'] else "no"}
- **Training**: {row['train_s']:.2f} s on CPU, seed 0 (single run). MLPs use early stopping.

## 5. Evaluation

Evaluated in two stages. **Offline numbers alone are not enough to choose a model**: this is the key caveat.

| Stage | Metric | This model | Demonstrator |
|---|---|---|---|
| Offline (held-out lap) | Steering MAE | {row['steer_mae_deg']:.2f}° | — |
| Offline (held-out lap) | Target-speed MAE | {row['speed_mae']:.3f} m/s | — |
| Closed loop (drives itself in sim, up to 3 laps) | Best lap | {lap} | {e_lap} |
| Closed loop | Laps completed | {row['laps']} | {expert['laps']} |
| Closed loop | Wall contacts | {row['wall_contacts']} | {expert['wall_contacts']} |
| Closed loop | Cross-track RMS | {row['cte_rms_m'] * 100:.1f} cm | {expert['cte_rms_m'] * 100:.1f} cm |
| Speed | Latency per decision (1 row -> action) | {row['latency_ms']:.2f} ms | — |

- The closed-loop sim is a kinematic model + 80 ms steering lag + 4.41 m/s² lateral-acceleration limit; the policy runs at about {E.POLICY_HZ:.0f} Hz.
- Latency was measured on the training machine's CPU (e.g. Colab); a small on-board computer will be slower.
{sib}
## Limitations

- **Covariate shift**: once the car drifts into states the demonstrator never visited, the policy may not know how to recover and the error grows. Most visible for MLPs without augmentation.
- **Copies the demonstrator's habits**: cloning a poor driver reproduces the same mistakes in the same corners.
- **Back-computed steering** (bags without a steering log) under-estimates steering where the tyres slide.
- **Single seed, simulation only**: variance and real-car performance were not measured (the real car's effective steering is smaller than the sim's).
- **Command delay, weak steering and slippery surfaces break it**: in the lecture-4 mini-car RL lab, an imitation policy of the same kind (imitation + DAgger) could not complete a lap with a 0.12 s command delay, and with 60% steering effectiveness it dropped to 18.42 s with 5 wall contacts (13.62 s, 0 contacts under the training conditions). **Not guaranteed to work with a command delay of 0.12 s or more, or steering effectiveness of 60% or less.**

## Lineage

Demonstration bag ({meta.get('title_en', meta['title'])}) -> observation/action table -> {"lateral-shift augmentation -> " if row['aug'] else ""}{kind} trained -> closed-loop evaluation in sim.
No pre-trained base model (trained from scratch).

## Related papers

Which idea each part of this model comes from. Because the card links to arXiv, the Hub also lists this model on each paper's page (Hugging Face Papers).

| Paper | Link | Where it shows up in this model |
|---|---|---|
{refs}

Course and simulator: https://github.com/mizuno0522/jetracer_sim

---

## 日本語（Japanese）

"""
    return _yaml(row, meta, namespace) + en + _demote(_card_ja(row, info, meta, expert, siblings, namespace))


def datasheet_md(meta, info):
    en = f"""# Datasheet: {meta.get('title_en', meta['title'])}

Describes the demonstration log following the questions of Gebru et al., "Datasheets for Datasets" (arXiv:1803.09010).
**The recording (bag) itself is not published.** The numbers below are a summary. (日本語は下にあります / Japanese below.)

## Motivation
To collect the "state and action" of a mini-car driving the M-05 course as a demonstration for imitation learning.

## Composition
- Format: ROS 2 bag (topics: {', '.join(sorted(set(__import__('re').findall(r'/[a-z_]+(?:/[a-z_]+)*', meta['desc'])))) or 'see Japanese section'})
- One row = one time step (after resampling to 20 Hz): position x, y [m], yaw [rad], speed v [m/s], steering steer_rad [rad] (if logged)
- Size: {meta['rows_raw']} rows, {_f(meta['duration_s'], 1, ' s')}, {meta['laps']} laps
- Demonstrator result: best lap {_f(meta['best_lap_s'], 2, ' s')}, {meta['contacts']} wall contacts, cross-track RMS {meta['cte_rms_cm']} cm
- Personal data: none (only the car's pose and controls)

## Collection process
- {meta.get('how_en', meta['how'])}
- Created by: {meta.get('who_en', meta['who'])}

## Preprocessing
- Resampled to 20 Hz; only moving rows (> 0.3 m/s) used ({meta['rows_used']} samples)
- Steering: {_steer_en(meta['steer_src'])}
- Train/validation split: {_split_en(info['split'])}
- Models with lateral-shift augmentation add synthetic shifted observations to the training rows only (not to validation)

## Uses
- Teaching material for imitation learning and evaluation
- Not intended for direct control of a real car

## Distribution and maintenance
- The bag is not distributed; only the trained models and this sheet are published
- Sample bags can be regenerated with `make_samples.py`

---

## 日本語（Japanese）

"""
    return en + _demote(_datasheet_ja(meta, info))


def save_bundle(row, info, meta, expert, siblings, out_dir, namespace=None):
    """1 モデル分のフォルダを作る: README.md・DATASHEET.md・model.skops・config.json。"""
    import skops.io as sio
    d = Path(out_dir) / repo_name(row)
    d.mkdir(parents=True, exist_ok=True)
    sio.dump(E.slim(row["model"]), d / "model.skops")
    (d / "README.md").write_text(card_md(row, info, meta, expert, siblings, namespace), encoding="utf-8")
    (d / "DATASHEET.md").write_text(datasheet_md(meta, info), encoding="utf-8")
    cfg = dict(features=P.FEATURES, feature_units=["m", "rad", "m/s"] + ["1/m"] * 4, outputs=["steer_rad", "v_target_mps"],
               lookahead_m=list(P.AHEAD), sample_hz=P.HZ, policy_hz=round(E.POLICY_HZ, 1), augmentation=bool(row["aug"]),
               family=row["name"], params=row["params"], params_unit=row["params_unit"],
               eval=dict(steer_mae_deg=round(row["steer_mae_deg"], 4), speed_mae=round(row["speed_mae"], 4),
                         best_lap_s=row["best_lap_s"], laps=row["laps"], wall_contacts=row["wall_contacts"],
                         cte_rms_m=round(row["cte_rms_m"], 4), latency_ms=round(row["latency_ms"], 4)),
               expert=dict(title=meta["title"], best_lap_s=meta["best_lap_s"], wall_contacts=meta["contacts"]))
    (d / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    return d


def save_all(rows, infos, meta, expert, out_dir, namespace=None, only_aug=None):
    """全モデル分を保存して、フォルダの一覧を返す。only_aug=True なら拡張ありだけ。"""
    pick = [r for r in rows if only_aug is None or r["aug"] == only_aug]
    return [save_bundle(r, infos[r["aug"]], meta, expert, rows, out_dir, namespace) for r in pick]


CARD_FILES = ["README.md", "DATASHEET.md", "config.json"]
ALL_FILES = CARD_FILES + ["model.skops"]


def push_bundle(folder, repo_id, token, private=False, files=None):
    """フォルダの中身を Hub のモデルリポジトリに上げる。上がるのは README・DATASHEET・model.skops・config.json だけ。
    files=CARD_FILES ならカードだけ (モデルはそのまま)。"""
    from huggingface_hub import HfApi
    api = HfApi(token=token)
    api.create_repo(repo_id, repo_type="model", private=private, exist_ok=True)
    api.upload_folder(repo_id=repo_id, folder_path=str(folder), repo_type="model",
                      allow_patterns=files or ALL_FILES,
                      commit_message="Update model card" + ("" if files == CARD_FILES else " and model") + " from the Mini-car Imitation Lab")
    return f"https://huggingface.co/{repo_id}"


def push_all(folders, token, private=False, collection=True):
    """まとめて公開し、Whisper のように 1 つのコレクションに並べる。戻り値: (各 URL, コレクション URL)。"""
    from huggingface_hub import HfApi
    api = HfApi(token=token)
    user = api.whoami()["name"]
    urls = [push_bundle(f, f"{user}/{Path(f).name}", token, private) for f in folders]
    curl = None
    if collection:
        try:
            c = api.create_collection(COLLECTION_TITLE, namespace=user, private=private, exists_ok=True,
                                      description="Behavior-cloning policies of different sizes trained on the same demonstration (AI Programming Lab 2026, lecture 2)")
            have = {i.item_id for i in c.items}
            for f in folders:
                rid = f"{user}/{Path(f).name}"
                if rid not in have:
                    api.add_collection_item(c.slug, item_id=rid, item_type="model", exists_ok=True)
            curl = f"https://huggingface.co/collections/{c.slug}"
        except Exception as e:  # コレクションは無くてもモデルは公開できている
            print("コレクションは作れませんでした:", e)
    return urls, curl


def trace_papers(arxiv_ids=None, limit=5, token=None):
    """論文から逆にたどる: 論文のタイトルと、同じ論文を引用している Hub のモデル (ダウンロード順)。トークン不要。"""
    from huggingface_hub import HfApi
    api = HfApi(token=token)
    out = []
    for a in arxiv_ids or ARXIV_IDS:
        try:
            title = api.paper_info(a).title
        except Exception:
            title = next((t for t, x, _ in PAPERS if x == a), a)
        try:
            models = [m.id for m in api.list_models(filter=f"arxiv:{a}", sort="downloads", limit=limit)]
        except Exception as e:
            models = [f"(取得できず: {e})"]
        out.append(dict(arxiv=a, title=title, url=f"https://huggingface.co/papers/{a}", models=models))
    return out


def make_collection(user, repo_ids, token, private=False):
    """コレクションを作って (あれば使って) モデルを並べる。失敗したら理由が分かる例外を出す。"""
    from huggingface_hub import HfApi
    api = HfApi(token=token)
    try:
        c = api.create_collection(COLLECTION_TITLE, namespace=user, private=private, exists_ok=True,
                                  description="Behavior-cloning policies of different sizes trained on the same demonstration (AI Programming Lab 2026, lecture 2)")
        have = {i.item_id for i in c.items}
        for rid in repo_ids:
            if rid not in have:
                api.add_collection_item(c.slug, item_id=rid, item_type="model", exists_ok=True)
        return f"https://huggingface.co/collections/{c.slug}"
    except Exception as e:
        resp = getattr(e, "response", None)
        code = getattr(resp, "status_code", None)
        body = (getattr(resp, "text", "") or "")[:300]
        hint = ""
        if code in (401, 403):
            hint = ("トークンにコレクションを書く権限がありません。https://huggingface.co/settings/tokens でこのトークンの "
                    "「Edit permissions」を開き、User permissions の Collections で Write（コレクションへの書き込み）にチェックして保存し、⑩-2 だけをもう一度実行してください。")
        raise RuntimeError(f"HTTP {code}: {body or str(e).splitlines()[0]} {hint}".strip()) from None


LIMIT_JA = '- **指令の遅れ・舵の効きが弱い・滑る路面では崩れる**: 第 4 回のミニカー RL ラボで、同じ模倣学習の方策（模倣＋DAgger）は、指令が 0.12 秒遅れると周回できず、舵の効きが 60% では 18.42 秒・壁接触 5 回に落ちた（学習時の条件では 13.62 秒・接触 0 回）。**遅れ 0.12 秒以上・舵 60% 以下では動作を保証しない。**'
LIMIT_EN = '- **Command delay, weak steering and slippery surfaces break it**: in the lecture-4 mini-car RL lab, an imitation policy of the same kind (imitation + DAgger) could not complete a lap with a 0.12 s command delay, and with 60% steering effectiveness it dropped to 18.42 s with 5 wall contacts (13.62 s, 0 contacts under the training conditions). **Not guaranteed to work with a command delay of 0.12 s or more, or steering effectiveness of 60% or less.**'


def patch_hub_limitations(repo_ids, token):
    """公開済みのカード (README.md) の限界欄に LIMIT_EN / LIMIT_JA を足して、README だけを上げ直す (再学習しない)。
    既に入っていれば何もしない。戻り値: [(repo_id, "updated" / "already" / エラー文)]"""
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi(token=token)
    out = []
    for rid in repo_ids:
        try:
            path = hf_hub_download(rid, "README.md", token=token, force_download=True)
            md = open(path, encoding="utf-8").read()
            if "0.12" in md and "18.42" in md:
                out.append((rid, "already")); continue
            en_key, ja_key = "- **Single seed, simulation only**", "- **評価は seed 0 の 1 回・sim だけ**"
            lines, new = md.splitlines(), []
            for ln in lines:
                new.append(ln)
                if ln.startswith(en_key):
                    new.append(LIMIT_EN)
                elif ln.startswith(ja_key):
                    new.append(LIMIT_JA)
            if len(new) != len(lines) + 2:
                out.append((rid, "限界欄が見つからず、追記できませんでした")); continue
            api.upload_file(path_or_fileobj=("\n".join(new) + "\n").encode("utf-8"), path_in_repo="README.md", repo_id=rid,
                            repo_type="model", commit_message="Model card: add known failure under command delay / weak steering (from lecture-4 RL lab)")
            out.append((rid, "updated"))
        except Exception as e:
            out.append((rid, str(e).splitlines()[0][:200]))
    return out
