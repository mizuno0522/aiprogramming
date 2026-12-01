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
COLLECTION_TITLE = "ミニカー模倣学習：同じタスク、違う大きさ"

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
ALVINN_URL = "https://proceedings.neurips.cc/paper/1988/hash/812b4ba287f5ee0bc9d43bbf5bbe87fb-Abstract.html"
ARXIV_IDS = [a for _, a, _ in PAPERS if a]


def repo_name(row):
    return REPO_PREFIX + row["slug"]


def dataset_meta(edf, expert, desc, steer_src, path=None, label=None):
    stem = Path(str(path)).stem if path else ""
    o = ORIGIN.get(stem, dict(title=label or stem or "利用者がアップロードした bag", how="利用者が用意した走行記録（出どころはこのカードでは不明）",
                              who="利用者"))
    X, Y, lap, _ = P.dataset(edf)
    return dict(title=o["title"], how=o["how"], who=o["who"], file=Path(str(path)).name if path else "",
                desc=" ".join(str(desc).split()), steer_src=steer_src, rows_raw=int(len(edf)), rows_used=int(len(X)),
                laps=int(expert["laps"]), best_lap_s=expert["best_lap_s"], contacts=int(expert["wall_contacts"]),
                cte_rms_cm=round(expert["cte_rms_m"] * 100, 1), duration_s=round(float(edf["t"].iloc[-1] - edf["t"].iloc[0]), 1)
                if "t" in edf else None, is_sample=stem in ORIGIN)


def _f(v, nd=2, unit=""):
    return "—" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{nd}f}{unit}"


def _yaml(row, meta, namespace):
    name = repo_name(row)
    m = [("mae", round(row["steer_mae_deg"], 3), "舵の誤差 MAE（検証周・オフライン）[deg]"),
         ("mae", round(row["speed_mae"], 3), "目標速度の誤差 MAE（検証周・オフライン）[m/s]"),
         ("lap_time", row["best_lap_s"] if row["best_lap_s"] else 0, "ベストラップ（sim 閉ループ・最大 3 周）[s]、0 は周回できず"),
         ("laps", row["laps"], "周回できた数（sim 閉ループ）"),
         ("wall_contacts", row["wall_contacts"], "壁接触の回数（sim 閉ループ）")]
    metrics = "\n".join(f"          - type: {t}\n            value: {v}\n            name: \"{n}\"" for t, v, n in m)
    return f"""---
language: ja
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
          name: 行動クローニング（観測 7 → 舵角・目標速度）
        dataset:
          type: custom
          name: "{meta['title']}"
        metrics:
{metrics}
---
"""


def card_md(row, info, meta, expert, siblings=None, namespace=None):
    """Model Card 本文 (講義の 5 つの問いの順)。siblings: 同じ手本で学習した他の大きさの行 (サイズ表に使う)。"""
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
    return _yaml(row, meta, namespace) + f"""
# 🧠 {name}

自動運転ミニカーの **手本の運転を真似る小さな方策**（行動クローニング）。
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


def datasheet_md(meta, info):
    return f"""# Datasheet：{meta['title']}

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


def push_bundle(folder, repo_id, token, private=False):
    """フォルダの中身を Hub のモデルリポジトリに上げる。上がるのは README・DATASHEET・model.skops・config.json だけ。"""
    from huggingface_hub import HfApi
    api = HfApi(token=token)
    api.create_repo(repo_id, repo_type="model", private=private, exist_ok=True)
    api.upload_folder(repo_id=repo_id, folder_path=str(folder), repo_type="model",
                      allow_patterns=["README.md", "DATASHEET.md", "model.skops", "config.json"],
                      commit_message="模倣学習ラボから Model Card とモデルを更新")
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
                                      description="同じ手本・同じタスクを、大きさの違うモデルで真似した比較（AI プログラミングラボ 2026 第 2 回）")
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
