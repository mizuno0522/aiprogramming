# 🧠 ミニカー模倣学習ラボ（Day2）

自動運転ミニカーの走行記録（rosbag）から、その運転を真似る小さなモデル（方策）をその場で学習し、簡易シミュレータで走らせて手本と比べる Gradio デモです。
AIプログラミングラボ 第 2 回（2026/12/2、モデルを探索する／Model Card・Dataset・論文）に合わせて、次の 4 つを足しました。

| 講義の話 | このデモでは（ノートブックのセル） |
|---|---|
| 同じタスク、違う大きさ（Whisper tiny〜large-v3） | ⑧ 線形・MLP tiny / small / base / large・勾配ブースティングを、大きさ・ファイル・判断の速さ・オフラインの誤差・sim の成績で並べる |
| モデルを読む 5 つの問い・Model Card / Datasheets | ⑨ 各モデルに 5 つの問いで Model Card（英語が先・日本語が後）と DATASHEET を自動で書く |
| Hugging Face Hub・huggingface_hub | ⑩ 1 モデル = 1 リポジトリとして公開、⑩-2 コレクションにまとめる |
| 系譜と論文の世界 | ⑪ カードに書いた arXiv の論文から、同じ論文を引用している他のモデルをたどる |

![大きさ比べ](screenshots/size_compare.png)

## モデルの中身（要約）

- **入力**：特徴量 7 個（横ずれ・方位誤差・車速・0.3 / 0.6 / 1.0 / 1.5 m 先の曲率）。カメラ画像は使わない（畳み込みなし）
- **出力**：舵角と 0.3 秒後の目標速度
- **モデル**：線形（7 → 2）、MLP tiny（7 → 8 → 2）/ small（7 → 16 → 16 → 2）/ base（7 → 64 → 64 → 2）/ large（7 → 256 → 256 → 256 → 2、ReLU・Adam）、勾配ブースティング（木 最大 200 本 × 2）
- **評価**：オフライン（検証周の舵の誤差）と閉ループ（sim で走らせたラップ・接触）の両方

全体の IPO と各モデルの詳しい設定は [docs/モデルの中身.md](docs/モデルの中身.md)。

## 公開したモデル（Hugging Face Hub）

| モデル | 大きさ | 舵の誤差 | ベストラップ・接触（sim） |
|---|---|---|---|
| [minicar-il-linear-aug](https://huggingface.co/mizuno0522/minicar-il-linear-aug) | 16 重み | 3.00° | 15.45 s・6 回 |
| [minicar-il-mlp-tiny-aug](https://huggingface.co/mizuno0522/minicar-il-mlp-tiny-aug) | 82 重み | 2.46° | 14.00 s・6 回 |
| [minicar-il-mlp-small-aug](https://huggingface.co/mizuno0522/minicar-il-mlp-small-aug) | 434 重み | 1.64° | **13.90 s・0 回** |
| [minicar-il-mlp-base-aug](https://huggingface.co/mizuno0522/minicar-il-mlp-base-aug) | 4,802 重み | 1.16° | 14.05 s・2 回 |
| [minicar-il-mlp-large-aug](https://huggingface.co/mizuno0522/minicar-il-mlp-large-aug) | 134,146 重み | 1.02° | 14.10 s・3 回 |
| [minicar-il-gbm-aug](https://huggingface.co/mizuno0522/minicar-il-gbm-aug) | 約 2.4 万ノード | 1.01〜1.03° | 13.90 s・0 回 |

手本は 13.60 s・接触 0 回。どれも横ずらし拡張あり・seed 0 の 1 回の結果です（数字は実行ごとに少し変わります）。
**一番大きいモデルが一番ではない**：オフラインの誤差は大きいほど小さくなりますが、走らせて一番だったのは 434 重みの MLP-small でした。拡張なしでは MLP は大きさに関係なく 1 周もできませんでした。

## フォルダの中身

```
Day2/minicar_imitation/
├── README.md            … このファイル
├── 改訂履歴.md          … ノートブックとコードの改訂の記録（コミットは古い順）
├── notebook/
│   ├── minicar_imitation_colab.ipynb   … Colab で開くノートブック（最新版、出力は消してある）
│   └── minicar_imitation_card_update.ipynb … 公開済みカードの限界欄に追記する（再学習なし）
├── app/                 … 模倣学習ラボのコード一式（minicar_imitation.zip を展開したもの）
│   ├── app.py           … Gradio の画面（「📏 大きさ比べ」「📇 Model Card」タブつき）
│   ├── policy.py        … 観測の作り方・学習・横ずらし拡張・sim で走らせる
│   ├── explore.py       … 第 2 回：同じタスクを大きさの違うモデルで解いて並べる
│   ├── modelcard.py     … 第 2 回：Model Card・Datasheet を書き、Hub に公開、論文からたどる
│   ├── viz_il.py / viz.py / track.py / bagio.py … 図、コースと sim、bag の読み込み
│   ├── make_samples.py  … サンプル bag を作り直す
│   ├── requirements.txt
│   ├── README.md        … アプリ自体の説明（講座の 6 項目つき）
│   ├── data/            … コース（M-05）、ゴースト走行の CSV、メッセージ定義
│   └── samples/         … サンプルの走行記録 4 種（アプリがそのまま読む bag フォルダの zip）
├── docs/
│   ├── 第2回_予習ノート.md / .html    … 講義の要点と、カードに引用した 5 本の論文のまとめ
│   ├── 第2回_デモ説明シート.html       … 受講者向けの 1 枚の説明（目的・手順・読み方）
│   ├── モデルの中身.md               … 入力・処理・出力（IPO）と 6 モデルの層の構成
│   └── model_card_example/            … 自動で書いたカードの例（MLP-small、README.md・DATASHEET.md・config.json）
└── screenshots/         … 画面のスクリーンショット
```

## 使い方（Google Colab）

1. `app/` の中身を zip にした `minicar_imitation.zip` を、Google ドライブの **マイドライブ/AIラボ/** に置く（無ければノートブックがアップロード画面を出します）
2. `notebook/minicar_imitation_colab.ipynb` を Colab で開く
3. Hub に公開するときだけ：Colab 左の 🔑（シークレット）に Write 権限の Hugging Face トークンを `HF_TOKEN` の名前で登録し、**このノートブックで**「ノートブックからのアクセス」をオンにする（ノートブックのファイルごとに必要）
4. 「ランタイム → すべてのセルを実行」。⑧ で大きさ比べ、⑨ でカード、⑩ で公開、⑩-2 でコレクション、⑪ で論文たどり、⑫ でアプリ（公開リンク）

トークンが無くても ⑩ 以外は全部動きます。公開されるのはカード・DATASHEET・モデル（skops 形式）・config だけで、bag は上がりません。

## 論文とのつながり

| 論文 | このデモのどこ |
|---|---|
| ALVINN（Pomerleau, NIPS 1988） | 行動クローニング＝学習方法そのもの |
| PilotNet（Bojarski ほか, NVIDIA, 2016, [arXiv:1604.07316](https://arxiv.org/abs/1604.07316)） | 横ずらし拡張（左右カメラのずれた視点に戻る舵を付ける） |
| DAgger（Ross ほか, AISTATS 2011, [arXiv:1011.0686](https://arxiv.org/abs/1011.0686)） | 共変量シフトの説明と、今後の改善 |
| Model Cards（Mitchell ほか, FAT* 2019, [arXiv:1810.03993](https://arxiv.org/abs/1810.03993)） | カードの書き方 |
| Datasheets for Datasets（Gebru ほか, 2018, [arXiv:1803.09010](https://arxiv.org/abs/1803.09010)） | DATASHEET.md の書き方 |

詳しくは [docs/第2回_予習ノート.md](docs/第2回_予習ノート.md)。
