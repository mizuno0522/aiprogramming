# ミニカー RL ラボ（Day4）

第 4 回のデモです。中身の説明・結果の表・講座の 6 項目は [app/README.md](app/README.md) にあります。

| フォルダ | 内容 |
|---|---|
| [app/](app/) | Gradio アプリ一式（Hugging Face Spaces にそのまま置ける）。学習済みモデル（`models/`）と 9 条件 × 6 方式の結果（`results/`）付き |
| [notebook/](notebook/) | Google Colab で動かすノートブック（実行結果は消してあります）。[Colab で開く（最終版）](https://colab.research.google.com/drive/1fiU3d8x-XSWwG0IALPlIvix72ra-Azls) |
| [docs/](docs/) | 第 4 回の予習ノート・デモ説明シート・マンガ解説 |

主な結果（2 周のベストラップ / 壁接触）：学習時の条件では RL（PPO）が 11.52 s / 0 で最速。指令が 0.12 s 遅れると RL は 17.94 s / 8 に崩れ、MPC は 12.84 s / 2 でほぼそのまま。
