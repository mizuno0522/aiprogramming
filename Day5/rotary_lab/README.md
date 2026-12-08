# ロータリー発電エンジンの台上試験ラボ（Day5）

第 5 回「試して、比べる」のデモです。中身の説明・使い方・結果・講座の 6 項目は [app/README.md](app/README.md) にあります。

| フォルダ | 内容 |
|---|---|
| [app/](app/) | Gradio アプリ一式（台上試験シミュレータ、一つだけ変える比較、13B→8C の内訳、点火マップの比較、AI サロゲートモデル、物理＋ML、LLM による次の試験の提案、MLflow・Langfuse への記録）。設計判断の記録は [app/docs/ADR-001](app/docs/ADR-001_物理＋MLサロゲート.md) |
| [notebook/](notebook/) | Google Colab で動かすノートブック（実行結果は消してあります）。[Colab で開く（最終版）](https://colab.research.google.com/drive/1jOfcU1PoKmzpkyicsgGG4PWEbq4FfEDS) |
| [docs/](docs/) | 第 5 回のマンガ解説 |

主な結果（数値はすべて合成）：13B→8C の燃費向上 +29.6% のうち +12.1% は寸法・排気量の仕様差。本当に 0.9% 良い点火マップでも、3 回ずつの比較で「差がある」と言えたのは 200 回中 89 回。サロゲートモデルは推定燃焼重心を足すだけで RMSE 23.1→12.1、物理＋ML は外挿で GP の 9.00→7.04。
