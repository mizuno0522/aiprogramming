# マツダ人材ポートフォリオ・タイムマシン（Day8）

第 8 回「AI Engineering と継続的改善」のデモです。1970〜2035 年のマツダを 1 年きざみでシミュレーションし、危機のたびに組織と人の施策（雇用維持・育成・採用・集中・MBD・DevOps・協業）を変えると、会社と人がどう変わるかを見ます。中身の説明・使い方・出典は [app/README.md](app/README.md)、使ったモデル 13 個の説明は [app/MODELS.md](app/MODELS.md) にあります。

| フォルダ | 内容 |
|---|---|
| [app/](app/) | Gradio アプリ一式（12 のタブ）。シミュレーター `talent.py`、Optuna の最適化 `optimize.py`、国内 7 社と費用 `peers*.py`・`costfit.py`、規制 `regs.py`、2030 年 `plan2030.py`・`outlook.py`、ファイブフォース `forces.py`、締め `rd_ideal.py`、自動テスト 17 件 |
| [notebook/](notebook/) | Google Colab で動かすノートブック（実行結果は消してあります）。[Colab で開く（最終版）](https://colab.research.google.com/drive/1h8ZU0xZu3SLKE_-YRe3PYHVg9mZjJONx)。Google ドライブの `マイドライブ/AIラボ/talent_lab.zip` を読み込みます（`app/` を zip にしたもの） |
| [docs/](docs/) | 第 8 回のマンガ解説と、役員説明用のディシジョンツリー（状況 → 現在とあるべき人材ポートフォリオ → ギャップ → 判断 → 施策） |

主な結果（モデルの値。史実の方針・史実の環境＝1.00）：「1975 年に解雇していたら」稼ぐ力 0.72。別の歴史 30 本の最悪は、史実だけで最適化した方針 0.96・別の歴史でも鍛えた方針 1.04。ファイブフォースを入れると 2030 年度の営業利益は基本線 1,500 億円 → 中央 約 1,100 億円・逆風 約 −200 億円。DevOps を入れる順番は、安全の条件を守っても点数の差は 0.003。
