# Day4（2026/12/4）AI/MLはなぜ失敗するのか

第 4 回（失敗の場所・Error Analysis・近道学習・Monitoring と Tracing・Model Card の限界欄・Langfuse / Opik / OpenTelemetry）で作ったもの。

| フォルダ・ファイル | 内容 |
|---|---|
| [minicar_rl/](minicar_rl/) | 🏎️ ミニカー RL ラボ：模倣学習 → DAgger → 強化学習（PPO）を MPC・MPPI とタイムアタックで比べ、条件を変えて「どこで、なぜ崩れるか」を Error Analysis・Tracing・Model Card の限界欄で調べる（Google Colab / Gradio で動かす）。[Colab の最終版](https://colab.research.google.com/drive/1fiU3d8x-XSWwG0IALPlIvix72ra-Azls)。走行の Trace を Langfuse（OpenTelemetry）に送れる |
| [rl_postmortem/](rl_postmortem/) | 🔍 昨年（[minicarbattle2025](https://github.com/mizuno0522/minicarbattle2025)）の強化学習が「すぐコースアウトした」理由のなぜなぜ分析。図解ページと、コース地図の上で累積報酬を計算した再現シミュレーション |
| [第4回_学びレポート.md](第4回_学びレポート.md) | 第 4 回の振り返り（今日知った失敗の見つけ方・自分のモデルについて分かったこと・なぜなぜ分析・予想と違ったこと・次に試したいこと・今日の問い）。[Word 版](第4回_学びレポート.docx)・[HTML 版](第4回_学びレポート.html)。図は [figures/](figures/) |

第 4 回の成果物はこれで最終版です（ノートブックは main の 7daa185 が Colab の最終版と同じ）。Model Card の限界欄の追記は [Day2/minicar_imitation](../Day2/minicar_imitation/)（f87955a）にあります。

改訂の記録は [改訂履歴.md](改訂履歴.md) を見てください。
