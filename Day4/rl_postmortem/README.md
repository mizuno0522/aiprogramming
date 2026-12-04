# 昨年の強化学習のなぜなぜ分析（Day4）

公開リポジトリ [mizuno0522/minicarbattle2025](https://github.com/mizuno0522/minicarbattle2025) の [42_Tokyo/ros_ws/src](https://github.com/mizuno0522/minicarbattle2025/tree/main/42_Tokyo/ros_ws/src)（main。分析した 42bbf1e から src 以下は変更なし）の強化学習（ROS 2 ＋ Stable-Baselines3 の PPO）が、スタート直後にすぐコースアウトした理由を調べたものです。

| ファイル | 内容 |
|---|---|
| [昨年RL_なぜなぜ分析.html](昨年RL_なぜなぜ分析.html) | 図解ページ（ブラウザで開く）。報酬の形・走り方ごとの累積報酬・リセットの流れ・センサーとステップのタイミング・学習時と実機の食い違い・なぜなぜ表・第 4 回の用語での分類・層の図 |
| [sim.py](sim.py) | 再現シミュレーション。コース地図の上で odom_sim・imu_sim・sonar_sim の式を Python で再実装し、rl_env.py と同じ報酬・終了条件で走り方ごとの累積報酬を計算する |

## 主な結果

- 報酬がプラスになるのは左壁から 0.15〜0.40 m の帯だけ。スタート地点（0.58 m）で 1 ステップ −0.12、衝突しても罰なし。
- 累積報酬は、すぐ衝突する走り方が −24〜−29、中央を走り続けると −348。長く走るほど成績が悪い。
- 起動している `imu_node/imu_sim.py` は `/reset` を購読しないため、リセット後も向き（yaw）が前回の衝突時のまま。
- 本質：強化学習では環境と報酬が仕様でありデータでもあるのに、モデルの外側を学習の前に検証していなかった。

## sim.py の動かし方

```
pip install numpy pillow
python sim.py <minicarbattle2025>/42_Tokyo/ros_ws/src/map_srv/map/course_map.png out.json
```

1 ステップ 20 ms、1 エピソード最大 1000 ステップと仮定しています。実際の ROS 上での値とは多少ずれるので、目安として見てください。
