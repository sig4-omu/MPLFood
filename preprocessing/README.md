# preprocessing/ — 共有前処理ステージ

`benchmarks/` の 3つの設定 が **共通で食う派生データ**を作る前処理ステージ置き場。
ベンチマーク(評価タスク)とは別概念で、ここは **データ生成**を担う。

- 入力は read-only の生データ(`/data/datasets`)、出力は plate crop の領域(`/data/crops`)。
  配布している `MPLFood_crops.zip` はこの出力に相当する。

## ステージ

| stage | 目的 | 主参照 |
|---|---|---|
| [plate_crop](plate_crop/) | 皿検出 → crop → 固定解像度 resize。plate frame メタと体積用 bbox を確定 | `../docs/input_image_policy.md` / `../docs/volume_construction.md` |

plate-crop は plate 検出(YOLO, `../models/yolo_plate/`)を **1キャプチャ1回**確定し、crop と体積構築の
**両方が同じ bbox / plate frame を共有**する。metric scale は crop 画素からではなく
plate 形状・空皿基準から与える(`../docs/input_image_policy.md`)。
