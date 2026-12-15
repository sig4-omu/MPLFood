# plate_crop — 皿 crop 前処理ステージ

3タスク共通の主入力 **plate-cropped image** を作る前処理。共通方針は
[../../docs/input_image_policy.md](../../docs/input_image_policy.md)、体積と共有する plate 検出は
[../../docs/volume_construction.md](../../docs/volume_construction.md)。

> **bbox/crop 方針は [bbox_policy.md](bbox_policy.md) に確定済み（必読）**：
> bbox は **皿の外縁だけ**（飛び出し食材は囲まない）。crop は `皿 bbox + margin`。
> auto(YOLO) も人手修正も同じ定義。

## パイプライン（実装済み）

```
1. bbox_select.py        全 capture に YOLO → 信頼度/構造で auto 採用 or manual キュー
   入力: models/yolo_plate/yolo_plate.pt, /data/datasets
   出力: _out/yolo_bbox/{bbox_auto.jsonl, manual_queue.jsonl, manual_overlays/, summary.md, meta.json}
   規則: n==1→採用 / n>=2→最高conf / n==0→低conf再検出 / border・未検出→manual

2. bbox_review_server.py  manual_queue を人手レビュー(web, 依存ゼロ)
   → bbox_corrections.jsonl (capture_id・bbox・action=accepted/corrected/no_plate・source=human)
   操作: A=採用 / 描画→S=修正 / N=皿なし / ←→=前後。bbox_policy.md に従い皿外縁のみ。

3. bbox_merge.py          bbox_gt = bbox_auto(auto) ∪ corrections(human override)
   → _out/yolo_bbox/bbox_gt.jsonl (bbox_source で yolo/human 区別)

4. build_crops.py        bbox_gt + margin で RGB/depth を crop+resize(384×384)、plate frame メタ書き出し
   出力: /data/crops/<recipe>/<sample_id>/, /data/crops/manifest.jsonl
```
