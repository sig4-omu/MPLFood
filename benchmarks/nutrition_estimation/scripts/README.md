# nutrition_estimation — scripts

**nutrition_estimation(残栄養回帰)** のタスク別スクリプト。RGB-only baseline
(比較モデル ResNet-50)を起点に、RGB-D / pseudo-depth / $M_V$ fusion(RGB+V)へ
拡張できる構成。

## 構成

| file | 役割 |
|---|---|
| `data.py` | crop manifest + nutrition GT + 5-fold split を解決し、recipe-level の train/val/test record と torch Dataset を作る。**fold 除外ロジックの単一実装**(下記)。 |
| `metrics.py` | per-target MAE / PMAE / RMSE と主指標 Mean PMAE、fold mean±std 集約。定義は `../../../docs/metric_definitions.md`。 |
| `models.py` | torchvision backbone(resnet50 ほか)+ dropout 付き回帰ヘッド → 5値。`in_chans` で後の RGB-D に拡張可。 |
| `common.py` | git hash / target 標準化 / JSON IO。 |
| `train.py` | 5-fold CV 学習。fold ごとに best ckpt・target stats・**loss curve PNG**・config snapshot・git hash・spec snapshot(`--spec`)を保存。 |
| `eval.py` | ckpt をロードし held-out の `fixed`/`noisy`/`ingredient_removed` を別々に評価、fold mean±std と Mean PMAE 主表・per-target pred-vs-GT 散布図 PNG・per-sample 予測 CSV を出力。 |
| `verify_split.py` | **学習なし**の read-only 検証。per-fold の train/val/test 件数・leakage assertion(recipe/ingredient/empty/zero-target)・target 統計を出力。 |

### モデル/backbone

- `--model rgb`(RGB-only)+ `--backbone`: `inception_v3`(299入力)/
  `resnet50`/ `convnext_tiny`/ `swin_t`。
  論文の `resnet50_rgb` など RGB の4モデル。
- `--model rgbd`(two-stream RGB+depth fusion)+ `--backbone`(RGB stream)+
  `--depth-backbone`: `resnet18`(論文の ResNet fusion, `resnet50_rgbd_fusion`)/ `smallcnn`(論文では未使用)。depth は RealSense raw(mm, 384²)を
  per-image z-score(有効画素)・無効=0 で 1ch 入力、RGB と同期 aug。**体積・空皿・
  segmentation は不要**(生 depth のみ)。
- 後の **$M_V$ fusion(RGB + volume-proxy map)** は別途 volume 構築(`docs/volume_construction.md`)が前提。

## fold 除外ロジック(benchmark 準拠、`data.build_fold_split`)

- **recipe-level split**: held-out fold の recipe は学習から完全除外。
- **ingredient-level 除外**: `ingredient_only` は、その単一食材が held-out recipe の
  いずれかで使われるなら学習から除外(held-out 食材を appearance ごと未知に保つ)。
- **`empty_plate`**: `subset==empty_plate` で routing(recipe_id ではない)。
  fold 除外対象外の zero-nutrition negative として常時学習利用、target は全 0。
- **GT 連結**: `noisy` は GT 行を持たないため対応 `fixed` capture の GT を流用。
  `skin_leftover` は GT 対象外で除外。
- main 実験の train = training recipes の `uniform_leftover fixed` + 絞った
  `ingredient_only` + `empty_plate`。`noisy`/`ingredient_removed` は held-out の
  test 専用。

## 呼び出し方(方針)

論文の各実行の引数は `configs/experiments/<id>.yaml` にあり、
`python scripts/run_experiment.py configs/experiments/<id>.yaml` で学習と評価を順に実行する。GPU 必須。

### 入出力

- 入力: `/data/crops` の 384×384 RGB(+depth)、`configs/nutrition/camera_ready/gt_by_sample.jsonl`、
  `configs/folds_5fold.json`、`configs/nutrition/camera_ready/recipe_foodcode_map.json`。
- 出力(`--out-dir`): `foldK_best.pt` / `foldK_target_stats.json` /
  `foldK_loss_curve.png` / `foldK_history.json` / `config_snapshot.json` /
  `git_hash.txt` / `train_summary.json`(train)、`metrics.json` /
  `predictions.csv`(eval)。
