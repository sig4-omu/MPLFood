# 重量 Ground Truth 作成方針

## 対象

- 本データセットでは `fixed` 撮影だけを重量GT作成の対象とする。
- `noisy` 撮影は重量GTの基準データとして使用しない。

## 基本原則

`ingredient_only` は、対象食材だけを全量載せた状態を表す。
したがって、食材ごとの100%重量は別途もう一度計測せず、対応する
`ingredient_only` の全量実測値をそのまま100%基準重量として使う。

ここでいう「全体」は料理全体ではなく、対象食材1種類の全量である。

食材 `i` の100%基準重量を `W_i,100` とすると、次のように定義する。

```text
W_i,100 = ingredient_onlyで計測した対象食材の全量重量
```

皿込み重量から求める場合は次式を使う。

```text
W_i,100 = plate_with_food_weight_g - empty_plate_weight_g
```

小数は記録値に合わせて0.1 g単位で扱う。

## 100%データの扱い

- `ingredient_only` の全量実測値が、その食材の100% GTである。
- `only_<ingredient>_100` というタスク名が存在しても、同じ100%重量を別の方法で再計測する必要はない。
- レシピ設定値(`raw_weight_g`、`cooked_weight_g`)やレシピ記載量から100% GTを作らない。
- 推定値や名目値ではなく、撮影に実際に使用した食材の実測値を採用する。

## 食材ごとのGT

`ingredient_only` の75%、50%、25%などについては、100%重量に名目割合を掛けた値をGTにしない。
各撮影時に実際に残っていた対象食材の実測重量をGTとする。

```text
ingredient_weight_gt_g = measured_weight_g
```

皿込み重量しかない場合は次式で求める。

```text
ingredient_weight_gt_g = plate_with_food_weight_g - empty_plate_weight_g
```

実測残存率が必要な場合に限り、100%基準重量で割る。

```text
actual_ingredient_remaining_rate = ingredient_weight_gt_g / W_i,100
```

`target_ingredient_remaining_rate` は作成時の目標割合であり、重量GTそのものではない。

## 料理全体の100%基準重量

料理全体の基準重量は、GT対象となる各食材の `ingredient_only` 全量重量を合計して作る。

```text
W_total,100 = sum(W_i,100)
```

対象は原則として `leftover_target !== false` の食材である。調味液など、食材別の重量が分離されていない要素を推測で加算してはならない。

実装上、この値は主に次のフィールドに記録される。

```text
phase_baseline_total_food_weight_g
full_food_weight_g
```

## uniform_leftover のGT

`uniform_leftover` の残食重量は、利用可能な実測記録から求める。

除去累積重量が記録されている場合:

```text
remaining_food_weight_gt_g = W_total,100 - removed_food_weight_g
```

皿込み重量を直接計測している場合:

```text
remaining_food_weight_gt_g = plate_with_food_weight_g - empty_plate_weight_g
```

実測残食率は次式で求める。

```text
actual_remaining_rate = remaining_food_weight_gt_g / W_total,100
```

`target_remaining_rate` は25%、50%、75%、100%などの作成目標であり、GTには使わない。実測値と目標値がずれた場合も、実測値を正とする。

## ingredient_removed のGT

`ingredient_removed` では、対象食材の除去実測重量を食材単位で使う。

- `measurement_type = removed_weight` の `measured_weight_g` は除去重量として解釈する。
- 残存重量が必要な場合は、対応する `W_i,100` から除去重量を引く。
- 負値になった場合はデータ不整合として扱い、0への丸めだけで問題を隠さない。

```text
remaining_ingredient_weight_gt_g = W_i,100 - removed_ingredient_weight_g
```

## 参照する記録

重量は撮影時の記録(撮影ごとのメタデータ)から取得した。二重に記録された値が一致しない場合は自動採用せず、
不整合として扱った。

## GT作成時の検証

各レコードについて最低限、次を確認する。

- `capture_mode` が `fixed` である。
- `recipe_id`、`plate_id`、`target_ingredient_id`、`sample_id` が対応している。
- 100%基準が同じレシピ、同じ食材の `ingredient_only` 全量実測値に由来する。
- 二重に記録された食材重量が一致する。
- 皿込み重量から空皿重量を引いた値が、記録済みの実重量と一致する。
- 重量が負ではなく、100%基準が0より大きい。
- 名目割合を掛けただけの値で実測GTを上書きしていない。

## 要点

```text
食材100% GT = ingredient_onlyの全量実測値
料理100% GT = 各食材のingredient_only全量実測値の合計
各残食GT = 各撮影時の実測重量
割合ラベル = 作成目標でありGTではない
```
