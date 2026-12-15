# GT build method (deterministic, broth-noise aware)

How the measured weights were turned into per-ingredient GT (from the weights recorded at capture). This page describes that first step, which covers the individually weighed
ingredients only. The released labels (`camera_ready/`) add, on top of it, the seasonings estimated for the residual mass
of each dish (`camera_ready/seasoning_recipe_ratio_spec.json`; see `README.md`), so the "Seasonings are excluded"
statement below applies to this first step only. The procedure is
**deterministic** — every value is produced by one rule, and any value not taken
straight from a clean `ingredient_only` capture is tagged so it is never confused
later. Captures are post-cooking → nutrition uses `cooked_food_code`.

## Noise principle (why ingredient_only is primary)

The capture setup unavoidably mixes noise into per-ingredient weights: viscous
foods and broth-heavy dishes drag sauce/broth when an ingredient is removed, and
sticky food (e.g. rice on the bowl) cannot always be weighed exactly. Therefore:

- **`ingredient_only` reproduces the broth-free state and is the primary, clean
  source.** Those rows are tagged `clean_source: true`.
- Every other derivation may carry broth noise and is tagged (`method` + `notes`).

## Weight records

The weights recorded during capture are joined to the captures by `sample_id`. Baselines (`W_i,100`) and dish
totals are taken from all records of a dish.

## Per-subset derivation (deterministic precedence)

1. **`ingredient_only`** → direct measured `remaining_weight` (else `plate_with_food
   − empty`). Broth-free. `method=ingredient_only`, `clean_source=true`.
2. **single-ingredient dish** (recipe_10 rice / recipe_11 salmon / recipe_22
   spinach — no `ingredient_only` baseline by design): remaining = plate total
   (`remaining_food_weight_g` if > 0, else `plate_with_food − empty`). At 100%, if
   the plate weight is broken/missing, recover `baseline = remaining(75%) +
   removed(75%)` → note `singledish_100_from_baseline`. `method=singledish`.
3. **`uniform_leftover`** → `remaining_i = W_i,100 − cumulative_removed_i` (per-step
   vs cumulative `removed` auto-detected by monotonicity of `removed_food_weight_g`).
   `method=uniform_removed` (broth noise possible).
4. **`ingredient_removed`** → `remaining_i = W_i,100 − removed_i`; non-removed
   ingredients stay `W_i,100`. `method=ingredient_removed`.

`W_i,100` (single-ingredient 100% baseline) always comes from `ingredient_only`.

## Negative / noise handling (never hidden)

A removed weight can exceed the baseline because of clinging broth → negative
remaining. In order:

1. **Reconcile** against the reliable plate total: `remaining_i = total − Σ(other
   ingredients)`, split across negatives by baseline weight → note `reconciled_neg`.
2. If no total is available (e.g. rice stuck to the bowl), **clamp to 0** → note
   `clamped_neg`.

Both are recorded in `notes`; nothing is silently zeroed.

## Output (`gt_by_sample.jsonl`, per fixed sample_id)

`remaining_mass_g`, `remaining_calories_kcal`, `remaining_fat_g`,
`remaining_carbohydrate_g`, `remaining_protein_g`, plus `per_ingredient_g`,
`method`, `clean_source`, `notes`, `flags`.

- **`flags` non-empty = genuine gap** (no weight measured at all). No row of the camera-ready
  labels has flags: the three salmon captures that were never weighed (`recipe_11` plate_d/plate_f
  at 075 and plate_b at 050) take the cross-plate food mass of their image set
  (note `singledish_uniform_plate_avg_filled`).
- **Out of scope (intentional, not a bug):** `skin_leftover` captures (recipe_11
  salmon skin / recipe_16) have no labels.
- Filter `clean_source=true` for the broth-free subset; `method`/`notes` tell you
  exactly how every other value was derived.

Nutrition: per-ingredient `g/100 × cooked-code components`
(`ENERC_KCAL / PROT- / FAT- / CHOCDF-`; see `nutrition_source.yaml`). Seasonings
(not weighed separately) are not part of this step; the camera-ready labels add them afterwards (see the top of
this page). noisy captures reuse the matching
fixed GT (same physical state).
