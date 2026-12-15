#!/usr/bin/env python3
"""Leave-one-plate-out (LOPO) preliminary experiment for supervised nutrition.

Two conditions (Swin-T RGB, Swin-T RGB+M_V) x 6 held-out plates x 5 dish-folds.
Held-out plate is removed from ALL training sources (uniform_leftover, filtered
ingredient_only, and the empty_plate depth negatives); the test set is the
held-out recipes on the held-out plate ("unseen plate AND unseen dish"). For CV
we also predict the other 5 plates of the held-out recipes.

M_V is per-image (each plate's own depth) -> no 6-plate-average leak; the only
LOPO leak to prevent is the held-out plate's captures entering training, which
the split below removes and the leak assert verifies.
"""
from __future__ import annotations
import argparse, json, re, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import common  # noqa: E402
from data import (load_records, load_folds, load_recipe_ingredients, make_dataset,  # noqa: E402
                  FoldSplit, TEST_CONDITIONS, fold_recipes_all)
from models import build_model  # noqa: E402
import train as T  # noqa: E402

PLATE_RE = re.compile(r"_plate_([a-g])_")
LEVEL_RE = re.compile(r"_uniform_(\d+)_")
PLATES = ["a", "b", "c", "d", "f", "g"]
FOLDS = [0, 1, 2, 3, 4]
CONDITIONS = [  # (tag, model_type, backbone, volume_dir)
    ("rgb_swin", "rgb", "swin_t", None),
    ("mv_swin", "rgbv", "swin_t", "/data/crops/_volume_maps"),
]


def plate_of(sid):
    m = PLATE_RE.search(sid); return m.group(1) if m else None


def build_lopo_split(fold, hop, records, folds, recipe_ing, n_val_recipes, seed):
    """held_out plate `hop` removed from all train/val; test = held recipes, all plates."""
    held_out = list(folds[fold]); held_set = set(held_out)
    held_ing = set()
    for r in held_out:
        held_ing |= recipe_ing.get(r, set())
    split = FoldSplit(fold=fold, held_out_recipes=held_out,
                      held_out_ingredients=sorted(held_ing),
                      test={c: [] for c in TEST_CONDITIONS})
    train_recipes = sorted(set(fold_recipes_all(folds)) - held_set)
    val_recipes = set()
    if n_val_recipes > 0:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(train_recipes))
        val_recipes = {train_recipes[i] for i in perm[:n_val_recipes]}
    for rec in records:
        sub, cond, rid = rec.subset, rec.condition, rec.recipe_id
        p = plate_of(rec.sample_id)
        if sub == "empty_plate":                      # fold-exempt negative
            if p != hop:
                split.train.append(rec)
            continue
        if rid in held_set:                           # test: held recipes, ALL plates
            if sub == "uniform_leftover" and cond == "fixed":
                split.test["fixed"].append(rec)
            continue
        if p == hop:                                  # LOPO: drop held-out plate
            continue
        if sub == "ingredient_only":
            if rec.ingredient is not None and rec.ingredient in held_ing:
                continue
            split.train.append(rec); continue
        if sub == "uniform_leftover" and cond == "fixed":
            (split.val if rid in val_recipes else split.train).append(rec)
    return split


def leak_check(split, hop, held_set):
    """Assert the held-out plate never appears in train/val, and held recipes
    never appear in train/val. Returns count of held-out-plate captures in train."""
    bad_plate = [r.sample_id for r in split.train + split.val if plate_of(r.sample_id) == hop]
    # empty_plate negatives are fold-exempt (zero-nutrition depth references, no dish
    # food); only a held recipe's FOOD captures would be a dish leak.
    bad_recipe = [r.sample_id for r in split.train + split.val
                  if r.recipe_id in held_set and r.subset != "empty_plate"]
    assert not bad_plate, f"LEAK: held-out plate {hop} in train/val: {bad_plate[:3]}"
    assert not bad_recipe, f"LEAK: held-out recipe FOOD in train/val: {bad_recipe[:3]}"
    # every test sample is on a held recipe; count those on the held-out plate
    n_test_hop = sum(1 for r in split.test["fixed"] if plate_of(r.sample_id) == hop)
    return len(bad_plate), n_test_hop


def infer(ckpt_path, test_recs, args, device):
    ck = torch.load(ckpt_path, map_location=device)
    model = build_model(args.model, args.backbone, bool(args.pretrained),
                        args.dropout, depth_backbone=args.depth_backbone).to(device)
    model.load_state_dict(ck["model"]); model.eval()
    st = ck["target_stats"]
    mean = torch.tensor(st["mean"], device=device); std = torch.tensor(st["std"], device=device)
    ds = make_dataset(test_recs, args.img_size, train=False, modality=args.model,
                      volume_dir=args.volume_dir, depth_dir=args.depth_dir)
    loader = torch.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                                         num_workers=args.num_workers)
    rows = []
    with torch.no_grad():
        for rgb, second, y, sids in loader:
            pred = model(rgb.to(device), second.to(device)) * std + mean
            for i, s in enumerate(sids):
                rows.append({"sample_id": s,
                             "gt_mass": float(y[i, 0]), "pred_mass": float(pred[i, 0]),
                             "gt_kcal": float(y[i, 1]), "pred_kcal": float(pred[i, 1])})
    del model
    torch.cuda.empty_cache()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops-root", default="/data/crops")
    ap.add_argument("--gt", default="configs/nutrition/camera_ready/gt_by_sample.jsonl")
    ap.add_argument("--folds-file", default="configs/folds_5fold.json")
    ap.add_argument("--recipe-map", default="configs/nutrition/camera_ready/recipe_foodcode_map.json")
    ap.add_argument("--out-dir", default="outputs/lopo_swin")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-val-recipes", type=int, default=4)
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    repo = SCRIPT_DIR.parents[2]
    out = repo / a.out_dir; out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not a.check_only:
        raise SystemExit("CUDA required for training (use --check-only on CPU).")
    T.set_seed(a.seed)

    records = load_records(Path(a.crops_root), repo / a.gt)
    folds = load_folds(repo / a.folds_file)
    recipe_ing = load_recipe_ingredients(repo / a.recipe_map)

    conds = CONDITIONS[:1] if a.smoke else CONDITIONS
    plates = PLATES[:1] if a.smoke else PLATES
    fset = FOLDS[:1] if a.smoke else FOLDS
    epochs = 2 if a.smoke else a.epochs

    leak_rows = []
    pred_path = out / ("lopo_predictions_smoke.jsonl" if a.smoke else "lopo_predictions.jsonl")
    fpred = None if a.check_only else pred_path.open("w")
    common.write_json(out / "config_snapshot.json",
                      {**vars(a), "conditions": [c[0] for c in conds], "epochs_used": epochs})
    (out / "git_hash.txt").write_text(common.git_hash(repo) + "\n")

    n_cells = len(conds) * len(plates) * len(fset)
    print(f"[lopo] cells={n_cells} check_only={a.check_only} smoke={a.smoke} epochs={epochs}")
    k = 0
    for tag, mtype, backbone, vdir in conds:
        for hop in plates:
            for fold in fset:
                k += 1
                split = build_lopo_split(fold, hop, records, folds, recipe_ing,
                                         a.n_val_recipes, a.seed)
                held_set = set(folds[fold])
                n_leak, n_test_hop = leak_check(split, hop, held_set)
                leak_rows.append({"cond": tag, "held_out_plate": hop, "fold": fold,
                                  "n_train": len(split.train), "n_val": len(split.val),
                                  "n_test_allplate": len(split.test["fixed"]),
                                  "n_test_heldplate": n_test_hop,
                                  "heldplate_in_train": n_leak})
                print(f"[{k}/{n_cells}] {tag} plate={hop} fold={fold} "
                      f"train={len(split.train)} val={len(split.val)} "
                      f"test6={len(split.test['fixed'])} testHOP={n_test_hop} leak={n_leak}")
                if a.check_only:
                    continue
                cell_dir = out / f"{tag}_plate_{hop}"; cell_dir.mkdir(exist_ok=True)
                args = SimpleNamespace(
                    model=mtype, backbone=backbone, depth_backbone="resnet18",
                    volume_dir=vdir, depth_dir=None, img_size=a.img_size, epochs=epochs,
                    batch_size=a.batch_size, lr=1e-4, weight_decay=1e-4, dropout=0.3,
                    pretrained=1, loss="pmae", num_workers=a.num_workers)
                t0 = time.time()
                T.train_one_fold(fold, split, args, cell_dir, device)
                rows = infer(cell_dir / f"fold{fold}_best.pt", split.test["fixed"], args, device)
                for r in rows:
                    sid = r["sample_id"]
                    r.update({"cond": tag, "held_out_plate": hop, "fold": fold,
                              "recipe": sid.split("_plate_")[0], "plate": plate_of(sid),
                              "level": (LEVEL_RE.search(sid).group(1) if LEVEL_RE.search(sid) else None)})
                    fpred.write(json.dumps(r) + "\n")
                fpred.flush()
                print(f"    cell done in {time.time()-t0:.0f}s ({len(rows)} preds)")

    common.write_json(out / "leak_report.json",
                      {"cells": leak_rows,
                       "max_heldplate_in_train": max(r["heldplate_in_train"] for r in leak_rows),
                       "all_leak_free": all(r["heldplate_in_train"] == 0 for r in leak_rows)})
    if fpred:
        fpred.close()
    print(f"[lopo] leak_report -> {out/'leak_report.json'} "
          f"(all_leak_free={all(r['heldplate_in_train']==0 for r in leak_rows)})")


if __name__ == "__main__":
    main()
