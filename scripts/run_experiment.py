#!/usr/bin/env python3
"""Run one experiment of the paper from its config (configs/experiments/<name>.yaml).

The config lists the training and evaluation commands exactly as they were run for
the paper. This script runs them in order from the repository root:

    python scripts/run_experiment.py configs/experiments/resnet50_mv_fusion.yaml            # train + eval
    python scripts/run_experiment.py configs/experiments/resnet50_mv_fusion.yaml --print    # only print the commands
    python scripts/run_experiment.py configs/experiments/resnet50_mv_fusion.yaml --eval-only

The configs read the plate crops from /data/crops (the path inside the Docker container).
Outside the container, set MPLFOOD_CROPS to your crops directory instead.
Training refuses to start if the output directory already exists.
"""
import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
CONTAINER_CROPS = "/data/crops"


def build_command(step, crops_root):
    args = [str(a) for a in step["args"]]
    if crops_root != CONTAINER_CROPS:
        args = [crops_root + a[len(CONTAINER_CROPS):] if a.startswith(CONTAINER_CROPS) else a
                for a in args]
    return [sys.executable, step["entrypoint"], *args]


def arg_value(args, flag):
    return args[args.index(flag) + 1] if flag in args else None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config", type=Path)
    p.add_argument("--print", action="store_true", help="print the commands without running them")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--train-only", action="store_true")
    group.add_argument("--eval-only", action="store_true")
    a = p.parse_args()

    config = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    crops_root = os.environ.get("MPLFOOD_CROPS", CONTAINER_CROPS).rstrip("/")
    steps = []
    if not a.eval_only:
        steps.append(("train", config["train"]))
    if not a.train_only:
        steps.append(("eval", config["eval"]))

    commands = [(name, build_command(step, crops_root)) for name, step in steps]
    if a.print:
        for name, cmd in commands:
            print(f"# {name}\n{shlex.join(['python', *cmd[1:]])}\n")
        return

    os.chdir(REPO)
    if not Path(crops_root).is_dir():
        sys.exit(f"crops directory not found: {crops_root} (set MPLFOOD_CROPS)")
    for name, cmd in commands:
        out_dir = arg_value(cmd, "--out-dir")
        if name == "train" and out_dir and Path(out_dir).exists():
            sys.exit(f"refusing to overwrite existing output directory: {out_dir}")
        print(f"[{config['experiment_id']}] {name}: {shlex.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
