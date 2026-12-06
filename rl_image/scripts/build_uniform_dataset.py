#!/usr/bin/env python3
"""
Build a uniformly mixed dataset (1:1:1:1:1:1 across 6 subsets).
Ablation pair to sperry_weighted.

Usage: python scripts/build_uniform_dataset.py [--target_total 60000]
"""
import json
import os
import random
import argparse
from collections import defaultdict

SRC = "dataset/sperry/train.jsonl"
DST_DIR = "dataset/sperry_uniform"

TASK_WEIGHTS = {
    "maze":               1.0,
    "synth_linetracking": 1.0,
    "counting_img2to4":   1.0,
    "synth_cubeview_v2":  1.0,
    "synth_blockcount":   1.0,
    "visual_jigsaw_v2":   1.0,
}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target_total", type=int, default=60000)
    args = parser.parse_args()

    buckets = defaultdict(list)
    with open(SRC) as f:
        for line in f:
            d = json.loads(line)
            buckets[d["dataset_name"]].append(line)

    total_weight = sum(TASK_WEIGHTS.get(t, 1.0) for t in buckets)
    target_counts = {
        t: int(args.target_total * TASK_WEIGHTS.get(t, 1.0) / total_weight)
        for t in buckets
    }

    random.seed(42)
    os.makedirs(DST_DIR, exist_ok=True)
    all_lines = []

    print(f"{'Task':<25} {'Original':>8} {'Target':>8} {'Method':<14}")
    print("-" * 65)
    for task, lines in sorted(buckets.items()):
        target = target_counts[task]
        if target <= len(lines):
            sampled = random.sample(lines, target)
            method = "subsample"
        else:
            full_copies = target // len(lines)
            remainder = target % len(lines)
            sampled = lines * full_copies + random.sample(lines, remainder)
            method = f"repeat {full_copies}x+{remainder}"
        all_lines.extend(sampled)
        print(f"{task:<25} {len(lines):>8} {len(sampled):>8} {method:<14}")

    random.shuffle(all_lines)
    out_path = os.path.join(DST_DIR, "train.jsonl")
    with open(out_path, "w") as f:
        f.writelines(all_lines)

    img_link = os.path.join(DST_DIR, "images")
    if not os.path.exists(img_link):
        os.symlink(os.path.abspath("dataset/sperry/images"), img_link)

    print("-" * 65)
    print(f"Total: {len(all_lines)} samples -> {out_path}")
    print(f"\nEffective sampling probabilities:")
    for task in sorted(buckets):
        prob = target_counts[task] / len(all_lines) * 100
        print(f"  {task:<25} {prob:>5.1f}%")


if __name__ == "__main__":
    main()
