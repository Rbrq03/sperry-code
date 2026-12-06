#!/usr/bin/env python3
"""
Build a weighted mixed dataset by adjusting per-task sample counts.
Uniform sampling over this dataset ≈ weighted sampling over tasks.

Usage:
    python scripts/build_weighted_dataset.py
    python scripts/build_weighted_dataset.py --target_total 60000
"""
import json
import os
import random
import argparse
from collections import defaultdict

SRC = "dataset/sperry/train.jsonl"
DST_DIR = "dataset/sperry_weighted"

# Sampling weights per task (relative)
# Higher weight = more samples = higher probability of being sampled per epoch
TASK_WEIGHTS = {
    "maze":               3.0,
    "synth_linetracking": 3.0,
    "counting_img2to4":   2.0,
    "synth_cubeview_v2":  0.5,
    "synth_blockcount":   0.5,
    "visual_jigsaw_v2":   0.5,
}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target_total", type=int, default=60000,
                        help="Approximate total samples in weighted dataset")
    args = parser.parse_args()

    # Load and bucket by task
    buckets = defaultdict(list)
    with open(SRC) as f:
        for line in f:
            d = json.loads(line)
            buckets[d["dataset_name"]].append(line)

    # Compute target counts
    total_weight = sum(TASK_WEIGHTS.get(t, 1.0) for t in buckets)
    target_counts = {
        t: int(args.target_total * TASK_WEIGHTS.get(t, 1.0) / total_weight)
        for t in buckets
    }

    # Build weighted dataset
    random.seed(42)
    os.makedirs(DST_DIR, exist_ok=True)
    all_lines = []

    print(f"{'Task':<25} {'Original':>8} {'Target':>8} {'Weight':>6} {'Method':<12}")
    print("-" * 70)
    for task, lines in sorted(buckets.items()):
        target = target_counts[task]
        weight = TASK_WEIGHTS.get(task, 1.0)

        if target <= len(lines):
            # Subsample
            sampled = random.sample(lines, target)
            method = "subsample"
        else:
            # Repeat + partial extra
            full_copies = target // len(lines)
            remainder = target % len(lines)
            sampled = lines * full_copies + random.sample(lines, remainder)
            method = f"repeat {full_copies}x+{remainder}"

        all_lines.extend(sampled)
        print(f"{task:<25} {len(lines):>8} {len(sampled):>8} {weight:>6.1f} {method:<12}")

    # Shuffle and write
    random.shuffle(all_lines)
    out_path = os.path.join(DST_DIR, "train.jsonl")
    with open(out_path, "w") as f:
        f.writelines(all_lines)

    # Symlink images
    img_link = os.path.join(DST_DIR, "images")
    if not os.path.exists(img_link):
        os.symlink(os.path.abspath("dataset/sperry/images"), img_link)

    print("-" * 70)
    print(f"Total: {len(all_lines)} samples -> {out_path}")

    # Show effective probabilities
    print(f"\nEffective sampling probabilities:")
    for task in sorted(buckets):
        count = target_counts[task]
        prob = count / len(all_lines) * 100
        print(f"  {task:<25} {prob:>5.1f}%")


if __name__ == "__main__":
    main()
