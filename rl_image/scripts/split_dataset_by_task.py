#!/usr/bin/env python3
"""Split the interleaved sperry dataset into per-task subsets."""
import json
import os
from collections import defaultdict

SRC = "dataset/sperry/train.jsonl"
DST_DIR = "dataset/sperry_tasks"

def main():
    os.makedirs(DST_DIR, exist_ok=True)
    buckets = defaultdict(list)

    with open(SRC) as f:
        for line in f:
            d = json.loads(line)
            buckets[d["dataset_name"]].append(line)

    for task, lines in buckets.items():
        task_dir = os.path.join(DST_DIR, task)
        os.makedirs(task_dir, exist_ok=True)
        out_path = os.path.join(task_dir, "train.jsonl")
        with open(out_path, "w") as f:
            f.writelines(lines)
        # Symlink images directory
        img_link = os.path.join(task_dir, "images")
        if not os.path.exists(img_link):
            os.symlink(os.path.abspath("dataset/sperry/images"), img_link)
        print(f"{task}: {len(lines)} samples -> {out_path}")

if __name__ == "__main__":
    main()
