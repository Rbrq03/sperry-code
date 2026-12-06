#!/usr/bin/env python3
"""
Convert Sperry SFT data to Flow-Factory JSONL format.

Includes 6 subsets:
  - maze (max_gen=1)
  - synth_cubeview_v2 (max_gen=3, multiple intermediate rotation images)
  - synth_linetracking (max_gen=1, only final trace matters)
  - synth_blockcount (max_gen=1, per-layer matching but kept simple)
  - visual_jigsaw_v2 (max_gen=1)
  - counting_img2to4 (max_gen=-1, sequential add/remove operations)

Each sub-problem becomes a JSONL row with:
  - input_sequence: interleaved list preserving original order,
        e.g. [{"type":"text","content":"..."}, {"type":"image","path":"..."}]
  - prompt: concatenated text (for Flow-Factory compatibility)
  - images: list of condition image paths (for Flow-Factory compatibility)
  - gt_image_path: absolute path to ground-truth generated image
  - dataset_name: one of the 5 subsets above
  - problem_image_paths: paths to user/problem images (for reward computation)
"""
import json
import os
import argparse


def parse_messages(messages, data_root):
    """Parse SFT messages into flat sequence with role tags."""
    items = []
    for msg in messages:
        content = msg["content"]
        if isinstance(content, str):
            items.append({"type": "text", "text": content, "role": msg["role"]})
        elif isinstance(content, list):
            for c in content:
                if c["type"] == "text":
                    items.append({"type": "text", "text": c["text"], "role": msg["role"]})
                elif c["type"] == "image":
                    img_path = os.path.join(data_root, c["image"])
                    items.append({"type": "image", "path": os.path.abspath(img_path), "role": msg["role"]})
    return items


def find_gen_points(items):
    """Find image indices in assistant turns (generation points)."""
    return [i for i, item in enumerate(items)
            if item["type"] == "image" and item.get("role") == "assistant"]


def build_row(items, gen_idx, dataset_name):
    """Build a JSONL row for a single generation point.

    input_sequence contains ALL items before the gen image
    (system + user + assistant reasoning text + assistant intermediate
    images), preserving the original interleaved order.
    """
    gt_image_path = items[gen_idx]["path"]

    # Build interleaved input_sequence + flat lists
    input_sequence = []
    context_images = []
    context_texts = []
    problem_image_paths = []

    for i in range(gen_idx):
        item = items[i]
        if item["type"] == "text":
            input_sequence.append({"type": "text", "content": item["text"], "role": item.get("role", "user")})
            context_texts.append(item["text"])
        elif item["type"] == "image":
            input_sequence.append({"type": "image", "path": item["path"], "role": item.get("role", "user")})
            context_images.append(item["path"])
            if item.get("role") == "user":
                problem_image_paths.append(item["path"])

    return {
        "input_sequence": json.dumps(input_sequence),  # JSON string to avoid HF columnar conversion
        "prompt": "\n".join(context_texts),  # for FF compatibility
        "images": context_images,             # for FF compatibility
        "gt_image_path": gt_image_path,
        "dataset_name": dataset_name,
        "problem_image_paths": problem_image_paths,
    }


def _all_images_exist(items):
    """Check that all image paths in the item list actually exist."""
    return all(
        os.path.exists(item["path"])
        for item in items
        if item["type"] == "image"
    )


def process_dataset(data_root, samples, dataset_name, gen_points_per_sample):
    """Process samples: extract gen_points_per_sample gen points each."""
    rows = []
    skipped = 0
    for sample in samples:
        items = parse_messages(sample["messages"], data_root)
        if not _all_images_exist(items):
            skipped += 1
            continue
        gen_indices = find_gen_points(items)
        if not gen_indices:
            continue
        selected = gen_indices if gen_points_per_sample < 0 else gen_indices[:gen_points_per_sample]
        for gen_idx in selected:
            rows.append(build_row(items, gen_idx, dataset_name))
    if skipped:
        print(f"  ({skipped} samples skipped due to missing images)")
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sft_data_root", required=True, help="Directory containing the source SFT subsets")
    parser.add_argument("--output_dir", default=None)
    args = parser.parse_args()

    if args.output_dir is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        args.output_dir = os.path.join(os.path.dirname(script_dir), "dataset", "sperry")

    os.makedirs(args.output_dir, exist_ok=True)

    all_rows = []

    # (dataset_name, subdir, max_gen_points, max_samples, oversample)
    # Cap large subsets at 6000 samples.
    # max_gen_points=-1 means all CoT gen points (each becomes a separate RL training row)
    # oversample: repeat rows by the factor given for each subset.
    datasets = [
        ("maze",               "maze",               -1, 4548, 2),  # 1 gen/sample, 2x oversample
        ("synth_cubeview_v2",  "synth_cubeview_v2",  -1, 6000, 1),  # 3 gen/sample
        ("synth_linetracking", "synth_linetracking", -1, 6000, 1),  # 2-4 gen/sample
        ("synth_blockcount",   "synth_blockcount",   -1, 5611, 1),  # 2-4 gen/sample
        ("visual_jigsaw_v2",   "visual_jigsaw_v2",   -1, 6000, 1),  # 1-4 gen/sample
        ("counting_img2to4",   "counting_img2to4",   -1, 3315, 2),  # 2-4 gen/sample, 2x oversample to balance
    ]

    for ds_name, subdir, max_gen, max_samples, oversample in datasets:
        ds_root = os.path.join(args.sft_data_root, subdir)
        ds_json = os.path.join(ds_root, "data_train.json")
        if not os.path.exists(ds_json):
            continue
        with open(ds_json) as f:
            samples = json.load(f)
        total = len(samples)
        samples = samples[:max_samples]
        rows = process_dataset(ds_root, samples, ds_name, max_gen)
        if oversample > 1:
            rows = rows * oversample
        print(f"{ds_name}: {len(samples)}/{total} samples -> {len(rows)} sub-problems (x{oversample})")
        all_rows.extend(rows)

    # Shuffle to ensure max_dataset_size truncation covers all subsets
    import random
    random.seed(42)
    random.shuffle(all_rows)

    jsonl_path = os.path.join(args.output_dir, "train.jsonl")
    with open(jsonl_path, "w") as f:
        for row in all_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Total: {len(all_rows)} sub-problems -> {jsonl_path}")

    os.makedirs(os.path.join(args.output_dir, "images"), exist_ok=True)
    print("Done!")


if __name__ == "__main__":
    main()
