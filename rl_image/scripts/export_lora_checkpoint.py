#!/usr/bin/env python3
"""
Export RL LoRA checkpoint to a full merged safetensors for benchmarking.

Strategy:
  1. Load the SFT checkpoint as full model (the base that RL was trained on)
  2. Extract LoRA A/B weights from the RL accelerator state
  3. Merge LoRA into SFT weights: W_merged = W_sft + (alpha/r) * B @ A
  4. Save complete Bagel model (LM + frozen components) as model.safetensors

The key insight: the RL checkpoint from accelerator.save_state() stores the PEFT-wrapped
model with `base_model.model.` prefix. The base weights inside are identical to SFT
(frozen by LoRA). So we only need the LoRA A/B deltas.

Usage:
    python scripts/export_lora_checkpoint.py \
        --ckpt /path/to/checkpoint-best \
        --sft_ckpt /path/to/sft \
        --base_model /path/to/base_model \
        --output /path/to/exported_ckpt
"""
import argparse
import os
import shutil
from safetensors.torch import load_file, save_file


def export(ckpt_path: str, output_path: str, sft_ckpt_path: str, base_model_path: str,
           lora_alpha: int = 128, lora_rank: int = 64):
    scaling = lora_alpha / lora_rank

    # 1. Load SFT checkpoint (complete Bagel model - our ground truth base)
    print(f"Loading SFT checkpoint: {sft_ckpt_path}/model.safetensors")
    sft_state = load_file(os.path.join(sft_ckpt_path, "model.safetensors"), device="cpu")
    print(f"  SFT keys: {len(sft_state)}")

    # 2. Load RL checkpoint and extract only LoRA A/B weights
    print(f"Loading RL checkpoint: {ckpt_path}/model.safetensors")
    rl_state = load_file(os.path.join(ckpt_path, "model.safetensors"), device="cpu")

    lora_a = {}  # module_path -> tensor
    lora_b = {}  # module_path -> tensor

    for key, tensor in rl_state.items():
        # RL keys: base_model.model.{model.layers.0.mlp_moe_gen.down_proj}.lora_A.default.weight
        # We need to map to SFT keys: language_model.{model.layers.0.mlp_moe_gen.down_proj}.weight
        if ".lora_A.default.weight" in key:
            # Strip PEFT prefix and LoRA suffix to get module path
            module_path = key.replace("base_model.model.", "").replace(".lora_A.default.weight", "")
            lora_a[module_path] = tensor
        elif ".lora_B.default.weight" in key:
            module_path = key.replace("base_model.model.", "").replace(".lora_B.default.weight", "")
            lora_b[module_path] = tensor

    print(f"  Found {len(lora_a)} LoRA A matrices, {len(lora_b)} LoRA B matrices")

    # 3. Merge LoRA into SFT weights
    merged_count = 0
    for module_path in lora_a:
        if module_path not in lora_b:
            print(f"  WARNING: LoRA A without B for {module_path}")
            continue

        # The SFT key for this module's weight
        sft_key = f"language_model.{module_path}.weight"
        if sft_key not in sft_state:
            print(f"  WARNING: SFT key not found: {sft_key}")
            continue

        A = lora_a[module_path]   # (rank, in_features)
        B = lora_b[module_path]   # (out_features, rank)
        delta = (B @ A) * scaling
        sft_state[sft_key] = sft_state[sft_key] + delta.to(sft_state[sft_key].dtype)
        merged_count += 1

    print(f"  Merged {merged_count} LoRA adapters (alpha={lora_alpha}, rank={lora_rank}, scaling={scaling})")

    # 4. Save complete model
    os.makedirs(output_path, exist_ok=True)
    out_file = os.path.join(output_path, "model.safetensors")
    save_file(sft_state, out_file)
    print(f"Saved merged model to {out_file} ({len(sft_state)} keys)")

    # 5. Copy all config/tokenizer files from SFT checkpoint
    # (SFT has resized vocab, added_tokens, tokenizer.json etc. that are essential)
    for fname in os.listdir(sft_ckpt_path):
        src = os.path.join(sft_ckpt_path, fname)
        dst = os.path.join(output_path, fname)
        if os.path.exists(dst):
            continue
        if not os.path.isfile(src):
            continue
        # Skip large training artifacts
        if fname.endswith(('.safetensors', '.bin', '.pt')) and fname not in ('ae.safetensors',):
            continue
        shutil.copy2(src, dst)
        print(f"  Copied {fname}")

    # Symlink ae.safetensors (large file)
    ae_dst = os.path.join(output_path, "ae.safetensors")
    if not os.path.exists(ae_dst):
        ae_src = os.path.join(sft_ckpt_path, "ae.safetensors")
        if not os.path.exists(ae_src):
            ae_src = os.path.join(base_model_path, "ae.safetensors")
        if os.path.exists(ae_src):
            os.symlink(os.path.abspath(ae_src), ae_dst)
            print(f"  Symlinked ae.safetensors")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export RL LoRA checkpoint for benchmarking")
    parser.add_argument("--ckpt", required=True, help="RL checkpoint path (e.g., checkpoint-best)")
    parser.add_argument("--output", required=True, help="Output directory")
    parser.add_argument("--sft_ckpt", required=True, help="SFT checkpoint with the base weights")
    parser.add_argument("--base_model", required=True, help="Base model directory containing ae.safetensors")
    parser.add_argument("--lora_alpha", type=int, default=128)
    parser.add_argument("--lora_rank", type=int, default=64)
    args = parser.parse_args()

    export(args.ckpt, args.output, args.sft_ckpt, args.base_model, args.lora_alpha, args.lora_rank)
