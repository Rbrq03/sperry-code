"""
TMI SFT evaluation script.

For each TMI subset, randomly samples N examples, runs inference,
and saves all results (inputs, outputs, ground truth) to a markdown report.
Use the index.html viewer in the output dir to browse results.

Usage:
    python test_interleaved.py --ft_model_path <path> --output_dir results/tmi_eval
    python test_interleaved.py --ft_model_path <path> --samples_per_subset 3 --seed 123
"""

import argparse
import json
import os
import random
from datetime import datetime

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file

from data.data_utils import add_special_tokens, pil_img2rgb
from data.dataset_info import DATASET_INFO
from data.transforms import ImageTransform
from inferencer_reasoner import InterleaveInferencer
from modeling.autoencoder import load_ae
from modeling.bagel.bagel import Bagel, BagelConfig
from modeling.bagel.qwen2_navit import Qwen2ForCausalLM, Qwen2Config
from modeling.bagel.siglip_navit import SiglipVisionModel, SiglipVisionConfig
from modeling.qwen2 import Qwen2Tokenizer


# ---------------------------------------------------------------------------
# TMI subset names (order matches tmi_sft.yaml)
# ---------------------------------------------------------------------------
TMI_SUBSETS = [
    "counting_img2to4",
    "geometry_box_ge4",
    "maze",
    "rotation_v2",
    "synth_cubeview_v2",
    "visual_jigsaw_v2",
    "visual_search_box_ge4",
]


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def load_tmi_samples(subset_name, n_samples, rng, data_split="all", data_root=None):
    """Load *n_samples* random samples from a TMI subset.

    Args:
        data_split: "all" uses data.json, "train" uses data_train.json,
                    "val" uses data_val.json.

    Returns a list of dicts, each with keys:
        input_list  – List[str | PIL.Image] ready for the inferencer
        gt_content  – list of {"type": "text", "data": str} or
                             {"type": "image", "data": PIL.Image}
                      preserving the original interleaved order
        raw_sample  – the original JSON object
    """
    if data_root:
        data_dir = os.path.join(data_root, subset_name)
        split_file = "data.json" if data_split == "all" else f"data_{data_split}.json"
        json_path = os.path.join(data_dir, split_file)
        if data_split == "all" and not os.path.exists(json_path):
            json_path = os.path.join(data_dir, "data_val.json")
    else:
        meta = DATASET_INFO["tmi_sft"][subset_name]
        data_dir = meta["data_dir"]
        json_path = meta["jsonl_path"]

    if not data_root and data_split in ("train", "val"):
        json_path = json_path.replace("data.json", f"data_{data_split}.json")

    with open(json_path, "r") as f:
        all_data = json.load(f)

    # Only keep valid samples
    valid = [s for s in all_data if "messages" in s]
    chosen = rng.sample(valid, min(n_samples, len(valid)))

    results = []
    for sample in chosen:
        input_list = []
        gt_content = []

        for turn in sample["messages"]:
            role = turn["role"]
            content = turn["content"]

            if role in ("system", "user"):
                # Build input_list from system + user turns
                if isinstance(content, str):
                    input_list.append(content)
                    continue
                for item in content:
                    if item["type"] == "text":
                        input_list.append(item["text"])
                    elif item["type"] == "image":
                        img_path = _resolve_image_path(data_dir, item["image"])
                        input_list.append(pil_img2rgb(Image.open(img_path)))

            elif role == "assistant":
                # Preserve interleaved order of text and images
                if isinstance(content, str):
                    gt_content.append({"type": "text", "data": content})
                    continue
                for item in content:
                    if item["type"] == "text":
                        gt_content.append({"type": "text", "data": item["text"]})
                    elif item["type"] == "image":
                        img_path = _resolve_image_path(data_dir, item["image"])
                        gt_content.append({"type": "image", "data": pil_img2rgb(Image.open(img_path))})

        results.append(dict(
            input_list=input_list,
            gt_content=gt_content,
            raw_sample=sample,
        ))

    return results


def _resolve_image_path(data_dir, raw_path):
    """Try several fallbacks to find the image file."""
    img_path = os.path.join(data_dir, raw_path)
    if os.path.exists(img_path):
        return img_path

    # Fallback: strip 'images/' prefix
    if "/images/" in raw_path:
        alt = raw_path.replace("/images/", "/")
        alt_full = os.path.join(data_dir, alt)
        if os.path.exists(alt_full):
            return alt_full

    # Fallback: swap extension
    for src_ext, dst_ext in [(".png", ".jpg"), (".jpg", ".png")]:
        if img_path.endswith(src_ext):
            alt = img_path[: -len(src_ext)] + dst_ext
            if os.path.exists(alt):
                return alt

    return img_path  # return original, will fail on open if truly missing


# ---------------------------------------------------------------------------
# Model loading (reused from original test_interleaved.py)
# ---------------------------------------------------------------------------

def load_model(bagel_model_path, ft_model_path, device):
    print("Loading model components...")

    llm_config = Qwen2Config.from_json_file(os.path.join(bagel_model_path, "llm_config.json"))
    llm_config.qk_norm = True
    llm_config.tie_word_embeddings = False
    llm_config.layer_module = "Qwen2MoTDecoderLayer"

    vit_config = SiglipVisionConfig.from_json_file(os.path.join(bagel_model_path, "vit_config.json"))
    vit_config.rope = False
    vit_config.num_hidden_layers -= 1

    vae_model, vae_config = load_ae(local_path=os.path.join(bagel_model_path, "ae.safetensors"))

    config = BagelConfig(
        visual_gen=True,
        visual_und=True,
        llm_config=llm_config,
        vit_config=vit_config,
        vae_config=vae_config,
        vit_max_num_patch_per_side=70,
        connector_act="gelu_pytorch_tanh",
        latent_patch_size=2,
        max_latent_size=64,
    )

    language_model = Qwen2ForCausalLM(llm_config)
    vit_model = SiglipVisionModel(vit_config)
    model = Bagel(language_model, vit_model, config)
    model.vit_model.vision_model.embeddings.convert_conv2d_to_linear(vit_config)

    # Tokenizer
    tokenizer_source = (
        ft_model_path
        if os.path.exists(os.path.join(ft_model_path, "vocab.json"))
        else bagel_model_path
    )
    tokenizer = Qwen2Tokenizer.from_pretrained(tokenizer_source)
    tokenizer, new_token_ids, num_new_tokens = add_special_tokens(tokenizer)

    # Load checkpoint
    ckpt_path = os.path.join(ft_model_path, "model.safetensors")
    if not os.path.exists(ckpt_path):
        ckpt_path = os.path.join(ft_model_path, "ema.safetensors")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Cannot find model.safetensors or ema.safetensors in {ft_model_path}")

    print(f"Loading checkpoint: {ckpt_path}")
    state_dict = load_file(ckpt_path, device="cpu")
    state_dict.pop("latent_pos_embed.pos_embed", None)
    state_dict.pop("vit_pos_embed.pos_embed", None)

    # Align vocab size to checkpoint
    ckpt_embed_key = "language_model.model.embed_tokens.weight"
    ckpt_head_key = "language_model.lm_head.weight"
    ckpt_vocab_size = None
    if ckpt_embed_key in state_dict:
        ckpt_vocab_size = state_dict[ckpt_embed_key].shape[0]
    elif ckpt_head_key in state_dict:
        ckpt_vocab_size = state_dict[ckpt_head_key].shape[0]

    if ckpt_vocab_size is not None:
        current_vocab_size = model.language_model.get_input_embeddings().weight.shape[0]
        if current_vocab_size != ckpt_vocab_size:
            print(f"Resizing LM vocab from {current_vocab_size} to {ckpt_vocab_size}")
            model.language_model.resize_token_embeddings(ckpt_vocab_size)
            model.config.llm_config.vocab_size = ckpt_vocab_size
            model.language_model.config.vocab_size = ckpt_vocab_size

    msg = model.load_state_dict(state_dict, strict=False)
    print(msg)
    del state_dict

    tokenizer_vocab_size = len(tokenizer)
    model_vocab_size = model.language_model.get_input_embeddings().weight.shape[0]
    if tokenizer_vocab_size > model_vocab_size:
        print(f"Expanding LM vocab from {model_vocab_size} to {tokenizer_vocab_size}")
        model.language_model.resize_token_embeddings(tokenizer_vocab_size)
        model.config.llm_config.vocab_size = tokenizer_vocab_size
        model.language_model.config.vocab_size = tokenizer_vocab_size

    model = model.to(device=device, dtype=torch.bfloat16).eval()

    vae_transform = ImageTransform(max_image_size=512, min_image_size=512, image_stride=16)
    vit_transform = ImageTransform(max_image_size=518, min_image_size=224, image_stride=14)

    inferencer = InterleaveInferencer(
        model=model,
        vae_model=vae_model.to(device).eval(),
        tokenizer=tokenizer,
        vae_transform=vae_transform,
        vit_transform=vit_transform,
        new_token_ids=new_token_ids,
    )

    return inferencer


# ---------------------------------------------------------------------------
# Markdown report generation
# ---------------------------------------------------------------------------

def build_report(all_results, output_dir, args):
    """Generate a markdown report with all evaluation results."""
    img_dir = os.path.join(output_dir, "images")
    os.makedirs(img_dir, exist_ok=True)

    lines = []
    lines.append(f"# TMI SFT Evaluation Report")
    lines.append("")
    lines.append(f"- **Date**: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    lines.append(f"- **Model**: `{args.ft_model_path}`")
    lines.append(f"- **Samples per subset**: {args.samples_per_subset}")
    lines.append(f"- **Seed**: {args.seed}")
    lines.append(f"- **Temperature**: {args.temperature}")
    lines.append(f"- **Max tokens**: {args.max_tokens}")
    lines.append("")

    img_counter = 0

    for subset_name, samples in all_results:
        lines.append(f"## {subset_name}")
        lines.append("")

        for sample_idx, sample in enumerate(samples):
            lines.append(f"### Sample {sample_idx + 1}")
            lines.append("")

            # --- Input ---
            lines.append("#### Input")
            lines.append("")
            for item in sample["input_list"]:
                if isinstance(item, str):
                    lines.append(f"> {item}")
                    lines.append("")
                elif isinstance(item, Image.Image):
                    fname = f"{subset_name}_s{sample_idx}_input_{img_counter}.png"
                    item.save(os.path.join(img_dir, fname))
                    lines.append(f"![input](images/{fname})")
                    lines.append("")
                    img_counter += 1

            # --- Model Output ---
            lines.append("#### Model Output")
            lines.append("")
            for item in sample["output"]:
                if item["type"] == "text":
                    lines.append(f"{item['data']}")
                    lines.append("")
                elif item["type"] == "image":
                    fname = f"{subset_name}_s{sample_idx}_pred_{img_counter}.png"
                    item["data"].save(os.path.join(img_dir, fname))
                    lines.append(f"![pred](images/{fname})")
                    lines.append("")
                    img_counter += 1

            # --- Ground Truth (interleaved text + images) ---
            lines.append("#### Ground Truth")
            lines.append("")
            for gt_item in sample["gt_content"]:
                if gt_item["type"] == "text":
                    lines.append(f"{gt_item['data']}")
                    lines.append("")
                elif gt_item["type"] == "image":
                    fname = f"{subset_name}_s{sample_idx}_gt_{img_counter}.png"
                    gt_item["data"].save(os.path.join(img_dir, fname))
                    lines.append(f"![gt](images/{fname})")
                    lines.append("")
                    img_counter += 1

            lines.append("---")
            lines.append("")

    md_path = os.path.join(output_dir, "report.md")
    with open(md_path, "w") as f:
        f.write("\n".join(lines))
    print(f"\nReport saved to {md_path}")
    print(f"View it:  cd {output_dir} && python -m http.server 8888")
    return md_path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="TMI SFT evaluation")
    parser.add_argument(
        "--bagel_model_path",
        default=os.environ.get("BAGEL_BASE_CKPT", os.path.join(os.environ.get("MODEL_ROOT", "models"), "base", "BAGEL-7B-MoT")),
    )
    parser.add_argument(
        "--ft_model_path",
        default=os.environ.get("MODEL_PATH"),
        required=not os.environ.get("MODEL_PATH"),
        help="Fine-tuned checkpoint directory (also settable with MODEL_PATH).",
    )
    parser.add_argument("--output_dir", default=os.path.join(os.environ.get("OUTPUT_ROOT", "outputs"), "tmi_eval"))
    parser.add_argument("--samples_per_subset", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--max_tokens", type=int, default=2000)
    parser.add_argument("--do_sample", action="store_true", default=True)
    parser.add_argument("--no_sample", dest="do_sample", action="store_false")
    parser.add_argument(
        "--subsets", nargs="+", default=None,
        help="Subset names to evaluate (default: all TMI_SUBSETS)",
    )
    parser.add_argument(
        "--data_split", default="all", choices=["all", "train", "val"],
        help="Which data split to sample from: all/train/val",
    )
    parser.add_argument(
        "--data_root",
        default=os.environ.get("TMI_EVAL_DATA_ROOT"),
        help="Optional root containing benchmark-style subset directories.",
    )
    args = parser.parse_args()

    # Seed everything
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    rng = random.Random(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Prepare output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Load model
    inferencer = load_model(args.bagel_model_path, args.ft_model_path, device)

    # Run evaluation
    subsets_to_eval = args.subsets if args.subsets else TMI_SUBSETS
    all_results = []
    for subset_name in subsets_to_eval:
        print(f"\n{'='*60}")
        print(f"Evaluating: {subset_name}")
        print(f"{'='*60}")

        samples = load_tmi_samples(
            subset_name,
            args.samples_per_subset,
            rng,
            data_split=args.data_split,
            data_root=args.data_root,
        )
        subset_results = []

        for i, sample in enumerate(samples):
            print(f"\n  [{subset_name}] Sample {i+1}/{len(samples)}")

            # Run inference
            output = inferencer.interleave_inference(
                input_lists=sample["input_list"],
                max_token_n=args.max_tokens,
                do_sample=args.do_sample,
                text_temperature=args.temperature,
            )

            # Format output
            formatted_output = []
            for item in output:
                if isinstance(item, str):
                    formatted_output.append({"type": "text", "data": item})
                elif isinstance(item, Image.Image):
                    formatted_output.append({"type": "image", "data": item})

            # Print summary
            types = [x["type"] for x in formatted_output]
            print(f"    Output: {types}")
            for x in formatted_output:
                if x["type"] == "text":
                    preview = x["data"][:200].replace("\n", " ")
                    print(f"    Text: {preview}...")

            subset_results.append(dict(
                input_list=sample["input_list"],
                output=formatted_output,
                gt_content=sample["gt_content"],
            ))

        all_results.append((subset_name, subset_results))

    # Generate report
    build_report(all_results, args.output_dir, args)
    print("\nDone!")


if __name__ == "__main__":
    main()
