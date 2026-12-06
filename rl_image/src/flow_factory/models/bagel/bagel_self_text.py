# src/flow_factory/models/bagel/bagel_self_text.py
"""
Bagel Self-Text / Self-Context Adapter

Variants of BagelAdapter for "self-rollout" RL training modes:

  • text_only (default, original behaviour):
      Only the trailing reasoning text T_i (the assistant text right
      before the target image, ending with `<abs_vis_token>`) is rolled
      out by the model itself. All other prefix items (T_0..T_{i-1},
      I_0..I_{i-1}, user inputs) remain ground-truth.

  • full:
      ALL assistant items in input_sequence are self-generated: every
      assistant text via `_gen_text`, every assistant image via
      `inferencer.gen_image` (with full SFT-inference settings — 50
      timesteps, cfg_text=3.0, cfg_img=1.5 by default). User inputs and
      the training target image (= I_i, the diffusion target outside
      input_sequence) remain GT.

Group sharing: within one rollout phase (`sample()`), the self-generated
content is cached by the (already-self-generated) prefix hash so that
all K replicas of the same unique prompt see an identical chain. The
cache is cleared at the start of every `rollout()` call.

For multi-step samples in `full` mode, image generation is the dominant
cost; tmp PNGs are written to a per-process scratch dir and referenced
by `path` so the trainer's KV-cache rebuild path stays unchanged. The
scratch dir is wiped at the start of each rollout phase.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from typing import Any, Dict, List, Optional, Tuple

import torch
from PIL import Image

from .bagel import BagelAdapter
from .data.data_utils import pil_img2rgb
from ...utils.base import filter_kwargs
from ...utils.logger_utils import setup_logger

logger = setup_logger(__name__)


_TRIGGER_TOKEN = "<abs_vis_token>"


class BagelSelfTextAdapter(BagelAdapter):
    """Bagel adapter that self-generates either T_i only (text_only) or all
    assistant items (full) before training on the target image."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._t_i_self_cache: Dict[str, Dict[str, Any]] = {}

        ta = self.training_args
        self._self_text_max_length = int(getattr(ta, "self_text_max_length", 500) or 500)
        self._self_text_temperature = float(getattr(ta, "self_text_temperature", 0.7) or 0.7)
        self._self_text_do_sample = bool(getattr(ta, "self_text_do_sample", True))
        self._self_text_require_trigger = bool(
            getattr(ta, "self_text_require_trigger", True)
        )

        # New: full self-context knobs.
        self._self_context_mode = str(
            getattr(ta, "self_context_mode", "text_only") or "text_only"
        ).lower()
        self._self_context_last_k = int(getattr(ta, "self_context_last_k", 2) or 2)
        if self._self_context_mode not in ("text_only", "full", "last_k"):
            raise ValueError(
                f"self_context_mode must be 'text_only', 'full' or 'last_k', got {self._self_context_mode!r}"
            )

        # Image-gen settings for self-generated prefix images (full mode only).
        # Defaults match the SFT/benchmark inference settings (NOT the trainer's
        # 10-step rollout, since prefix images are context, not training targets).
        self._self_img_num_timesteps = int(getattr(ta, "self_context_img_num_timesteps", 50) or 50)
        self._self_img_cfg_text = float(getattr(ta, "self_context_img_cfg_text", 3.0) or 3.0)
        self._self_img_cfg_img = float(getattr(ta, "self_context_img_cfg_img", 1.5) or 1.5)
        self._self_img_cfg_interval = list(
            getattr(ta, "self_context_img_cfg_interval", (0.4, 1.0)) or (0.4, 1.0)
        )
        self._self_img_cfg_renorm_min = float(
            getattr(ta, "self_context_img_cfg_renorm_min", 0.0) or 0.0
        )
        self._self_img_cfg_renorm_type = str(
            getattr(ta, "self_context_img_cfg_renorm_type", "global") or "global"
        )
        self._self_img_timestep_shift = float(
            getattr(ta, "self_context_img_timestep_shift", 3.0) or 3.0
        )

        # Tmp dir for self-generated prefix images.
        # IMPORTANT: do NOT use /tmp — on cluster nodes /tmp can be small / per-node /
        # cleaned by janitors; and we need files to persist ACROSS rollout boundaries
        # because the trainer (off-policy NFT, EMA, etc.) may keep references to
        # earlier rollouts' image paths past the rollout() boundary.
        # Default: cwd-relative `.self_ctx_tmp/`. Override via training_args.self_context_tmp_root.
        configured_root = getattr(ta, "self_context_tmp_root", None)
        base_root = configured_root if configured_root else os.path.join(os.getcwd(), ".self_ctx_tmp")
        self._tmp_base = os.path.abspath(base_root)
        os.makedirs(self._tmp_base, exist_ok=True)
        self._cleanup_orphan_pid_dirs()
        self._tmp_root = os.path.join(self._tmp_base, f"pid_{os.getpid()}")
        os.makedirs(self._tmp_root, exist_ok=True)
        self._tmp_seq = 0

        logger.info(
            "BagelSelfTextAdapter init: mode=%s, text(max_length=%d, temperature=%.2f, "
            "do_sample=%s, require_trigger=%s), img(num_steps=%d, cfg=%.2f/%.2f, interval=%s, "
            "shift=%.2f), tmp_root=%s",
            self._self_context_mode,
            self._self_text_max_length,
            self._self_text_temperature,
            self._self_text_do_sample,
            self._self_text_require_trigger,
            self._self_img_num_timesteps,
            self._self_img_cfg_text,
            self._self_img_cfg_img,
            self._self_img_cfg_interval,
            self._self_img_timestep_shift,
            self._tmp_root,
        )

    def __del__(self):
        try:
            if getattr(self, "_tmp_root", None) and os.path.isdir(self._tmp_root):
                shutil.rmtree(self._tmp_root, ignore_errors=True)
        except Exception:
            pass

    def rollout(self, *args, **kwargs):
        # New sampling phase → fresh self-generated content per group this epoch.
        # NOTE: only clear the self-gen content cache. Do NOT wipe self._tmp_root —
        # the trainer (off-policy NFT etc.) may still reference image paths from the
        # previous rollout when this one starts; deleting them would race with reads.
        # Files accumulate during training and are cleaned at process exit (__del__)
        # or by orphan-pid sweep on the next process startup.
        self._t_i_self_cache.clear()
        return super().rollout(*args, **kwargs)

    def _cleanup_orphan_pid_dirs(self):
        """Remove pid_<N> subdirs in self._tmp_base whose PID is no longer alive."""
        if not os.path.isdir(self._tmp_base):
            return
        pat = re.compile(r"^pid_(\d+)$")
        for name in os.listdir(self._tmp_base):
            m = pat.match(name)
            if not m:
                continue
            pid = int(m.group(1))
            try:
                os.kill(pid, 0)
                # Process exists — leave it alone.
            except (OSError, ProcessLookupError):
                shutil.rmtree(os.path.join(self._tmp_base, name), ignore_errors=True)

    @staticmethod
    def _parse_input_sequence(input_seq) -> List[Dict[str, Any]]:
        if isinstance(input_seq, str):
            return json.loads(input_seq)
        if (
            isinstance(input_seq, list)
            and input_seq
            and isinstance(input_seq[0], str)
        ):
            return json.loads(input_seq[0])
        return list(input_seq)

    @staticmethod
    def _find_last_text_idx(seq: List[Dict[str, Any]]) -> Optional[int]:
        for j in range(len(seq) - 1, -1, -1):
            if seq[j].get("type") == "text":
                return j
        return None

    @staticmethod
    def _prefix_cache_key(prefix_items: List[Dict[str, Any]]) -> str:
        h = hashlib.sha256()
        for item in prefix_items:
            t = item.get("type", "")
            if t == "text":
                h.update(b"T:")
                h.update(item.get("role", "user").encode("utf-8"))
                h.update(b":")
                h.update((item.get("content") or "").encode("utf-8"))
            elif t == "image":
                h.update(b"I:")
                h.update((item.get("path") or "").encode("utf-8"))
            h.update(b"|")
        return h.hexdigest()

    # ----- Generation helpers -----

    def _generate_t_i_self(self, prefix_items: List[Dict[str, Any]]) -> str:
        """Walk prefix items to build a partial KV-cache, then autoregressively
        sample the trailing assistant text via Bagel's `_gen_text`."""
        inf = self._get_inferencer()
        gen_context = inf.init_gen_context()
        with self._eval_mode(self.pipeline.bagel):
            for item in prefix_items:
                t = item.get("type")
                if t == "text":
                    gen_context = inf.update_context_text(item["content"], gen_context)
                elif t == "image":
                    img = pil_img2rgb(self._open_image(item))
                    img_pil = self.vae_transform.resize_transform(img)
                    gen_context = inf.update_context_image(
                        img_pil, gen_context, vae=True, vit=True
                    )
            text = self._gen_text(
                gen_context,
                max_length=self._self_text_max_length,
                do_sample=self._self_text_do_sample,
                temperature=self._self_text_temperature,
            )
        n_chars = len(text)
        head = text[:160].replace("\n", "\\n")
        tail = text[-80:].replace("\n", "\\n") if n_chars > 240 else ""
        ends_with_trigger = text.rstrip().endswith(_TRIGGER_TOKEN)
        logger.info(
            "T_self gen: chars=%d, ends_with_trigger=%s | head=%r | tail=%r",
            n_chars, ends_with_trigger, head, tail,
        )
        return text

    def _generate_text_at(self, prefix_items: List[Dict[str, Any]]) -> str:
        # Same recipe as _generate_t_i_self; named separately for clarity in `full` mode.
        return self._generate_t_i_self(prefix_items)

    def _generate_image_at(
        self, prefix_items: List[Dict[str, Any]], gt_item: Dict[str, Any]
    ) -> Tuple[str, Tuple[int, int]]:
        """Self-generate one assistant image conditioned on prefix items.

        Returns (saved_path, (H, W)) where H,W is the image size after
        vae_transform.resize_transform — i.e. the size the trainer uses to
        rebuild the KV-cache, matching `_build_gen_context_from_input_sequence`.
        """
        gt_pil = pil_img2rgb(self._open_image(gt_item))
        resized = self.vae_transform.resize_transform(gt_pil)
        # PIL .size is (W, H); image_shape passed to gen_image is (H, W).
        W, H = resized.size
        image_shape = (H, W)

        inf = self._get_inferencer()
        with self._eval_mode(self.pipeline.bagel):
            gen_ctx, cfg_text_ctx, cfg_img_ctx, _ = (
                self._build_gen_context_from_input_sequence(prefix_items)
            )
            pil = inf.gen_image(
                image_shape=image_shape,
                gen_context=gen_ctx,
                cfg_text_scale=self._self_img_cfg_text,
                cfg_img_scale=self._self_img_cfg_img,
                cfg_text_precontext=cfg_text_ctx,
                cfg_img_precontext=cfg_img_ctx,
                cfg_interval=tuple(self._self_img_cfg_interval),
                cfg_renorm_min=self._self_img_cfg_renorm_min,
                cfg_renorm_type=self._self_img_cfg_renorm_type,
                num_timesteps=self._self_img_num_timesteps,
                timestep_shift=self._self_img_timestep_shift,
            )
        path = self._save_tmp_image(pil)
        logger.info(
            "I_self gen: saved=%s, shape=%s, prefix_len=%d",
            os.path.basename(path), image_shape, len(prefix_items),
        )
        return path, image_shape

    def _save_tmp_image(self, pil_img: Image.Image) -> str:
        self._tmp_seq += 1
        path = os.path.join(self._tmp_root, f"img_{self._tmp_seq:08d}.png")
        pil_img.save(path, format="PNG")
        return path

    @staticmethod
    def _open_image(item: Dict[str, Any]) -> Image.Image:
        # Future-proofed: also accept inline PIL via `image_pil` if a caller
        # sets it. Default path stays unchanged.
        if "image_pil" in item and item["image_pil"] is not None:
            return item["image_pil"]
        return Image.open(item["path"])

    # ----- Replacement entry points -----

    def _maybe_replace_last_text(self, md: Dict[str, Any]) -> Dict[str, Any]:
        """text_only mode: replace only the trailing assistant text T_i."""
        if not isinstance(md, dict):
            return md
        input_seq = md.get("input_sequence")
        if input_seq is None:
            return md

        seq = self._parse_input_sequence(input_seq)
        last_idx = self._find_last_text_idx(seq)
        if last_idx is None:
            return md

        last_item = seq[last_idx]
        if self._self_text_require_trigger and (
            _TRIGGER_TOKEN not in (last_item.get("content") or "")
        ):
            return md

        cache_key = self._prefix_cache_key(seq[:last_idx])
        cached = self._t_i_self_cache.get(cache_key)
        if cached is None:
            t_i_self = self._generate_t_i_self(seq[:last_idx])
            cached = {"content": t_i_self}
            self._t_i_self_cache[cache_key] = cached
        t_i_self = cached["content"]

        new_seq = list(seq)
        new_item = dict(last_item)
        new_item["content"] = t_i_self
        new_item["role"] = "assistant"
        new_seq[last_idx] = new_item

        new_md = dict(md)
        new_md["input_sequence"] = json.dumps(new_seq)
        new_md["input_sequence_gt"] = (
            input_seq if isinstance(input_seq, str) else json.dumps(seq)
        )
        new_md["t_i_self"] = t_i_self
        return new_md

    def _maybe_replace_all_assistant_items(self, md: Dict[str, Any], last_k: int = 0) -> Dict[str, Any]:
        """full mode: walk the sequence, self-generate every assistant text and
        every assistant image conditioned on the (already self-generated) prefix.
        last_k > 0: only self-generate the LAST k assistant items (text/image both
        count); earlier assistant items stay ground-truth ("last_k" mode).
        """
        if not isinstance(md, dict):
            return md
        input_seq = md.get("input_sequence")
        if input_seq is None:
            return md

        seq = self._parse_input_sequence(input_seq)
        new_seq = list(seq)

        # Optional: keep the last-text trigger guard from text_only mode so we
        # don't accidentally enable full mode on samples without trailing trigger.
        last_idx = self._find_last_text_idx(seq)
        if last_idx is not None and self._self_text_require_trigger:
            last_text = seq[last_idx]
            if _TRIGGER_TOKEN not in (last_text.get("content") or ""):
                return md

        assistant_idxs = [j for j, it in enumerate(seq)
                          if it.get("role") == "assistant" and it.get("type") in ("text", "image")]
        skip_before = assistant_idxs[-last_k] if (last_k and len(assistant_idxs) > last_k) else -1

        gt_t_self_log: List[str] = []
        for j, item in enumerate(seq):
            if item.get("role") != "assistant":
                continue
            if j < skip_before:
                continue
            t = item.get("type")
            if t not in ("text", "image"):
                continue

            cache_key = self._prefix_cache_key(new_seq[:j])
            cached = self._t_i_self_cache.get(cache_key)
            if cached is not None and cached.get("type") == t:
                new_seq[j] = cached["item"]
                if t == "text":
                    gt_t_self_log.append(cached["item"].get("content", ""))
                continue

            if t == "text":
                content = self._generate_text_at(new_seq[:j])
                new_item = {"type": "text", "role": "assistant", "content": content}
                gt_t_self_log.append(content)
            else:  # image
                path, _shape = self._generate_image_at(new_seq[:j], item)
                new_item = {"type": "image", "role": "assistant", "path": path}

            new_seq[j] = new_item
            self._t_i_self_cache[cache_key] = {"type": t, "item": new_item}

        new_md = dict(md)
        new_md["input_sequence"] = json.dumps(new_seq)
        new_md["input_sequence_gt"] = (
            input_seq if isinstance(input_seq, str) else json.dumps(seq)
        )
        if gt_t_self_log:
            new_md["t_i_self"] = gt_t_self_log[-1]
            if len(gt_t_self_log) > 1:
                new_md["t_self_chain"] = gt_t_self_log
        return new_md

    @torch.no_grad()
    def inference(self, *args, **kwargs):
        # Trainer calls filter_kwargs(adapter.inference, ...). Our override has
        # *args/**kwargs, so the trainer's filter is a no-op and we receive
        # extra trainer-side kwargs (e.g. trainer_type) that the parent's
        # strict signature rejects. Re-filter against the parent here.
        kwargs = filter_kwargs(BagelAdapter.inference, **kwargs)

        metadata = kwargs.get("metadata")
        if metadata is None:
            return super().inference(*args, **kwargs)

        if self._self_context_mode == "full":
            new_metadata = [self._maybe_replace_all_assistant_items(md) for md in metadata]
        elif self._self_context_mode == "last_k":
            new_metadata = [self._maybe_replace_all_assistant_items(md, last_k=self._self_context_last_k) for md in metadata]
        else:
            new_metadata = [self._maybe_replace_last_text(md) for md in metadata]
        kwargs["metadata"] = new_metadata
        return super().inference(*args, **kwargs)
