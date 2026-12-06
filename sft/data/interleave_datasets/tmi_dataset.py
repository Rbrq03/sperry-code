import json
import os
import random
from PIL import Image

from .interleave_t2i_dataset import InterleavedBaseIterableDataset
from ..data_utils import pil_img2rgb


class TmiSftIterableDataset(InterleavedBaseIterableDataset):
    """Dataset loader for TMI SFT data in messages format.

    Differences from MonetIterableDataset:
    - Reads data.json with top-level key 'messages' (OpenAI-style)
    - Accepts any number of images per turn (no 1-user/1-assistant filter)
    - ALL images (user and assistant) use both VIT and VAE
    - Assistant images additionally compute MSE generation loss
    """

    def __init__(
        self,
        dataset_name,
        transform,
        tokenizer,
        vit_transform,
        jsonl_path_list,
        data_dir_list,
        num_used_data,
        local_rank=0,
        world_size=1,
        num_workers=8,
        data_status=None,
        skip_vae_user_img_indices=None,
    ):
        super().__init__(dataset_name, local_rank, world_size, num_workers)
        self.transform = transform
        self.vit_transform = vit_transform
        self.tokenizer = tokenizer
        self.data_status = data_status
        # Set of 0-based user image indices that should skip VAE (VIT only)
        self.skip_vae_user_img_indices = set(skip_vae_user_img_indices or [])

        self.data_paths = self._load_data(jsonl_path_list, data_dir_list, num_used_data)
        self.set_epoch()

    def _load_data(self, jsonl_path_list, data_dir_list, num_used_data_list):
        all_data = []
        for json_path, data_dir, num_used in zip(jsonl_path_list, data_dir_list, num_used_data_list):
            with open(json_path, "r") as f:
                samples = json.load(f)

            valid = []
            for sample in samples:
                if "messages" not in sample:
                    continue
                valid.append((sample, data_dir))

            if num_used > 0:
                valid = valid[:num_used]

            all_data.extend(valid)
        return all_data

    def set_epoch(self, seed=42):
        if not self.data_paths:
            return
        data_paths = list(self.data_paths)
        self.rng.seed(seed)
        self.rng.shuffle(data_paths)

        num_per_rank = len(data_paths) // self.world_size
        local_start = self.local_rank * num_per_rank
        local_end = local_start + num_per_rank
        self.num_files_per_rank = num_per_rank
        self.data_paths_per_rank = data_paths[local_start:local_end]

    def __iter__(self):
        samples_per_worker, worker_id = self.get_data_paths_per_worker()

        start_idx = 0
        if self.data_status is not None:
            start_idx = self.data_status.get(worker_id, 0)

        print(
            f"rank-{self.local_rank} worker-{worker_id} dataset-{self.dataset_name}: "
            f"resuming at {start_idx}"
        )

        while True:
            current_batch = samples_per_worker[start_idx:]

            for idx, (sample, data_dir) in enumerate(current_batch, start=start_idx):
                data = self._init_data()
                try:
                    messages = sample["messages"]
                    user_img_counter = 0

                    for turn in messages:
                        role = turn["role"]
                        content = turn["content"]

                        # System messages: plain text, no loss
                        if role == "system":
                            if isinstance(content, str):
                                self._add_text(data, content, need_loss=False)
                            continue

                        need_loss = role == "assistant"

                        # content may be a plain string or a list of items
                        if isinstance(content, str):
                            self._add_text(data, content, need_loss=need_loss)
                            continue

                        for item in content:
                            if item["type"] == "text":
                                self._add_text(data, item["text"], need_loss=need_loss)

                            elif item["type"] == "image":
                                raw_path = item["image"]
                                img_path = os.path.join(data_dir, raw_path)

                                # Fallback 1: strip 'images/' prefix if file is missing
                                if not os.path.exists(img_path) and "/images/" in raw_path:
                                    alt = raw_path.replace("/images/", "/")
                                    alt_full = os.path.join(data_dir, alt)
                                    if os.path.exists(alt_full):
                                        img_path = alt_full

                                # Fallback 2: swap extension between .png and .jpg
                                if not os.path.exists(img_path):
                                    if img_path.endswith(".png"):
                                        alt = img_path[:-4] + ".jpg"
                                    elif img_path.endswith(".jpg"):
                                        alt = img_path[:-4] + ".png"
                                    else:
                                        alt = None
                                    if alt and os.path.exists(alt):
                                        img_path = alt

                                image = pil_img2rgb(Image.open(img_path))

                                # Determine VAE usage for user images
                                if role in ("user", "system"):
                                    use_vae = user_img_counter not in self.skip_vae_user_img_indices
                                    user_img_counter += 1
                                else:
                                    use_vae = True

                                self._add_image(
                                    data,
                                    image,
                                    need_loss=need_loss,
                                    need_vae=use_vae,
                                    need_vit=True,
                                    enable_cfg=False,
                                )

                    data["data_indexes"] = {
                        "data_indexes": idx,
                        "worker_id": worker_id,
                        "dataset_name": self.dataset_name,
                    }
                    yield data

                except Exception as e:
                    print(f"Error processing sample {idx} in {self.dataset_name}: {e}")
                    continue

            start_idx = 0
            print(f"{self.dataset_name} repeat in rank-{self.local_rank} worker-{worker_id}")
