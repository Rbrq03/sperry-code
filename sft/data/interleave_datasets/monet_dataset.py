import json
import os
import random
from PIL import Image
import io

from .interleave_t2i_dataset import InterleavedBaseIterableDataset
from ..data_utils import pil_img2rgb

class MonetIterableDataset(InterleavedBaseIterableDataset):
    def __init__(
        self, dataset_name, transform, tokenizer, vit_transform, 
        jsonl_path_list, data_dir_list, num_used_data,
        local_rank=0, world_size=1, num_workers=8, data_status=None,
    ):
        super().__init__(dataset_name, local_rank, world_size, num_workers)
        self.transform = transform
        self.vit_transform = vit_transform
        self.tokenizer = tokenizer
        self.data_status = data_status
        
        # Load and filter data directly in __init__
        self.data_paths = self._load_and_filter_data(jsonl_path_list, data_dir_list, num_used_data)
        self.set_epoch()

    def _load_and_filter_data(self, jsonl_path_list, data_dir_list, num_used_data_list):
        filtered_data = []
        
        for json_path, data_dir, num_used in zip(jsonl_path_list, data_dir_list, num_used_data_list):
            with open(json_path, 'r') as f:
                data = json.load(f)
            
            current_file_data = []
            for sample in data:
                if 'data' not in sample:
                    continue
                    
                turns = sample['data']
                
                # Check structure: User -> Assistant
                n_user_img = 0
                n_asst_img = 0
                
                for i, turn in enumerate(turns):
                    role = turn['role']
                    content = turn['content']
                    imgs = [x for x in content if x['type'] == 'image']
                    if role == 'user':
                        n_user_img += len(imgs)
                    elif role == 'assistant':
                        n_asst_img += len(imgs)
                
                # Filter condition: Exactly 1 user image and 1 assistant image
                if n_user_img == 1 and n_asst_img == 1:
                    # Append tuple (sample, data_dir) so we know where to find images
                    current_file_data.append((sample, data_dir))
            
            if num_used > 0:
                current_file_data = current_file_data[:num_used]
            
            filtered_data.extend(current_file_data)
            
        return filtered_data

    def set_epoch(self, seed=42):
        if self.data_paths is None:
            return

        # Skip sorting because data_paths contains dicts which are not comparable
        # The list order is already deterministic from file reading.
        data_paths = list(self.data_paths)

        self.rng.seed(seed)
        self.rng.shuffle(data_paths)

        num_files_per_rank = len(data_paths) // self.world_size
        local_start = self.local_rank * num_files_per_rank
        local_end = (self.local_rank + 1) * num_files_per_rank
        self.num_files_per_rank = num_files_per_rank
        self.data_paths_per_rank = data_paths[local_start:local_end]

    def __iter__(self):
        samples_per_worker, worker_id = self.get_data_paths_per_worker()
        
        if self.data_status is not None:
             start_idx = self.data_status.get(worker_id, 0)
        else:
             start_idx = 0
             
        print(f"rank-{self.local_rank} worker-{worker_id} dataset-{self.dataset_name}: resuming at {start_idx}")

        while True:
            # Slicing is safe even if start_idx is 0 or large (returns empty list if out of bounds)
            # data_paths_per_worker is a list of tuples
            current_batch = samples_per_worker[start_idx:]
            
            for idx, (sample, data_dir) in enumerate(current_batch, start=start_idx):
                data = self._init_data()
                try:
                    turns = sample['data']
                    
                    for turn in turns:
                        role = turn['role']
                        content = turn['content']
                        
                        need_loss = (role == 'assistant')
                        
                        for item in content:
                            if item['type'] == 'text':
                                self._add_text(data, item['text'], need_loss=need_loss)
                                
                            elif item['type'] == 'image':
                                raw_img_path = item['image']
                                img_path = os.path.join(data_dir, raw_img_path)
                                
                                # General fix: if path contains '/images/' and file missing, try removing 'images/'
                                if not os.path.exists(img_path) and '/images/' in raw_img_path:
                                    alt_img_path = raw_img_path.replace('/images/', '/')
                                    alt_full_path = os.path.join(data_dir, alt_img_path)
                                    if os.path.exists(alt_full_path):
                                        img_path = alt_full_path
                                
                                image = pil_img2rgb(Image.open(img_path))
                                
                                if role == 'user':
                                    # Input image: use ViT, no VAE
                                    self._add_image(
                                        data, image, 
                                        need_loss=False, 
                                        need_vae=True, 
                                        need_vit=True,
                                        enable_cfg=False
                                    )
                                elif role == 'assistant':
                                    # Output image: Generate it. use VAE.
                                    self._add_image(
                                        data, image, 
                                        need_loss=True, 
                                        need_vae=False, 
                                        need_vit=False
                                    )
                
                    data['data_indexes'] = {
                        "data_indexes": idx, 
                        "worker_id": worker_id,
                        "dataset_name": self.dataset_name,
                    }
                    
                    yield data
                    
                except Exception as e:
                    print(f"Error processing sample {idx}: {e}")
                    continue

            # Reset logic for next epoch
            start_idx = 0
            print(f"{self.dataset_name} repeat in rank-{self.local_rank} worker-{worker_id}")
