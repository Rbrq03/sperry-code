# Copyright 2025 Bytedance Ltd. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0

import os
from pathlib import Path

from .interleave_datasets import UnifiedEditIterableDataset, MonetIterableDataset, TmiSftIterableDataset
from .t2i_dataset import T2IIterableDataset
from .vlm_dataset import SftJSONLIterableDataset




def _env_path(name: str, default: str) -> str:
    return os.environ.get(name, default)

_RELEASE_ROOT = Path(os.environ.get("SPERRY_RELEASE_ROOT", Path(__file__).resolve().parents[3]))
_DATA_ROOT = Path(os.environ.get("DATA_ROOT", _RELEASE_ROOT / "data"))
TMI_SFT_DATA_ROOT = str(Path(os.environ.get("TMI_SFT_DATA_ROOT", _DATA_ROOT / "train" / "sft" / "final_sft_data")))
MONET_DATA_ROOT = str(Path(os.environ.get("MONET_DATA_ROOT", _DATA_ROOT / "external" / "monet-sft-125k")))
BAGEL_EXAMPLE_DATA_ROOT = str(Path(os.environ.get("BAGEL_EXAMPLE_DATA_ROOT", _DATA_ROOT / "examples" / "bagel_example")))

DATASET_REGISTRY = {
    't2i_pretrain': T2IIterableDataset,
    'vlm_sft': SftJSONLIterableDataset,
    'unified_edit': UnifiedEditIterableDataset,
    'monet': MonetIterableDataset,
    'tmi_sft': TmiSftIterableDataset,
}


DATASET_INFO = {
    't2i_pretrain': {
        't2i': {
            'data_dir': f'{BAGEL_EXAMPLE_DATA_ROOT}/t2i', # path of the parquet files
            'num_files': 10, # number of data units to be sharded across all ranks and workers
            'num_total_samples': 1000, # number of total samples in the dataset
        },
    },
    'unified_edit':{
        'seedxedit_multi': {
            'data_dir': f'{BAGEL_EXAMPLE_DATA_ROOT}/editing/seedxedit_multi',
            'num_files': 10,
            'num_total_samples': 1000,
            "parquet_info_path": f'{BAGEL_EXAMPLE_DATA_ROOT}/editing/parquet_info/seedxedit_multi_nas.json', # information of the parquet files
		},
    },
    'vlm_sft': {
        'llava_ov': {
			'data_dir': f'{BAGEL_EXAMPLE_DATA_ROOT}/vlm/images',
			'jsonl_path': f'{BAGEL_EXAMPLE_DATA_ROOT}/vlm/llava_ov_si.jsonl',
			'num_total_samples': 1000
		},
    },
    'monet': {
        'cogcom': {
            'data_dir': f'{MONET_DATA_ROOT}',
            'jsonl_path': f'{MONET_DATA_ROOT}/metadata/v12_cleaned/CogCoM_train_system.json',
            'num_used_data': 500000, 
        },
        'refocus': {
            'data_dir': f'{MONET_DATA_ROOT}',
            'jsonl_path': f'{MONET_DATA_ROOT}/metadata/v12_cleaned/ReFocus_train_system.json',
            'num_used_data': 500000,
        },
        'visual_cot': {
            'data_dir': f'{MONET_DATA_ROOT}',
            'jsonl_path': f'{MONET_DATA_ROOT}/metadata/v12_cleaned/Visual_CoT_train_system.json',
            'num_used_data': 500000,
        },
        'zebra_cot_count': {
            'data_dir': f'{MONET_DATA_ROOT}',
            'jsonl_path': f'{MONET_DATA_ROOT}/metadata/v12_cleaned/Zebra_CoT_count_train_system.json',
            'num_used_data': 500000,
        },
        'zebra_cot_geometry': {
            'data_dir': f'{MONET_DATA_ROOT}',
            'jsonl_path': f'{MONET_DATA_ROOT}/metadata/v12_cleaned/Zebra_CoT_geometry_train_system.json',
            'num_used_data': 500000,
        },
        'zebra_cot_visual_search': {
            'data_dir': f'{MONET_DATA_ROOT}',
            'jsonl_path': f'{MONET_DATA_ROOT}/metadata/v12_cleaned/Zebra_CoT_visual_search_train_system.json',
            'num_used_data': 500000,
        },
    },
    'tmi_sft': {
        'counting_img2to4': {
            'data_dir': f'{TMI_SFT_DATA_ROOT}/counting_img2to4',
            'jsonl_path': f'{TMI_SFT_DATA_ROOT}/counting_img2to4/data.json',
            'num_used_data': 500000,
        },
        'geometry_box_ge4': {
            'data_dir': f'{TMI_SFT_DATA_ROOT}/geometry_box_ge4',
            'jsonl_path': f'{TMI_SFT_DATA_ROOT}/geometry_box_ge4/data.json',
            'num_used_data': 500000,
        },
        'maze': {
            'data_dir': f'{TMI_SFT_DATA_ROOT}/maze',
            'jsonl_path': f'{TMI_SFT_DATA_ROOT}/maze/data.json',
            'num_used_data': 500000,
        },
        'rotation_v2': {
            'data_dir': f'{TMI_SFT_DATA_ROOT}/rotation_v2',
            'jsonl_path': f'{TMI_SFT_DATA_ROOT}/rotation_v2/data.json',
            'num_used_data': 500000,
        },
        'synth_cubeview_v2': {
            'data_dir': f'{TMI_SFT_DATA_ROOT}/synth_cubeview_v2',
            'jsonl_path': f'{TMI_SFT_DATA_ROOT}/synth_cubeview_v2/data.json',
            'num_used_data': 500000,
        },
        'visual_jigsaw_v2': {
            'data_dir': f'{TMI_SFT_DATA_ROOT}/visual_jigsaw_v2',
            'jsonl_path': f'{TMI_SFT_DATA_ROOT}/visual_jigsaw_v2/data.json',
            'num_used_data': 500000,
        },
        'visual_search_box_ge4': {
            'data_dir': f'{TMI_SFT_DATA_ROOT}/visual_search_box_ge4',
            'jsonl_path': f'{TMI_SFT_DATA_ROOT}/visual_search_box_ge4/data.json',
            'num_used_data': 500000,
        },
        'synth_blockcount': {
            'data_dir': f'{TMI_SFT_DATA_ROOT}/synth_blockcount',
            'jsonl_path': f'{TMI_SFT_DATA_ROOT}/synth_blockcount/data.json',
            'num_used_data': 500000,
        },
        'synth_linetracking': {
            'data_dir': f'{TMI_SFT_DATA_ROOT}/synth_linetracking',
            'jsonl_path': f'{TMI_SFT_DATA_ROOT}/synth_linetracking/data.json',
            'num_used_data': 500000,
        },
        # ── train split (95%, seed=42) ──
        'synth_blockcount_train': {
            'data_dir': f'{TMI_SFT_DATA_ROOT}/synth_blockcount',
            'jsonl_path': f'{TMI_SFT_DATA_ROOT}/synth_blockcount/data_train.json',
            'num_used_data': 500000,
        },
        'synth_linetracking_train': {
            'data_dir': f'{TMI_SFT_DATA_ROOT}/synth_linetracking',
            'jsonl_path': f'{TMI_SFT_DATA_ROOT}/synth_linetracking/data_train.json',
            'num_used_data': 500000,
        },
        'counting_img2to4_train': {
            'data_dir': f'{TMI_SFT_DATA_ROOT}/counting_img2to4',
            'jsonl_path': f'{TMI_SFT_DATA_ROOT}/counting_img2to4/data_train.json',
            'num_used_data': 500000,
        },
        'maze_train': {
            'data_dir': f'{TMI_SFT_DATA_ROOT}/maze',
            'jsonl_path': f'{TMI_SFT_DATA_ROOT}/maze/data_train.json',
            'num_used_data': 500000,
        },
        'rotation_v2_train': {
            'data_dir': f'{TMI_SFT_DATA_ROOT}/rotation_v2',
            'jsonl_path': f'{TMI_SFT_DATA_ROOT}/rotation_v2/data_train.json',
            'num_used_data': 500000,
        },
        'synth_cubeview_v2_train': {
            'data_dir': f'{TMI_SFT_DATA_ROOT}/synth_cubeview_v2',
            'jsonl_path': f'{TMI_SFT_DATA_ROOT}/synth_cubeview_v2/data_train.json',
            'num_used_data': 500000,
        },
        'visual_jigsaw_v2_train': {
            'data_dir': f'{TMI_SFT_DATA_ROOT}/visual_jigsaw_v2',
            'jsonl_path': f'{TMI_SFT_DATA_ROOT}/visual_jigsaw_v2/data_train.json',
            'num_used_data': 500000,
        },
        'visual_search_box_ge4_train': {
            'data_dir': f'{TMI_SFT_DATA_ROOT}/visual_search_box_ge4',
            'jsonl_path': f'{TMI_SFT_DATA_ROOT}/visual_search_box_ge4/data_train.json',
            'num_used_data': 500000,
        },
    },
}