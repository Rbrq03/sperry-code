# src/flow_factory/rewards/sperry.py
"""
Binary programmatic reward functions for Sperry visual reasoning tasks.
- Maze: cell-level blue path matching (0/1)
- Cubeview: silhouette IoU threshold (0/1)
- Linetracking: red trace IoU threshold (0/1)
- Blockcount: red block IoU threshold (0/1)
- Jigsaw: filled region pixel similarity (0/1)
- Counting: HSV color-cluster matching (0/1)
"""
from __future__ import annotations

from typing import Optional, List
import numpy as np
import cv2
import torch
from PIL import Image
from accelerate import Accelerator

from .abc import PointwiseRewardModel, RewardModelOutput
from .registry import register_reward_model
from ..hparams import RewardArguments


# ============================================================
# Maze helpers
# ============================================================

def _blue_path_mask(img: np.ndarray) -> np.ndarray:
    """Detect blue path pixels: B > 200 and B >> R, G."""
    r, g, b = img[:, :, 0].astype(int), img[:, :, 1].astype(int), img[:, :, 2].astype(int)
    return (b > 200) & (b > r + 50) & (b > g + 50)


def _cluster_lines(positions: np.ndarray, gap: int = 5) -> list:
    """Cluster adjacent pixel positions into line centers."""
    if len(positions) == 0:
        return []
    groups = [[positions[0]]]
    for p in positions[1:]:
        if p - groups[-1][-1] <= gap:
            groups[-1].append(p)
        else:
            groups.append([p])
    return [int(np.mean(g)) for g in groups]


def _detect_grid(img: np.ndarray):
    """Detect grid lines from black walls. Returns (h_centers, v_centers)."""
    black = (img[:, :, 0] < 50) & (img[:, :, 1] < 50) & (img[:, :, 2] < 50)
    h_lines = np.where(black.mean(axis=1) > 0.3)[0]
    v_lines = np.where(black.mean(axis=0) > 0.3)[0]
    return _cluster_lines(h_lines), _cluster_lines(v_lines)


def _cells_with_mask(mask: np.ndarray, h_centers: list, v_centers: list) -> set:
    """Return set of (row, col) cells that contain True pixels."""
    result = set()
    for r in range(len(h_centers) - 1):
        for c in range(len(v_centers) - 1):
            region = mask[h_centers[r]:h_centers[r + 1], v_centers[c]:v_centers[c + 1]]
            if region.sum() > 0:
                result.add((r, c))
    return result


def maze_reward(problem_img: np.ndarray, gt_img: np.ndarray, gen_img: np.ndarray) -> float:
    """Binary: 1.0 if generated blue path visits same cells as GT."""
    h, w = gt_img.shape[:2]
    problem_resized = np.array(Image.fromarray(problem_img).resize((w, h)))
    gen_resized = np.array(Image.fromarray(gen_img).resize((w, h)))

    h_centers, v_centers = _detect_grid(problem_resized)
    if len(h_centers) < 2 or len(v_centers) < 2:
        return 0.0

    prob_blue = _blue_path_mask(problem_resized)
    gt_cells = _cells_with_mask(_blue_path_mask(gt_img) & ~prob_blue, h_centers, v_centers)
    gen_cells = _cells_with_mask(_blue_path_mask(gen_resized) & ~prob_blue, h_centers, v_centers)

    return 1.0 if gt_cells == gen_cells else 0.0


# ============================================================
# Cubeview helpers
# ============================================================

_CV_SIL_SIZE = 128
_CV_IOU_THRESHOLD = 0.5


def _silhouette(img: np.ndarray, size: int = _CV_SIL_SIZE) -> np.ndarray:
    """Extract foreground mask at fixed resolution (no crop-to-bbox)."""
    resized = np.array(Image.fromarray(img).resize((size, size)))
    gray = resized.mean(axis=2)
    return gray < 220


def cubeview_reward(gt_img: np.ndarray, gen_img: np.ndarray) -> float:
    """Binary: 1.0 if foreground silhouette IoU >= 0.5."""
    gt_sil = _silhouette(gt_img)
    gen_sil = _silhouette(gen_img)
    inter = (gt_sil & gen_sil).sum()
    union = (gt_sil | gen_sil).sum()
    iou = float(inter) / float(union) if union > 0 else 0.0
    return 1.0 if iou >= _CV_IOU_THRESHOLD else 0.0


# ============================================================
# Linetracking helpers
# ============================================================

_LT_IOU_THRESHOLD = 0.5


def _red_trace_mask(img: np.ndarray, problem: np.ndarray) -> np.ndarray:
    """Extract red trace mask by diffing with the problem image."""
    diff = np.abs(img.astype(int) - problem.astype(int)).sum(axis=-1) > 30
    red = (img[:, :, 0] > 180) & (img[:, :, 1] < 120) & (img[:, :, 2] < 120)
    return diff & red


def linetracking_reward(problem_img: np.ndarray, gt_img: np.ndarray, gen_img: np.ndarray) -> float:
    """Binary: 1.0 if red trace IoU >= 0.5 between GT and generated image.

    Extracts red trace from both GT and gen by diffing with the problem image,
    then computes IoU of the two red masks.
    """
    sz = (problem_img.shape[1], problem_img.shape[0])
    gt_resized = np.array(Image.fromarray(gt_img).resize(sz))
    gen_resized = np.array(Image.fromarray(gen_img).resize(sz))

    gt_mask = _red_trace_mask(gt_resized, problem_img)
    gen_mask = _red_trace_mask(gen_resized, problem_img)

    if gt_mask.sum() == 0:
        return 0.0

    inter = (gt_mask & gen_mask).sum()
    union = (gt_mask | gen_mask).sum()
    iou = float(inter) / float(union) if union > 0 else 0.0

    return 1.0 if iou >= _LT_IOU_THRESHOLD else 0.0


# ============================================================
# Blockcount helpers
# ============================================================

_BC_IOU_THRESHOLD = 0.5


def _diff_mask(img: np.ndarray, ref: np.ndarray, threshold: int = 50) -> np.ndarray:
    """Binary mask of pixels that differ between img and ref."""
    return np.abs(img.astype(int) - ref.astype(int)).sum(axis=-1) > threshold


def blockcount_reward(problem_img: np.ndarray, gt_img: np.ndarray, gen_img: np.ndarray) -> float:
    """Binary: 1.0 if red-highlighted block IoU >= 0.5 between GT and generated image.

    Extracts red block mask from both GT and gen by diffing with the problem image,
    then computes IoU of the two red masks.
    """
    sz = (problem_img.shape[1], problem_img.shape[0])
    gt_resized = np.array(Image.fromarray(gt_img).resize(sz))
    gen_resized = np.array(Image.fromarray(gen_img).resize(sz))

    gt_mask = _red_trace_mask(gt_resized, problem_img)
    gen_mask = _red_trace_mask(gen_resized, problem_img)

    if gt_mask.sum() == 0:
        return 0.0

    inter = (gt_mask & gen_mask).sum()
    union = (gt_mask | gen_mask).sum()
    iou = float(inter) / float(union) if union > 0 else 0.0

    return 1.0 if iou >= _BC_IOU_THRESHOLD else 0.0


# ============================================================
# Counting helpers
# ============================================================

# HSV color ranges (OpenCV convention: H=0-180, S=0-255, V=0-255)
_COUNTING_COLOR_RANGES = {
    'red1':   ((0, 70, 50),   (10, 255, 255)),
    'red2':   ((170, 70, 50), (180, 255, 255)),
    'orange': ((10, 70, 50),  (25, 255, 255)),
    'yellow': ((25, 70, 50),  (35, 255, 255)),
    'green':  ((35, 70, 50),  (80, 255, 255)),
    'cyan':   ((80, 70, 50),  (100, 255, 255)),
    'blue':   ((100, 70, 50), (130, 255, 255)),
    'purple': ((130, 70, 50), (170, 255, 255)),
}
_COUNTING_DARK_RANGE = ((0, 0, 0), (180, 100, 60))
_COUNTING_FIXED_SIZE = (512, 384)
_COUNTING_MIN_AREA = 300
_COUNTING_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


def _count_color_clusters(img: np.ndarray) -> list:
    """Count objects by HSV color thresholding + contour detection.

    Resizes to a fixed size, segments each color range independently,
    applies morphological cleanup, and counts contours above a minimum area.
    Returns a sorted list of color labels (one per detected object).
    """
    img = cv2.resize(img, _COUNTING_FIXED_SIZE)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    kernel = _COUNTING_KERNEL

    results = []
    for color_name, (lo, hi) in _COUNTING_COLOR_RANGES.items():
        if color_name == 'red2':
            continue
        mask = cv2.inRange(hsv, np.array(lo), np.array(hi))
        if color_name == 'red1':
            lo2, hi2 = _COUNTING_COLOR_RANGES['red2']
            mask = cv2.bitwise_or(
                mask, cv2.inRange(hsv, np.array(lo2), np.array(hi2))
            )
            color_name = 'red'
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        for c in contours:
            if cv2.contourArea(c) >= _COUNTING_MIN_AREA:
                results.append(color_name)

    # Dark / black objects
    lo_d, hi_d = _COUNTING_DARK_RANGE
    mask_dark = cv2.inRange(hsv, np.array(lo_d), np.array(hi_d))
    mask_dark = cv2.morphologyEx(mask_dark, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask_dark = cv2.morphologyEx(mask_dark, cv2.MORPH_OPEN, kernel, iterations=2)
    contours, _ = cv2.findContours(
        mask_dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    for c in contours:
        if cv2.contourArea(c) >= _COUNTING_MIN_AREA:
            results.append('black')

    return sorted(results)


def counting_reward(gt_img: np.ndarray, gen_img: np.ndarray) -> float:
    """Binary: 1.0 if the color-cluster list matches between GT and generated image.

    Detects objects via per-color HSV segmentation + contour counting.
    Both images are resized to the same fixed resolution before comparison.
    """
    gt_clusters = _count_color_clusters(gt_img)
    gen_clusters = _count_color_clusters(gen_img)
    return 1.0 if gt_clusters == gen_clusters else 0.0


# ============================================================
# Jigsaw helpers
# ============================================================

def _split_regions(mask: np.ndarray, min_area: int = 50):
    """Split a binary mask into connected components. Returns list of per-region masks."""
    mask_u8 = mask.astype(np.uint8)
    num_labels, labels = cv2.connectedComponents(mask_u8)
    regions = []
    for label_id in range(1, num_labels):  # skip background (0)
        region = labels == label_id
        if region.sum() >= min_area:
            regions.append(region)
    return regions


def jigsaw_reward(
    source_img: np.ndarray,
    gt_img: np.ndarray,
    gen_img: np.ndarray,
    continuous: bool = False,
    per_region: bool = False,
    max_mse: float = 5000.0,
) -> float:
    """Reward for jigsaw fill quality.

    Args:
        continuous: If False (default), binary reward (MSE <= 100 → 1.0).
                    If True, continuous reward: max(0, 1 - MSE / max_mse).
        per_region: If True (requires continuous=True), score each connected
                    fill region independently, then average. Equal weight per piece.
        max_mse: MSE ceiling for continuous reward. Regions with MSE >= max_mse get 0.
    """
    h, w = source_img.shape[:2]
    gt_resized = np.array(Image.fromarray(gt_img).resize((w, h)))
    gen_resized = np.array(Image.fromarray(gen_img).resize((w, h)))

    fill_mask = _diff_mask(gt_resized, source_img, threshold=30)
    if fill_mask.sum() == 0:
        return 1.0  # no fill region detected, trivially correct

    if not continuous:
        mse = float(np.mean((gt_resized[fill_mask].astype(float) - gen_resized[fill_mask].astype(float)) ** 2))
        return 1.0 if mse <= 100 else 0.0

    if not per_region:
        # Global continuous: single MSE across all fill pixels
        mse = float(np.mean((gt_resized[fill_mask].astype(float) - gen_resized[fill_mask].astype(float)) ** 2))
        return max(0.0, 1.0 - mse / max_mse)

    # Per-region scoring: each connected component scored independently
    regions = _split_regions(fill_mask)
    if not regions:
        return 1.0

    region_rewards = []
    for region_mask in regions:
        mse = float(np.mean((gt_resized[region_mask].astype(float) - gen_resized[region_mask].astype(float)) ** 2))
        region_rewards.append(max(0.0, 1.0 - mse / max_mse))

    return float(np.mean(region_rewards))


# ============================================================
# Flow-Factory Reward Model
# ============================================================

def _pil_to_rgb(img: Image.Image) -> np.ndarray:
    return np.array(img.convert("RGB"))


def _load_rgb(path: str) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB"))


@register_reward_model('sperry')
class SperryRewardModel(PointwiseRewardModel):
    """
    Binary programmatic reward for Sperry visual reasoning tasks.

    Supports 6 datasets:
        - maze: cell-level blue path matching
        - synth_cubeview_v2: silhouette IoU threshold
        - synth_linetracking: red trace IoU threshold
        - synth_blockcount: red block IoU threshold
        - visual_jigsaw_v2: filled region pixel similarity
        - counting_img2to4: HSV color-cluster matching

    Expects each sample's metadata dict to contain:
        - dataset_name: one of the 5 datasets above
        - gt_image_path: path to ground-truth image
        - problem_image_paths: list of problem image paths
    """
    required_fields = ("image", "metadata")
    use_tensor_inputs = False

    def __init__(self, config: RewardArguments, accelerator: Accelerator):
        super().__init__(config, accelerator)
        self.model = None  # No neural model needed

        # Jigsaw continuous reward settings (via extra_kwargs in YAML)
        self.jigsaw_continuous = config.extra_kwargs.get("jigsaw_continuous", False)
        self.jigsaw_per_region = config.extra_kwargs.get("jigsaw_per_region", False)
        self.jigsaw_max_mse = config.extra_kwargs.get("jigsaw_max_mse", 5000.0)

    @torch.no_grad()
    def __call__(
        self,
        image: List[Image.Image],
        metadata: List[dict],
        prompt: Optional[List[str]] = None,
        **kwargs,
    ) -> RewardModelOutput:
        scores = []
        for i, meta in enumerate(metadata):
            gen_rgb = _pil_to_rgb(image[i])
            ds = meta["dataset_name"]

            gt_img = _load_rgb(meta["gt_image_path"])

            if ds == "maze":
                problem_img = _load_rgb(meta["problem_image_paths"][0])
                score = maze_reward(problem_img, gt_img, gen_rgb)
            elif ds == "synth_cubeview_v2":
                score = cubeview_reward(gt_img, gen_rgb)
            elif ds == "synth_linetracking":
                problem_img = _load_rgb(meta["problem_image_paths"][0])
                score = linetracking_reward(problem_img, gt_img, gen_rgb)
            elif ds == "synth_blockcount":
                problem_img = _load_rgb(meta["problem_image_paths"][0])
                score = blockcount_reward(problem_img, gt_img, gen_rgb)
            elif ds == "visual_jigsaw_v2":
                problem_img = _load_rgb(meta["problem_image_paths"][0])
                score = jigsaw_reward(
                    problem_img, gt_img, gen_rgb,
                    continuous=self.jigsaw_continuous,
                    per_region=self.jigsaw_per_region,
                    max_mse=self.jigsaw_max_mse,
                )
            elif ds == "counting_img2to4":
                score = counting_reward(gt_img, gen_rgb)
            else:
                raise ValueError(f"Unknown dataset: {ds}")

            scores.append(score)

        return RewardModelOutput(
            rewards=torch.tensor(scores, dtype=torch.float32),
        )
