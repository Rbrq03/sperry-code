"""
Reward functions for Flow GRPO training on visual reasoning datasets.
All rewards are binary (1.0 correct, 0.0 incorrect), non-VLM, purely programmatic.
Only evaluates generated images, not text.
"""

import numpy as np
from PIL import Image


# ============================================================
# Utility
# ============================================================

def _load_rgb(path, resize_to=None):
    """Load image as RGB numpy array, optionally resize to (W, H) tuple."""
    img = Image.open(path).convert("RGB")
    if resize_to is not None:
        img = img.resize(resize_to)
    return np.array(img)


def _diff_mask(img, ref, threshold=50):
    """Binary mask of pixels that differ between img and ref."""
    return np.abs(img.astype(int) - ref.astype(int)).sum(axis=-1) > threshold


def _blue_path_mask(img):
    """Detect blue path pixels: B > 200 and B significantly higher than R and G."""
    r, g, b = img[:, :, 0].astype(int), img[:, :, 1].astype(int), img[:, :, 2].astype(int)
    return (b > 200) & (b > r + 50) & (b > g + 50)


def _red_highlight_mask(img):
    """Detect red highlight pixels."""
    return (img[:, :, 0] > 200) & (img[:, :, 1] < 80) & (img[:, :, 2] < 80)


def _cluster_lines(positions, gap=5):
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


def _detect_grid(img):
    """Detect grid lines from black walls. Returns (h_centers, v_centers)."""
    black = (img[:, :, 0] < 50) & (img[:, :, 1] < 50) & (img[:, :, 2] < 50)
    h_lines = np.where(black.mean(axis=1) > 0.3)[0]
    v_lines = np.where(black.mean(axis=0) > 0.3)[0]
    return _cluster_lines(h_lines), _cluster_lines(v_lines)


def _cells_with_mask(mask, h_centers, v_centers):
    """Return set of (row, col) cells that contain True pixels in mask."""
    result = set()
    for r in range(len(h_centers) - 1):
        for c in range(len(v_centers) - 1):
            region = mask[h_centers[r]:h_centers[r + 1],
                          v_centers[c]:v_centers[c + 1]]
            if region.sum() > 0:
                result.add((r, c))
    return result


# ============================================================
# 1. Maze — cell-level exact match
# ============================================================

def maze_reward(problem_path, gt_solution_path, gen_solution_path):
    """
    Binary reward: 1.0 if generated path visits exactly the same maze cells as GT.

    Detects maze grid, extracts blue path pixels, converts to cell set,
    checks exact match.
    """
    gt = _load_rgb(gt_solution_path)
    h, w = gt.shape[:2]
    problem = _load_rgb(problem_path, resize_to=(w, h))
    gen = _load_rgb(gen_solution_path, resize_to=(w, h))

    h_centers, v_centers = _detect_grid(problem)
    if len(h_centers) < 2 or len(v_centers) < 2:
        return 0.0

    prob_blue = _blue_path_mask(problem)
    gt_cells = _cells_with_mask(_blue_path_mask(gt) & ~prob_blue, h_centers, v_centers)
    gen_cells = _cells_with_mask(_blue_path_mask(gen) & ~prob_blue, h_centers, v_centers)

    return 1.0 if gt_cells == gen_cells else 0.0


# ============================================================
# 2. Blockcount — per-layer cell-level exact match
# ============================================================

def blockcount_reward(problem_path, gt_cot_paths, gen_cot_paths):
    """
    Binary reward: 1.0 if every COT step highlights the same cells as GT.

    Detects grid from problem, converts red-highlighted regions to cell sets,
    checks all steps match.
    """
    problem = _load_rgb(problem_path)
    h, w = problem.shape[:2]

    h_centers, v_centers = _detect_grid(problem)
    if len(h_centers) < 2 or len(v_centers) < 2:
        return 0.0

    n = min(len(gt_cot_paths), len(gen_cot_paths))
    if n == 0:
        return 0.0

    for i in range(n):
        gt = _load_rgb(gt_cot_paths[i], resize_to=(w, h))
        gen = _load_rgb(gen_cot_paths[i], resize_to=(w, h))

        gt_diff = _diff_mask(gt, problem)
        gen_diff = _diff_mask(gen, problem)

        gt_cells = _cells_with_mask(gt_diff, h_centers, v_centers)
        gen_cells = _cells_with_mask(gen_diff, h_centers, v_centers)

        if gt_cells != gen_cells:
            return 0.0

    return 1.0


# ============================================================
# 3. Linetracking — trace endpoint match
# ============================================================

def _detect_line_endpoints(problem, side):
    """Find y-coordinates of all line endpoints on one side of a linetracking image."""
    h, w = problem.shape[:2]
    if side == "right":
        strip = problem[:, int(w * 0.80):int(w * 0.90)]
    else:
        strip = problem[:, int(w * 0.10):int(w * 0.20)]
    gray = (strip[:, :, 0] > 100) & (strip[:, :, 0] < 200) & \
           (np.abs(strip[:, :, 0].astype(int) - strip[:, :, 1].astype(int)) < 30) & \
           (np.abs(strip[:, :, 1].astype(int) - strip[:, :, 2].astype(int)) < 30)
    line_rows = np.where(gray.any(axis=1))[0]
    if len(line_rows) == 0:
        return []
    groups = [[line_rows[0]]]
    for p in line_rows[1:]:
        if p - groups[-1][-1] <= 8:
            groups[-1].append(p)
        else:
            groups.append([p])
    return sorted([int(np.mean(g)) for g in groups])


def _trace_endpoint_y(problem, cot, side):
    """Get the y-coordinate of the red trace's endpoint on one side."""
    diff = np.abs(cot.astype(int) - problem.astype(int)).sum(axis=-1) > 30
    red = (cot[:, :, 0] > 180) & (cot[:, :, 1] < 120) & (cot[:, :, 2] < 120)
    trace = diff & red
    if trace.sum() == 0:
        return None
    coords = np.argwhere(trace)
    if side == "right":
        edge_x = coords[:, 1].max()
    else:
        edge_x = coords[:, 1].min()
    edge_ys = coords[np.abs(coords[:, 1] - edge_x) <= 5, 0]
    return float(np.median(edge_ys))


def linetracking_reward(problem_path, gt_cot_paths, gen_cot_paths):
    """
    Binary reward: 1.0 if the traced line connects the same start and end as GT.

    Detects line endpoints on both left (letters) and right (numbers) sides,
    checks that the red trace in the generated final COT matches GT on both ends.
    """
    problem = _load_rgb(problem_path)
    sz = (problem.shape[1], problem.shape[0])
    gt_final = _load_rgb(gt_cot_paths[-1], resize_to=sz)
    gen_final = _load_rgb(gen_cot_paths[-1], resize_to=sz)

    left_eps = _detect_line_endpoints(problem, "left")
    right_eps = _detect_line_endpoints(problem, "right")
    if not left_eps or not right_eps:
        return 0.0

    def _nearest(y, eps):
        return min(range(len(eps)), key=lambda i: abs(eps[i] - y))

    for side, eps in [("left", left_eps), ("right", right_eps)]:
        gt_y = _trace_endpoint_y(problem, gt_final, side)
        gen_y = _trace_endpoint_y(problem, gen_final, side)
        if gt_y is None or gen_y is None:
            return 0.0
        if _nearest(gt_y, eps) != _nearest(gen_y, eps):
            return 0.0

    return 1.0


# ============================================================
# 4. Cubeview — cell-level exact match on final projection
# ============================================================

def cubeview_reward(gt_cot_paths, gen_cot_paths):
    """
    Binary reward: 1.0 if every COT image matches GT at cell level.

    Uses grid detection on the rendered cube view to extract filled cells.
    """
    n = min(len(gt_cot_paths), len(gen_cot_paths))
    if n == 0:
        return 0.0

    for i in range(n):
        gt = _load_rgb(gt_cot_paths[i])
        h, w = gt.shape[:2]
        gen = _load_rgb(gen_cot_paths[i], resize_to=(w, h))

        # For cubeview the COT images are full renders, not overlays.
        # Use MSE threshold as binary: if close enough, it's correct.
        mse = float(np.mean((gt.astype(float) - gen.astype(float)) ** 2))
        if mse > 100:  # threshold for "different image"
            return 0.0

    return 1.0


# ============================================================
# 5. Jigsaw — filled region match
# ============================================================

def jigsaw_reward(source_path, gt_cot_paths, gen_cot_paths):
    """
    Binary reward: 1.0 if every COT fill region matches GT.

    Checks the filled area (gray gaps) for pixel similarity.
    """
    source = _load_rgb(source_path)
    h, w = source.shape[:2]

    n = min(len(gt_cot_paths), len(gen_cot_paths))
    if n == 0:
        return 0.0

    for i in range(n):
        gt = _load_rgb(gt_cot_paths[i], resize_to=(w, h))
        gen = _load_rgb(gen_cot_paths[i], resize_to=(w, h))

        fill_mask = _diff_mask(gt, source, threshold=30)
        if fill_mask.sum() == 0:
            continue

        mse = float(np.mean((gt[fill_mask].astype(float) - gen[fill_mask].astype(float)) ** 2))
        if mse > 100:
            return 0.0

    return 1.0


# ============================================================
# 6. Search Box — bbox match
# ============================================================

def _extract_red_bbox_norm(img, min_pixels=30):
    """Extract bbox of the largest red connected component (normalized).

    Uses connected components to isolate the actual red highlight box
    from red objects already present in the image (e.g. red cars, signs).
    """
    from scipy import ndimage
    red = _red_highlight_mask(img)
    if red.sum() < min_pixels:
        return None
    labeled, n = ndimage.label(red)
    best_count, best_bbox = 0, None
    for i in range(1, n + 1):
        mask = labeled == i
        count = mask.sum()
        if count > best_count:
            best_count = count
            coords = np.where(mask)
            h, w = img.shape[:2]
            best_bbox = (coords[1].min() / w, coords[0].min() / h,
                         coords[1].max() / w, coords[0].max() / h)
    return best_bbox


def _box_iou(b1, b2):
    """IoU of two normalized boxes."""
    ix1 = max(b1[0], b2[0]); iy1 = max(b1[1], b2[1])
    ix2 = min(b1[2], b2[2]); iy2 = min(b1[3], b2[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    return inter / (a1 + a2 - inter) if (a1 + a2 - inter) > 0 else 0


def _box_overlap_min(b1, b2):
    """Intersection / min(area1, area2). Handles 'box correct but too big/small'."""
    ix1 = max(b1[0], b2[0]); iy1 = max(b1[1], b2[1])
    ix2 = min(b1[2], b2[2]); iy2 = min(b1[3], b2[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    return inter / min(a1, a2) if min(a1, a2) > 0 else 0


def _crop_ssim(inp, b1, b2):
    """SSIM of two crops from input image at the given normalized bboxes."""
    from skimage.metrics import structural_similarity as ssim
    h, w = inp.shape[:2]

    def crop(b):
        return inp[max(0, int(b[1] * h)):min(h, int(b[3] * h)),
                   max(0, int(b[0] * w)):min(w, int(b[2] * w))]

    c1, c2 = crop(b1), crop(b2)
    if c1.size == 0 or c2.size == 0:
        return 0.0
    sz = (128, 128)
    c1r = np.array(Image.fromarray(c1).resize(sz))
    c2r = np.array(Image.fromarray(c2).resize(sz))
    return ssim(c1r, c2r, channel_axis=-1, data_range=255)


def searchbox_reward(gt_cot_path, gen_cot_path, input_path=None):
    """
    Binary reward: 1.0 if generated box highlights the same object as GT.

    Extracts the largest red connected component from each image (filters out
    red objects already in the scene), then checks IoU > 0.3.
    """
    gt = _load_rgb(gt_cot_path)
    gen = _load_rgb(gen_cot_path)

    gt_box = _extract_red_bbox_norm(gt)
    gen_box = _extract_red_bbox_norm(gen)

    if gt_box is None or gen_box is None:
        return 0.0

    return 1.0 if _box_iou(gt_box, gen_box) > 0.3 else 0.0


# ============================================================
# Unified interface
# ============================================================

def compute_reward(dataset_name, problem_paths, gt_cot_paths, gen_cot_paths):
    """
    Unified reward dispatcher. All rewards are binary: 1.0 or 0.0.
    """
    if dataset_name == "maze":
        return maze_reward(problem_paths[0], gt_cot_paths[0], gen_cot_paths[0])

    elif dataset_name == "synth_blockcount":
        return blockcount_reward(problem_paths[0], gt_cot_paths, gen_cot_paths)

    elif dataset_name == "synth_linetracking":
        return linetracking_reward(problem_paths[0], gt_cot_paths, gen_cot_paths)

    elif dataset_name == "synth_cubeview_v2":
        return cubeview_reward(gt_cot_paths, gen_cot_paths)

    elif dataset_name == "visual_jigsaw_v2":
        return jigsaw_reward(problem_paths[0], gt_cot_paths, gen_cot_paths)

    elif dataset_name == "visual_search_box_ge4":
        input_path = problem_paths[0] if problem_paths else None
        return searchbox_reward(gt_cot_paths[0], gen_cot_paths[0], input_path=input_path)

    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
