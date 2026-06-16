import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from mmcv.runner import get_dist_info
from mmcv.runner.hooks.hook import HOOKS, Hook


def _unwrap_dc(value):
    """Unwrap mmcv.DataContainer (or nested collated forms) into a python object."""
    if value is None:
        return None
    if hasattr(value, 'data'):
        value = value.data
        # Common collate pattern: value.data is [list_of_samples]
        if isinstance(value, list) and len(value) == 1 and isinstance(value[0], (list, tuple)):
            return list(value[0])
        return value
    return value


def _get_first_sample(batch_value):
    batch_value = _unwrap_dc(batch_value)
    if batch_value is None:
        return None
    if isinstance(batch_value, (list, tuple)):
        return batch_value[0] if len(batch_value) > 0 else None
    return batch_value


def _lidar_boxes_to_numpy_xywlyaw(boxes) -> np.ndarray:
    """Convert LiDARInstance3DBoxes to numpy array [N, 5] = (x, y, w, l, yaw)."""
    if boxes is None:
        return np.zeros((0, 5), dtype=np.float32)
    if hasattr(boxes, 'gravity_center') and hasattr(boxes, 'tensor'):
        xy = boxes.gravity_center[:, :2].detach().cpu().numpy()
        wl = boxes.tensor[:, 3:5].detach().cpu().numpy()
        yaw = boxes.tensor[:, 6].detach().cpu().numpy() if boxes.tensor.shape[1] > 6 else np.zeros((len(xy),), dtype=np.float32)
        return np.concatenate([xy, wl, yaw[:, None]], axis=1)
    # Already a tensor/array?
    if hasattr(boxes, 'detach'):
        arr = boxes.detach().cpu().numpy()
    else:
        arr = np.asarray(boxes)
    if arr.shape[-1] >= 5:
        return arr[:, :5].astype(np.float32)
    raise ValueError(f'Unsupported boxes format with shape {arr.shape}')


def _ids_to_numpy(ids) -> np.ndarray:
    if ids is None:
        return np.zeros((0,), dtype=np.int64)
    if hasattr(ids, 'detach'):
        return ids.detach().cpu().numpy().astype(np.int64)
    return np.asarray(ids, dtype=np.int64)


def _rect_corners(x: float, y: float, w: float, l: float, yaw: float) -> np.ndarray:
    # Corners in the box local frame.
    dx = l / 2.0
    dy = w / 2.0
    corners = np.array(
        [[dx, dy], [dx, -dy], [-dx, -dy], [-dx, dy]],
        dtype=np.float32,
    )
    c = np.cos(yaw)
    s = np.sin(yaw)
    rot = np.array([[c, -s], [s, c]], dtype=np.float32)
    corners = corners @ rot.T
    corners[:, 0] += x
    corners[:, 1] += y
    return corners


@HOOKS.register_module()
class InstanceTrackingBevVisHook(Hook):
    """Periodically saves a BEV plot showing GT instance IDs across (t-1, t).

    This is qualitative debugging/progress monitoring:
      - prev-frame boxes are drawn dashed
      - current-frame boxes are drawn solid
      - same-ID associations are drawn as connecting lines

    Notes:
      - This visualizes GT IDs (not predicted track IDs). Your current aux head
        is contrastive-only and does not output track identities at inference.
      - Runs on rank 0 only.

    Args:
        interval (int): Save every N training iterations.
        max_samples (int): How many samples from the batch to render (starting from 0).
        bev_range (float): Half-extent in meters for plot limits.
        out_dir (str|None): Subdir under runner.work_dir (default: 'track_vis').
    """

    def __init__(
        self,
        interval: int = 1000,
        max_samples: int = 1,
        bev_range: float = 51.2,
        out_dir: Optional[str] = 'track_vis',
    ):
        self.interval = int(interval)
        self.max_samples = int(max_samples)
        self.bev_range = float(bev_range)
        self.out_dir = out_dir

    def after_train_iter(self, runner):
        rank, _ = get_dist_info()
        if rank != 0:
            return
        if self.interval <= 0 or not self.every_n_iters(runner, self.interval):
            return

        model = runner.model
        if hasattr(model, 'module'):
            model = model.module

        data_batch = getattr(model, '_last_data_batch', None)
        if data_batch is None:
            return

        # Pull first sample(s) from the batch.
        gt_boxes_t_all = _unwrap_dc(data_batch.get('gt_bboxes_3d', None))
        gt_ids_t_all = _unwrap_dc(data_batch.get('gt_instance_ids', None))
        gt_boxes_prev_all = _unwrap_dc(data_batch.get('gt_bboxes_3d_prev', None))
        gt_ids_prev_all = _unwrap_dc(data_batch.get('gt_instance_ids_prev', None))

        if gt_boxes_t_all is None or gt_ids_t_all is None:
            return

        # Normalize to list-of-samples.
        if not isinstance(gt_boxes_t_all, (list, tuple)):
            gt_boxes_t_all = [gt_boxes_t_all]
        if not isinstance(gt_ids_t_all, (list, tuple)):
            gt_ids_t_all = [gt_ids_t_all]
        if gt_boxes_prev_all is not None and not isinstance(gt_boxes_prev_all, (list, tuple)):
            gt_boxes_prev_all = [gt_boxes_prev_all]
        if gt_ids_prev_all is not None and not isinstance(gt_ids_prev_all, (list, tuple)):
            gt_ids_prev_all = [gt_ids_prev_all]

        # Prepare output directory.
        out_root = runner.work_dir
        out_dir = os.path.join(out_root, self.out_dir or 'track_vis')
        os.makedirs(out_dir, exist_ok=True)

        # Lazy import: avoids matplotlib cost unless we actually render.
        import matplotlib.pyplot as plt
        from matplotlib.patches import Polygon

        num = min(self.max_samples, len(gt_boxes_t_all))
        for b in range(num):
            boxes_t = gt_boxes_t_all[b]
            ids_t = gt_ids_t_all[b]
            boxes_prev = gt_boxes_prev_all[b] if gt_boxes_prev_all is not None and b < len(gt_boxes_prev_all) else None
            ids_prev = gt_ids_prev_all[b] if gt_ids_prev_all is not None and b < len(gt_ids_prev_all) else None

            boxes_t_np = _lidar_boxes_to_numpy_xywlyaw(_get_first_sample(boxes_t) if isinstance(boxes_t, (list, tuple)) else boxes_t)
            ids_t_np = _ids_to_numpy(_get_first_sample(ids_t) if isinstance(ids_t, (list, tuple)) else ids_t)

            boxes_prev_np = _lidar_boxes_to_numpy_xywlyaw(_get_first_sample(boxes_prev) if isinstance(boxes_prev, (list, tuple)) else boxes_prev)
            ids_prev_np = _ids_to_numpy(_get_first_sample(ids_prev) if isinstance(ids_prev, (list, tuple)) else ids_prev)

            fig = plt.figure(figsize=(7, 7), dpi=140)
            ax = fig.add_subplot(1, 1, 1)
            ax.set_title(f'GT instance tracking (iter={runner.iter}, sample={b})')
            ax.set_xlim(-self.bev_range, self.bev_range)
            ax.set_ylim(-self.bev_range, self.bev_range)
            ax.set_aspect('equal', adjustable='box')
            ax.grid(True, linewidth=0.5, alpha=0.3)

            cmap = plt.get_cmap('tab20')

            # Draw prev boxes (dashed)
            prev_centers: Dict[int, Tuple[float, float]] = {}
            if boxes_prev_np.shape[0] > 0 and ids_prev_np.shape[0] == boxes_prev_np.shape[0]:
                for (x, y, w, l, yaw), inst_id in zip(boxes_prev_np, ids_prev_np):
                    color = cmap(int(inst_id) % 20)
                    poly = Polygon(_rect_corners(x, y, w, l, yaw), closed=True, fill=False,
                                   edgecolor=color, linewidth=1.0, linestyle='--', alpha=0.9)
                    ax.add_patch(poly)
                    prev_centers[int(inst_id)] = (float(x), float(y))

            # Draw current boxes (solid)
            curr_centers: Dict[int, Tuple[float, float]] = {}
            if boxes_t_np.shape[0] > 0 and ids_t_np.shape[0] == boxes_t_np.shape[0]:
                for (x, y, w, l, yaw), inst_id in zip(boxes_t_np, ids_t_np):
                    color = cmap(int(inst_id) % 20)
                    poly = Polygon(_rect_corners(x, y, w, l, yaw), closed=True, fill=False,
                                   edgecolor=color, linewidth=1.4, linestyle='-', alpha=0.95)
                    ax.add_patch(poly)
                    curr_centers[int(inst_id)] = (float(x), float(y))

            # Connect matched IDs
            for inst_id, (x2, y2) in curr_centers.items():
                if inst_id in prev_centers:
                    x1, y1 = prev_centers[inst_id]
                    color = cmap(int(inst_id) % 20)
                    ax.plot([x1, x2], [y1, y2], color=color, linewidth=1.0, alpha=0.8)

            save_path = os.path.join(out_dir, f'gt_track_iter_{runner.iter:07d}_b{b}.png')
            fig.tight_layout()
            fig.savefig(save_path)
            plt.close(fig)
