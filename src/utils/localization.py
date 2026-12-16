import math

import cv2
import numpy as np
import poselib
import torch
import torch.nn.functional as F

from src.utils.graphics import w2c_from_qvec_tvec


def simple_nms(scores: torch.Tensor, nms_radius: int) -> torch.Tensor:
    """Non-maximum suppression on a (..., H, W) score map; suppressed scores are set to zero."""

    def max_pool(x):
        return F.max_pool2d(x, kernel_size=nms_radius * 2 + 1, stride=1, padding=nms_radius)

    zeros = torch.zeros_like(scores)
    max_mask = scores == max_pool(scores)
    for _ in range(2):
        supp_mask = max_pool(max_mask.float()) > 0
        supp_scores = torch.where(supp_mask, zeros, scores)
        new_max_mask = supp_scores == max_pool(supp_scores)
        max_mask = max_mask | (new_max_mask & (~supp_mask))
    return torch.where(max_mask, scores, zeros)


def sample_descriptors(keypoints: torch.Tensor, descriptors: torch.Tensor, s: int = 8) -> torch.Tensor:
    """Bilinearly sample and L2-normalise descriptors at pixel keypoints.

    keypoints: (B, N, 2) pixel (x, y) of an image `s` times larger than the (B, C, h, w) descriptor map.
    Returns (B, C, N)."""
    b, c, h, w = descriptors.shape
    keypoints = (keypoints + 0.5) / (keypoints.new_tensor([w, h]) * s)
    keypoints = keypoints * 2 - 1
    descriptors = F.grid_sample(descriptors, keypoints.view(b, 1, -1, 2), mode="bilinear", align_corners=False)
    return F.normalize(descriptors.reshape(b, c, -1), p=2, dim=1)


def dual_softmax(corr: torch.Tensor, temperature: float) -> torch.Tensor:
    corr = corr / temperature
    return F.softmax(corr, dim=-2) * F.softmax(corr, dim=-1)


def mnn_match(corr: torch.Tensor, threshold: float) -> tuple:
    """Mutual nearest neighbours of a (B, N, M) score matrix above `threshold` -> (b, i, j) index tensors."""
    mask = (
        (corr > threshold)
        & (corr == corr.max(dim=-1, keepdim=True).values)
        & (corr == corr.max(dim=-2, keepdim=True).values)
    )
    return torch.where(mask)


def topk_match(corr: torch.Tensor, k: int, threshold: float) -> tuple:
    """Top-k columns of every row of a (N, M) score matrix above `threshold` -> (row, column, score)."""
    values, columns = torch.topk(corr, k, dim=-1)
    rows = torch.arange(corr.shape[0], device=corr.device)[:, None].expand(-1, k)
    keep = values > threshold
    return rows[keep], columns[keep], values[keep]


def lift_2d_to_3d(points2d: torch.Tensor, K: torch.Tensor, c2w: torch.Tensor, depth: torch.Tensor) -> torch.Tensor:
    """Back-project integer pixels (N, 2) through their pixel centres with a (H, W) depth map -> (N, 3) world points."""
    index = points2d.long()
    rays = torch.cat([points2d + 0.5, torch.ones_like(points2d[:, :1])], dim=1)
    points_cam = torch.inverse(K) @ rays.T * depth[index[:, 1], index[:, 0]]
    points_cam = torch.cat([points_cam, torch.ones_like(points_cam[:1])], dim=0)
    return (c2w @ points_cam).T[:, :3]


def solve_pose(p2d: np.ndarray, p3d: np.ndarray, K: np.ndarray, cfg) -> tuple:
    """RANSAC PnP with poselib. Returns (w2c float32 4x4 or None on failure, number of inliers)."""
    if p2d.shape[0] < 4:
        return None, 0
    camera = {
        "model": "PINHOLE",
        "width": int(K[0, 2] * 2),
        "height": int(K[1, 2] * 2),
        "params": [K[0, 0], K[1, 1], K[0, 2], K[1, 2]],
    }
    pose, info = poselib.estimate_absolute_pose(
        p2d,
        p3d,
        camera,
        {
            "max_iterations": cfg.max_iterations,
            "min_iterations": cfg.min_iterations,
            "max_reproj_error": cfg.reprojection_error,
            "success_prob": cfg.confidence,
        },
        {"verbose": False},
    )
    if info["num_inliers"] == 0:
        return None, 0
    w2c = np.concatenate([pose.Rt, np.array([[0.0, 0.0, 0.0, 1.0]])], axis=0).astype(np.float32)
    return w2c, int(info["num_inliers"])


def pose_error(pred_w2c: np.ndarray, gt_w2c: np.ndarray) -> tuple:
    """Rotation error (degrees) and camera-centre error (centimetres)."""
    r_err = cv2.Rodrigues(gt_w2c[:3, :3] @ pred_w2c[:3, :3].T)[0]
    angle = float(np.linalg.norm(r_err) * 180 / math.pi)
    translation = float(np.linalg.norm(np.linalg.inv(pred_w2c)[:3, 3] - np.linalg.inv(gt_w2c)[:3, 3]) * 100)
    return angle, translation


def summarize(angles, translations) -> dict:
    """Median translation (cm) and rotation (deg) errors, and the percentage of poses within each threshold."""
    angles, translations = np.asarray(angles), np.asarray(translations)

    def recall(max_translation, max_angle):
        return 100.0 * int(np.count_nonzero((angles <= max_angle) & (translations <= max_translation))) / angles.size

    return {
        "median_te": float(np.median(translations)),
        "median_ae": float(np.median(angles)),
        "recall_1cm_1d": recall(1, 1),
        "recall_2cm_2d": recall(2, 2),
        "recall_5cm_5d": recall(5, 5),
    }


def read_pose_file(path: str) -> dict:
    """Pose file with lines `name qw qx qy qz tx ty tz [...]` (COLMAP world-to-camera convention)
    -> name -> (4, 4) float32 world-to-camera."""
    poses = {}
    with open(path) as f:
        for line in f:
            tokens = line.split()
            if len(tokens) < 8:
                continue
            qvec = np.array([float(x) for x in tokens[1:5]])
            tvec = np.array([float(x) for x in tokens[5:8]])
            poses[tokens[0]] = w2c_from_qvec_tvec(qvec / np.linalg.norm(qvec), tvec).astype(np.float32)
    return poses
