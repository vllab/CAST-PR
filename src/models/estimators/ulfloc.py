import numpy as np
import torch
import torch.nn.functional as F

from src.utils.localization import solve_pose, topk_match


class ULFLoc:
    """Sparse localisation against ULF-Loc landmarks: query SuperPoint keypoints are matched to the fused
    descriptors of sampled Gaussians, then the pose is solved with RANSAC PnP."""

    def __init__(self, xyz: torch.Tensor, features: torch.Tensor, cfg):
        """xyz: (L, 3) landmark positions, features: (L, 256) landmark descriptors, cfg: sparse settings."""
        self.xyz = xyz
        self.features = F.normalize(features, p=2, dim=-1)
        self.cfg = cfg

    def __call__(self, query: dict) -> dict:
        corr = F.normalize(query["descriptors"], p=2, dim=-1) @ self.features.T
        rows, columns, _ = topk_match(corr, self.cfg.topk, self.cfg.threshold)
        p2d = query["keypoints"][rows].double().cpu().numpy()
        p3d = self.xyz[columns].double().cpu().numpy()
        pose_w2c, inliers = solve_pose(p2d + 0.5, p3d, query["K"], self.cfg)
        if pose_w2c is None:
            pose_w2c = np.eye(4, dtype=np.float32)
        return {"pose_w2c": pose_w2c, "inliers": inliers}
