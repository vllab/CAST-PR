import os

import torch
import torch.nn as nn

from src.models.aggregator import AggregatorV1, AggregatorV2
from src.models.descriptors.superpoint import SuperPoint
from src.models.gaussians.gaussian_model import GaussianModel
from src.models.gaussians.gaussian_renderer import render
from src.utils.general import latest_iteration

AGGREGATORS = {1: AggregatorV1, 2: AggregatorV2}


class Map(nn.Module):
    """Feature 3DGS scene plus the Aggregator that turns its rendered features into SuperPoint-like
    descriptors and keypoint scores. Rendered with a white background."""

    def __init__(self, model_cfg, aggregator_cfg):
        super().__init__()
        self.gaussians = GaussianModel(model_cfg.sh_degree, model_cfg.feature_dim)
        self.aggregator = AGGREGATORS[aggregator_cfg.version](model_cfg.feature_dim, SuperPoint.descriptor_dim)
        self.normalize_features = model_cfg.normalize_features
        self.register_buffer("background", torch.ones(3), persistent=False)

    def forward(self, w2c: torch.Tensor, K: torch.Tensor, width: int, height: int, render_depth: bool = False) -> dict:
        """Render the map from a (4, 4) world-to-camera pose with (3, 3) intrinsics of a (width, height) image.

        Returns the renderer outputs (render, depth, features, means2d, visibility, radii) plus the
        aggregated descriptors (256, H, W) and scores (1, H, W)."""
        output = render(
            self.gaussians,
            w2c,
            K,
            width,
            height,
            background=self.background,
            render_depth=render_depth,
            normalize_features=self.normalize_features,
        )
        output["descriptors"], output["scores"] = self.aggregator(output["features"], torch.linalg.inv(w2c))
        return output

    def save(self, directory: str, iteration: int) -> None:
        path = os.path.join(directory, f"iteration_{iteration}")
        os.makedirs(path, exist_ok=True)
        self.gaussians.save_ply(os.path.join(path, "gaussians.ply"))
        torch.save(self.aggregator.state_dict(), os.path.join(path, "aggregator.pth"))

    def load(self, directory: str, iteration: int = None) -> int:
        """Load a saved iteration (the latest if None) and return it."""
        if iteration is None:
            iteration = latest_iteration(directory)
        path = os.path.join(directory, f"iteration_{iteration}")
        self.gaussians.load_ply(os.path.join(path, "gaussians.ply"), device=self.background.device.type)
        self.aggregator.load_state_dict(torch.load(os.path.join(path, "aggregator.pth"), map_location="cpu"))
        return iteration
