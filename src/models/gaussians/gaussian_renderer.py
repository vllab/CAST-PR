from typing import Optional

import torch
import torch.nn.functional as F
from gsplat import rasterization

from src.models.gaussians.gaussian_model import GaussianModel


def render(
    gaussians: GaussianModel,
    w2c: torch.Tensor,
    K: torch.Tensor,
    width: int,
    height: int,
    background: Optional[torch.Tensor] = None,
    render_features: bool = True,
    render_depth: bool = False,
    normalize_features: bool = False,
    rasterize_mode: str = "antialiased",
    near_plane: float = 0.01,
    far_plane: float = 10000.0,
) -> dict:
    """Render colours (and expected depth) of all Gaussians, then the features of the visible ones.

    w2c: (4, 4) world-to-camera, K: (3, 3) intrinsics of the (width, height) image, background: (3,) colour.
    Returns render (3, H, W), depth (1, H, W) or None, features (F, H, W) or None, means2d (1, N, 2)
    screen-space means (their gradient drives densification), visibility (N,) and radii (N,)."""
    opacities = gaussians.opacity.squeeze(-1)
    means, quats, scales = gaussians.xyz, gaussians.rotation, gaussians.scaling
    common = dict(
        viewmats=w2c[None],
        Ks=K[None],
        width=width,
        height=height,
        packed=False,
        near_plane=near_plane,
        far_plane=far_plane,
        rasterize_mode=rasterize_mode,
    )

    colors, _, info = rasterization(
        means=means,
        quats=quats,
        scales=scales,
        opacities=opacities,
        colors=gaussians.sh,
        sh_degree=gaussians.active_sh_degree,
        backgrounds=None if background is None else background[None],
        render_mode="RGB+ED" if render_depth else "RGB",
        **common,
    )
    colors = colors[0].permute(2, 0, 1)
    radii = info["radii"][0]
    radii = radii.amax(dim=-1) if radii.dim() == 2 else radii
    visibility = radii > 0
    means2d = info["means2d"]
    if means2d.requires_grad:
        means2d.retain_grad()

    output = {
        "render": colors[:3],
        "depth": colors[3:4] if render_depth else None,
        "features": None,
        "means2d": means2d,
        "visibility": visibility,
        "radii": radii,
    }
    if not render_features:
        return output

    features = gaussians.features[visibility]
    if normalize_features:
        features = F.normalize(features, p=2, dim=-1)
    feature_map, _, _ = rasterization(
        means=means[visibility],
        quats=quats[visibility],
        scales=scales[visibility],
        opacities=opacities[visibility],
        colors=features,
        **common,
    )
    feature_map = feature_map[0].permute(2, 0, 1)
    output["features"] = F.normalize(feature_map, p=2, dim=0) if normalize_features else feature_map
    return output


def render_visibility(gaussians: GaussianModel, w2c: torch.Tensor, K: torch.Tensor, width: int, height: int) -> torch.Tensor:
    """(N,) mask of the Gaussians that contribute to at least one pixel of the colour image."""
    means = gaussians.xyz.detach().requires_grad_(True)
    with torch.enable_grad():
        colors, _, _ = rasterization(
            means=means,
            quats=gaussians.rotation.detach(),
            scales=gaussians.scaling.detach(),
            opacities=gaussians.opacity.detach().squeeze(-1),
            colors=gaussians.sh.detach(),
            viewmats=w2c[None],
            Ks=K[None],
            width=width,
            height=height,
            packed=False,
            sh_degree=gaussians.active_sh_degree,
        )
        colors.sum().backward()
    return means.grad.norm(dim=-1) > 0
