"""ULF-Loc landmark sampling: Gaussians that repeatedly project onto SuperPoint keypoints are selected as
landmarks, and their descriptors are fused from all training views."""

import faiss
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.datasets.base import camera_loader
from src.models.gaussians.gaussian_renderer import render_visibility
from src.utils.graphics import intrinsics
from src.utils.image import mask_query, resize_mask


def project(xyz: torch.Tensor, w2c: torch.Tensor, K: torch.Tensor) -> tuple:
    """(N, 3) world points -> (N, 2) continuous pixel coordinates and (N,) depths."""
    cam = xyz @ w2c[:3, :3].T + w2c[:3, 3]
    depth = cam[:, 2]
    uv = (cam / depth[:, None]) @ K.T
    return uv[:, :2], depth


def in_image(uv: torch.Tensor, depth: torch.Tensor, width: int, height: int) -> torch.Tensor:
    return (depth > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height)


def keypoint_neighbourhood(keypoints: torch.Tensor, width: int, height: int, max_distance: float) -> torch.Tensor:
    """(H, W) mask of the pixels within `max_distance` of an integer pixel keypoint."""
    keypoint_map = torch.zeros((1, 1, height, width), device=keypoints.device)
    keypoint_map[0, 0, keypoints[:, 1].long(), keypoints[:, 0].long()] = 1.0
    radius = int(np.floor(max_distance))
    offsets = torch.arange(-radius, radius + 1, device=keypoints.device, dtype=torch.float32)
    disk = (offsets[:, None] ** 2 + offsets[None, :] ** 2 <= max_distance**2).float()
    return F.conv2d(keypoint_map, disk[None, None], padding=radius)[0, 0] > 0


@torch.no_grad()
def vote_keypoints(gaussians, loader: DataLoader, superpoint, max_distance: float) -> torch.Tensor:
    """(N,) number of training views in which each visible Gaussian projects within `max_distance` pixels of a
    SuperPoint keypoint of the (masked) image."""
    xyz = gaussians.xyz.detach()
    votes = torch.zeros(xyz.shape[0], dtype=torch.int32, device=xyz.device)
    for camera in tqdm(loader, desc="Landmark voting"):
        width, height = camera.width, camera.height
        w2c = camera.w2c.cuda()
        K = torch.from_numpy(intrinsics(camera.fovx, camera.fovy, width, height)).cuda()
        visible = render_visibility(gaussians, w2c, K, width, height)

        image = camera.image.cuda()
        if camera.mask is not None:
            image = mask_query(image, camera.mask.cuda(), camera.sky.cuda())
        keypoints = superpoint.detect(image[None])["keypoints"]
        near_keypoint = keypoint_neighbourhood(keypoints, width, height, max_distance)

        uv, depth = project(xyz, w2c, K)
        valid = torch.where(in_image(uv, depth, width, height) & visible)[0]
        pixels = uv[valid].floor().long()
        votes[valid[near_keypoint[pixels[:, 1], pixels[:, 0]]]] += 1
    return votes


def select_landmarks(xyz: torch.Tensor, votes: torch.Tensor, num_samples: int, k: int, seed: int) -> torch.Tensor:
    """Sample Gaussians at random and replace each by its most-voted, not yet selected, neighbour among its k
    nearest Gaussians. Returns the sorted unique landmark indices."""
    points = xyz.detach().float().cpu().numpy()
    votes = votes.cpu().numpy()
    num_samples, k = min(num_samples, points.shape[0]), min(k, points.shape[0])

    index = faiss.IndexFlatL2(3)
    index.add(points)
    samples = np.random.default_rng(seed).choice(points.shape[0], num_samples, replace=False)
    _, neighbours = index.search(points[samples], k)

    selected = set()
    for row in neighbours:
        for neighbour in row[np.argsort(-votes[row], kind="stable")]:
            if neighbour not in selected:
                selected.add(int(neighbour))
                break
    return torch.tensor(sorted(selected), dtype=torch.long)


@torch.no_grad()
def fuse_features(gaussians, indices: torch.Tensor, loader: DataLoader, superpoint) -> torch.Tensor:
    """(L, 256) landmark descriptors: the mean of the SuperPoint descriptors sampled at the landmark's projection
    in every training view where it lies in the unmasked image, weighted by |cos| of the angle between the
    Gaussian's shortest axis and the viewing direction."""
    indices = indices.to(gaussians.xyz.device)
    xyz = gaussians.xyz.detach()[indices]
    normals = F.normalize(gaussians.smallest_axis().detach()[indices], dim=-1, eps=1e-6)

    weighted_sum = torch.zeros((xyz.shape[0], superpoint.descriptor_dim), device=xyz.device)
    weight_sum = torch.zeros((xyz.shape[0], 1), device=xyz.device)
    for camera in tqdm(loader, desc="Landmark feature fusion"):
        width, height = camera.width, camera.height
        w2c = camera.w2c.cuda()
        K = torch.from_numpy(intrinsics(camera.fovx, camera.fovy, width, height)).cuda()
        uv, depth = project(xyz, w2c, K)
        visible = in_image(uv, depth, width, height)
        if camera.mask is not None:
            mask = resize_mask(camera.mask.cuda() & camera.sky.cuda(), height, width)[0]
            pixels = uv.floor().long()
            pixels[:, 0].clamp_(0, width - 1)
            pixels[:, 1].clamp_(0, height - 1)
            visible &= mask[pixels[:, 1], pixels[:, 0]]

        descriptor_map, _ = superpoint(camera.image.cuda()[None])
        grid = torch.stack([2 * uv[:, 0] / width - 1, 2 * uv[:, 1] / height - 1], dim=-1)
        grid = torch.where(visible[:, None], grid, torch.zeros_like(grid))
        descriptors = F.grid_sample(descriptor_map, grid[None, :, None], mode="bilinear", align_corners=False)
        descriptors = descriptors[0, :, :, 0].T  # (L, 256)

        center = torch.linalg.inv(w2c)[:3, 3]
        weight = (normals * F.normalize(center - xyz, dim=-1, eps=1e-6)).sum(dim=-1, keepdim=True).abs()
        weight = weight * visible[:, None]
        weighted_sum += descriptors * weight
        weight_sum += weight
    return weighted_sum / (weight_sum + 1e-6)


def sample_landmarks(gaussians, dataset, superpoint, cfg, num_workers: int, seed: int) -> tuple:
    """Landmark indices (L,) and fused descriptors (L, 256) from the training split `dataset`."""
    loader = camera_loader(dataset, num_workers, persistent=True)
    votes = vote_keypoints(gaussians, loader, superpoint, cfg.max_distance)
    indices = select_landmarks(gaussians.xyz, votes, cfg.num_landmarks, cfg.knn, seed)
    features = fuse_features(gaussians, indices, loader, superpoint)
    return indices, features
