import os
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.datasets.colmap_reader import read_model, read_point_cloud
from src.utils.graphics import focal2fov, w2c_from_qvec_tvec
from src.utils.image import load_image, load_masks


@dataclass
class Camera:
    name: str
    w2c: torch.Tensor  # (4, 4) float32 world-to-camera
    fovx: float
    fovy: float
    image: torch.Tensor  # (3, H, W) in [0, 1]
    width: int
    height: int
    mask: Optional[torch.Tensor] = None  # (h, w) bool, False on dynamic objects and the undistortion border
    sky: Optional[torch.Tensor] = None  # (h, w) bool, False on sky


@dataclass
class _Entry:
    name: str
    path: str
    w2c: np.ndarray
    fovx: float
    fovy: float


def _read_split_names(path: str) -> set:
    """Image names of a split file: the first token of every line (header lines never match an image)."""
    with open(path) as f:
        return {line.split()[0] for line in f if line.strip()}


def _fov(camera) -> tuple:
    if camera.model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL"):
        fx = fy = camera.params[0]
    elif camera.model in ("PINHOLE", "OPENCV"):
        fx, fy = camera.params[0], camera.params[1]
    else:
        raise ValueError(f"Unsupported COLMAP camera model {camera.model}: only undistorted images are supported.")
    return focal2fov(fx, camera.width), focal2fov(fy, camera.height)


def pack_masks(pairs: list) -> tuple:
    """[(mask, sky)] of (H, W) boolean masks -> one flat shared-memory buffer holding every pair, and the
    (offset, height, width) of each pair in it."""
    index, offset = [], 0
    for mask, _ in pairs:
        index.append((offset, *mask.shape))
        offset += 2 * mask.numel()
    return torch.cat([m.flatten() for pair in pairs for m in pair]).share_memory_(), index


class ColmapDataset(Dataset):
    """Train or test split of a COLMAP scene (sparse/0), sorted by image name.

    data config keys:
        source_path, images (image folder relative to source_path), resolution, test_list (relative to
        source_path), masks (masks.pkl relative to source_path, or null; loaded for the train split only),
        image_name_format (null, or a format string giving image names from the image's position in the COLMAP
        model), num_workers.
    """

    def __init__(self, cfg, split: str):
        if split not in ("train", "test"):
            raise ValueError(f"Unknown split {split}.")
        self.split = split
        self.resolution = cfg.resolution
        self.sparse_dir = os.path.join(cfg.source_path, "sparse", "0")

        cameras, images = read_model(self.sparse_dir)
        test_names = _read_split_names(os.path.join(cfg.source_path, cfg.test_list))
        image_dir = os.path.join(cfg.source_path, cfg.images)

        entries = []
        for index, image in enumerate(images.values()):
            name = image.name if cfg.image_name_format is None else cfg.image_name_format.format(index)
            if (name in test_names) != (split == "test"):
                continue
            camera = cameras[image.camera_id]
            fovx, fovy = _fov(camera)
            entries.append(
                _Entry(
                    name=name,
                    path=os.path.join(image_dir, name),
                    w2c=w2c_from_qvec_tvec(image.qvec, image.tvec),
                    fovx=fovx,
                    fovy=fovy,
                )
            )
        self.entries = sorted(entries, key=lambda entry: entry.name)
        if not self.entries:
            raise RuntimeError(f"No {split} images in {cfg.source_path}.")

        # Masks only serve construction and landmark sampling: test (query) images are localised unmasked.
        # The masks of the split live in one shared-memory buffer: DataLoader workers hand out views of it instead of
        # copying every mask they load into shared memory of their own.
        self.masks = None
        if cfg.masks is not None and split == "train":
            masks = load_masks(os.path.join(cfg.source_path, cfg.masks))
            self.masks, self.mask_index = pack_masks([masks[entry.name] for entry in self.entries])

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, index: int) -> Camera:
        entry = self.entries[index]
        image = load_image(entry.path, self.resolution)
        camera = Camera(
            name=entry.name,
            w2c=torch.from_numpy(entry.w2c.astype(np.float32)),
            fovx=entry.fovx,
            fovy=entry.fovy,
            image=image,
            width=image.shape[2],
            height=image.shape[1],
        )
        if self.masks is not None:
            offset, height, width = self.mask_index[index]
            camera.mask, camera.sky = self.masks[offset : offset + 2 * height * width].view(2, height, width)
        return camera

    @property
    def names(self) -> list:
        return [entry.name for entry in self.entries]

    @property
    def w2c(self) -> torch.Tensor:
        """(N, 4, 4) float32 world-to-camera poses."""
        return torch.from_numpy(np.stack([entry.w2c for entry in self.entries]).astype(np.float32))

    @property
    def extent(self) -> float:
        """1.1 x the largest distance of a camera centre from the mean camera centre."""
        centers = np.stack([np.linalg.inv(entry.w2c)[:3, 3] for entry in self.entries])
        return float(np.linalg.norm(centers - centers.mean(axis=0), axis=1).max() * 1.1)

    def point_cloud(self) -> tuple:
        return read_point_cloud(self.sparse_dir)


def camera_loader(
    dataset: ColmapDataset, num_workers: int, shuffle: bool = False, persistent: bool = False
) -> DataLoader:
    """DataLoader over single cameras. Its workers are spawned rather than forked: a forked worker shares this
    process's heap, which unpickling masks.pkl leaves gigabytes large, and copies every page of it that it writes
    to."""
    return DataLoader(
        dataset,
        batch_size=None,
        shuffle=shuffle,
        num_workers=num_workers,
        persistent_workers=persistent and num_workers > 0,
        multiprocessing_context="spawn" if num_workers > 0 else None,
    )
