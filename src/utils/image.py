import io
import pickle

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def _load_tensor_on_cpu(data: bytes) -> torch.Tensor:
    return torch.load(io.BytesIO(data), map_location="cpu", weights_only=False)


class _CPUUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "torch.storage" and name == "_load_from_bytes":
            return _load_tensor_on_cpu
        return super().find_class(module, name)


def load_masks(path: str) -> dict:
    """masks.pkl (image name -> (object mask, sky mask, undistortion mask), possibly pickled as CUDA tensors)
    -> image name -> (mask, sky) boolean CPU tensors, mask = object & undistortion, sky = False on sky."""
    with open(path, "rb") as f:
        masks = _CPUUnpickler(f).load()
    return {
        name: (torch.as_tensor(obj) & torch.as_tensor(undistorted), torch.as_tensor(sky))
        for name, (obj, sky, undistorted) in masks.items()
    }


def load_image(path: str, resolution: int) -> torch.Tensor:
    """Image file -> (3, H, W) float tensor in [0, 1], resized (PIL's default filter) as `resolution` says."""
    with Image.open(path) as image:
        image = image.convert("RGB")
        size = image_size_for_resolution(image.width, image.height, resolution)
        if size != image.size:
            image = image.resize(size)
        array = np.array(image)
    return torch.from_numpy(array).permute(2, 0, 1).float() / 255.0


def image_size_for_resolution(width: int, height: int, resolution: int) -> tuple:
    """(width, height) an image is loaded at: `resolution` in {1, 2, 3, 4, 8} divides the size,
    -1 caps the width at 1600 pixels, any other positive value is the target width."""
    if resolution in [1, 2, 3, 4, 8]:
        return round(width / resolution), round(height / resolution)
    if resolution == -1:
        scale = width / 1600 if width > 1600 else 1.0
    elif resolution > 0:
        scale = width / resolution
    else:
        raise ValueError(f"Invalid image resolution {resolution}.")
    return int(width / scale), int(height / scale)


def resize(image: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Bilinear resize of a (C, H, W) tensor."""
    if image.shape[-2:] == (height, width):
        return image
    return F.interpolate(image[None], size=(height, width), mode="bilinear", align_corners=False)[0]


def resize_mask(mask: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Bilinear resize of a boolean (H, W) mask, thresholded at 0.5 -> (1, H, W) boolean mask."""
    resized = F.interpolate(mask[None, None].float(), size=(height, width), mode="bilinear", align_corners=False)
    return resized[0] > 0.5


def mask_query(image: torch.Tensor, mask: torch.Tensor, sky: torch.Tensor) -> torch.Tensor:
    """Zero the masked-out (dynamic objects, undistortion border) and sky pixels of a (3, H, W) image."""
    height, width = image.shape[-2:]
    keep = resize_mask(mask, height, width) & resize_mask(sky, height, width)
    return image * keep
