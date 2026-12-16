import math

import numpy as np
import torch

SH_C0 = 0.28209479177387814


def fov2focal(fov: float, pixels: int) -> float:
    return pixels / (2 * math.tan(fov / 2))


def focal2fov(focal: float, pixels: int) -> float:
    return 2 * math.atan(pixels / (2 * focal))


def qvec2rotmat(qvec) -> np.ndarray:
    """COLMAP quaternion (w, x, y, z) -> 3x3 rotation matrix."""
    w, x, y, z = qvec
    return np.array(
        [
            [1 - 2 * y**2 - 2 * z**2, 2 * x * y - 2 * w * z, 2 * z * x + 2 * w * y],
            [2 * x * y + 2 * w * z, 1 - 2 * x**2 - 2 * z**2, 2 * y * z - 2 * w * x],
            [2 * z * x - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x**2 - 2 * y**2],
        ]
    )


def rotmat2qvec(R) -> np.ndarray:
    """3x3 rotation matrix -> COLMAP quaternion (w, x, y, z) with w >= 0."""
    Rxx, Ryx, Rzx, Rxy, Ryy, Rzy, Rxz, Ryz, Rzz = np.asarray(R, dtype=np.float64).flat
    K = (
        np.array(
            [
                [Rxx - Ryy - Rzz, 0, 0, 0],
                [Ryx + Rxy, Ryy - Rxx - Rzz, 0, 0],
                [Rzx + Rxz, Rzy + Ryz, Rzz - Rxx - Ryy, 0],
                [Ryz - Rzy, Rzx - Rxz, Rxy - Ryx, Rxx + Ryy + Rzz],
            ]
        )
        / 3.0
    )
    eigenvalues, eigenvectors = np.linalg.eigh(K)
    qvec = eigenvectors[[3, 0, 1, 2], np.argmax(eigenvalues)]
    return -qvec if qvec[0] < 0 else qvec


def w2c_from_qvec_tvec(qvec, tvec) -> np.ndarray:
    """COLMAP (qvec, tvec) -> 4x4 world-to-camera matrix (float64)."""
    w2c = np.eye(4)
    w2c[:3, :3] = qvec2rotmat(qvec)
    w2c[:3, 3] = tvec
    return w2c


def qvec_tvec_from_w2c(w2c) -> tuple:
    """4x4 world-to-camera matrix -> COLMAP (qvec, tvec) (float64), the inverse of w2c_from_qvec_tvec."""
    w2c = np.asarray(w2c, dtype=np.float64)
    return rotmat2qvec(w2c[:3, :3]), w2c[:3, 3].copy()


def intrinsics(fovx: float, fovy: float, width: int, height: int) -> np.ndarray:
    """Pinhole intrinsics for a (width, height) image with the principal point at the centre."""
    return np.array(
        [
            [fov2focal(fovx, width), 0.0, width / 2],
            [0.0, fov2focal(fovy, height), height / 2],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )


def longest_edge_size(height: int, width: int, longest_edge: int) -> tuple:
    """(height, width) rescaled so that the longest edge equals `longest_edge` (up- or down-scaling)."""
    if height > width:
        scale = longest_edge / height
        return longest_edge, int(width * scale)
    scale = longest_edge / width
    return int(height * scale), longest_edge


def downscale_to_longest_edge(height: int, width: int, longest_edge: int) -> tuple:
    """(height, width) downscaled so that the longest edge is at most `longest_edge` (never upscales)."""
    max_edge = max(width, height)
    if max_edge > longest_edge:
        factor = longest_edge / max_edge
        return int(height * factor), int(width * factor)
    return height, width


def rgb2sh(rgb: torch.Tensor) -> torch.Tensor:
    return (rgb - 0.5) / SH_C0


def pose_inverse(pose: np.ndarray) -> np.ndarray:
    return np.linalg.inv(pose)
