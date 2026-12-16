import os
import struct
from typing import NamedTuple

import numpy as np
from plyfile import PlyData


class ColmapCamera(NamedTuple):
    id: int
    model: str
    width: int
    height: int
    params: np.ndarray


class ColmapImage(NamedTuple):
    id: int
    qvec: np.ndarray
    tvec: np.ndarray
    camera_id: int
    name: str


# model_id -> (model_name, number of parameters)
CAMERA_MODELS = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
    5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12),
    7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4),
    9: ("RADIAL_FISHEYE", 5),
    10: ("THIN_PRISM_FISHEYE", 12),
}


def _read(fid, num_bytes: int, fmt: str) -> tuple:
    return struct.unpack("<" + fmt, fid.read(num_bytes))


def read_cameras_binary(path: str) -> dict:
    cameras = {}
    with open(path, "rb") as fid:
        for _ in range(_read(fid, 8, "Q")[0]):
            camera_id, model_id, width, height = _read(fid, 24, "iiQQ")
            model_name, num_params = CAMERA_MODELS[model_id]
            params = np.array(_read(fid, 8 * num_params, "d" * num_params))
            cameras[camera_id] = ColmapCamera(camera_id, model_name, width, height, params)
    return cameras


def read_images_binary(path: str) -> dict:
    """Image entries in file order (2D observations are skipped)."""
    images = {}
    with open(path, "rb") as fid:
        for _ in range(_read(fid, 8, "Q")[0]):
            props = _read(fid, 64, "idddddddi")
            name = b""
            char = fid.read(1)
            while char != b"\x00":
                name += char
                char = fid.read(1)
            num_points2d = _read(fid, 8, "Q")[0]
            fid.seek(24 * num_points2d, os.SEEK_CUR)
            images[props[0]] = ColmapImage(
                props[0], np.array(props[1:5]), np.array(props[5:8]), props[8], name.decode("utf-8")
            )
    return images


def read_points3d_binary(path: str) -> tuple:
    """-> xyz (N, 3) float64, rgb (N, 3) uint8."""
    with open(path, "rb") as fid:
        num_points = _read(fid, 8, "Q")[0]
        xyz = np.empty((num_points, 3))
        rgb = np.empty((num_points, 3), dtype=np.uint8)
        for i in range(num_points):
            props = _read(fid, 43, "QdddBBBd")
            xyz[i] = props[1:4]
            rgb[i] = props[4:7]
            track_length = _read(fid, 8, "Q")[0]
            fid.seek(8 * track_length, os.SEEK_CUR)
    return xyz, rgb


def _text_lines(path: str):
    with open(path) as fid:
        for line in fid:
            line = line.strip()
            if line and not line.startswith("#"):
                yield line


def read_cameras_text(path: str) -> dict:
    cameras = {}
    for line in _text_lines(path):
        elems = line.split()
        camera_id = int(elems[0])
        cameras[camera_id] = ColmapCamera(
            camera_id, elems[1], int(elems[2]), int(elems[3]), np.array([float(x) for x in elems[4:]])
        )
    return cameras


def read_images_text(path: str) -> dict:
    """Image entries in file order. Each image takes two lines; the second (2D observations) may be empty."""
    images = {}
    with open(path) as fid:
        lines = [line.strip() for line in fid if not line.startswith("#")]
    for line in lines[0::2]:
        elems = line.split()
        image_id = int(elems[0])
        images[image_id] = ColmapImage(
            image_id,
            np.array([float(x) for x in elems[1:5]]),
            np.array([float(x) for x in elems[5:8]]),
            int(elems[8]),
            elems[9],
        )
    return images


def read_points3d_text(path: str) -> tuple:
    xyz, rgb = [], []
    for line in _text_lines(path):
        elems = line.split()
        xyz.append([float(x) for x in elems[1:4]])
        rgb.append([int(x) for x in elems[4:7]])
    return np.array(xyz), np.array(rgb, dtype=np.uint8)


def read_model(sparse_dir: str) -> tuple:
    """COLMAP model (binary, else text) -> (cameras, images)."""
    if os.path.exists(os.path.join(sparse_dir, "images.bin")):
        return (
            read_cameras_binary(os.path.join(sparse_dir, "cameras.bin")),
            read_images_binary(os.path.join(sparse_dir, "images.bin")),
        )
    return (
        read_cameras_text(os.path.join(sparse_dir, "cameras.txt")),
        read_images_text(os.path.join(sparse_dir, "images.txt")),
    )


def read_point_cloud(sparse_dir: str) -> tuple:
    """-> xyz (N, 3) float64, rgb (N, 3) float64 in [0, 1], from points3D.ply, else points3D.bin/.txt."""
    ply_path = os.path.join(sparse_dir, "points3D.ply")
    if os.path.exists(ply_path):
        vertices = PlyData.read(ply_path)["vertex"]
        xyz = np.stack([vertices["x"], vertices["y"], vertices["z"]], axis=1).astype(np.float64)
        rgb = np.stack([vertices["red"], vertices["green"], vertices["blue"]], axis=1)
    elif os.path.exists(os.path.join(sparse_dir, "points3D.bin")):
        xyz, rgb = read_points3d_binary(os.path.join(sparse_dir, "points3D.bin"))
    else:
        xyz, rgb = read_points3d_text(os.path.join(sparse_dir, "points3D.txt"))
    return xyz, rgb / 255.0
