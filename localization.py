"""Localise the test images of a scene with a constructed CAST-PR map and report pose errors.

    python localization.py -c configs/cambridge/shop.yaml --estimator ace
    python localization.py -c configs/cambridge/shop.yaml --estimator ulfloc

Writes to <map>/localization/<estimator>/: summary.csv (one row per stage: sparse, dense_1 ... dense_N),
results.csv (per-image errors, inliers and world-to-camera poses as qw qx qy qz tx ty tz, one row per image and
stage) and config.yaml.
"""

import argparse
import csv
import os

import torch
from tqdm import tqdm

from src.datasets.base import ColmapDataset, camera_loader
from src.models.castpr import CASTPR
from src.models.estimators.cached import CachedPoses
from src.models.estimators.ulfloc import ULFLoc
from src.models.map import Map
from src.utils.config import load_config, save_config
from src.utils.general import seed_everything
from src.utils.graphics import qvec_tvec_from_w2c
from src.utils.image import mask_query
from src.utils.localization import pose_error, summarize

ROOT = os.path.dirname(os.path.abspath(__file__))
POSE_COLUMNS = ("qw", "qx", "qy", "qz", "tx", "ty", "tz")


def build_estimator(name: str, cfg, scene_map: Map, map_path: str, iteration: int):
    if name == "ulfloc":
        landmarks = torch.load(os.path.join(map_path, f"iteration_{iteration}", "landmarks.pt"), map_location="cuda")
        xyz = scene_map.gaussians.xyz.detach()[landmarks["indices"]]
        return ULFLoc(xyz, landmarks["features"], cfg.localization.sparse)
    if name not in cfg.localization.cached:
        raise ValueError(f"No cached poses '{name}' for this scene; available: {list(cfg.localization.cached)}.")
    return CachedPoses(os.path.join(ROOT, cfg.localization.cached[name]))


def stages(result: dict):
    """(stage, stage result) pairs of one image: the sparse pose, then every dense iteration."""
    yield "sparse", result["sparse"]
    for i, dense in enumerate(result["dense"]):
        yield f"dense_{i + 1}", dense


def summary_rows(results: list) -> list:
    """One row of summary metrics per stage: the sparse pose, then every dense iteration."""
    by_stage = {}
    for result in results:
        for stage, pose in stages(result):
            by_stage.setdefault(stage, []).append(pose)
    return [
        {"stage": stage, **summarize([p["AE"] for p in poses], [p["TE"] for p in poses])}
        for stage, poses in by_stage.items()
    ]


def pose_columns(w2c, prefix: str = "") -> dict:
    """The (4, 4) world-to-camera pose as {prefix}qw ... {prefix}tz (COLMAP convention)."""
    qvec, tvec = qvec_tvec_from_w2c(w2c)
    return {prefix + column: float(value) for column, value in zip(POSE_COLUMNS, [*qvec, *tvec])}


def result_rows(results: list) -> list:
    """One row per image and stage: errors, inliers, the estimated pose and the ground-truth pose."""
    rows = []
    for result in results:
        gt = pose_columns(result["gt_pose_w2c"], prefix="gt_")
        for stage, pose in stages(result):
            rows.append(
                {
                    "name": result["name"],
                    "stage": stage,
                    "te": pose["TE"],
                    "ae": pose["AE"],
                    "inliers": pose["inliers"],
                    **pose_columns(pose["pose_w2c"]),
                    **gt,
                }
            )
    return rows


def write_csv(path: str, rows: list) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Localise the test images of a scene.")
    parser.add_argument("-c", "--config", required=True, help="scene YAML config")
    parser.add_argument("--estimator", required=True, help="ulfloc, or a cached pose source (ace, glace, dfnet, marepo, ace-g)")
    parser.add_argument("--output_path", default=None, help="map directory; overrides output_path of the config")
    parser.add_argument("--iteration", type=int, default=None, help="map iteration (default: latest)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.output_path is not None:
        cfg.output_path = args.output_path
    map_path = os.path.join(ROOT, cfg.output_path)
    cfg.data.source_path = os.path.join(ROOT, cfg.data.source_path)
    seed_everything(cfg.seed)

    scene_map = Map(cfg.model, cfg.aggregator).cuda()
    iteration = scene_map.load(map_path, args.iteration)
    print(f"Loaded map {map_path} at iteration {iteration}")
    estimator = build_estimator(args.estimator, cfg, scene_map, map_path, iteration)
    castpr = CASTPR(scene_map, estimator, cfg.localization.dense, cfg.model.longest_edge)

    dataset = ColmapDataset(cfg.data, "test")
    loader = camera_loader(dataset, cfg.data.num_workers)

    results = []
    for camera in tqdm(loader, desc=f"Localization ({args.estimator})"):
        image = camera.image.cuda()
        if camera.mask is not None:
            image = mask_query(image, camera.mask.cuda(), camera.sky.cuda())
        prediction = castpr(image, camera.fovx, camera.fovy, camera.name)

        gt_w2c = camera.w2c.numpy()
        result = {"name": camera.name, "gt_pose_w2c": gt_w2c}
        for stage in [prediction["sparse"]] + prediction["dense"]:
            stage["AE"], stage["TE"] = pose_error(stage["pose_w2c"], gt_w2c)
        result["sparse"], result["dense"] = prediction["sparse"], prediction["dense"]
        results.append(result)
        final = result["dense"][-1] if result["dense"] else result["sparse"]
        tqdm.write(
            f"{camera.name}: sparse {result['sparse']['AE']:.3f} deg {result['sparse']['TE']:.3f} cm, "
            f"dense {final['AE']:.3f} deg {final['TE']:.3f} cm, {final['inliers']} inliers"
        )

    rows = summary_rows(results)
    print(f"Map {map_path} (iteration {iteration}), estimator {args.estimator}, {len(results)} images")
    print(f"{'stage':<10}{'median_te':>12}{'median_ae':>12}{'recall_1cm_1d':>15}{'recall_2cm_2d':>15}{'recall_5cm_5d':>15}")
    for row in rows:
        print(
            f"{row['stage']:<10}{row['median_te']:>12.4f}{row['median_ae']:>12.4f}"
            f"{row['recall_1cm_1d']:>15.2f}{row['recall_2cm_2d']:>15.2f}{row['recall_5cm_5d']:>15.2f}"
        )

    output_path = os.path.join(map_path, "localization", args.estimator)
    os.makedirs(output_path, exist_ok=True)
    save_config(cfg, os.path.join(output_path, "config.yaml"))
    write_csv(os.path.join(output_path, "summary.csv"), rows)
    write_csv(os.path.join(output_path, "results.csv"), result_rows(results))
    print(f"Results saved to {output_path}")


if __name__ == "__main__":
    main()
