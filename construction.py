"""Build a CAST-PR map: optimise a feature 3DGS scene and its Aggregator on the training images, then sample
ULF-Loc landmarks.

    python construction.py -c configs/cambridge/shop.yaml
"""

import argparse
import os

import torch
import torch.nn.functional as F
from tqdm import tqdm

from src.datasets.base import ColmapDataset, camera_loader
from src.models.descriptors.superpoint import SuperPoint
from src.models.map import Map
from src.utils.config import load_config, save_config
from src.utils.general import latest_iteration, seed_everything
from src.utils.graphics import downscale_to_longest_edge, intrinsics
from src.utils.image import resize, resize_mask
from src.utils.landmark import sample_landmarks
from src.utils.loss import l1_loss, ssim

ROOT = os.path.dirname(os.path.abspath(__file__))


def cycle(loader):
    while True:
        yield from loader


def train(cfg, scene_map: Map, dataset: ColmapDataset, superpoint: SuperPoint, output_path: str) -> int:
    opt = cfg.construction
    gaussians = scene_map.gaussians
    extent = dataset.extent

    xyz, rgb = dataset.point_cloud()
    gaussians.create_from_pcd(xyz, rgb, extent)
    gaussians.training_setup(opt)
    scene_map.aggregator.set_camera_normalizer(torch.linalg.inv(dataset.w2c.cuda()))
    aggregator_optimizer = torch.optim.Adam(scene_map.aggregator.parameters(), lr=opt.aggregator_lr)
    save_iterations = set(opt.save_iterations) | {opt.iterations}

    cameras = cycle(camera_loader(dataset, cfg.data.num_workers, shuffle=True, persistent=True))
    progress = tqdm(range(1, opt.iterations + 1), desc="Construction")
    ema_loss = 0.0
    for iteration in progress:
        gaussians.update_learning_rate(iteration)
        if iteration % 1000 == 0:
            gaussians.oneup_sh_degree()

        camera = next(cameras)
        height, width = downscale_to_longest_edge(camera.height, camera.width, cfg.model.longest_edge)
        K = torch.from_numpy(intrinsics(camera.fovx, camera.fovy, width, height)).cuda()
        output = scene_map(camera.w2c.cuda(), K, width, height)
        image, descriptors, scores = output["render"], output["descriptors"], output["scores"]

        original = camera.image.cuda()
        gt_image = resize(original, height, width)
        with torch.no_grad():
            gt_descriptors, gt_scores = superpoint(original[None])
            gt_descriptors = F.normalize(
                F.interpolate(gt_descriptors, size=(height, width), mode="bilinear", align_corners=False)[0], p=2, dim=0
            )
            gt_scores = F.interpolate(gt_scores[None], size=(height, width), mode="bilinear", align_corners=False)[0]

        if camera.mask is not None:
            # Ignore dynamic objects and the undistortion border; the sky is rendered as the white background.
            mask = resize_mask(camera.mask.cuda(), height, width)
            sky = resize_mask(camera.sky.cuda(), height, width)
            image, gt_image = image * mask, gt_image * mask
            gt_image = torch.where(sky, gt_image, torch.ones_like(gt_image))
            descriptors, gt_descriptors = descriptors * mask, gt_descriptors * mask
            scores, gt_scores = scores * mask, gt_scores * mask

        loss = (
            (1.0 - opt.lambda_dssim) * l1_loss(image, gt_image)
            + opt.lambda_dssim * (1.0 - ssim(image, gt_image))
            + l1_loss(descriptors, gt_descriptors)
            + l1_loss(scores, gt_scores)
        )
        loss.backward()

        with torch.no_grad():
            ema_loss = 0.4 * loss.item() + 0.6 * ema_loss
            if iteration % 10 == 0:
                progress.set_postfix({"loss": f"{ema_loss:.6f}", "gaussians": gaussians.num_points})

            if iteration in save_iterations:
                scene_map.save(output_path, iteration)

            if iteration < opt.densify_until_iter:
                gaussians.update_max_radii(output["radii"], output["visibility"])
                gaussians.add_densification_stats(output["means2d"], output["visibility"], width, height)
                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    max_screen_size = opt.max_screen_size if iteration > opt.opacity_reset_interval else None
                    gaussians.densify_and_prune(opt.densify_grad_threshold, opt.min_opacity, extent, max_screen_size)
                # The opacity is also reset when densification starts, because of the white background.
                if iteration % opt.opacity_reset_interval == 0 or iteration == opt.densify_from_iter:
                    gaussians.reset_opacity()

            if iteration < opt.iterations:
                gaussians.optimizer.step()
                aggregator_optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none=True)
                aggregator_optimizer.zero_grad(set_to_none=True)
    return opt.iterations


def main():
    parser = argparse.ArgumentParser(description="Build a CAST-PR map.")
    parser.add_argument("-c", "--config", required=True, help="scene YAML config")
    parser.add_argument("--output_path", default=None, help="overrides output_path of the config")
    parser.add_argument("--skip_landmarks", action="store_true", help="do not sample ULF-Loc landmarks")
    parser.add_argument(
        "--landmarks_only", action="store_true", help="only sample landmarks for an already constructed map"
    )
    parser.add_argument("--iteration", type=int, default=None, help="map iteration for --landmarks_only (latest)")
    parser.add_argument("--iterations", type=int, default=None, help="overrides construction.iterations (training length)")
    parser.add_argument("--feature_lr", type=float, default=None, help="overrides construction.feature_lr")
    parser.add_argument("--aggregator_lr", type=float, default=None, help="overrides construction.aggregator_lr")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.output_path is not None:
        cfg.output_path = args.output_path
    for key in ("iterations", "feature_lr", "aggregator_lr"):
        if getattr(args, key) is not None:
            cfg.construction[key] = getattr(args, key)
    output_path = os.path.join(ROOT, cfg.output_path)
    cfg.data.source_path = os.path.join(ROOT, cfg.data.source_path)
    seed_everything(cfg.seed)

    dataset = ColmapDataset(cfg.data, "train")
    print(f"{len(dataset)} training images from {cfg.data.source_path}")
    scene_map = Map(cfg.model, cfg.aggregator).cuda()
    superpoint = SuperPoint(max_keypoints=cfg.landmarks.num_keypoints).cuda()

    if args.landmarks_only:
        iteration = latest_iteration(output_path) if args.iteration is None else args.iteration
    else:
        os.makedirs(output_path, exist_ok=True)
        save_config(cfg, os.path.join(output_path, "config.yaml"))
        iteration = train(cfg, scene_map, dataset, superpoint, output_path)
        print(f"Map saved to {output_path}")
        if args.skip_landmarks:
            return

    # Landmarks are sampled on the saved map, exactly as it is loaded for localisation.
    scene_map.load(output_path, iteration)
    indices, features = sample_landmarks(
        scene_map.gaussians, dataset, superpoint, cfg.landmarks, cfg.data.num_workers, cfg.seed
    )
    path = os.path.join(output_path, f"iteration_{iteration}", "landmarks.pt")
    torch.save({"indices": indices.cpu(), "features": features.cpu()}, path)
    print(f"{indices.shape[0]} landmarks saved to {path}")


if __name__ == "__main__":
    main()
