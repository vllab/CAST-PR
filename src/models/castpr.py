import numpy as np
import torch
import torch.nn.functional as F

from src.models.descriptors.superpoint import SuperPoint
from src.models.map import Map
from src.models.matchers.lightglue import LightGlue
from src.utils.graphics import intrinsics, longest_edge_size
from src.utils.localization import dual_softmax, lift_2d_to_3d, mnn_match, sample_descriptors, simple_nms, solve_pose

WINDOW = 8  # side of the fine-matching windows (the SuperPoint descriptor stride)


class CASTPR:
    """Visual localisation: a sparse initial pose from an estimator, refined by iterative dense matching of the
    query's SuperPoint features against descriptors rendered from the map at the current pose estimate."""

    def __init__(self, scene_map: Map, estimator, cfg, longest_edge: int):
        """scene_map: trained Map on CUDA, estimator: callable query dict -> {pose_w2c, inliers}, cfg: dense
        localization settings, longest_edge: longest edge of the rendered (fine) images."""
        self.map = scene_map.eval()
        self.estimator = estimator
        self.cfg = cfg
        self.longest_edge = longest_edge
        self.superpoint = SuperPoint(max_keypoints=None).cuda()  # every query keypoint above the threshold
        self.matcher = LightGlue(filter_threshold=cfg.lightglue_threshold).cuda()

    @torch.no_grad()
    def forward(self, image: torch.Tensor, fovx: float, fovy: float, name: str) -> dict:
        """image: (3, H, W) CUDA query in [0, 1]. Returns the sparse result and one result per dense iteration,
        each {pose_w2c: (4, 4) float32 world-to-camera, inliers}."""
        query = self.prepare_query(image, fovx, fovy, name)
        sparse = self.loc_sparse(query)
        pose_w2c, dense = sparse["pose_w2c"], []
        for _ in range(self.cfg.iters):
            result = self.loc_dense(query, pose_w2c)
            pose_w2c = result["pose_w2c"]
            dense.append(result)
        return {"sparse": sparse, "dense": dense}

    __call__ = forward

    def prepare_query(self, image: torch.Tensor, fovx: float, fovy: float, name: str) -> dict:
        """SuperPoint on the full-resolution query; the dense descriptors and keypoints are moved to the fine
        resolution (longest edge `longest_edge`) at which the map is rendered."""
        height, width = image.shape[-2:]
        fine_height, fine_width = longest_edge_size(height, width, self.longest_edge)
        detection = self.superpoint.detect(image[None])

        fine_map = F.interpolate(
            detection["descriptor_map"], size=(fine_height, fine_width), mode="bilinear", align_corners=False
        )[0]
        scale = torch.tensor([fine_width / width, fine_height / height], device=image.device)
        return {
            "name": name,
            "width": fine_width,
            "height": fine_height,
            "K": intrinsics(fovx, fovy, fine_width, fine_height),
            "descriptor_map": F.normalize(fine_map, p=2, dim=0),
            "keypoints": (detection["keypoints"] + 0.5) * scale - 0.5,
            "descriptors": detection["descriptors"],
        }

    def loc_sparse(self, query: dict) -> dict:
        return self.estimator(query)

    def loc_dense(self, query: dict, pose_w2c: np.ndarray) -> dict:
        """One refinement step. On failure the input pose is kept, with 0 inliers."""
        failure = {"pose_w2c": pose_w2c, "inliers": 0}
        width, height = query["width"], query["height"]
        K = torch.from_numpy(query["K"]).cuda()
        w2c = torch.from_numpy(pose_w2c).cuda()
        rendered = self.map(w2c, K, width, height, render_depth=True)
        if (rendered["features"] == 0).all():
            return failure

        # Keypoints of the rendered view: the strongest NMS maxima of the aggregated score map.
        scores = simple_nms(rendered["scores"], self.cfg.nms).flatten()
        _, ids = torch.topk(scores, self.cfg.detect_num)
        ids = ids[scores[ids] > 0]
        rendered_kps = torch.stack([ids % width, ids // width], dim=1).float()
        rendered_desc = sample_descriptors(rendered_kps[None], rendered["descriptors"][None], s=1)[0].T

        matches = self.matcher(
            rendered_kps,
            rendered_desc,
            query["keypoints"],
            query["descriptors"],
            image_size0=torch.tensor([width, height], device=K.device, dtype=torch.float32),
        )
        if matches.shape[0] < 3:
            return failure

        # Fine matching inside the WINDOW x WINDOW cells that contain the matched keypoints.
        cells_h, cells_w = height // WINDOW, width // WINDOW

        def cell_ids(kps):
            x = kps[:, 0].floor().long().clamp(0, width - 1)
            y = kps[:, 1].floor().long().clamp(0, height - 1)
            return (y // WINDOW).clamp(max=cells_h - 1) * cells_w + (x // WINDOW).clamp(max=cells_w - 1)

        def cell_features(descriptor_map, ids):
            cells = F.unfold(descriptor_map[None], (WINDOW, WINDOW), stride=WINDOW)
            cells = cells.reshape(descriptor_map.shape[0], WINDOW * WINDOW, -1).permute(2, 1, 0)
            return cells.index_select(0, ids)  # (S, WINDOW^2, C)

        rendered_cells = cell_ids(rendered_kps[matches[:, 0]])
        query_cells = cell_ids(query["keypoints"][matches[:, 1]])
        corr = cell_features(query["descriptor_map"], query_cells) @ cell_features(
            rendered["descriptors"], rendered_cells
        ).transpose(-2, -1)
        corr = dual_softmax(corr, self.cfg.temperature)
        b, i, j = mnn_match(corr, self.cfg.threshold)
        if b.shape[0] < 3:
            return failure

        query_p2d = torch.stack(
            [query_cells[b] % cells_w * WINDOW + i % WINDOW, query_cells[b] // cells_w * WINDOW + i // WINDOW], dim=1
        ).float()
        rendered_p2d = torch.stack(
            [rendered_cells[b] % cells_w * WINDOW + j % WINDOW, rendered_cells[b] // cells_w * WINDOW + j // WINDOW],
            dim=1,
        ).float()
        p3d = lift_2d_to_3d(rendered_p2d, K, torch.linalg.inv(w2c), rendered["depth"][0])

        pose, inliers = solve_pose(
            query_p2d.double().cpu().numpy() + 0.5, p3d.double().cpu().numpy(), query["K"], self.cfg
        )
        if pose is None:
            return failure
        return {"pose_w2c": pose, "inliers": inliers}
