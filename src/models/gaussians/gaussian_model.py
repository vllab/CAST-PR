import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from plyfile import PlyData, PlyElement
from simple_knn._C import distCUDA2

from src.utils.general import build_rotation, get_expon_lr_func, inverse_sigmoid
from src.utils.graphics import rgb2sh

# Optimiser parameter groups, in order.
GROUPS = ("xyz", "f_dc", "f_rest", "opacity", "scaling", "rotation", "feature")


class GaussianModel:
    """3D Gaussian splatting scene whose Gaussians also carry a low-dimensional localisation feature (N, F)."""

    def __init__(self, sh_degree: int, feature_dim: int):
        self.max_sh_degree = sh_degree
        self.feature_dim = feature_dim
        self.active_sh_degree = 0
        self.params = {name: torch.empty(0) for name in GROUPS}
        self.optimizer = None
        self.percent_dense = 0.0
        self.spatial_lr_scale = 0.0
        self.max_radii2D = torch.empty(0)
        self.xyz_gradient_accum = torch.empty(0)
        self.denom = torch.empty(0)

    # ----------------------------------------------------------------------------------------------- properties
    @property
    def xyz(self) -> torch.Tensor:
        return self.params["xyz"]

    @property
    def scaling(self) -> torch.Tensor:
        return torch.exp(self.params["scaling"])

    @property
    def rotation(self) -> torch.Tensor:
        return F.normalize(self.params["rotation"])

    @property
    def opacity(self) -> torch.Tensor:
        return torch.sigmoid(self.params["opacity"])

    @property
    def sh(self) -> torch.Tensor:
        """(N, (sh_degree + 1)^2, 3) spherical harmonics coefficients."""
        return torch.cat([self.params["f_dc"], self.params["f_rest"]], dim=1)

    @property
    def features(self) -> torch.Tensor:
        return self.params["feature"]

    @property
    def num_points(self) -> int:
        return self.params["xyz"].shape[0]

    def smallest_axis(self) -> torch.Tensor:
        """(N, 3) unit direction of every Gaussian's shortest axis."""
        rotations = build_rotation(self.params["rotation"])
        index = torch.argmin(self.scaling, dim=1)[:, None, None].expand(-1, 3, 1)
        return torch.gather(rotations, dim=2, index=index).squeeze(-1)

    def oneup_sh_degree(self) -> None:
        if self.active_sh_degree < self.max_sh_degree:
            self.active_sh_degree += 1

    # ------------------------------------------------------------------------------------------ initialisation
    def create_from_pcd(self, points: np.ndarray, colors: np.ndarray, spatial_lr_scale: float) -> None:
        self.spatial_lr_scale = spatial_lr_scale
        xyz = torch.tensor(points).float().cuda()
        num_points = xyz.shape[0]

        sh = torch.zeros((num_points, 3, (self.max_sh_degree + 1) ** 2), device="cuda")
        sh[:, :3, 0] = rgb2sh(torch.tensor(colors).float().cuda())

        dist2 = torch.clamp_min(distCUDA2(xyz), 0.0000001)
        scales = torch.log(torch.sqrt(dist2))[..., None].repeat(1, 3)
        rots = torch.zeros((num_points, 4), device="cuda")
        rots[:, 0] = 1
        opacities = inverse_sigmoid(0.1 * torch.ones((num_points, 1), device="cuda"))
        features = F.normalize(torch.randn((num_points, self.feature_dim)).cuda(), p=2, dim=1)

        tensors = {
            "xyz": xyz,
            "f_dc": sh[:, :, 0:1].transpose(1, 2).contiguous(),
            "f_rest": sh[:, :, 1:].transpose(1, 2).contiguous(),
            "opacity": opacities,
            "scaling": scales,
            "rotation": rots,
            "feature": features,
        }
        self.params = {name: nn.Parameter(tensors[name].requires_grad_(True)) for name in GROUPS}
        self.max_radii2D = torch.zeros(num_points, device="cuda")
        print(f"Number of points at initialisation: {num_points}")

    def training_setup(self, cfg) -> None:
        self.percent_dense = cfg.percent_dense
        self.xyz_gradient_accum = torch.zeros((self.num_points, 1), device="cuda")
        self.denom = torch.zeros((self.num_points, 1), device="cuda")

        lrs = {
            "xyz": cfg.position_lr_init * self.spatial_lr_scale,
            "f_dc": cfg.sh_lr,
            "f_rest": cfg.sh_lr / 20.0,
            "opacity": cfg.opacity_lr,
            "scaling": cfg.scaling_lr,
            "rotation": cfg.rotation_lr,
            "feature": cfg.feature_lr,
        }
        self.optimizer = torch.optim.Adam(
            [{"params": [self.params[name]], "lr": lrs[name], "name": name} for name in GROUPS], lr=0.0, eps=1e-15
        )
        self.xyz_scheduler = get_expon_lr_func(
            lr_init=cfg.position_lr_init * self.spatial_lr_scale,
            lr_final=cfg.position_lr_final * self.spatial_lr_scale,
            lr_delay_mult=cfg.position_lr_delay_mult,
            max_steps=cfg.position_lr_max_steps,
        )

    def update_learning_rate(self, iteration: int) -> None:
        for group in self.optimizer.param_groups:
            if group["name"] == "xyz":
                group["lr"] = self.xyz_scheduler(iteration)

    # ---------------------------------------------------------------------------------------- densification
    def add_densification_stats(self, means2d: torch.Tensor, visible: torch.Tensor, width: int, height: int) -> None:
        """Accumulate screen-space gradient norms of the visible Gaussians (gsplat means2d, scaled to NDC)."""
        grad = means2d.grad.squeeze(0)
        grad[:, 0] *= width * 0.5
        grad[:, 1] *= height * 0.5
        self.xyz_gradient_accum[visible] += torch.norm(grad[visible, :2], dim=-1, keepdim=True)
        self.denom[visible] += 1

    def update_max_radii(self, radii: torch.Tensor, visible: torch.Tensor) -> None:
        self.max_radii2D[visible] = torch.max(self.max_radii2D[visible], radii[visible].float())

    def densify_and_prune(self, max_grad: float, min_opacity: float, extent: float, max_screen_size) -> None:
        grads = self.xyz_gradient_accum / self.denom
        grads[grads.isnan()] = 0.0

        self._densify_and_clone(grads, max_grad, extent)
        self._densify_and_split(grads, max_grad, extent)

        prune_mask = (self.opacity < min_opacity).squeeze()
        if max_screen_size:
            big_points_vs = self.max_radii2D > max_screen_size
            big_points_ws = self.scaling.max(dim=1).values > 0.1 * extent
            prune_mask = prune_mask | big_points_vs | big_points_ws
        self._prune_points(prune_mask)
        torch.cuda.empty_cache()

    def reset_opacity(self) -> None:
        opacities = inverse_sigmoid(torch.min(self.opacity, torch.ones_like(self.opacity) * 0.01))
        for group in self.optimizer.param_groups:
            if group["name"] == "opacity":
                state = self.optimizer.state.pop(group["params"][0], None)
                group["params"][0] = nn.Parameter(opacities.requires_grad_(True))
                if state is not None:
                    state["exp_avg"] = torch.zeros_like(opacities)
                    state["exp_avg_sq"] = torch.zeros_like(opacities)
                    self.optimizer.state[group["params"][0]] = state
                self.params["opacity"] = group["params"][0]

    def _densify_and_clone(self, grads: torch.Tensor, grad_threshold: float, extent: float) -> None:
        selected = torch.norm(grads, dim=-1) >= grad_threshold
        selected &= self.scaling.max(dim=1).values <= self.percent_dense * extent
        self._append({name: self.params[name][selected] for name in GROUPS})

    def _densify_and_split(self, grads: torch.Tensor, grad_threshold: float, extent: float, n: int = 2) -> None:
        padded_grad = torch.zeros(self.num_points, device="cuda")
        padded_grad[: grads.shape[0]] = grads.squeeze()
        selected = padded_grad >= grad_threshold
        selected &= self.scaling.max(dim=1).values > self.percent_dense * extent

        stds = self.scaling[selected].repeat(n, 1)
        samples = torch.normal(mean=torch.zeros((stds.shape[0], 3), device="cuda"), std=stds)
        rots = build_rotation(self.params["rotation"][selected]).repeat(n, 1, 1)
        new = {name: self.params[name][selected].repeat(n, *[1] * (self.params[name].dim() - 1)) for name in GROUPS}
        new["xyz"] = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + self.xyz[selected].repeat(n, 1)
        new["scaling"] = torch.log(self.scaling[selected].repeat(n, 1) / (0.8 * n))
        self._append(new)

        prune_filter = torch.cat([selected, torch.zeros(n * selected.sum(), device="cuda", dtype=torch.bool)])
        self._prune_points(prune_filter)

    def _append(self, new: dict) -> None:
        """Append Gaussians (zero Adam moments) and reset the densification statistics."""
        for group in self.optimizer.param_groups:
            name = group["name"]
            old = group["params"][0]
            state = self.optimizer.state.pop(old, None)
            group["params"][0] = nn.Parameter(torch.cat([old, new[name]], dim=0).requires_grad_(True))
            if state is not None:
                state["exp_avg"] = torch.cat([state["exp_avg"], torch.zeros_like(new[name])], dim=0)
                state["exp_avg_sq"] = torch.cat([state["exp_avg_sq"], torch.zeros_like(new[name])], dim=0)
                self.optimizer.state[group["params"][0]] = state
            self.params[name] = group["params"][0]

        self.xyz_gradient_accum = torch.zeros((self.num_points, 1), device="cuda")
        self.denom = torch.zeros((self.num_points, 1), device="cuda")
        self.max_radii2D = torch.zeros(self.num_points, device="cuda")

    def _prune_points(self, mask: torch.Tensor) -> None:
        keep = ~mask
        for group in self.optimizer.param_groups:
            name = group["name"]
            old = group["params"][0]
            state = self.optimizer.state.pop(old, None)
            group["params"][0] = nn.Parameter(old[keep].requires_grad_(True))
            if state is not None:
                state["exp_avg"] = state["exp_avg"][keep]
                state["exp_avg_sq"] = state["exp_avg_sq"][keep]
                self.optimizer.state[group["params"][0]] = state
            self.params[name] = group["params"][0]

        self.xyz_gradient_accum = self.xyz_gradient_accum[keep]
        self.denom = self.denom[keep]
        self.max_radii2D = self.max_radii2D[keep]

    # ------------------------------------------------------------------------------------------------- I/O
    def _attributes(self) -> list:
        attributes = ["x", "y", "z", "nx", "ny", "nz"]
        attributes += [f"f_dc_{i}" for i in range(3)]
        attributes += [f"f_rest_{i}" for i in range(3 * ((self.max_sh_degree + 1) ** 2 - 1))]
        attributes += ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
        attributes += [f"feat_{i}" for i in range(self.feature_dim)]
        return attributes

    def save_ply(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        p = {name: self.params[name].detach() for name in GROUPS}
        xyz = p["xyz"].cpu().numpy()
        values = np.concatenate(
            [
                xyz,
                np.zeros_like(xyz),
                p["f_dc"].transpose(1, 2).flatten(start_dim=1).cpu().numpy(),
                p["f_rest"].transpose(1, 2).flatten(start_dim=1).cpu().numpy(),
                p["opacity"].cpu().numpy(),
                p["scaling"].cpu().numpy(),
                p["rotation"].cpu().numpy(),
                p["feature"].cpu().numpy(),
            ],
            axis=1,
        )
        elements = np.empty(xyz.shape[0], dtype=[(attribute, "f4") for attribute in self._attributes()])
        elements[:] = list(map(tuple, values))
        PlyData([PlyElement.describe(elements, "vertex")]).write(path)

    def load_ply(self, path: str, device: str = "cuda") -> None:
        vertex = PlyData.read(path)["vertex"]

        def stack(names):
            return torch.tensor(np.stack([np.asarray(vertex[name]) for name in names], axis=1), dtype=torch.float, device=device)

        num_rest = (self.max_sh_degree + 1) ** 2 - 1
        f_dc = stack([f"f_dc_{i}" for i in range(3)])
        f_rest = stack([f"f_rest_{i}" for i in range(3 * num_rest)])
        tensors = {
            "xyz": stack(["x", "y", "z"]),
            "f_dc": f_dc.reshape(-1, 3, 1).transpose(1, 2).contiguous(),
            "f_rest": f_rest.reshape(-1, 3, num_rest).transpose(1, 2).contiguous(),
            "opacity": stack(["opacity"]),
            "scaling": stack([f"scale_{i}" for i in range(3)]),
            "rotation": stack([f"rot_{i}" for i in range(4)]),
            "feature": stack([f"feat_{i}" for i in range(self.feature_dim)]),
        }
        self.params = {name: nn.Parameter(tensors[name].requires_grad_(True)) for name in GROUPS}
        self.active_sh_degree = self.max_sh_degree
        self.optimizer = None
        self.max_radii2D = self.xyz_gradient_accum = self.denom = torch.empty(0)
