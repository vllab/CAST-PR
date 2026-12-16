import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_block(in_dim: int, out_dim: int, kernel_size: int = 1) -> nn.Sequential:
    """Conv (no bias) -> GroupNorm -> SiLU."""
    return nn.Sequential(
        nn.Conv2d(in_dim, out_dim, kernel_size=kernel_size, padding=kernel_size // 2, bias=False),
        nn.GroupNorm(8, out_dim),
        nn.SiLU(inplace=True),
    )


class Aggregator(nn.Module):
    """Lifts rendered low-dimensional Gaussian features to SuperPoint descriptors and keypoint scores, conditioned on
    learnable scene tokens and a camera token (an MLP of the normalised camera centre and viewing direction).

    AggregatorV1 and AggregatorV2 differ in how the pixels read the tokens."""

    dim = 256
    num_scene_tokens = 8

    def __init__(self):
        super().__init__()
        # Camera centres are normalised by the mean centre and RMS radius of the training cameras.
        self.register_buffer("camera_center", torch.zeros(3))
        self.register_buffer("camera_scale", torch.ones(()))
        self.register_buffer("has_camera_normalizer", torch.tensor(False))

        self.scene_tokens = nn.Parameter(torch.empty(self.num_scene_tokens, self.dim))
        nn.init.normal_(self.scene_tokens, std=0.02)
        self.camera_mlp = nn.Sequential(nn.Linear(6, self.dim), nn.SiLU(inplace=True), nn.Linear(self.dim, self.dim))
        self.token_norm = nn.LayerNorm(self.dim)

    @torch.no_grad()
    def set_camera_normalizer(self, c2w: torch.Tensor, eps: float = 1e-6) -> None:
        """c2w: (N, 4, 4) camera-to-world poses of the training cameras."""
        centers = c2w[:, :3, 3].to(self.camera_center)
        center = centers.mean(dim=0)
        scale = (centers - center).square().sum(dim=-1).mean().sqrt()
        if not (torch.isfinite(center).all() and torch.isfinite(scale) and scale > 0):
            raise ValueError("Invalid training camera poses for the camera normaliser.")
        self.camera_center.copy_(center)
        self.camera_scale.copy_(scale.clamp_min(eps))
        self.has_camera_normalizer.fill_(True)

    def camera_encoding(self, c2w: torch.Tensor) -> torch.Tensor:
        """(B, 4, 4) camera-to-world -> (B, 6) normalised camera centre and unit viewing direction."""
        center = (c2w[:, :3, 3] - self.camera_center) / self.camera_scale
        forward = F.normalize(c2w[:, :3, 2], p=2, dim=-1, eps=1e-6)
        return torch.cat([center, forward], dim=-1)

    def tokens(self, c2w: torch.Tensor) -> torch.Tensor:
        """(B, num_scene_tokens + 1, dim) normalised scene and camera tokens."""
        if not bool(self.has_camera_normalizer):
            raise RuntimeError("The camera normaliser is not set (set_camera_normalizer).")
        scene = self.scene_tokens.expand(c2w.shape[0], -1, -1)
        camera = self.camera_mlp(self.camera_encoding(c2w)).unsqueeze(1)
        return self.token_norm(torch.cat([scene, camera], dim=1))

    def aggregate(self, feat: torch.Tensor, c2w: torch.Tensor) -> tuple:
        """(B, F, H, W) features and (B, 4, 4) camera-to-world -> descriptors (B, D, H, W), scores (B, 1, H, W)."""
        raise NotImplementedError

    def forward(self, feat: torch.Tensor, pose: torch.Tensor) -> tuple:
        """feat: (F, H, W) or (B, F, H, W) rendered features; pose: (4, 4) or (B, 4, 4) camera-to-world.

        Returns L2-normalised descriptors (D, H, W) and sigmoid scores (1, H, W), batched like `feat`."""
        unbatched = feat.dim() == 3
        if unbatched:
            feat, pose = feat[None], pose.reshape(1, 4, 4)
        descriptors, scores = self.aggregate(feat, pose.to(feat))
        if unbatched:
            return descriptors[0], scores[0]
        return descriptors, scores


class AggregatorV1(Aggregator):
    """Every pixel sees the mean of the tokens.

        local = SiLU(GN(Conv3x3(feature)))
        ctx   = SiLU(GN(Conv1x1([local, mean(LN([scene tokens; camera token]))])))
        x     = local + SiLU(GN(Conv1x1([local, ctx])))
        [descriptors; score] = Conv1x1(x),  descriptors = L2(descriptors),  scores = sigmoid(score)"""

    def __init__(self, in_dim: int, descriptor_dim: int):
        super().__init__()
        self.stem = conv_block(in_dim, self.dim, kernel_size=3)
        self.context_proj = conv_block(2 * self.dim, self.dim)
        self.fusion = conv_block(2 * self.dim, self.dim)
        self.head = nn.Conv2d(self.dim, descriptor_dim + 1, kernel_size=1)

    def aggregate(self, feat: torch.Tensor, c2w: torch.Tensor) -> tuple:
        x = self.stem(feat)
        tokens = self.tokens(c2w).mean(dim=1)[:, :, None, None].expand(-1, -1, *x.shape[-2:])
        context = self.context_proj(torch.cat([x, tokens], dim=1))
        x = x + self.fusion(torch.cat([x, context], dim=1))
        output = self.head(x)
        return F.normalize(output[:, :-1], p=2, dim=1, eps=1e-6), torch.sigmoid(output[:, -1:])


class AggregatorV2(Aggregator):
    """Every pixel cross-attends to the tokens:

        local = SiLU(GN(Conv3x3(feature)))
        ctx   = Attention(q = Conv1x1(LN(local)), k, v = Linear(LN([scene tokens; camera token])))
        x     = local + SiLU(GN(Conv1x1([local, ctx])))
        descriptors = L2(Conv1x1(x)),  scores = sigmoid(Conv1x1(x))
    """

    num_heads = 4
    qk_dim = 128

    def __init__(self, in_dim: int, descriptor_dim: int):
        super().__init__()
        self.stem = conv_block(in_dim, self.dim, kernel_size=3)
        self.pixel_norm = nn.LayerNorm(self.dim)
        self.to_q = nn.Conv2d(self.dim, self.qk_dim, kernel_size=1)
        self.to_k = nn.Linear(self.dim, self.qk_dim)
        self.to_v = nn.Linear(self.dim, self.dim)
        self.fusion = conv_block(2 * self.dim, self.dim)
        self.descriptor_head = nn.Conv2d(self.dim, descriptor_dim, kernel_size=1)
        self.score_head = nn.Conv2d(self.dim, 1, kernel_size=1)

    def aggregate(self, feat: torch.Tensor, c2w: torch.Tensor) -> tuple:
        x = self.stem(feat)
        b, c, h, w = x.shape
        tokens = self.tokens(c2w)
        q = self.to_q(self.pixel_norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2))
        q = q.reshape(b, self.num_heads, -1, h * w).transpose(-1, -2)
        k = self.to_k(tokens).unflatten(-1, (self.num_heads, -1)).transpose(1, 2)
        v = self.to_v(tokens).unflatten(-1, (self.num_heads, -1)).transpose(1, 2)
        context = F.scaled_dot_product_attention(q, k, v).transpose(-1, -2).reshape(b, c, h, w)
        x = x + self.fusion(torch.cat([x, context], dim=1))
        descriptors = F.normalize(self.descriptor_head(x), p=2, dim=1, eps=1e-6)
        return descriptors, torch.sigmoid(self.score_head(x))
