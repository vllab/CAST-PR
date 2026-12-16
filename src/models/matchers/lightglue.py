"""LightGlue for SuperPoint keypoints (Lindenberger et al., ICCV 2023), inference only."""

from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

WEIGHTS_URL = "https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv/superpoint_lightglue.pth"
WEIGHTS_FILE = "superpoint_lightglue_v0-1_arxiv.pth"


def normalize_keypoints(kpts: torch.Tensor, size: torch.Tensor) -> torch.Tensor:
    size = size.to(kpts)
    shift = size / 2
    scale = size.max(-1).values / 2
    return (kpts - shift[..., None, :]) / scale[..., None, None]


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.unflatten(-1, (-1, 2)).unbind(dim=-1)
    return torch.stack((-x2, x1), dim=-1).flatten(start_dim=-2)


def apply_cached_rotary_emb(freqs: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    return (t * freqs[0]) + (rotate_half(t) * freqs[1])


class LearnableFourierPositionalEncoding(nn.Module):
    def __init__(self, M: int, dim: int) -> None:
        super().__init__()
        self.Wr = nn.Linear(M, dim // 2, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        projected = self.Wr(x)
        emb = torch.stack([torch.cos(projected), torch.sin(projected)], 0).unsqueeze(-3)
        return emb.repeat_interleave(2, dim=-1)


class TokenConfidence(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.token = nn.Sequential(nn.Linear(dim, 1), nn.Sigmoid())

    def forward(self, desc0: torch.Tensor, desc1: torch.Tensor):
        return self.token(desc0.detach()).squeeze(-1), self.token(desc1.detach()).squeeze(-1)


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Scaled dot-product attention, in half precision on CUDA."""
    if q.shape[-2] == 0 or k.shape[-2] == 0:
        return q.new_zeros((*q.shape[:-1], v.shape[-1]))
    if q.device.type == "cuda":
        args = [x.half().contiguous() for x in (q, k, v)]
        return F.scaled_dot_product_attention(*args).to(q.dtype)
    return F.scaled_dot_product_attention(q.contiguous(), k.contiguous(), v.contiguous())


class SelfBlock(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.Wqkv = nn.Linear(embed_dim, 3 * embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(2 * embed_dim, 2 * embed_dim),
            nn.LayerNorm(2 * embed_dim, elementwise_affine=True),
            nn.GELU(),
            nn.Linear(2 * embed_dim, embed_dim),
        )

    def forward(self, x: torch.Tensor, encoding: torch.Tensor) -> torch.Tensor:
        qkv = self.Wqkv(x).unflatten(-1, (self.num_heads, -1, 3)).transpose(1, 2)
        q, k, v = qkv[..., 0], qkv[..., 1], qkv[..., 2]
        q = apply_cached_rotary_emb(encoding, q)
        k = apply_cached_rotary_emb(encoding, k)
        context = attention(q, k, v)
        message = self.out_proj(context.transpose(1, 2).flatten(start_dim=-2))
        return x + self.ffn(torch.cat([x, message], -1))


class CrossBlock(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int) -> None:
        super().__init__()
        self.heads = num_heads
        self.to_qk = nn.Linear(embed_dim, embed_dim)
        self.to_v = nn.Linear(embed_dim, embed_dim)
        self.to_out = nn.Linear(embed_dim, embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(2 * embed_dim, 2 * embed_dim),
            nn.LayerNorm(2 * embed_dim, elementwise_affine=True),
            nn.GELU(),
            nn.Linear(2 * embed_dim, embed_dim),
        )

    def forward(self, x0: torch.Tensor, x1: torch.Tensor) -> tuple:
        def split_heads(t):
            return t.unflatten(-1, (self.heads, -1)).transpose(1, 2)

        qk0, qk1 = split_heads(self.to_qk(x0)), split_heads(self.to_qk(x1))
        v0, v1 = split_heads(self.to_v(x0)), split_heads(self.to_v(x1))
        m0 = self.to_out(attention(qk0, qk1, v1).transpose(1, 2).flatten(start_dim=-2))
        m1 = self.to_out(attention(qk1, qk0, v0).transpose(1, 2).flatten(start_dim=-2))
        x0 = x0 + self.ffn(torch.cat([x0, m0], -1))
        x1 = x1 + self.ffn(torch.cat([x1, m1], -1))
        return x0, x1


class TransformerLayer(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int):
        super().__init__()
        self.self_attn = SelfBlock(embed_dim, num_heads)
        self.cross_attn = CrossBlock(embed_dim, num_heads)

    def forward(self, desc0, desc1, encoding0, encoding1):
        desc0 = self.self_attn(desc0, encoding0)
        desc1 = self.self_attn(desc1, encoding1)
        return self.cross_attn(desc0, desc1)


def sigmoid_log_double_softmax(sim: torch.Tensor, z0: torch.Tensor, z1: torch.Tensor) -> torch.Tensor:
    """Log assignment matrix (B, M+1, N+1) from similarities and matchability logits."""
    b, m, n = sim.shape
    certainties = F.logsigmoid(z0) + F.logsigmoid(z1).transpose(1, 2)
    scores0 = F.log_softmax(sim, 2)
    scores1 = F.log_softmax(sim.transpose(-1, -2).contiguous(), 2).transpose(-1, -2)
    scores = sim.new_full((b, m + 1, n + 1), 0)
    scores[:, :m, :n] = scores0 + scores1 + certainties
    scores[:, :-1, -1] = F.logsigmoid(-z0.squeeze(-1))
    scores[:, -1, :-1] = F.logsigmoid(-z1.squeeze(-1))
    return scores


class MatchAssignment(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.matchability = nn.Linear(dim, 1, bias=True)
        self.final_proj = nn.Linear(dim, dim, bias=True)

    def forward(self, desc0: torch.Tensor, desc1: torch.Tensor) -> torch.Tensor:
        mdesc0, mdesc1 = self.final_proj(desc0), self.final_proj(desc1)
        d = mdesc0.shape[-1]
        mdesc0, mdesc1 = mdesc0 / d**0.25, mdesc1 / d**0.25
        sim = torch.einsum("bmd,bnd->bmn", mdesc0, mdesc1)
        return sigmoid_log_double_softmax(sim, self.matchability(desc0), self.matchability(desc1))

    def get_matchability(self, desc: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.matchability(desc)).squeeze(-1)


def filter_matches(scores: torch.Tensor, threshold: float) -> tuple:
    """Mutual-nearest matches of a log assignment matrix (B, M+1, N+1) with probability above `threshold`."""
    max0, max1 = scores[:, :-1, :-1].max(2), scores[:, :-1, :-1].max(1)
    m0, m1 = max0.indices, max1.indices
    indices0 = torch.arange(m0.shape[1], device=m0.device)[None]
    mutual0 = indices0 == m1.gather(1, m0)
    mscores0 = torch.where(mutual0, max0.values.exp(), max0.values.new_tensor(0))
    valid0 = mutual0 & (mscores0 > threshold)
    return torch.where(valid0, m0, -1), mscores0


class LightGlue(nn.Module):
    """SuperPoint LightGlue with adaptive depth (early stopping) and width (point pruning)."""

    def __init__(
        self,
        filter_threshold: float = 0.01,
        depth_confidence: float = 0.95,
        width_confidence: float = 0.99,
        n_layers: int = 9,
        num_heads: int = 4,
        descriptor_dim: int = 256,
    ) -> None:
        super().__init__()
        self.filter_threshold = filter_threshold
        self.depth_confidence = depth_confidence
        self.width_confidence = width_confidence
        self.n_layers = n_layers

        self.posenc = LearnableFourierPositionalEncoding(2, descriptor_dim // num_heads)
        self.transformers = nn.ModuleList([TransformerLayer(descriptor_dim, num_heads) for _ in range(n_layers)])
        self.log_assignment = nn.ModuleList([MatchAssignment(descriptor_dim) for _ in range(n_layers)])
        self.token_confidence = nn.ModuleList([TokenConfidence(descriptor_dim) for _ in range(n_layers - 1)])
        thresholds = [np.clip(0.8 + 0.1 * np.exp(-4.0 * i / n_layers), 0, 1) for i in range(n_layers)]
        self.register_buffer("confidence_thresholds", torch.tensor(thresholds, dtype=torch.float32), persistent=False)

        state_dict = torch.hub.load_state_dict_from_url(WEIGHTS_URL, file_name=WEIGHTS_FILE, map_location="cpu")
        state_dict = {k: v for k, v in state_dict.items() if not (k.startswith("log_assignment.") and k.endswith(".r"))}
        for i in range(n_layers):
            state_dict = {
                k.replace(f"self_attn.{i}.", f"transformers.{i}.self_attn.").replace(
                    f"cross_attn.{i}.", f"transformers.{i}.cross_attn."
                ): v
                for k, v in state_dict.items()
            }
        self.load_state_dict(state_dict)
        self.requires_grad_(False)
        self.eval()

    def pruning_min_keypoints(self, device: torch.device) -> int:
        # Point pruning has a gather overhead, so on CUDA it is only used for many keypoints.
        return 1536 if device.type == "cuda" else -1

    @torch.no_grad()
    def forward(
        self,
        kpts0: torch.Tensor,
        desc0: torch.Tensor,
        kpts1: torch.Tensor,
        desc1: torch.Tensor,
        image_size0: torch.Tensor,
        image_size1: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Match one image pair.

        kpts: (M, 2) / (N, 2) pixel keypoints, desc: (M, 256) / (N, 256) descriptors, image_size: (2,) (width, height).
        Returns (S, 2) index pairs into (kpts0, kpts1)."""
        image_size1 = image_size0 if image_size1 is None else image_size1
        device = kpts0.device
        m, n = kpts0.shape[0], kpts1.shape[0]
        encoding0 = self.posenc(normalize_keypoints(kpts0[None], image_size0))
        encoding1 = self.posenc(normalize_keypoints(kpts1[None], image_size1))
        desc0, desc1 = desc0[None].contiguous(), desc1[None].contiguous()

        prune_threshold = self.pruning_min_keypoints(device)
        ind0 = torch.arange(m, device=device)[None]
        ind1 = torch.arange(n, device=device)[None]
        for i in range(self.n_layers):
            if desc0.shape[1] == 0 or desc1.shape[1] == 0:
                return torch.empty((0, 2), dtype=torch.long, device=device)
            desc0, desc1 = self.transformers[i](desc0, desc1, encoding0, encoding1)
            if i == self.n_layers - 1:
                continue  # no early stopping or pruning after the last layer

            token0 = token1 = None
            if self.depth_confidence > 0:
                token0, token1 = self.token_confidence[i](desc0, desc1)
                if self.check_if_stop(token0, token1, i, m + n):
                    break
            if self.width_confidence > 0 and desc0.shape[-2] > prune_threshold:
                keep0 = torch.where(self.pruning_mask(token0, self.log_assignment[i].get_matchability(desc0), i))[1]
                ind0, desc0 = ind0.index_select(1, keep0), desc0.index_select(1, keep0)
                encoding0 = encoding0.index_select(-2, keep0)
            if self.width_confidence > 0 and desc1.shape[-2] > prune_threshold:
                keep1 = torch.where(self.pruning_mask(token1, self.log_assignment[i].get_matchability(desc1), i))[1]
                ind1, desc1 = ind1.index_select(1, keep1), desc1.index_select(1, keep1)
                encoding1 = encoding1.index_select(-2, keep1)

        if desc0.shape[1] == 0 or desc1.shape[1] == 0:
            return torch.empty((0, 2), dtype=torch.long, device=device)

        scores = self.log_assignment[i](desc0, desc1)
        matches0, _ = filter_matches(scores, self.filter_threshold)
        valid = matches0[0] > -1
        return torch.stack([ind0[0, torch.where(valid)[0]], ind1[0, matches0[0][valid]]], dim=-1)

    def pruning_mask(self, confidences: torch.Tensor, scores: torch.Tensor, layer_index: int) -> torch.Tensor:
        """Points to keep: matchable ones and those with low confidence (which are never pruned)."""
        keep = scores > (1 - self.width_confidence)
        if confidences is not None:
            keep |= confidences <= self.confidence_thresholds[layer_index]
        return keep

    def check_if_stop(self, confidences0, confidences1, layer_index: int, num_points: int) -> bool:
        confidences = torch.cat([confidences0, confidences1], -1)
        threshold = self.confidence_thresholds[layer_index]
        ratio_confident = 1.0 - (confidences < threshold).float().sum() / num_points
        return bool(ratio_confident > self.depth_confidence)
