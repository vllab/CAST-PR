from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.transforms.functional import rgb_to_grayscale

from src.utils.localization import sample_descriptors, simple_nms

WEIGHTS = Path(__file__).parent / "weights" / "superpoint_v1.pth"


class SuperPoint(nn.Module):
    """Frozen SuperPoint (Magic Leap weights) giving 256-d dense descriptors, softmax keypoint scores
    and NMS keypoints."""

    descriptor_dim = 256

    def __init__(
        self,
        nms_radius: int = 4,
        border: int = 4,
        detection_threshold: float = 0.005,
        max_keypoints: Optional[int] = 2048,
    ):
        super().__init__()
        self.nms_radius = nms_radius
        self.border = border
        self.detection_threshold = detection_threshold
        self.max_keypoints = max_keypoints

        c1, c2, c3, c4, c5 = 64, 64, 128, 128, 256
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv1a = nn.Conv2d(1, c1, kernel_size=3, stride=1, padding=1)
        self.conv1b = nn.Conv2d(c1, c1, kernel_size=3, stride=1, padding=1)
        self.conv2a = nn.Conv2d(c1, c2, kernel_size=3, stride=1, padding=1)
        self.conv2b = nn.Conv2d(c2, c2, kernel_size=3, stride=1, padding=1)
        self.conv3a = nn.Conv2d(c2, c3, kernel_size=3, stride=1, padding=1)
        self.conv3b = nn.Conv2d(c3, c3, kernel_size=3, stride=1, padding=1)
        self.conv4a = nn.Conv2d(c3, c4, kernel_size=3, stride=1, padding=1)
        self.conv4b = nn.Conv2d(c4, c4, kernel_size=3, stride=1, padding=1)
        self.convPa = nn.Conv2d(c4, c5, kernel_size=3, stride=1, padding=1)
        self.convPb = nn.Conv2d(c5, 65, kernel_size=1, stride=1, padding=0)
        self.convDa = nn.Conv2d(c4, c5, kernel_size=3, stride=1, padding=1)
        self.convDb = nn.Conv2d(c5, self.descriptor_dim, kernel_size=1, stride=1, padding=0)

        self.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
        self.requires_grad_(False)
        self.eval()

    @torch.no_grad()
    def forward(self, image: torch.Tensor) -> tuple:
        """image: (B, 3, H, W) RGB in [0, 1].

        Returns L2-normalised descriptors (B, 256, H/8, W/8) and keypoint scores (B, 8*(H/8), 8*(W/8))."""
        x = rgb_to_grayscale(image)
        x = self.relu(self.conv1a(x))
        x = self.relu(self.conv1b(x))
        x = self.pool(x)
        x = self.relu(self.conv2a(x))
        x = self.relu(self.conv2b(x))
        x = self.pool(x)
        x = self.relu(self.conv3a(x))
        x = self.relu(self.conv3b(x))
        x = self.pool(x)
        x = self.relu(self.conv4a(x))
        x = self.relu(self.conv4b(x))

        scores = F.softmax(self.convPb(self.relu(self.convPa(x))), dim=1)[:, :-1]
        b, _, h, w = scores.shape
        scores = scores.permute(0, 2, 3, 1).reshape(b, h, w, 8, 8)
        scores = scores.permute(0, 1, 3, 2, 4).reshape(b, h * 8, w * 8)

        descriptors = self.convDb(self.relu(self.convDa(x)))
        descriptors = F.normalize(descriptors, p=2, dim=1)
        return descriptors, scores

    @torch.no_grad()
    def detect(self, image: torch.Tensor) -> dict:
        """image: (1, 3, H, W) RGB in [0, 1].

        Returns the dense outputs of forward() plus the NMS keypoints above the detection threshold (only the
        `max_keypoints` highest-scoring ones unless `max_keypoints` is None):
        keypoints (N, 2) pixel (x, y), scores (N,), descriptors (N, 256)."""
        descriptors, scores = self(image)

        nms_scores = simple_nms(scores, self.nms_radius)[0]
        b = self.border
        if b > 0:
            nms_scores[:b, :] = 0
            nms_scores[:, :b] = 0
            nms_scores[-b:, :] = 0
            nms_scores[:, -b:] = 0

        ys, xs = torch.where(nms_scores > self.detection_threshold)
        keypoint_scores = nms_scores[ys, xs]
        if self.max_keypoints is not None and keypoint_scores.shape[0] > self.max_keypoints:
            keypoint_scores, keep = torch.topk(keypoint_scores, self.max_keypoints)
            ys, xs = ys[keep], xs[keep]
        keypoints = torch.stack([xs, ys], dim=-1).float()
        keypoint_descriptors = sample_descriptors(keypoints[None], descriptors, 8)[0].T

        return {
            "keypoints": keypoints,
            "scores": keypoint_scores,
            "descriptors": keypoint_descriptors,
            "descriptor_map": descriptors,
            "score_map": scores,
        }
