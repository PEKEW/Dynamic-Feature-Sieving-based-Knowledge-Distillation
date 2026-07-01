from dataclasses import dataclass
from utils.Manifold import GaussianManifold
from functools import cached_property
import torch


@dataclass
class NetworkConfig:
    video_frames: int = 30
    video_channels: int = 3
    video_size: int = 224
    eeg_channels: int = 30
    eeg_length: int = 9
    video_embed_dim: int = 128
    eeg_embed_dim: int = 128
    temperature: float = 0.2

    visualize_manifolds: bool = False
    manifold_dim_default: int = 12
    manifold_dim_3d: int = 3
    manifold_proj_dim: int = 64

    @property
    def manifold_dim(self) -> int:
        return (
            self.manifold_dim_3d
            if self.visualize_manifolds
            else self.manifold_dim_default
        )

    @cached_property
    def manifold(self) -> GaussianManifold:
        manifold = GaussianManifold()
        manifold.dim = self.manifold_dim
        manifold.mu = torch.zeros(self.manifold_dim)
        manifold.L = torch.eye(self.manifold_dim)
        return manifold
