from utils.Manifold import GaussianManifold as gm
import torch
import torch.nn as nn
from utils.Config import NetworkConfig
from typing import TypeVar

T = TypeVar('T', bound=torch.Tensor)
M = TypeVar('M', bound=torch.nn.Module)


class KDBase(nn.Module):
    def __init__(self, config: NetworkConfig):
        super().__init__()
        self.device = torch.device('cpu')
        self.config = config
        self.encoder = nn.ModuleDict()
        self.classifier = None
        self._init_classifier()

    def _init_encoder(self):
        raise NotImplementedError

    def _init_classifier(self):
        single_modality_dim = self.config.manifold_dim
        from models.Student import StudentModel
        input_modality = 3
        input_dim = single_modality_dim * input_modality
        if input_dim < 10:
            hidden_dim1 = 64
            hidden_dim2 = 32
        else:
            hidden_dim1 = 128
            hidden_dim2 = 64

        self.classifier = nn.Sequential(
            nn.Linear(input_dim, hidden_dim1),
            nn.LayerNorm(hidden_dim1),
            nn.GELU(),
            nn.Linear(hidden_dim1, hidden_dim2),
            nn.LayerNorm(hidden_dim2),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim2, 2)
        )

    def to(self, device):
        self.device = device
        return super().to(device)

    def forward(self, x) -> T:
        raise NotImplementedError
