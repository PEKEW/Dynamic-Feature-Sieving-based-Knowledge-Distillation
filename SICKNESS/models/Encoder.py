import torch
import torch.nn as nn
from utils.Config import NetworkConfig
from utils.GaussianUtils import compute_expected_feature_dim, GaussianParameterHead
from typing import TypeVar

T = TypeVar('T', bound=torch.Tensor)


class VideoEncoder(nn.Module):
    def __init__(self, config: NetworkConfig):
        super().__init__()
        self.config = config
        self.conv_layers = nn.Sequential(
            nn.Conv3d(in_channels=3, out_channels=32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size=2, stride=2),
            nn.Conv3d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(),
        )
        self.adaptive_pool = nn.AdaptiveAvgPool3d((1, 1, 1))

        output_dim = compute_expected_feature_dim(config.manifold_dim)
        hidden_dim = max(int(output_dim * 1.5), 32)
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, output_dim),
            nn.LayerNorm(output_dim),
        )

        self.param_head = GaussianParameterHead(config.manifold_dim)

    def forward(self, x: T) -> T:
        x = x.permute(0, 2, 1, 3, 4)
        x = self.conv_layers(x)
        x = self.adaptive_pool(x)
        x = self.fc(x)
        x = self.param_head(x)
        return x


class EEGEncoder(nn.Module):
    def __init__(self, config: NetworkConfig, alpha: nn.Parameter = None):
        super().__init__()
        conv_out_channels = 16
        self.conv = nn.Conv1d(config.eeg_channels, conv_out_channels, 3, 1)
        self.bn = nn.BatchNorm1d(conv_out_channels)
        self.relu = nn.ReLU()
        self.adaptive_pool = nn.AdaptiveAvgPool1d(1)
        output_dim = compute_expected_feature_dim(config.manifold_dim)
        hidden_dim = max(int(output_dim * 1.5), 32)
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(conv_out_channels, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, output_dim),
            nn.LayerNorm(output_dim),
        )

        self.param_head = GaussianParameterHead(config.manifold_dim)

    def forward(self, x: T, alpha: T) -> T:
        B, Time, C, Frame = x.shape
        x = x.view(B * Time, C, Frame)
        x = self.conv(x)
        x = self.bn(x)
        if alpha is not None:
            x = x * alpha.unsqueeze(-1)
        x = self.relu(x)
        x = self.adaptive_pool(x).squeeze(-1)
        x = x.view(B, Time, -1).mean(dim=1)
        x = self.fc(x)
        x = self.param_head(x)
        return x


class MotionEncoder(nn.Module):
    def __init__(self, config: NetworkConfig):
        super().__init__()
        self.config = config
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels=7, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
        )

        self.adaptive_pool = nn.AdaptiveAvgPool1d(1)
        output_dim = compute_expected_feature_dim(config.manifold_dim)
        hidden_dim = max(int(output_dim * 1.5), 32)
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, output_dim),
            nn.LayerNorm(output_dim),
        )

        self.param_head = GaussianParameterHead(config.manifold_dim)

    def forward(self, x: T) -> T:
        x = x.permute(0, 2, 1)
        x = self.conv(x)
        x = self.adaptive_pool(x)
        x = self.fc(x)
        x = self.param_head(x)
        return x
