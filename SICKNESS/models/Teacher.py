from utils.Manifold import GaussianManifold as gm
from utils.GaussianUtils import features_to_gaussian, gaussian_to_features
import torch
import torch.nn as nn
from utils.Config import NetworkConfig
from typing import TypeVar, Dict, List, Callable, Any
import models.Encoder as Encoder
from models.KDBase import KDBase

T = TypeVar('T', bound=torch.Tensor)
M = TypeVar('M', bound=torch.nn.Module)


class TeacherModel(KDBase):
    def __init__(self, config: NetworkConfig):
        super().__init__(config)
        self.config = config
        self.video_encoder = None
        self.motion_encoder = None
        self.eeg_encoder = None
        self.classifier = None
        self.alpha = None
        self._is_distillation_mode = False

        self._init_alpha()
        self._init_encoder()
        self._init_classifier()
        self._init_modality_normalization()

    def _init_alpha(self):
        conv_out_channels = 16
        self.alpha = nn.Parameter(
            torch.randn(1, conv_out_channels),
            requires_grad=True
        )

    def _init_modality_normalization(self):
        rep_dim = self.config.manifold_dim
        self.video_norm = nn.LayerNorm(rep_dim)
        self.eeg_norm = nn.LayerNorm(rep_dim)
        self.motion_norm = nn.LayerNorm(rep_dim)

    def channel_weighting(self, x: T) -> T:
        return x * self.alpha.unsqueeze(1).unsqueeze(-1)

    def _init_encoder(self):
        self.video_encoder = Encoder.VideoEncoder(self.config)
        self.eeg_encoder = Encoder.EEGEncoder(self.config)
        self.motion_encoder = Encoder.MotionEncoder(self.config)

    def _process_modality(self, features: T) -> gm:
        return features_to_gaussian(features, self.config.manifold_dim)

    def kd_parameters(self):
        for name, param in self.named_parameters():
            if name == 'alpha':
                yield param

    def train(self, mode: bool = True):
        super().train(mode)
        if mode:
            self._is_distillation_mode = False
            for param in self.parameters():
                param.requires_grad = True
        return self

    def distillation(self):
        self.eval()
        self._is_distillation_mode = True
        for name, param in self.named_parameters():
            if name != 'alpha':
                param.requires_grad = False
            else:
                param.requires_grad = True
        return self

    @staticmethod
    def _get_feat_and_manifold_and_representation(
        x: T, encoder: M, processor: Callable, training: bool, alpha: T = None
    ) -> tuple:
        if alpha is None:
            feat = encoder(x)
        else:
            feat = encoder(x, alpha=alpha)
        manifold = processor(feat)
        rep = gaussian_to_features(manifold, training=training)
        return manifold, rep

    def forward(self, input_dict: Dict[str, List[T]]) -> Dict[str, Any]:
        handle = self._get_feat_and_manifold_and_representation
        video_manifold, video_rep = handle(
            input_dict['video'],
            self.video_encoder,
            self._process_modality,
            self.training)

        eeg_manifold, eeg_rep = handle(
            input_dict['eeg'],
            self.eeg_encoder,
            self._process_modality,
            self.training,
            self.alpha)

        motion_manifold, motion_rep = handle(
            input_dict['motion'],
            self.motion_encoder,
            self._process_modality,
            self.training)

        video_rep = self.video_norm(video_rep)
        eeg_rep = self.eeg_norm(eeg_rep)
        motion_rep = self.motion_norm(motion_rep)
        fused_rep = torch.cat([video_rep, eeg_rep, motion_rep], dim=-1)
        prediction = self.classifier(fused_rep)

        outputs = {
            'prediction': prediction,
            'video_manifold': video_manifold,
            'eeg_manifold': eeg_manifold,
            'motion_manifold': motion_manifold,
            'alpha': self.alpha.clone(),
            'fused_rep': fused_rep,
        }

        if self._is_distillation_mode:
            video_mu = self.video_norm(video_manifold.mu)
            eeg_mu = self.eeg_norm(eeg_manifold.mu)
            motion_mu = self.motion_norm(motion_manifold.mu)
            distill_rep = torch.cat([video_mu, eeg_mu, motion_mu], dim=-1)
            outputs['distill_rep'] = distill_rep

        return outputs
