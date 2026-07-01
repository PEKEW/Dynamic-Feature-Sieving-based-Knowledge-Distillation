from utils.Manifold import GaussianManifold as gm
from utils.GaussianUtils import features_to_gaussian, gaussian_to_features, GaussianParameterHead
import torch
import torch.nn as nn
from utils.Config import NetworkConfig
from typing import TypeVar, Dict, List, Callable
import models.Encoder as Encoder
from models.KDBase import KDBase

T = TypeVar('T', bound=torch.Tensor)
M = TypeVar('M', bound=torch.nn.Module)


class StudentModel(KDBase):
    def __init__(self, config: NetworkConfig):
        super().__init__(config)
        self.config = config
        self.video_encoder = None
        self.motion_encoder = None
        self.classifier = None

        self._init_encoder()
        self._init_classifier()
        self._init_concat_projection()
        self._init_modality_normalization()

    def _init_concat_projection(self):
        from utils.GaussianUtils import compute_expected_feature_dim
        rep_dim = self.config.manifold_dim
        hidden_dim = self.config.manifold_proj_dim
        output_dim = compute_expected_feature_dim(rep_dim)
        self.projector = nn.Sequential(
            nn.Linear(rep_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, output_dim)
        )
        self.param_head = GaussianParameterHead(rep_dim)

    def _init_modality_normalization(self):
        rep_dim = self.config.manifold_dim
        self.video_norm = nn.LayerNorm(rep_dim)
        self.motion_norm = nn.LayerNorm(rep_dim)
        self.fake_eeg_norm = nn.LayerNorm(rep_dim)

    def _init_encoder(self):
        self.video_encoder = Encoder.VideoEncoder(self.config)
        self.motion_encoder = Encoder.MotionEncoder(self.config)

    def _process_modality(self, features: T) -> gm:
        return features_to_gaussian(features, self.config.manifold_dim)

    @staticmethod
    def _get_feat_and_manifold_and_representation(
            x: T, encoder: M, processor: Callable, training: bool
    ) -> tuple:
        feat = encoder(x)
        manifold = processor(feat)
        rep = gaussian_to_features(manifold, training=training)
        return manifold, rep

    def get_param_and_buffer(self) -> List[Dict]:
        return [dict(self.named_parameters()), dict(self.named_buffers())]

    def load_teacher_dict(self, teacher_state_dict: Dict[str, T]):
        student_state_dict = self.state_dict()
        for name, param in teacher_state_dict.items():
            if name.startswith('video_encoder') or name.startswith('motion_encoder'):
                if name in student_state_dict:
                    student_state_dict[name].data.copy_(param.data)

        for name, param in teacher_state_dict.items():
            if name.startswith('classifier'):
                if name in student_state_dict:
                    student_state_dict[name].data.copy_(param.data)

        for name, param in teacher_state_dict.items():
            if name in ['video_norm', 'motion_norm']:
                if name in student_state_dict:
                    student_state_dict[name].data.copy_(param.data)

        print("Loaded weights from teacher model into student model's encoders.")

    def forward(self, input_dict: Dict[str, List[T]]) -> T:
        handle = self._get_feat_and_manifold_and_representation

        video_manifold, video_rep = handle(
            input_dict['video'],
            self.video_encoder,
            self._process_modality,
            self.training)

        motion_manifold, motion_rep = handle(
            input_dict['motion'],
            self.motion_encoder,
            self._process_modality,
            self.training)

        video_rep = self.video_norm(video_rep)
        motion_rep = self.motion_norm(motion_rep)

        video_rep_mu = self.video_norm(video_manifold.mu)
        motion_rep_mu = self.motion_norm(motion_manifold.mu)

        proj_out = self.projector(torch.cat([video_rep_mu, motion_rep_mu], dim=-1))
        proj_out = self.param_head(proj_out)
        fake_eeg_manifold = features_to_gaussian(proj_out, self.config.manifold_dim)
        fake_eeg_rep = gaussian_to_features(fake_eeg_manifold, training=self.training)

        fused_rep = torch.cat([video_rep, fake_eeg_rep, motion_rep], dim=-1)
        prediction = self.classifier(fused_rep)

        fake_eeg_rep_mu = self.fake_eeg_norm(fake_eeg_manifold.mu)
        distill_rep = torch.cat([video_rep_mu, fake_eeg_rep_mu, motion_rep_mu], dim=-1)

        return {
            'prediction': prediction,
            'video_manifold': video_manifold,
            'motion_manifold': motion_manifold,
            'eeg_manifold': fake_eeg_manifold,
            'projected_rep': fused_rep,
            'distill_rep': distill_rep
        }
