

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F
import numpy as np
import h5py
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from scipy.spatial.distance import mahalanobis
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Dict, List, Tuple, Optional
import argparse

from models.Student import StudentModel
from utils.Config import NetworkConfig
from utils.Manifold import GaussianManifold


class InteractiveManifoldVisualizer:


    def __init__(
        self,
        model_path: str,
        data_path: str,
        device: str = 'cuda',
        confidence_threshold: float = 0.9,
        outlier_percentile: float = 5.0,
        samples_per_class: int = 5,
        n_typical: int = 3,
        n_boundary: int = 2,
        n_gaussian_samples: int = 20,
        ellipsoid_resolution: int = 20,
        batch_size: int = 16,
    ):
        self.model_path = model_path
        self.data_path = data_path
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.confidence_threshold = confidence_threshold
        self.outlier_percentile = outlier_percentile
        self.samples_per_class = samples_per_class
        self.n_typical = n_typical
        self.n_boundary = n_boundary
        self.n_gaussian_samples = n_gaussian_samples
        self.ellipsoid_resolution = ellipsoid_resolution
        self.batch_size = batch_size


        self.class_colors = {
            0: 'rgba(52, 152, 219, {alpha})',
            1: 'rgba(231, 76, 60, {alpha})',
        }
        self.class_names = {
            0: 'Negative (Class 0)',
            1: 'Positive (Class 1)',
        }

        self.model = None
        self.config = None
        self.pca = None

    def load_model(self) -> None:

        print(f"Loading model from {self.model_path}...")

        self.config = NetworkConfig()
        self.model = StudentModel(self.config)

        checkpoint = torch.load(self.model_path, map_location=self.device, weights_only=False)

        if isinstance(checkpoint, dict):
            if 'model_state_dict' in checkpoint:
                state_dict = checkpoint['model_state_dict']
            elif 'state_dict' in checkpoint:
                state_dict = checkpoint['state_dict']
            else:
                state_dict = checkpoint
        else:
            state_dict = checkpoint

        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith('module.'):
                new_state_dict[k[7:]] = v
            else:
                new_state_dict[k] = v

        self.model.load_state_dict(new_state_dict)
        self.model.to(self.device)
        self.model.eval()


        del checkpoint, state_dict, new_state_dict
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        print(f"Model loaded. Manifold dim: {self.config.manifold_dim}")

    def load_data(self, split: str = 'test') -> Tuple[Dict, np.ndarray]:

        print(f"Loading {split} data from {self.data_path}...")

        with h5py.File(self.data_path, 'r') as f:
            group = f[split]
            video = torch.from_numpy(group['video'][:]).float()
            motion = torch.from_numpy(group['motion'][:]).float()
            labels = group['labels'][:]

        video = self._normalize(video)
        motion = self._normalize(motion)

        data = {'video': video, 'motion': motion}
        print(f"Loaded {len(labels)} samples")
        return data, labels

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        dims = tuple(range(1, x.dim()))
        x_min = x.amin(dim=dims, keepdim=True)
        x_max = x.amax(dim=dims, keepdim=True)
        return (x - x_min) / (x_max - x_min + 1e-8)

    @torch.no_grad()
    def extract_manifolds(
        self,
        data: Dict,
        labels: np.ndarray,
    ) -> Dict:

        print("Extracting manifold parameters...")

        n_samples = len(labels)
        video_mus, video_Ls = [], []
        motion_mus, motion_Ls = [], []
        predictions, confidences = [], []

        for i in range(0, n_samples, self.batch_size):
            end_idx = min(i + self.batch_size, n_samples)
            batch_video = data['video'][i:end_idx].to(self.device)
            batch_motion = data['motion'][i:end_idx].to(self.device)

            input_dict = {'video': batch_video, 'motion': batch_motion}
            output = self.model(input_dict)

            logits = output['prediction']
            probs = F.softmax(logits, dim=-1)
            pred_class = probs.argmax(dim=-1)
            pred_conf = probs.max(dim=-1).values

            predictions.append(pred_class.cpu().numpy())
            confidences.append(pred_conf.cpu().numpy())

            video_manifold = output['video_manifold']
            motion_manifold = output['motion_manifold']

            video_mus.append(video_manifold.mu.detach().cpu().numpy())
            video_Ls.append(video_manifold.L.detach().cpu().numpy())
            motion_mus.append(motion_manifold.mu.detach().cpu().numpy())
            motion_Ls.append(motion_manifold.L.detach().cpu().numpy())


            video_manifold.clear_cache()
            motion_manifold.clear_cache()
            if 'eeg_manifold' in output:
                output['eeg_manifold'].clear_cache()


            del batch_video, batch_motion, input_dict, output
            del logits, probs, video_manifold, motion_manifold


            if (i // self.batch_size) % 5 == 0 and torch.cuda.is_available():
                torch.cuda.empty_cache()

        return {
            'video_mu': np.concatenate(video_mus, axis=0),
            'video_L': np.concatenate(video_Ls, axis=0),
            'motion_mu': np.concatenate(motion_mus, axis=0),
            'motion_L': np.concatenate(motion_Ls, axis=0),
            'predictions': np.concatenate(predictions, axis=0),
            'confidences': np.concatenate(confidences, axis=0),
            'labels': labels,
        }

    def filter_samples(self, manifold_data: Dict) -> Dict:

        print("Filtering samples...")

        predictions = manifold_data['predictions']
        confidences = manifold_data['confidences']
        labels = manifold_data['labels']

        correct_mask = predictions == labels
        confident_mask = confidences > self.confidence_threshold
        valid_mask = correct_mask & confident_mask

        print(f"  Correct & confident: {valid_mask.sum()}/{len(labels)}")

        if valid_mask.sum() < 10:
            confident_mask = confidences > 0.7
            valid_mask = correct_mask & confident_mask
            print(f"  After adjustment: {valid_mask.sum()}/{len(labels)}")

        valid_indices = np.where(valid_mask)[0]
        combined_mu = np.concatenate([
            manifold_data['video_mu'][valid_indices],
            manifold_data['motion_mu'][valid_indices]
        ], axis=1)

        filtered_indices = []
        for cls in [0, 1]:
            cls_mask = labels[valid_indices] == cls
            cls_indices = valid_indices[cls_mask]

            if len(cls_indices) < 3:
                filtered_indices.extend(cls_indices.tolist())
                continue

            cls_mu = combined_mu[cls_mask]
            mean = np.mean(cls_mu, axis=0)
            cov = np.cov(cls_mu.T) + np.eye(cls_mu.shape[1]) * 1e-6

            try:
                cov_inv = np.linalg.inv(cov)
                distances = np.array([mahalanobis(x, mean, cov_inv) for x in cls_mu])
                threshold = np.percentile(distances, 100 - self.outlier_percentile)
                keep_mask = distances <= threshold
                filtered_indices.extend(cls_indices[keep_mask].tolist())
            except np.linalg.LinAlgError:
                filtered_indices.extend(cls_indices.tolist())

        filtered_indices = np.array(filtered_indices)

        return {
            'video_mu': manifold_data['video_mu'][filtered_indices],
            'video_L': manifold_data['video_L'][filtered_indices],
            'motion_mu': manifold_data['motion_mu'][filtered_indices],
            'motion_L': manifold_data['motion_L'][filtered_indices],
            'predictions': manifold_data['predictions'][filtered_indices],
            'confidences': manifold_data['confidences'][filtered_indices],
            'labels': manifold_data['labels'][filtered_indices],
            'indices': filtered_indices,
        }

    def select_representative_samples(self, filtered_data: Dict) -> Dict:

        print("Selecting representative samples...")

        selected = {
            'video_mu': [], 'video_L': [], 'video_sigma': [],
            'motion_mu': [], 'motion_L': [], 'motion_sigma': [],
            'labels': [], 'sample_type': [], 'confidences': [],
        }

        for cls in [0, 1]:
            cls_mask = filtered_data['labels'] == cls
            n_cls = cls_mask.sum()

            if n_cls < self.samples_per_class:
                indices = np.where(cls_mask)[0]
                sample_types = ['typical'] * len(indices)
            else:
                cls_video_mu = filtered_data['video_mu'][cls_mask]
                cls_motion_mu = filtered_data['motion_mu'][cls_mask]
                combined = np.concatenate([cls_video_mu, cls_motion_mu], axis=1)

                center = combined.mean(axis=0)
                distances = np.linalg.norm(combined - center, axis=1)

                typical_indices = np.argsort(distances)[:self.n_typical]
                boundary_indices = np.argsort(distances)[-self.n_boundary:]

                cls_indices = np.where(cls_mask)[0]
                indices = np.concatenate([cls_indices[typical_indices], cls_indices[boundary_indices]])
                sample_types = ['typical'] * self.n_typical + ['boundary'] * self.n_boundary

            for idx, stype in zip(indices, sample_types):
                video_L = filtered_data['video_L'][idx]
                motion_L = filtered_data['motion_L'][idx]

                selected['video_mu'].append(filtered_data['video_mu'][idx])
                selected['video_L'].append(video_L)
                selected['video_sigma'].append(video_L @ video_L.T)

                selected['motion_mu'].append(filtered_data['motion_mu'][idx])
                selected['motion_L'].append(motion_L)
                selected['motion_sigma'].append(motion_L @ motion_L.T)

                selected['labels'].append(cls)
                selected['sample_type'].append(stype)
                selected['confidences'].append(filtered_data['confidences'][idx])

        for key in selected:
            if key not in ['sample_type']:
                selected[key] = np.array(selected[key])

        return selected

    def project_to_3d(self, selected_data: Dict) -> Dict:

        manifold_dim = self.config.manifold_dim

        if manifold_dim == 3:
            return selected_data

        print(f"Projecting {manifold_dim}D to 3D...")

        all_mus = np.concatenate([
            selected_data['video_mu'],
            selected_data['motion_mu']
        ], axis=0)

        self.pca = PCA(n_components=3)
        self.pca.fit(all_mus)

        print(f"  PCA variance explained: {self.pca.explained_variance_ratio_.sum():.2%}")

        projected = {
            'labels': selected_data['labels'],
            'sample_type': selected_data['sample_type'],
            'confidences': selected_data['confidences'],
        }

        projected['video_mu'] = self.pca.transform(selected_data['video_mu'])
        projected['motion_mu'] = self.pca.transform(selected_data['motion_mu'])

        P = self.pca.components_
        projected['video_sigma'] = np.array([P @ sigma @ P.T for sigma in selected_data['video_sigma']])
        projected['motion_sigma'] = np.array([P @ sigma @ P.T for sigma in selected_data['motion_sigma']])

        return projected

    def create_ellipsoid_mesh(
        self,
        center: np.ndarray,
        sigma: np.ndarray,
        n_points: int = 20
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:

        eigenvalues, eigenvectors = np.linalg.eigh(sigma)
        eigenvalues = np.maximum(eigenvalues, 1e-6)

        u = np.linspace(0, 2 * np.pi, n_points)
        v = np.linspace(0, np.pi, n_points)

        x = np.outer(np.cos(u), np.sin(v))
        y = np.outer(np.sin(u), np.sin(v))
        z = np.outer(np.ones_like(u), np.cos(v))

        sphere_points = np.stack([x, y, z], axis=-1)
        original_shape = sphere_points.shape
        sphere_points = sphere_points.reshape(-1, 3)

        scales = np.sqrt(eigenvalues)
        transformed = sphere_points * scales
        transformed = transformed @ eigenvectors.T
        transformed = transformed + center

        transformed = transformed.reshape(original_shape)
        return transformed[..., 0], transformed[..., 1], transformed[..., 2]

    def sample_gaussian_points(
        self,
        mu: np.ndarray,
        sigma: np.ndarray,
        n_samples: int = 20
    ) -> np.ndarray:

        return np.random.multivariate_normal(mu, sigma, size=n_samples)

    def create_background_sphere(self, radius: float = 1.5, n_points: int = 30):

        u = np.linspace(0, 2 * np.pi, n_points)
        v = np.linspace(0, np.pi, n_points)

        x = radius * np.outer(np.cos(u), np.sin(v))
        y = radius * np.outer(np.sin(u), np.sin(v))
        z = radius * np.outer(np.ones_like(u), np.cos(v))

        return x, y, z

    def create_plotly_figure(self, projected_data: Dict) -> go.Figure:

        print("Creating interactive visualization...")


        all_mus = np.concatenate([projected_data['video_mu'], projected_data['motion_mu']])
        scale = 0.8 / (np.abs(all_mus).max() + 1e-6)

        video_mu_scaled = projected_data['video_mu'] * scale
        motion_mu_scaled = projected_data['motion_mu'] * scale
        video_sigma_scaled = projected_data['video_sigma'] * (scale ** 2)
        motion_sigma_scaled = projected_data['motion_sigma'] * (scale ** 2)


        fig = make_subplots(
            rows=1, cols=3,
            specs=[[{'type': 'scene'}, {'type': 'scene'}, {'type': 'scene'}]],
            subplot_titles=['Video Manifolds', 'Motion Manifolds', 'Multi-modal Alignment'],
            horizontal_spacing=0.02,
        )

        labels = projected_data['labels']
        sample_types = projected_data['sample_type']
        confidences = projected_data['confidences']


        self._add_modality_to_figure(
            fig, video_mu_scaled, video_sigma_scaled, labels, sample_types, confidences,
            'Video', col=1
        )
        self._add_modality_to_figure(
            fig, motion_mu_scaled, motion_sigma_scaled, labels, sample_types, confidences,
            'Motion', col=2
        )
        self._add_alignment_view(
            fig, video_mu_scaled, motion_mu_scaled,
            video_sigma_scaled, motion_sigma_scaled,
            labels, sample_types, col=3
        )


        scene_config = dict(
            xaxis_title='PC1',
            yaxis_title='PC2',
            zaxis_title='PC3',
            aspectmode='cube',
            camera=dict(eye=dict(x=1.5, y=1.5, z=1.5)),
        )

        fig.update_layout(
            title=dict(
                text='Gaussian Manifold Visualization<br><sup>Ellipsoids show 1-sigma Mahalanobis distance boundaries</sup>',
                x=0.5,
                font=dict(size=18),
            ),
            showlegend=True,
            legend=dict(
                x=1.02,
                y=0.5,
                bgcolor='rgba(255,255,255,0.8)',
            ),
            scene=scene_config,
            scene2=scene_config,
            scene3=scene_config,
            height=600,
            width=1800,
        )

        return fig

    def _add_modality_to_figure(
        self,
        fig: go.Figure,
        mus: np.ndarray,
        sigmas: np.ndarray,
        labels: np.ndarray,
        sample_types: List[str],
        confidences: np.ndarray,
        modality: str,
        col: int
    ) -> None:


        bx, by, bz = self.create_background_sphere(radius=1.2)
        fig.add_trace(
            go.Surface(
                x=bx, y=by, z=bz,
                colorscale=[[0, 'rgba(200,200,200,0.03)'], [1, 'rgba(200,200,200,0.03)']],
                showscale=False,
                name='Latent Space',
                hoverinfo='skip',
            ),
            row=1, col=col
        )

        for i, (mu, sigma, label, stype, conf) in enumerate(zip(mus, sigmas, labels, sample_types, confidences)):
            alpha = 0.5 if stype == 'typical' else 0.25
            color = self.class_colors[label].format(alpha=alpha)


            X, Y, Z = self.create_ellipsoid_mesh(mu, sigma, self.ellipsoid_resolution)

            fig.add_trace(
                go.Surface(
                    x=X, y=Y, z=Z,
                    colorscale=[[0, color], [1, color]],
                    showscale=False,
                    opacity=alpha,
                    name=f'{modality} {self.class_names[label]} ({stype})',
                    hovertemplate=f'{modality}<br>Class: {label}<br>Type: {stype}<br>Conf: {conf:.2%}<extra></extra>',
                    showlegend=(i == 0 or i == len(labels) // 2),
                    legendgroup=f'class{label}_{stype}',
                ),
                row=1, col=col
            )


            samples = self.sample_gaussian_points(mu, sigma, self.n_gaussian_samples)
            dot_color = self.class_colors[label].format(alpha=0.4)

            fig.add_trace(
                go.Scatter3d(
                    x=samples[:, 0],
                    y=samples[:, 1],
                    z=samples[:, 2],
                    mode='markers',
                    marker=dict(size=2, color=dot_color),
                    showlegend=False,
                    hoverinfo='skip',
                ),
                row=1, col=col
            )


            marker_symbol = 'square' if stype == 'typical' else 'diamond'
            center_color = self.class_colors[label].format(alpha=1.0)

            fig.add_trace(
                go.Scatter3d(
                    x=[mu[0]], y=[mu[1]], z=[mu[2]],
                    mode='markers',
                    marker=dict(
                        size=6,
                        color=center_color,
                        symbol=marker_symbol,
                        line=dict(color='white', width=1),
                    ),
                    showlegend=False,
                    hovertemplate=f'Center<br>Class: {label}<br>Conf: {conf:.2%}<extra></extra>',
                ),
                row=1, col=col
            )

    def _add_alignment_view(
        self,
        fig: go.Figure,
        video_mu: np.ndarray,
        motion_mu: np.ndarray,
        video_sigma: np.ndarray,
        motion_sigma: np.ndarray,
        labels: np.ndarray,
        sample_types: List[str],
        col: int
    ) -> None:


        bx, by, bz = self.create_background_sphere(radius=1.2)
        fig.add_trace(
            go.Surface(
                x=bx, y=by, z=bz,
                colorscale=[[0, 'rgba(200,200,200,0.03)'], [1, 'rgba(200,200,200,0.03)']],
                showscale=False,
                hoverinfo='skip',
            ),
            row=1, col=col
        )

        for i, (v_mu, m_mu, v_sigma, m_sigma, label, stype) in enumerate(
            zip(video_mu, motion_mu, video_sigma, motion_sigma, labels, sample_types)
        ):
            alpha = 0.4 if stype == 'typical' else 0.2
            color = self.class_colors[label].format(alpha=alpha)


            vX, vY, vZ = self.create_ellipsoid_mesh(v_mu, v_sigma, self.ellipsoid_resolution)
            fig.add_trace(
                go.Surface(
                    x=vX, y=vY, z=vZ,
                    colorscale=[[0, color], [1, color]],
                    showscale=False,
                    opacity=alpha,
                    showlegend=False,
                ),
                row=1, col=col
            )


            mX, mY, mZ = self.create_ellipsoid_mesh(m_mu, m_sigma, self.ellipsoid_resolution)
            fig.add_trace(
                go.Surface(
                    x=mX, y=mY, z=mZ,
                    colorscale=[[0, color], [1, color]],
                    showscale=False,
                    opacity=alpha * 0.7,
                    showlegend=False,
                ),
                row=1, col=col
            )


            fig.add_trace(
                go.Scatter3d(
                    x=[v_mu[0], m_mu[0]],
                    y=[v_mu[1], m_mu[1]],
                    z=[v_mu[2], m_mu[2]],
                    mode='lines',
                    line=dict(
                        color=self.class_colors[label].format(alpha=0.8),
                        width=2,
                        dash='dash',
                    ),
                    showlegend=False,
                    hovertemplate=f'Alignment<br>Class: {label}<extra></extra>',
                ),
                row=1, col=col
            )


            center_color = self.class_colors[label].format(alpha=1.0)
            fig.add_trace(
                go.Scatter3d(
                    x=[v_mu[0]], y=[v_mu[1]], z=[v_mu[2]],
                    mode='markers',
                    marker=dict(size=5, color=center_color, symbol='circle'),
                    showlegend=False,
                    hovertemplate='Video<extra></extra>',
                ),
                row=1, col=col
            )
            fig.add_trace(
                go.Scatter3d(
                    x=[m_mu[0]], y=[m_mu[1]], z=[m_mu[2]],
                    mode='markers',
                    marker=dict(size=5, color=center_color, symbol='diamond'),
                    showlegend=False,
                    hovertemplate='Motion<extra></extra>',
                ),
                row=1, col=col
            )

    def run(self, save_html: Optional[str] = None, show: bool = True) -> go.Figure:


        self.load_model()
        data, labels = self.load_data(split='test')
        manifold_data = self.extract_manifolds(data, labels)
        filtered_data = self.filter_samples(manifold_data)
        selected_data = self.select_representative_samples(filtered_data)
        projected_data = self.project_to_3d(selected_data)

        fig = self.create_plotly_figure(projected_data)

        if save_html:
            fig.write_html(save_html)
            print(f"Saved interactive visualization to {save_html}")

        if show:
            fig.show()

        return fig


def main():
    parser = argparse.ArgumentParser(description='Interactive Gaussian Manifold Visualization')
    parser.add_argument('--model_path', type=str,
                        default='student_model_multi_gpu/best_f1_score_0.8646_student.pt')
    parser.add_argument('--data_path', type=str, default='data/newdataset2.h5')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--confidence', type=float, default=0.9)
    parser.add_argument('--outlier_pct', type=float, default=5.0)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--save_html', type=str, default='visual/gaussian_manifolds_interactive.html')
    parser.add_argument('--no_show', action='store_true')

    args = parser.parse_args()

    visualizer = InteractiveManifoldVisualizer(
        model_path=args.model_path,
        data_path=args.data_path,
        device=args.device,
        confidence_threshold=args.confidence,
        outlier_percentile=args.outlier_pct,
        batch_size=args.batch_size,
    )

    visualizer.run(save_html=args.save_html, show=not args.no_show)


if __name__ == '__main__':
    main()
