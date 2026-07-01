

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F
import numpy as np
import h5py
from sklearn.decomposition import PCA
from scipy.spatial.distance import mahalanobis
import plotly.graph_objects as go
from typing import Dict, List, Tuple, Optional
import argparse
import gc

from models.Student import StudentModel
from utils.Config import NetworkConfig


class InteractiveDualModalVisualizer:


    def __init__(
        self,
        model_path: str,
        data_path: str,
        device: str = 'cuda',
        confidence_threshold: float = 0.9,
        outlier_percentile: float = 5.0,
        n_typical: int = 3,
        n_boundary: int = 2,
        n_gaussian_samples: int = 20,
        batch_size: int = 16,
        ellipsoid_scale: float = 2.0,
        ellipsoid_resolution: int = 20,
    ):
        self.model_path = model_path
        self.data_path = data_path
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.confidence_threshold = confidence_threshold
        self.outlier_percentile = outlier_percentile
        self.n_typical = n_typical
        self.n_boundary = n_boundary
        self.n_gaussian_samples = n_gaussian_samples
        self.batch_size = batch_size
        self.ellipsoid_scale = ellipsoid_scale
        self.ellipsoid_resolution = ellipsoid_resolution


        self.colors = {
            (0, 'video'): 'rgba(26, 82, 118, {alpha})',
            (0, 'motion'): 'rgba(133, 193, 233, {alpha})',
            (1, 'video'): 'rgba(146, 43, 33, {alpha})',
            (1, 'motion'): 'rgba(241, 148, 138, {alpha})',
        }


        self.solid_colors = {
            (0, 'video'): '#1a5276',
            (0, 'motion'): '#85c1e9',
            (1, 'video'): '#922b21',
            (1, 'motion'): '#f1948a',
        }


        self.alphas = {
            'video': 0.3,
            'motion': 0.15,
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

        print(f"Loading {split} data...")

        with h5py.File(self.data_path, 'r') as f:
            group = f[split]
            video = torch.from_numpy(group['video'][:]).float()
            motion = torch.from_numpy(group['motion'][:]).float()
            labels = group['labels'][:]

        video = self._normalize(video)
        motion = self._normalize(motion)

        return {'video': video, 'motion': motion}, labels

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        dims = tuple(range(1, x.dim()))
        x_min = x.amin(dim=dims, keepdim=True)
        x_max = x.amax(dim=dims, keepdim=True)
        return (x - x_min) / (x_max - x_min + 1e-8)

    @torch.no_grad()
    def extract_manifolds(self, data: Dict, labels: np.ndarray) -> Dict:

        print("Extracting manifolds...")

        n_samples = len(labels)
        video_mus, video_Ls = [], []
        motion_mus, motion_Ls = [], []
        predictions, confidences = [], []

        for i in range(0, n_samples, self.batch_size):
            end_idx = min(i + self.batch_size, n_samples)
            batch = {
                'video': data['video'][i:end_idx].to(self.device),
                'motion': data['motion'][i:end_idx].to(self.device),
            }

            output = self.model(batch)

            probs = F.softmax(output['prediction'], dim=-1)
            predictions.append(probs.argmax(dim=-1).cpu().numpy())
            confidences.append(probs.max(dim=-1).values.cpu().numpy())

            video_mus.append(output['video_manifold'].mu.detach().cpu().numpy())
            video_Ls.append(output['video_manifold'].L.detach().cpu().numpy())
            motion_mus.append(output['motion_manifold'].mu.detach().cpu().numpy())
            motion_Ls.append(output['motion_manifold'].L.detach().cpu().numpy())

            output['video_manifold'].clear_cache()
            output['motion_manifold'].clear_cache()
            if 'eeg_manifold' in output:
                output['eeg_manifold'].clear_cache()

            del batch, output

            if (i // self.batch_size) % 5 == 0 and torch.cuda.is_available():
                torch.cuda.empty_cache()

        gc.collect()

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

        valid_mask = (predictions == labels) & (confidences > self.confidence_threshold)
        print(f"  Valid samples: {valid_mask.sum()}/{len(labels)}")

        if valid_mask.sum() < 10:
            valid_mask = (predictions == labels) & (confidences > 0.7)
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
                filtered_indices.extend(cls_indices[distances <= threshold].tolist())
            except:
                filtered_indices.extend(cls_indices.tolist())

        filtered_indices = np.array(filtered_indices)

        video_sigmas = np.array([
            manifold_data['video_L'][i] @ manifold_data['video_L'][i].T
            for i in filtered_indices
        ])
        motion_sigmas = np.array([
            manifold_data['motion_L'][i] @ manifold_data['motion_L'][i].T
            for i in filtered_indices
        ])

        return {
            'video_mu': manifold_data['video_mu'][filtered_indices],
            'video_sigma': video_sigmas,
            'motion_mu': manifold_data['motion_mu'][filtered_indices],
            'motion_sigma': motion_sigmas,
            'labels': manifold_data['labels'][filtered_indices],
            'confidences': manifold_data['confidences'][filtered_indices],
        }

    def fit_unified_pca(self, filtered_data: Dict) -> None:

        print("Fitting unified PCA...")

        all_mus = np.concatenate([
            filtered_data['video_mu'],
            filtered_data['motion_mu']
        ], axis=0)

        self.pca = PCA(n_components=3)
        self.pca.fit(all_mus)
        print(f"  Explained variance: {self.pca.explained_variance_ratio_.sum():.2%}")

    def select_representative_samples(self, filtered_data: Dict) -> Dict:

        print("Selecting samples...")

        video_mu_3d = self.pca.transform(filtered_data['video_mu'])
        motion_mu_3d = self.pca.transform(filtered_data['motion_mu'])
        combined_3d = (video_mu_3d + motion_mu_3d) / 2

        selected = {k: [] for k in [
            'video_mu', 'video_sigma', 'motion_mu', 'motion_sigma',
            'labels', 'sample_type', 'confidences'
        ]}

        for cls in [0, 1]:
            cls_mask = filtered_data['labels'] == cls
            cls_indices = np.where(cls_mask)[0]
            n_cls = len(cls_indices)

            if n_cls < self.n_typical + self.n_boundary:
                indices = cls_indices
                types = ['typical'] * len(indices)
            else:
                center = combined_3d[cls_mask].mean(axis=0)
                dists = np.linalg.norm(combined_3d[cls_mask] - center, axis=1)

                typical_idx = cls_indices[np.argsort(dists)[:self.n_typical]]
                boundary_idx = cls_indices[np.argsort(dists)[-self.n_boundary:]]
                indices = np.concatenate([typical_idx, boundary_idx])
                types = ['typical'] * self.n_typical + ['boundary'] * self.n_boundary

            for idx, stype in zip(indices, types):
                selected['video_mu'].append(filtered_data['video_mu'][idx])
                selected['video_sigma'].append(filtered_data['video_sigma'][idx])
                selected['motion_mu'].append(filtered_data['motion_mu'][idx])
                selected['motion_sigma'].append(filtered_data['motion_sigma'][idx])
                selected['labels'].append(filtered_data['labels'][idx])
                selected['sample_type'].append(stype)
                selected['confidences'].append(filtered_data['confidences'][idx])

        for k in selected:
            if k != 'sample_type':
                selected[k] = np.array(selected[k])

        return selected

    def project_to_3d(self, selected_data: Dict) -> Dict:

        print("Projecting to 3D...")

        W = self.pca.components_.T

        return {
            'video_mu': self.pca.transform(selected_data['video_mu']),
            'motion_mu': self.pca.transform(selected_data['motion_mu']),
            'video_sigma': np.array([W.T @ s @ W for s in selected_data['video_sigma']]),
            'motion_sigma': np.array([W.T @ s @ W for s in selected_data['motion_sigma']]),
            'labels': selected_data['labels'],
            'sample_type': selected_data['sample_type'],
            'confidences': selected_data['confidences'],
        }

    def create_ellipsoid_mesh(
        self, center: np.ndarray, sigma: np.ndarray,
        n_points: int = 20, scale: float = 1.0
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:

        eigenvalues, eigenvectors = np.linalg.eigh(sigma)
        eigenvalues = np.maximum(eigenvalues, 1e-8)

        u = np.linspace(0, 2 * np.pi, n_points)
        v = np.linspace(0, np.pi, n_points)

        x = np.outer(np.cos(u), np.sin(v))
        y = np.outer(np.sin(u), np.sin(v))
        z = np.outer(np.ones_like(u), np.cos(v))

        sphere = np.stack([x, y, z], axis=-1).reshape(-1, 3)
        scales = np.sqrt(eigenvalues) * scale
        transformed = (sphere * scales) @ eigenvectors.T + center

        return tuple(transformed.reshape(x.shape + (3,))[..., i] for i in range(3))

    def create_background_sphere(self, radius: float = 1.0, n_points: int = 30):

        u = np.linspace(0, 2 * np.pi, n_points)
        v = np.linspace(0, np.pi, n_points)

        x = radius * np.outer(np.cos(u), np.sin(v))
        y = radius * np.outer(np.sin(u), np.sin(v))
        z = radius * np.outer(np.ones_like(u), np.cos(v))

        return x, y, z

    def sample_gaussian_points(self, mu: np.ndarray, sigma: np.ndarray, n: int = 20):

        return np.random.multivariate_normal(mu, sigma + np.eye(3) * 1e-8, size=n)

    def create_figure(self, projected_data: Dict) -> go.Figure:

        print("Creating interactive visualization...")

        fig = go.Figure()


        all_mus = np.concatenate([projected_data['video_mu'], projected_data['motion_mu']])
        norm_scale = 0.7 / (np.abs(all_mus).max() + 1e-6)

        v_mu = projected_data['video_mu'] * norm_scale
        m_mu = projected_data['motion_mu'] * norm_scale
        v_sigma = projected_data['video_sigma'] * (norm_scale ** 2)
        m_sigma = projected_data['motion_sigma'] * (norm_scale ** 2)

        labels = projected_data['labels']
        stypes = projected_data['sample_type']
        confs = projected_data['confidences']


        bx, by, bz = self.create_background_sphere(1.0, 30)
        fig.add_trace(go.Surface(
            x=bx, y=by, z=bz,
            colorscale=[[0, 'rgba(200,200,200,0.02)'], [1, 'rgba(200,200,200,0.02)']],
            showscale=False, hoverinfo='skip', name='Latent Space'
        ))


        added_legends = set()

        for i, (vm, mm, vs, ms, lbl, st, cf) in enumerate(zip(
            v_mu, m_mu, v_sigma, m_sigma, labels, stypes, confs
        )):
            v_alpha = self.alphas['video']
            m_alpha = self.alphas['motion']
            v_color = self.colors[(lbl, 'video')].format(alpha=v_alpha)
            m_color = self.colors[(lbl, 'motion')].format(alpha=m_alpha)


            fig.add_trace(go.Scatter3d(
                x=[vm[0], mm[0]], y=[vm[1], mm[1]], z=[vm[2], mm[2]],
                mode='lines',
                line=dict(color='gray', width=1, dash='dash'),
                showlegend=False, hoverinfo='skip'
            ))


            vX, vY, vZ = self.create_ellipsoid_mesh(
                vm, vs, self.ellipsoid_resolution, self.ellipsoid_scale
            )
            legend_key_v = f'Class {lbl} Video'
            fig.add_trace(go.Surface(
                x=vX, y=vY, z=vZ,
                colorscale=[[0, v_color], [1, v_color]],
                showscale=False, opacity=v_alpha,
                showlegend=legend_key_v not in added_legends,
                legendgroup=legend_key_v, name=legend_key_v,
                hovertemplate=f'Video<br>Class: {lbl}<br>Type: {st}<br>Conf: {cf:.2%}<extra></extra>'
            ))
            added_legends.add(legend_key_v)


            mX, mY, mZ = self.create_ellipsoid_mesh(
                mm, ms, self.ellipsoid_resolution, self.ellipsoid_scale
            )
            legend_key_m = f'Class {lbl} Motion'
            fig.add_trace(go.Surface(
                x=mX, y=mY, z=mZ,
                colorscale=[[0, m_color], [1, m_color]],
                showscale=False, opacity=m_alpha,
                showlegend=legend_key_m not in added_legends,
                legendgroup=legend_key_m, name=legend_key_m,
                hovertemplate=f'Motion<br>Class: {lbl}<br>Type: {st}<br>Conf: {cf:.2%}<extra></extra>'
            ))
            added_legends.add(legend_key_m)


            vs_scaled = vs * (self.ellipsoid_scale ** 2)
            ms_scaled = ms * (self.ellipsoid_scale ** 2)
            v_samples = self.sample_gaussian_points(vm, vs_scaled, self.n_gaussian_samples)
            m_samples = self.sample_gaussian_points(mm, ms_scaled, self.n_gaussian_samples)

            fig.add_trace(go.Scatter3d(
                x=v_samples[:, 0], y=v_samples[:, 1], z=v_samples[:, 2],
                mode='markers',
                marker=dict(size=1, color=self.solid_colors[(lbl, 'video')]),
                showlegend=False, hoverinfo='skip'
            ))
            fig.add_trace(go.Scatter3d(
                x=m_samples[:, 0], y=m_samples[:, 1], z=m_samples[:, 2],
                mode='markers',
                marker=dict(size=1, color=self.solid_colors[(lbl, 'motion')]),
                showlegend=False, hoverinfo='skip'
            ))


            marker_sym = 'square' if st == 'typical' else 'diamond'
            for mu, modal, color in [(vm, 'Video', self.solid_colors[(lbl, 'video')]),
                                     (mm, 'Motion', self.solid_colors[(lbl, 'motion')])]:
                fig.add_trace(go.Scatter3d(
                    x=[mu[0]], y=[mu[1]], z=[mu[2]],
                    mode='markers',
                    marker=dict(size=5, color=color, symbol=marker_sym,
                               line=dict(color='white', width=1)),
                    showlegend=False,
                    hovertemplate=f'{modal}<br>Class: {lbl}<br>Type: {st}<br>Conf: {cf:.2%}<extra></extra>'
                ))


        fig.add_trace(go.Scatter3d(
            x=[None], y=[None], z=[None], mode='markers',
            marker=dict(size=8, color='gray', symbol='square'),
            name='Typical (■)', showlegend=True
        ))
        fig.add_trace(go.Scatter3d(
            x=[None], y=[None], z=[None], mode='markers',
            marker=dict(size=8, color='gray', symbol='diamond'),
            name='Boundary (◆)', showlegend=True
        ))
        fig.add_trace(go.Scatter3d(
            x=[None], y=[None], z=[None], mode='lines',
            line=dict(color='gray', width=2, dash='dash'),
            name='V-M Alignment', showlegend=True
        ))


        fig.update_layout(
            title=dict(
                text=(f'Dual-Modal Gaussian Manifolds<br>'
                      f'<sup>Ellipsoid Scale: {self.ellipsoid_scale}x | '
                      f'{len(labels)} sample pairs</sup>'),
                x=0.5, font=dict(size=18)
            ),
            scene=dict(
                xaxis_title='PC1',
                yaxis_title='PC2',
                zaxis_title='PC3',
                aspectmode='cube',
                camera=dict(eye=dict(x=1.5, y=1.5, z=1.2))
            ),
            legend=dict(x=1.02, y=0.5, bgcolor='rgba(255,255,255,0.9)'),
            width=1200, height=900,
            margin=dict(l=0, r=200, t=80, b=0)
        )

        return fig

    def run(self, save_html: Optional[str] = None, show: bool = True) -> go.Figure:


        self.load_model()
        data, labels = self.load_data('test')
        manifold_data = self.extract_manifolds(data, labels)
        filtered_data = self.filter_samples(manifold_data)
        self.fit_unified_pca(filtered_data)
        selected_data = self.select_representative_samples(filtered_data)
        projected_data = self.project_to_3d(selected_data)
        fig = self.create_figure(projected_data)

        if save_html:
            fig.write_html(save_html)
            print(f"Saved to {save_html}")

        if show:
            fig.show()

        return fig


def main():
    parser = argparse.ArgumentParser(description='Interactive Dual-Modal Visualization')
    parser.add_argument('--model_path', type=str,
                        default='student_model_multi_gpu/best_f1_score_0.8646_student.pt')
    parser.add_argument('--data_path', type=str, default='data/newdataset2.h5')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--confidence', type=float, default=0.9)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--ellipsoid_scale', type=float, default=2.0)
    parser.add_argument('--save_html', type=str, default='visual/dual_modal_interactive.html')
    parser.add_argument('--no_show', action='store_true')

    args = parser.parse_args()

    visualizer = InteractiveDualModalVisualizer(
        model_path=args.model_path,
        data_path=args.data_path,
        device=args.device,
        confidence_threshold=args.confidence,
        batch_size=args.batch_size,
        ellipsoid_scale=args.ellipsoid_scale,
    )

    visualizer.run(save_html=args.save_html, show=not args.no_show)


if __name__ == '__main__':
    main()
