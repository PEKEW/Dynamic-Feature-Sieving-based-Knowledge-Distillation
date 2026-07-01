

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import numpy as np
import torch
import torch.nn.functional as F
import h5py
from sklearn.decomposition import PCA
from scipy.spatial.distance import mahalanobis
import gc

from models.Student import StudentModel
from utils.Config import NetworkConfig


import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

import plotly.graph_objects as go

from typing import Dict, Tuple, Optional, List


class UltimateDualModalVisualizer:


    def __init__(
        self,
        model_path: str,
        data_path: str,
        device: str = 'cuda',

        confidence_threshold: float = 0.9,
        outlier_percentile: float = 5.0,
        max_intra_distance: float = None,
        select_strategy: str = 'balanced',
        n_typical: int = 3,
        n_boundary: int = 2,

        ellipsoid_mode: str = '3d',
        slice_plane: str = 'max_var',
        ellipsoid_scale: float = 3.0,
        n_gaussian_samples: int = 20,
        output_format: str = 'png',

        batch_size: int = 16,
    ):
        self.model_path = model_path
        self.data_path = data_path
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')


        self.confidence_threshold = confidence_threshold
        self.outlier_percentile = outlier_percentile
        self.max_intra_distance = max_intra_distance
        self.select_strategy = select_strategy
        self.n_typical = n_typical
        self.n_boundary = n_boundary


        self.ellipsoid_mode = ellipsoid_mode
        self.slice_plane = slice_plane
        self.ellipsoid_scale = ellipsoid_scale
        self.n_gaussian_samples = n_gaussian_samples
        self.output_format = output_format


        self.batch_size = batch_size


        self.colors = {
            (0, 'video'): '#0047AB',
            (0, 'motion'): '#00BFFF',
            (1, 'video'): '#8B0000',
            (1, 'motion'): '#FF6347',
        }
        self.colors_rgba = {
            (0, 'video'): 'rgba(0, 71, 171, {alpha})',
            (0, 'motion'): 'rgba(0, 191, 255, {alpha})',
            (1, 'video'): 'rgba(139, 0, 0, {alpha})',
            (1, 'motion'): 'rgba(255, 99, 71, {alpha})',
        }
        self.centroid_colors = {0: '#000080', 1: '#FF0000'}

        self.model = None
        self.config = None
        self.pca = None

    def load_model(self):
        print(f"Loading model...")
        self.config = NetworkConfig()
        self.model = StudentModel(self.config)

        checkpoint = torch.load(self.model_path, map_location=self.device, weights_only=False)
        state_dict = checkpoint.get('model_state_dict',
                    checkpoint.get('state_dict', checkpoint)) if isinstance(checkpoint, dict) else checkpoint
        state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}

        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()

        del checkpoint, state_dict
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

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
        n = len(labels)
        results = {k: [] for k in ['video_mu', 'video_L', 'motion_mu', 'motion_L',
                                   'predictions', 'confidences']}

        for i in range(0, n, self.batch_size):
            end = min(i + self.batch_size, n)
            batch = {'video': data['video'][i:end].to(self.device),
                    'motion': data['motion'][i:end].to(self.device)}

            out = self.model(batch)
            probs = F.softmax(out['prediction'], dim=-1)

            results['predictions'].append(probs.argmax(dim=-1).cpu().numpy())
            results['confidences'].append(probs.max(dim=-1).values.cpu().numpy())
            results['video_mu'].append(out['video_manifold'].mu.detach().cpu().numpy())
            results['video_L'].append(out['video_manifold'].L.detach().cpu().numpy())
            results['motion_mu'].append(out['motion_manifold'].mu.detach().cpu().numpy())
            results['motion_L'].append(out['motion_manifold'].L.detach().cpu().numpy())

            out['video_manifold'].clear_cache()
            out['motion_manifold'].clear_cache()
            del batch, out

            if (i // self.batch_size) % 5 == 0 and torch.cuda.is_available():
                torch.cuda.empty_cache()

        gc.collect()
        return {k: np.concatenate(v, axis=0) for k, v in results.items()} | {'labels': labels}

    def filter_samples(self, data: Dict) -> Dict:
        print("Filtering samples...")
        valid = (data['predictions'] == data['labels']) & (data['confidences'] > self.confidence_threshold)
        if valid.sum() < 10:
            valid = (data['predictions'] == data['labels']) & (data['confidences'] > 0.7)
            print(f"  Adjusted threshold, valid: {valid.sum()}")

        valid_idx = np.where(valid)[0]
        combined = np.concatenate([data['video_mu'][valid_idx], data['motion_mu'][valid_idx]], axis=1)

        filtered_idx = []
        for cls in [0, 1]:
            mask = data['labels'][valid_idx] == cls
            idx = valid_idx[mask]
            if len(idx) < 3:
                filtered_idx.extend(idx.tolist())
                continue

            mu = combined[mask]
            mean = mu.mean(axis=0)
            cov = np.cov(mu.T) + np.eye(mu.shape[1]) * 1e-6
            try:
                cov_inv = np.linalg.inv(cov)
                dists = np.array([mahalanobis(x, mean, cov_inv) for x in mu])
                thresh = np.percentile(dists, 100 - self.outlier_percentile)
                filtered_idx.extend(idx[dists <= thresh].tolist())
            except:
                filtered_idx.extend(idx.tolist())

        filtered_idx = np.array(filtered_idx)
        return {
            'video_mu': data['video_mu'][filtered_idx],
            'video_sigma': np.array([data['video_L'][i] @ data['video_L'][i].T for i in filtered_idx]),
            'motion_mu': data['motion_mu'][filtered_idx],
            'motion_sigma': np.array([data['motion_L'][i] @ data['motion_L'][i].T for i in filtered_idx]),
            'labels': data['labels'][filtered_idx],
            'confidences': data['confidences'][filtered_idx],
        }

    def fit_pca(self, data: Dict):
        print("Fitting unified PCA...")
        all_mu = np.concatenate([data['video_mu'], data['motion_mu']], axis=0)
        self.pca = PCA(n_components=3)
        self.pca.fit(all_mu)

    def select_samples(self, data: Dict) -> Dict:
        print(f"Selecting samples (strategy: {self.select_strategy})...")
        v3d = self.pca.transform(data['video_mu'])
        m3d = self.pca.transform(data['motion_mu'])
        comb = (v3d + m3d) / 2

        sel = {k: [] for k in ['video_mu', 'video_sigma', 'motion_mu', 'motion_sigma',
                               'labels', 'sample_type', 'confidences']}

        for cls in [0, 1]:
            mask = data['labels'] == cls
            idx = np.where(mask)[0]
            n = len(idx)

            if n < self.n_typical + self.n_boundary:
                indices, types = idx, ['typical'] * len(idx)
            else:
                center = comb[mask].mean(axis=0)
                dists = np.linalg.norm(comb[mask] - center, axis=1)


                if self.max_intra_distance is not None:
                    std = dists.std()
                    threshold = self.max_intra_distance * std
                    valid_mask = dists <= threshold
                    if valid_mask.sum() >= self.n_typical + self.n_boundary:
                        idx = idx[valid_mask]
                        dists = dists[valid_mask]
                        print(f"  Class {cls}: Filtered to {valid_mask.sum()} within {self.max_intra_distance}σ")


                if self.select_strategy == 'compact':
                    n_select = self.n_typical + self.n_boundary
                    indices = idx[np.argsort(dists)[:n_select]]
                    types = ['typical'] * len(indices)
                elif self.select_strategy == 'diverse':
                    n_bnd = min(self.n_boundary + 2, len(idx) - self.n_typical)
                    typ_idx = idx[np.argsort(dists)[:self.n_typical]]
                    bnd_idx = idx[np.argsort(dists)[-n_bnd:]]
                    indices = np.concatenate([typ_idx, bnd_idx])
                    types = ['typical'] * self.n_typical + ['boundary'] * n_bnd
                else:
                    typ_idx = idx[np.argsort(dists)[:self.n_typical]]
                    bnd_idx = idx[np.argsort(dists)[-self.n_boundary:]]
                    indices = np.concatenate([typ_idx, bnd_idx])
                    types = ['typical'] * self.n_typical + ['boundary'] * self.n_boundary

            for i, t in zip(indices, types):
                sel['video_mu'].append(data['video_mu'][i])
                sel['video_sigma'].append(data['video_sigma'][i])
                sel['motion_mu'].append(data['motion_mu'][i])
                sel['motion_sigma'].append(data['motion_sigma'][i])
                sel['labels'].append(data['labels'][i])
                sel['sample_type'].append(t)
                sel['confidences'].append(data['confidences'][i])

        for k in sel:
            if k != 'sample_type':
                sel[k] = np.array(sel[k])
        return sel

    def project_3d(self, data: Dict) -> Dict:
        print("Projecting to 3D...")
        W = self.pca.components_.T
        return {
            'video_mu': self.pca.transform(data['video_mu']),
            'motion_mu': self.pca.transform(data['motion_mu']),
            'video_sigma': np.array([W.T @ s @ W for s in data['video_sigma']]),
            'motion_sigma': np.array([W.T @ s @ W for s in data['motion_sigma']]),
            'labels': data['labels'],
            'sample_type': data['sample_type'],
            'confidences': data['confidences'],
        }

    def compute_stats(self, data: Dict) -> Dict:
        stats = {}
        for cls in [0, 1]:
            mask = data['labels'] == cls
            v_mu = data['video_mu'][mask]
            m_mu = data['motion_mu'][mask]
            comb_cent = ((v_mu.mean(axis=0) + m_mu.mean(axis=0)) / 2)
            all_pts = np.concatenate([v_mu, m_mu], axis=0)
            stats[cls] = {
                'combined_centroid': comb_cent,
                'class_cov': np.cov(all_pts.T) + np.eye(3) * 1e-6,
            }
        stats['inter_class_distance'] = np.linalg.norm(
            stats[0]['combined_centroid'] - stats[1]['combined_centroid']
        )
        return stats


    def create_ellipsoid_surface(self, center, sigma, n_points=25, scale=1.0):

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

    def create_ellipse_slice_2d(self, center, sigma, plane='xy', n_points=100, scale=1.0):

        if plane == 'max_var':
            eigenvalues, eigenvectors = np.linalg.eigh(sigma)
            sorted_idx = np.argsort(eigenvalues)[::-1]
            v1 = eigenvectors[:, sorted_idx[0]]
            v2 = eigenvectors[:, sorted_idx[1]]
            e1 = np.sqrt(eigenvalues[sorted_idx[0]]) * scale
            e2 = np.sqrt(eigenvalues[sorted_idx[1]]) * scale
            theta = np.linspace(0, 2 * np.pi, n_points)
            circle = np.stack([np.cos(theta), np.sin(theta)], axis=1)
            return center + circle[:, 0:1] * e1 * v1 + circle[:, 1:2] * e2 * v2


        plane_map = {'xy': ([0,1], 2), 'xz': ([0,2], 1), 'yz': ([1,2], 0)}
        idx2d, idx_fixed = plane_map[plane]

        sigma_2d = sigma[np.ix_(idx2d, idx2d)]
        center_2d = center[idx2d]
        fixed_coord = center[idx_fixed]

        eigenvalues, eigenvectors = np.linalg.eigh(sigma_2d)
        eigenvalues = np.maximum(eigenvalues, 1e-8)

        theta = np.linspace(0, 2 * np.pi, n_points)
        circle = np.stack([np.cos(theta), np.sin(theta)], axis=1)
        scales = np.sqrt(eigenvalues) * scale
        ellipse_2d = (circle * scales) @ eigenvectors.T + center_2d

        points_3d = np.zeros((n_points, 3))
        points_3d[:, idx2d] = ellipse_2d
        points_3d[:, idx_fixed] = fixed_coord
        return points_3d

    def sample_gaussian(self, mu, sigma, n=20):
        return np.random.multivariate_normal(mu, sigma + np.eye(3) * 1e-8, size=n)


    def render_matplotlib(self, data: Dict, stats: Dict, save_path: str, show: bool):
        print(f"Rendering with Matplotlib (mode: {self.ellipsoid_mode})...")

        fig = plt.figure(figsize=(16, 14))
        ax = fig.add_subplot(111, projection='3d')


        all_mu = np.concatenate([data['video_mu'], data['motion_mu']])
        scale = 0.6 / (np.abs(all_mu).max() + 1e-6)

        v_mu = data['video_mu'] * scale
        m_mu = data['motion_mu'] * scale
        v_sigma = data['video_sigma'] * (scale ** 2)
        m_sigma = data['motion_sigma'] * (scale ** 2)

        labels = data['labels']
        stypes = data['sample_type']


        u = np.linspace(0, 2 * np.pi, 30)
        v = np.linspace(0, np.pi, 30)
        x = np.outer(np.cos(u), np.sin(v))
        y = np.outer(np.sin(u), np.sin(v))
        z = np.outer(np.ones_like(u), np.cos(v))
        ax.plot_surface(x, y, z, color='lightgray', alpha=0.02, linewidth=0)


        for cls in [0, 1]:
            cent = stats[cls]['combined_centroid'] * scale
            cov = stats[cls]['class_cov'] * (scale ** 2)
            bX, bY, bZ = self.create_ellipsoid_surface(cent, cov, 25, 2.0)
            ax.plot_surface(bX, bY, bZ, color=self.centroid_colors[cls],
                          alpha=0.03, linewidth=0, zorder=0)


        for vm, mm, vs, ms, lbl, st in zip(v_mu, m_mu, v_sigma, m_sigma, labels, stypes):
            v_color = self.colors[(lbl, 'video')]
            m_color = self.colors[(lbl, 'motion')]


            ax.plot([vm[0], mm[0]], [vm[1], mm[1]], [vm[2], mm[2]],
                   color='gray', linestyle=':', linewidth=1.0, alpha=0.6, zorder=1)

            if self.ellipsoid_mode == '2d':

                v_pts = self.create_ellipse_slice_2d(vm, vs, self.slice_plane, 100, self.ellipsoid_scale)
                ax.plot(v_pts[:, 0], v_pts[:, 1], v_pts[:, 2],
                       color=v_color, linewidth=2.5, alpha=0.8, zorder=3)
                ax.plot_trisurf(v_pts[:, 0], v_pts[:, 1], v_pts[:, 2],
                               color=v_color, alpha=0.15, linewidth=0, zorder=2)


                m_pts = self.create_ellipse_slice_2d(mm, ms, self.slice_plane, 100, self.ellipsoid_scale)
                ax.plot(m_pts[:, 0], m_pts[:, 1], m_pts[:, 2],
                       color=m_color, linewidth=2.0, alpha=0.7, linestyle='--', zorder=3)

            else:

                vX, vY, vZ = self.create_ellipsoid_surface(vm, vs, 20, self.ellipsoid_scale)
                ax.plot_surface(vX, vY, vZ, color=v_color, alpha=0.35, linewidth=0, zorder=2)


                for plane in ['xy', 'xz', 'yz']:
                    circ = self.create_ellipse_slice_2d(mm, ms, plane, 50, self.ellipsoid_scale)
                    ax.plot(circ[:, 0], circ[:, 1], circ[:, 2],
                           color=m_color, linewidth=1.2, alpha=0.6, zorder=3)


            vs_sc = vs * (self.ellipsoid_scale ** 2)
            ms_sc = ms * (self.ellipsoid_scale ** 2)
            v_samp = self.sample_gaussian(vm, vs_sc, self.n_gaussian_samples)
            m_samp = self.sample_gaussian(mm, ms_sc, self.n_gaussian_samples)

            ax.scatter(v_samp[:, 0], v_samp[:, 1], v_samp[:, 2],
                      c=v_color, s=2, alpha=0.5, marker='.', zorder=4)
            ax.scatter(m_samp[:, 0], m_samp[:, 1], m_samp[:, 2],
                      c=m_color, s=2, alpha=0.4, marker='x', zorder=4)


            marker = 's' if st == 'typical' else 'd'
            size = 60 if st == 'typical' else 50
            ax.scatter([vm[0]], [vm[1]], [vm[2]], c=v_color, s=size, alpha=1.0,
                      marker=marker, edgecolors='white', linewidths=1.0, zorder=6)
            ax.scatter([mm[0]], [mm[1]], [mm[2]], c=m_color, s=size, alpha=1.0,
                      marker=marker, edgecolors='black', linewidths=1.0, zorder=6)


        for cls in [0, 1]:
            cent = stats[cls]['combined_centroid'] * scale
            ax.scatter([cent[0]], [cent[1]], [cent[2]], c=self.centroid_colors[cls],
                      s=300, alpha=0.9, marker='*', edgecolors='white', linewidths=1.5, zorder=10)


        c0 = stats[0]['combined_centroid'] * scale
        c1 = stats[1]['combined_centroid'] * scale
        ax.plot([c0[0], c1[0]], [c0[1], c1[1]], [c0[2], c1[2]],
               color='black', linewidth=2.5, alpha=0.8, zorder=9)


        ax.set_xlabel('PC1', fontsize=12, labelpad=10)
        ax.set_ylabel('PC2', fontsize=12, labelpad=10)
        ax.set_zlabel('PC3', fontsize=12, labelpad=10)

        mode_desc = f"2D Slices ({self.slice_plane})" if self.ellipsoid_mode == '2d' else "3D Ellipsoids"
        title = f'Dual-Modal Gaussian Manifolds\n{mode_desc} | {self.select_strategy.capitalize()} | Scale: {self.ellipsoid_scale}x'
        ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
        ax.set_box_aspect([1, 1, 1])


        legend_elements = [
            Patch(facecolor=self.colors[(0, 'video')], alpha=0.6, label='Class 0 Video'),
            Line2D([0], [0], color=self.colors[(0, 'motion')], linewidth=2, label='Class 0 Motion'),
            Patch(facecolor=self.colors[(1, 'video')], alpha=0.6, label='Class 1 Video'),
            Line2D([0], [0], color=self.colors[(1, 'motion')], linewidth=2, label='Class 1 Motion'),
            Line2D([0], [0], marker='*', color='w', markerfacecolor='gray', markersize=15, label='Centroid'),
            Line2D([0], [0], marker='s', color='w', markerfacecolor='gray', markersize=10, label='Typical'),
            Line2D([0], [0], marker='d', color='w', markerfacecolor='gray', markersize=10, label='Boundary'),
        ]
        ax.legend(handles=legend_elements, loc='upper left', fontsize=9, framealpha=0.95)

        ax.view_init(elev=25, azim=45)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
            print(f"Saved to {save_path}")

        if show:
            plt.show()

        plt.close()


    def render_plotly(self, data: Dict, stats: Dict, save_path: str, show: bool):
        print(f"Rendering with Plotly (mode: {self.ellipsoid_mode})...")

        fig = go.Figure()


        all_mu = np.concatenate([data['video_mu'], data['motion_mu']])
        scale = 0.6 / (np.abs(all_mu).max() + 1e-6)

        v_mu = data['video_mu'] * scale
        m_mu = data['motion_mu'] * scale
        v_sigma = data['video_sigma'] * (scale ** 2)
        m_sigma = data['motion_sigma'] * (scale ** 2)

        labels = data['labels']
        stypes = data['sample_type']
        confs = data['confidences']


        bx, by, bz = self.create_ellipsoid_surface(np.zeros(3), np.eye(3), 30, 1.0)
        fig.add_trace(go.Surface(
            x=bx, y=by, z=bz,
            colorscale=[[0, 'rgba(200,200,200,0.02)'], [1, 'rgba(200,200,200,0.02)']],
            showscale=False, hoverinfo='skip', name='Latent Space'
        ))


        for cls in [0, 1]:
            cent = stats[cls]['combined_centroid'] * scale
            cov = stats[cls]['class_cov'] * (scale ** 2)
            bX, bY, bZ = self.create_ellipsoid_surface(cent, cov, 25, 2.0)
            fig.add_trace(go.Surface(
                x=bX, y=bY, z=bZ,
                colorscale=[[0, self.colors_rgba[(cls, 'video')].format(alpha=0.05)],
                           [1, self.colors_rgba[(cls, 'video')].format(alpha=0.05)]],
                showscale=False, opacity=0.05, hoverinfo='skip'
            ))

        added_legends = set()

        for i, (vm, mm, vs, ms, lbl, st, cf) in enumerate(zip(
            v_mu, m_mu, v_sigma, m_sigma, labels, stypes, confs
        )):
            v_color = self.colors[(lbl, 'video')]
            m_color = self.colors[(lbl, 'motion')]


            fig.add_trace(go.Scatter3d(
                x=[vm[0], mm[0]], y=[vm[1], mm[1]], z=[vm[2], mm[2]],
                mode='lines', line=dict(color='gray', width=1, dash='dot'),
                showlegend=False, hoverinfo='skip'
            ))

            if self.ellipsoid_mode == '2d':

                v_pts = self.create_ellipse_slice_2d(vm, vs, self.slice_plane, 100, self.ellipsoid_scale)
                legend_key = f'Class {lbl} Video'
                fig.add_trace(go.Scatter3d(
                    x=v_pts[:, 0], y=v_pts[:, 1], z=v_pts[:, 2],
                    mode='lines', line=dict(color=v_color, width=4),
                    showlegend=legend_key not in added_legends,
                    legendgroup=legend_key, name=legend_key,
                    hovertemplate=f'Video<br>Class: {lbl}<br>Conf: {cf:.1%}<extra></extra>'
                ))
                added_legends.add(legend_key)


                m_pts = self.create_ellipse_slice_2d(mm, ms, self.slice_plane, 100, self.ellipsoid_scale)
                legend_key_m = f'Class {lbl} Motion'
                fig.add_trace(go.Scatter3d(
                    x=m_pts[:, 0], y=m_pts[:, 1], z=m_pts[:, 2],
                    mode='lines', line=dict(color=m_color, width=3, dash='dash'),
                    showlegend=legend_key_m not in added_legends,
                    legendgroup=legend_key_m, name=legend_key_m,
                    hovertemplate=f'Motion<br>Class: {lbl}<br>Conf: {cf:.1%}<extra></extra>'
                ))
                added_legends.add(legend_key_m)

            else:

                vX, vY, vZ = self.create_ellipsoid_surface(vm, vs, 20, self.ellipsoid_scale)
                legend_key = f'Class {lbl} Video'
                fig.add_trace(go.Surface(
                    x=vX, y=vY, z=vZ,
                    colorscale=[[0, self.colors_rgba[(lbl, 'video')].format(alpha=0.35)],
                               [1, self.colors_rgba[(lbl, 'video')].format(alpha=0.35)]],
                    showscale=False, opacity=0.35,
                    showlegend=legend_key not in added_legends,
                    legendgroup=legend_key, name=legend_key,
                    hovertemplate=f'Video<br>Class: {lbl}<br>Conf: {cf:.1%}<extra></extra>'
                ))
                added_legends.add(legend_key)


                legend_key_m = f'Class {lbl} Motion'
                for plane_idx, plane in enumerate(['xy', 'xz', 'yz']):
                    circ = self.create_ellipse_slice_2d(mm, ms, plane, 50, self.ellipsoid_scale)
                    fig.add_trace(go.Scatter3d(
                        x=circ[:, 0], y=circ[:, 1], z=circ[:, 2],
                        mode='lines', line=dict(color=m_color, width=2),
                        showlegend=(plane_idx == 0 and legend_key_m not in added_legends),
                        legendgroup=legend_key_m, name=legend_key_m if plane_idx == 0 else None,
                        hoverinfo='skip'
                    ))
                if legend_key_m not in added_legends:
                    added_legends.add(legend_key_m)


            vs_sc = vs * (self.ellipsoid_scale ** 2)
            ms_sc = ms * (self.ellipsoid_scale ** 2)
            v_samp = self.sample_gaussian(vm, vs_sc, self.n_gaussian_samples)
            m_samp = self.sample_gaussian(mm, ms_sc, self.n_gaussian_samples)

            fig.add_trace(go.Scatter3d(
                x=v_samp[:, 0], y=v_samp[:, 1], z=v_samp[:, 2],
                mode='markers', marker=dict(size=1.5, color=v_color),
                showlegend=False, hoverinfo='skip'
            ))
            fig.add_trace(go.Scatter3d(
                x=m_samp[:, 0], y=m_samp[:, 1], z=m_samp[:, 2],
                mode='markers', marker=dict(size=1.5, color=m_color, symbol='x'),
                showlegend=False, hoverinfo='skip'
            ))


            sym = 'square' if st == 'typical' else 'diamond'
            sz = 7 if st == 'typical' else 6
            for mu, col in [(vm, v_color), (mm, m_color)]:
                fig.add_trace(go.Scatter3d(
                    x=[mu[0]], y=[mu[1]], z=[mu[2]],
                    mode='markers',
                    marker=dict(size=sz, color=col, symbol=sym, line=dict(color='white', width=1)),
                    showlegend=False, hoverinfo='skip'
                ))


        for cls in [0, 1]:
            cent = stats[cls]['combined_centroid'] * scale
            fig.add_trace(go.Scatter3d(
                x=[cent[0]], y=[cent[1]], z=[cent[2]],
                mode='markers',
                marker=dict(size=15, color=self.centroid_colors[cls], symbol='diamond',
                           line=dict(color='white', width=2)),
                name=f'Class {cls} Centroid'
            ))


        c0 = stats[0]['combined_centroid'] * scale
        c1 = stats[1]['combined_centroid'] * scale
        fig.add_trace(go.Scatter3d(
            x=[c0[0], c1[0]], y=[c0[1], c1[1]], z=[c0[2], c1[2]],
            mode='lines', line=dict(color='black', width=4),
            name='Inter-class Dist'
        ))


        fig.add_trace(go.Scatter3d(
            x=[None], y=[None], z=[None], mode='markers',
            marker=dict(size=10, color='gray', symbol='square'),
            name='Typical'
        ))
        fig.add_trace(go.Scatter3d(
            x=[None], y=[None], z=[None], mode='markers',
            marker=dict(size=10, color='gray', symbol='diamond'),
            name='Boundary'
        ))


        mode_desc = f"2D Slices ({self.slice_plane})" if self.ellipsoid_mode == '2d' else "3D Ellipsoids"
        fig.update_layout(
            title=dict(
                text=f'Dual-Modal Gaussian Manifolds<br><sup>{mode_desc} | {self.select_strategy.capitalize()}</sup>',
                x=0.5, font=dict(size=16)
            ),
            scene=dict(
                xaxis_title='PC1', yaxis_title='PC2', zaxis_title='PC3',
                aspectmode='cube',
                camera=dict(eye=dict(x=1.5, y=1.5, z=1.2))
            ),
            legend=dict(x=1.02, y=0.5, bgcolor='rgba(255,255,255,0.95)'),
            width=1400, height=1000,
            margin=dict(l=0, r=250, t=80, b=0)
        )

        if save_path:
            fig.write_html(save_path)
            print(f"Saved to {save_path}")

        if show:
            fig.show()


    def run(self, save_path: str, show: bool = True):
        self.load_model()
        data, labels = self.load_data('test')
        manifold_data = self.extract_manifolds(data, labels)
        filtered = self.filter_samples(manifold_data)
        self.fit_pca(filtered)
        selected = self.select_samples(filtered)
        projected = self.project_3d(selected)
        stats = self.compute_stats(projected)

        if self.output_format == 'png':
            self.render_matplotlib(projected, stats, save_path, show)
        else:
            self.render_plotly(projected, stats, save_path, show)


def main():
    parser = argparse.ArgumentParser(
        description='Ultimate Dual-Modal Gaussian Manifold Visualization',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # 2D slices, compact strategy, HTML output
  python visualize_dual_modal_ultimate.py --output_format html --ellipsoid_mode 2d --slice_plane max_var --select_strategy compact

  # 3D ellipsoids, diverse strategy, PNG output
  python visualize_dual_modal_ultimate.py --output_format png --ellipsoid_mode 3d --select_strategy diverse

  # Maximum filtering (very tight clusters)
  python visualize_dual_modal_ultimate.py --max_intra_distance 1.5 --confidence 0.95 --outlier_pct 10 --select_strategy compact
        """
    )


    parser.add_argument('--model_path', type=str,
                        default='student_model_multi_gpu/best_f1_score_0.8646_student.pt')
    parser.add_argument('--data_path', type=str, default='data/newdataset2.h5')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--batch_size', type=int, default=16)


    parser.add_argument('--confidence', type=float, default=0.9,
                        help='Confidence threshold (higher = tighter)')
    parser.add_argument('--outlier_pct', type=float, default=5.0,
                        help='Outlier removal percentage (higher = tighter)')
    parser.add_argument('--max_intra_distance', type=float, default=None,
                        help='Max intra-class distance in std (e.g., 2.0)')
    parser.add_argument('--select_strategy', type=str, default='balanced',
                        choices=['compact', 'diverse', 'balanced'],
                        help='Sample selection strategy')
    parser.add_argument('--n_typical', type=int, default=3)
    parser.add_argument('--n_boundary', type=int, default=2)


    parser.add_argument('--output_format', type=str, default='png',
                        choices=['png', 'html'],
                        help='Output format')
    parser.add_argument('--ellipsoid_mode', type=str, default='3d',
                        choices=['3d', '2d'],
                        help='3D ellipsoids or 2D slices')
    parser.add_argument('--slice_plane', type=str, default='max_var',
                        choices=['xy', 'xz', 'yz', 'max_var'],
                        help='Slice plane for 2D mode')
    parser.add_argument('--ellipsoid_scale', type=float, default=3.0)


    parser.add_argument('--save_path', type=str, default=None,
                        help='Output path (auto-generated if not specified)')
    parser.add_argument('--no_show', action='store_true')

    args = parser.parse_args()


    if args.save_path is None:
        ext = 'html' if args.output_format == 'html' else 'png'
        mode = '2d' if args.ellipsoid_mode == '2d' else '3d'
        args.save_path = f'visual/dual_modal_{mode}_{args.select_strategy}.{ext}'

    print("\n" + "="*70)
    print("ULTIMATE DUAL-MODAL VISUALIZATION")
    print("="*70)
    print(f"Output: {args.output_format.upper()} → {args.save_path}")
    print(f"Mode: {args.ellipsoid_mode.upper()}", end='')
    if args.ellipsoid_mode == '2d':
        print(f" ({args.slice_plane} plane)")
    else:
        print()
    print(f"Strategy: {args.select_strategy.capitalize()}")
    print(f"Filtering: conf>{args.confidence}, outlier<{args.outlier_pct}%", end='')
    if args.max_intra_distance:
        print(f", max_dist<{args.max_intra_distance}σ")
    else:
        print()
    print(f"Samples: {args.n_typical} typical + {args.n_boundary} boundary per class")
    print("="*70 + "\n")

    viz = UltimateDualModalVisualizer(
        model_path=args.model_path,
        data_path=args.data_path,
        device=args.device,
        batch_size=args.batch_size,
        confidence_threshold=args.confidence,
        outlier_percentile=args.outlier_pct,
        max_intra_distance=args.max_intra_distance,
        select_strategy=args.select_strategy,
        n_typical=args.n_typical,
        n_boundary=args.n_boundary,
        output_format=args.output_format,
        ellipsoid_mode=args.ellipsoid_mode,
        slice_plane=args.slice_plane,
        ellipsoid_scale=args.ellipsoid_scale,
    )

    viz.run(save_path=args.save_path, show=not args.no_show)


if __name__ == '__main__':
    main()
