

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


class InteractiveDualModalV2:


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
        ellipsoid_scale: float = 3.0,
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
            (0, 'video'): 'rgba(0, 71, 171, {alpha})',
            (0, 'motion'): 'rgba(0, 191, 255, {alpha})',
            (1, 'video'): 'rgba(139, 0, 0, {alpha})',
            (1, 'motion'): 'rgba(255, 99, 71, {alpha})',
        }

        self.solid_colors = {
            (0, 'video'): '#0047AB',
            (0, 'motion'): '#00BFFF',
            (1, 'video'): '#8B0000',
            (1, 'motion'): '#FF6347',
        }

        self.centroid_colors = {
            0: '#000080',
            1: '#FF0000',
        }

        self.model = None
        self.config = None
        self.pca = None

    def load_model(self) -> None:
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
        print(f"Loading data...")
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
        print("Filtering...")
        valid = (data['predictions'] == data['labels']) & (data['confidences'] > self.confidence_threshold)
        if valid.sum() < 10:
            valid = (data['predictions'] == data['labels']) & (data['confidences'] > 0.7)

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

    def fit_pca(self, data: Dict) -> None:
        print("Fitting PCA...")
        all_mu = np.concatenate([data['video_mu'], data['motion_mu']], axis=0)
        self.pca = PCA(n_components=3)
        self.pca.fit(all_mu)
        print(f"  Explained: {self.pca.explained_variance_ratio_.sum():.2%}")

    def select_samples(self, data: Dict) -> Dict:
        print("Selecting samples...")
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

            v_cent = v_mu.mean(axis=0)
            m_cent = m_mu.mean(axis=0)
            comb_cent = (v_cent + m_cent) / 2

            all_pts = np.concatenate([v_mu, m_mu], axis=0)
            class_cov = np.cov(all_pts.T) + np.eye(3) * 1e-6

            stats[cls] = {
                'video_centroid': v_cent,
                'motion_centroid': m_cent,
                'combined_centroid': comb_cent,
                'class_cov': class_cov,
                'video_spread': np.linalg.norm(v_mu - v_cent, axis=1).mean(),
                'motion_spread': np.linalg.norm(m_mu - m_cent, axis=1).mean(),
                'vm_alignment': np.linalg.norm(v_mu - m_mu, axis=1).mean(),
            }

        stats['inter_class_distance'] = np.linalg.norm(
            stats[0]['combined_centroid'] - stats[1]['combined_centroid']
        )
        return stats

    def create_ellipsoid(self, center, sigma, n=20, scale=1.0):
        eigenvalues, eigenvectors = np.linalg.eigh(sigma)
        eigenvalues = np.maximum(eigenvalues, 1e-8)

        u = np.linspace(0, 2 * np.pi, n)
        v = np.linspace(0, np.pi, n)
        x = np.outer(np.cos(u), np.sin(v))
        y = np.outer(np.sin(u), np.sin(v))
        z = np.outer(np.ones_like(u), np.cos(v))

        sphere = np.stack([x, y, z], axis=-1).reshape(-1, 3)
        scales = np.sqrt(eigenvalues) * scale
        transformed = (sphere * scales) @ eigenvectors.T + center

        return tuple(transformed.reshape(x.shape + (3,))[..., i] for i in range(3))

    def create_wireframe_traces(self, center, sigma, n_circles=6, n_points=40, scale=1.0, color='blue'):
        eigenvalues, eigenvectors = np.linalg.eigh(sigma)
        eigenvalues = np.maximum(eigenvalues, 1e-8)
        scales = np.sqrt(eigenvalues) * scale

        traces = []


        for i in range(n_circles):
            phi = np.pi * (i + 1) / (n_circles + 1)
            theta = np.linspace(0, 2 * np.pi, n_points)

            pts = np.stack([
                np.sin(phi) * np.cos(theta),
                np.sin(phi) * np.sin(theta),
                np.cos(phi) * np.ones_like(theta)
            ], axis=1) * scales
            pts = pts @ eigenvectors.T + center

            traces.append(go.Scatter3d(
                x=pts[:, 0], y=pts[:, 1], z=pts[:, 2],
                mode='lines', line=dict(color=color, width=2),
                showlegend=False, hoverinfo='skip'
            ))


        for i in range(n_circles // 2):
            theta = np.pi * i / (n_circles // 2)
            phi = np.linspace(0, 2 * np.pi, n_points)

            pts = np.stack([
                np.sin(phi) * np.cos(theta),
                np.sin(phi) * np.sin(theta),
                np.cos(phi)
            ], axis=1) * scales
            pts = pts @ eigenvectors.T + center

            traces.append(go.Scatter3d(
                x=pts[:, 0], y=pts[:, 1], z=pts[:, 2],
                mode='lines', line=dict(color=color, width=2),
                showlegend=False, hoverinfo='skip'
            ))

        return traces

    def sample_gaussian(self, mu, sigma, n=20):
        return np.random.multivariate_normal(mu, sigma + np.eye(3) * 1e-8, size=n)

    def create_figure(self, data: Dict, stats: Dict) -> go.Figure:
        print("Creating figure...")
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


        bx, by, bz = self.create_ellipsoid(np.zeros(3), np.eye(3), n=30, scale=1.0)
        fig.add_trace(go.Surface(
            x=bx, y=by, z=bz,
            colorscale=[[0, 'rgba(200,200,200,0.02)'], [1, 'rgba(200,200,200,0.02)']],
            showscale=False, hoverinfo='skip', name='Latent Space'
        ))


        for cls in [0, 1]:
            cent = stats[cls]['combined_centroid'] * scale
            cov = stats[cls]['class_cov'] * (scale ** 2)
            bX, bY, bZ = self.create_ellipsoid(cent, cov, n=25, scale=2.0)
            fig.add_trace(go.Surface(
                x=bX, y=bY, z=bZ,
                colorscale=[[0, f'rgba({",".join(map(str, self._hex_to_rgb(self.centroid_colors[cls])))},0.05)'],
                           [1, f'rgba({",".join(map(str, self._hex_to_rgb(self.centroid_colors[cls])))},0.05)']],
                showscale=False, opacity=0.05,
                name=f'Class {cls} Boundary',
                hoverinfo='skip'
            ))


        added = set()

        for i, (vm, mm, vs, ms, lbl, st, cf) in enumerate(zip(
            v_mu, m_mu, v_sigma, m_sigma, labels, stypes, confs
        )):
            v_color = self.solid_colors[(lbl, 'video')]
            m_color = self.solid_colors[(lbl, 'motion')]


            fig.add_trace(go.Scatter3d(
                x=[vm[0], mm[0]], y=[vm[1], mm[1]], z=[vm[2], mm[2]],
                mode='lines', line=dict(color='gray', width=1, dash='dot'),
                showlegend=False, hoverinfo='skip'
            ))


            vX, vY, vZ = self.create_ellipsoid(vm, vs, self.ellipsoid_resolution, self.ellipsoid_scale)
            legend_key = f'Class {lbl} Video'
            fig.add_trace(go.Surface(
                x=vX, y=vY, z=vZ,
                colorscale=[[0, self.colors[(lbl, 'video')].format(alpha=0.35)],
                           [1, self.colors[(lbl, 'video')].format(alpha=0.35)]],
                showscale=False, opacity=0.35,
                showlegend=legend_key not in added,
                legendgroup=legend_key, name=legend_key,
                hovertemplate=f'Video<br>Class: {lbl}<br>Type: {st}<br>Conf: {cf:.1%}<extra></extra>'
            ))
            added.add(legend_key)


            legend_key_m = f'Class {lbl} Motion'
            wire_traces = self.create_wireframe_traces(
                mm, ms, n_circles=6, n_points=40, scale=self.ellipsoid_scale, color=m_color
            )
            for j, trace in enumerate(wire_traces):
                if j == 0 and legend_key_m not in added:
                    trace.showlegend = True
                    trace.legendgroup = legend_key_m
                    trace.name = legend_key_m
                    added.add(legend_key_m)
                fig.add_trace(trace)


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
            for mu, modal, col in [(vm, 'Video', v_color), (mm, 'Motion', m_color)]:
                fig.add_trace(go.Scatter3d(
                    x=[mu[0]], y=[mu[1]], z=[mu[2]],
                    mode='markers',
                    marker=dict(size=sz, color=col, symbol=sym,
                               line=dict(color='white' if modal == 'Video' else 'black', width=1)),
                    showlegend=False,
                    hovertemplate=f'{modal}<br>Class: {lbl}<br>Type: {st}<br>Conf: {cf:.1%}<extra></extra>'
                ))


        for cls in [0, 1]:
            cent = stats[cls]['combined_centroid'] * scale
            fig.add_trace(go.Scatter3d(
                x=[cent[0]], y=[cent[1]], z=[cent[2]],
                mode='markers',
                marker=dict(size=15, color=self.centroid_colors[cls], symbol='diamond',
                           line=dict(color='white', width=2)),
                name=f'Class {cls} Centroid',
                hovertemplate=f'Class {cls} Centroid<extra></extra>'
            ))


        c0 = stats[0]['combined_centroid'] * scale
        c1 = stats[1]['combined_centroid'] * scale
        fig.add_trace(go.Scatter3d(
            x=[c0[0], c1[0]], y=[c0[1], c1[1]], z=[c0[2], c1[2]],
            mode='lines', line=dict(color='black', width=4),
            name='Inter-class Dist',
            hovertemplate=f'd={stats["inter_class_distance"]*scale:.3f}<extra></extra>'
        ))


        fig.add_trace(go.Scatter3d(
            x=[None], y=[None], z=[None], mode='markers',
            marker=dict(size=10, color='gray', symbol='square'),
            name='Typical (■)'
        ))
        fig.add_trace(go.Scatter3d(
            x=[None], y=[None], z=[None], mode='markers',
            marker=dict(size=10, color='gray', symbol='diamond'),
            name='Boundary (◆)'
        ))


        stats_text = (
            f"<b>Statistics:</b><br>"
            f"Class 0: V-spread={stats[0]['video_spread']*scale:.3f}, M-spread={stats[0]['motion_spread']*scale:.3f}<br>"
            f"Class 1: V-spread={stats[1]['video_spread']*scale:.3f}, M-spread={stats[1]['motion_spread']*scale:.3f}<br>"
            f"Inter-class dist: {stats['inter_class_distance']*scale:.3f}"
        )

        fig.update_layout(
            title=dict(
                text=(f'Dual-Modal Gaussian Manifolds (Video:Solid | Motion:Wire)<br>'
                      f'<sup>Scale: {self.ellipsoid_scale}x | {len(labels)} pairs</sup>'),
                x=0.5, font=dict(size=16)
            ),
            scene=dict(
                xaxis_title='PC1', yaxis_title='PC2', zaxis_title='PC3',
                aspectmode='cube',
                camera=dict(eye=dict(x=1.5, y=1.5, z=1.2)),
                annotations=[dict(
                    x=0, y=0, z=-1.2,
                    text=stats_text,
                    showarrow=False,
                    font=dict(size=10),
                    bgcolor='rgba(255,255,255,0.8)'
                )]
            ),
            legend=dict(x=1.02, y=0.5, bgcolor='rgba(255,255,255,0.95)'),
            width=1400, height=1000,
            margin=dict(l=0, r=250, t=80, b=0)
        )

        return fig

    def _hex_to_rgb(self, hex_color: str) -> Tuple[int, int, int]:
        hex_color = hex_color.lstrip('#')
        return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))

    def run(self, save_html: Optional[str] = None, show: bool = True) -> go.Figure:
        self.load_model()
        data, labels = self.load_data('test')
        manifold_data = self.extract_manifolds(data, labels)
        filtered = self.filter_samples(manifold_data)
        self.fit_pca(filtered)
        selected = self.select_samples(filtered)
        projected = self.project_3d(selected)
        stats = self.compute_stats(projected)

        print("\n" + "="*50)
        print("STATISTICS")
        print("="*50)
        for cls in [0, 1]:
            print(f"Class {cls}: V={stats[cls]['video_spread']:.4f}, M={stats[cls]['motion_spread']:.4f}, VM={stats[cls]['vm_alignment']:.4f}")
        print(f"Inter-class: {stats['inter_class_distance']:.4f}")
        print("="*50 + "\n")

        fig = self.create_figure(projected, stats)

        if save_html:
            fig.write_html(save_html)
            print(f"Saved to {save_html}")

        if show:
            fig.show()

        return fig


def main():
    parser = argparse.ArgumentParser(description='Interactive Dual-Modal V2')
    parser.add_argument('--model_path', type=str,
                        default='student_model_multi_gpu/best_f1_score_0.8646_student.pt')
    parser.add_argument('--data_path', type=str, default='data/newdataset2.h5')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--confidence', type=float, default=0.9)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--ellipsoid_scale', type=float, default=3.0)
    parser.add_argument('--save_html', type=str, default='visual/dual_modal_v2_interactive.html')
    parser.add_argument('--no_show', action='store_true')

    args = parser.parse_args()

    viz = InteractiveDualModalV2(
        model_path=args.model_path,
        data_path=args.data_path,
        device=args.device,
        confidence_threshold=args.confidence,
        batch_size=args.batch_size,
        ellipsoid_scale=args.ellipsoid_scale,
    )

    viz.run(save_html=args.save_html, show=not args.no_show)


if __name__ == '__main__':
    main()
