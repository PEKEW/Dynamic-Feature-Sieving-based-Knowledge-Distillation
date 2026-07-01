

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F
import numpy as np
import h5py
from sklearn.decomposition import PCA
from scipy.spatial.distance import mahalanobis
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from typing import Dict, List, Tuple, Optional
import argparse
import gc

from models.Student import StudentModel
from utils.Config import NetworkConfig


class DualModalSliceVisualizer:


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
        ellipsoid_mode: str = '3d',
        slice_plane: str = 'xy',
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
        self.ellipsoid_mode = ellipsoid_mode
        self.slice_plane = slice_plane


        self.colors = {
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
                'combined_centroid': comb_cent,
                'class_cov': class_cov,
            }

        stats['inter_class_distance'] = np.linalg.norm(
            stats[0]['combined_centroid'] - stats[1]['combined_centroid']
        )
        return stats

    def create_ellipse_slice_2d(
        self,
        center: np.ndarray,
        sigma: np.ndarray,
        plane: str = 'xy',
        n_points: int = 100,
        scale: float = 1.0
    ) -> np.ndarray:


        if plane == 'xy':
            idx1, idx2, idx3 = 0, 1, 2
        elif plane == 'xz':
            idx1, idx2, idx3 = 0, 2, 1
        elif plane == 'yz':
            idx1, idx2, idx3 = 1, 2, 0
        else:
            eigenvalues, eigenvectors = np.linalg.eigh(sigma)

            sorted_idx = np.argsort(eigenvalues)[::-1]

            v1 = eigenvectors[:, sorted_idx[0]]
            v2 = eigenvectors[:, sorted_idx[1]]
            e1 = np.sqrt(eigenvalues[sorted_idx[0]]) * scale
            e2 = np.sqrt(eigenvalues[sorted_idx[1]]) * scale


            theta = np.linspace(0, 2 * np.pi, n_points)
            circle = np.stack([np.cos(theta), np.sin(theta)], axis=1)


            points_3d = center + circle[:, 0:1] * e1 * v1 + circle[:, 1:2] * e2 * v2
            return points_3d


        sigma_2d = sigma[[idx1, idx2]][:, [idx1, idx2]]
        center_2d = center[[idx1, idx2]]
        fixed_coord = center[idx3]


        eigenvalues, eigenvectors = np.linalg.eigh(sigma_2d)
        eigenvalues = np.maximum(eigenvalues, 1e-8)


        theta = np.linspace(0, 2 * np.pi, n_points)
        circle = np.stack([np.cos(theta), np.sin(theta)], axis=1)


        scales = np.sqrt(eigenvalues) * scale
        ellipse_2d = (circle * scales) @ eigenvectors.T + center_2d


        points_3d = np.zeros((n_points, 3))
        points_3d[:, idx1] = ellipse_2d[:, 0]
        points_3d[:, idx2] = ellipse_2d[:, 1]
        points_3d[:, idx3] = fixed_coord

        return points_3d

    def create_ellipsoid_surface(
        self,
        center: np.ndarray,
        sigma: np.ndarray,
        n_points: int = 25,
        scale: float = 1.0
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

    def sample_gaussian(self, mu: np.ndarray, sigma: np.ndarray, n: int = 20):
        return np.random.multivariate_normal(mu, sigma + np.eye(3) * 1e-8, size=n)

    def _draw_background_sphere(self, ax, radius: float = 1.0):
        u = np.linspace(0, 2 * np.pi, 30)
        v = np.linspace(0, np.pi, 30)

        x = radius * np.outer(np.cos(u), np.sin(v))
        y = radius * np.outer(np.sin(u), np.sin(v))
        z = radius * np.outer(np.ones_like(u), np.cos(v))

        ax.plot_surface(x, y, z, color='lightgray', alpha=0.02, linewidth=0)

    def plot_dual_modal(
        self,
        data: Dict,
        stats: Dict,
        save_path: Optional[str] = None,
        show: bool = True
    ) -> None:

        print(f"Creating visualization (mode: {self.ellipsoid_mode})...")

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


        self._draw_background_sphere(ax, 1.0)


        for cls in [0, 1]:
            cent = stats[cls]['combined_centroid'] * scale
            cov = stats[cls]['class_cov'] * (scale ** 2)
            bX, bY, bZ = self.create_ellipsoid_surface(cent, cov, n_points=25, scale=2.0)
            ax.plot_surface(bX, bY, bZ, color=self.centroid_colors[cls],
                          alpha=0.03, linewidth=0, zorder=0)


        for i, (vm, mm, vs, ms, lbl, st) in enumerate(zip(
            v_mu, m_mu, v_sigma, m_sigma, labels, stypes
        )):
            v_color = self.colors[(lbl, 'video')]
            m_color = self.colors[(lbl, 'motion')]


            ax.plot([vm[0], mm[0]], [vm[1], mm[1]], [vm[2], mm[2]],
                   color='gray', linestyle=':', linewidth=1.0, alpha=0.6, zorder=1)


            if self.ellipsoid_mode == '2d':

                v_ellipse = self.create_ellipse_slice_2d(
                    vm, vs, self.slice_plane, n_points=100, scale=self.ellipsoid_scale
                )
                ax.plot(v_ellipse[:, 0], v_ellipse[:, 1], v_ellipse[:, 2],
                       color=v_color, linewidth=2.5, alpha=0.8, zorder=3)

                ax.plot_trisurf(v_ellipse[:, 0], v_ellipse[:, 1], v_ellipse[:, 2],
                               color=v_color, alpha=0.15, linewidth=0, zorder=2)


                m_ellipse = self.create_ellipse_slice_2d(
                    mm, ms, self.slice_plane, n_points=100, scale=self.ellipsoid_scale
                )
                ax.plot(m_ellipse[:, 0], m_ellipse[:, 1], m_ellipse[:, 2],
                       color=m_color, linewidth=2.0, alpha=0.7, linestyle='--', zorder=3)

            else:

                vX, vY, vZ = self.create_ellipsoid_surface(
                    vm, vs, n_points=20, scale=self.ellipsoid_scale
                )
                ax.plot_surface(vX, vY, vZ, color=v_color, alpha=0.35,
                              linewidth=0, antialiased=True, zorder=2)


                for plane_idx, (i1, i2, i3) in enumerate([(0,1,2), (0,2,1), (1,2,0)]):
                    circle = self.create_ellipse_slice_2d(
                        mm, ms, ['xy', 'xz', 'yz'][plane_idx],
                        n_points=50, scale=self.ellipsoid_scale
                    )
                    ax.plot(circle[:, 0], circle[:, 1], circle[:, 2],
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
            ax.scatter([cent[0]], [cent[1]], [cent[2]],
                      c=self.centroid_colors[cls], s=300, alpha=0.9,
                      marker='*', edgecolors='white', linewidths=1.5, zorder=10)


        c0 = stats[0]['combined_centroid'] * scale
        c1 = stats[1]['combined_centroid'] * scale
        ax.plot([c0[0], c1[0]], [c0[1], c1[1]], [c0[2], c1[2]],
               color='black', linewidth=2.5, linestyle='-', alpha=0.8, zorder=9)


        ax.set_xlabel('PC1', fontsize=12, labelpad=10)
        ax.set_ylabel('PC2', fontsize=12, labelpad=10)
        ax.set_zlabel('PC3', fontsize=12, labelpad=10)

        mode_desc = f"2D Ellipse Slices ({self.slice_plane.upper()} plane)" if self.ellipsoid_mode == '2d' else "3D Ellipsoids"
        title = (f'Dual-Modal Gaussian Manifolds\n'
                f'{mode_desc} | Scale: {self.ellipsoid_scale}x')
        ax.set_title(title, fontsize=14, fontweight='bold', pad=20)

        ax.set_box_aspect([1, 1, 1])


        legend_elements = [
            Patch(facecolor=self.colors[(0, 'video')], alpha=0.6, label='Class 0 Video'),
            Line2D([0], [0], color=self.colors[(0, 'motion')], linewidth=2,
                   linestyle='--' if self.ellipsoid_mode == '2d' else '-',
                   label='Class 0 Motion'),
            Patch(facecolor=self.colors[(1, 'video')], alpha=0.6, label='Class 1 Video'),
            Line2D([0], [0], color=self.colors[(1, 'motion')], linewidth=2,
                   linestyle='--' if self.ellipsoid_mode == '2d' else '-',
                   label='Class 1 Motion'),
            Line2D([0], [0], marker='*', color='w', markerfacecolor='gray',
                   markersize=15, label='Class Centroid'),
            Line2D([0], [0], marker='s', color='w', markerfacecolor='gray',
                   markersize=10, label='Typical'),
            Line2D([0], [0], marker='d', color='w', markerfacecolor='gray',
                   markersize=10, label='Boundary'),
        ]

        ax.legend(handles=legend_elements, loc='upper left', fontsize=9,
                 framealpha=0.95, ncol=1)

        ax.view_init(elev=25, azim=45)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight',
                       facecolor='white', edgecolor='none')
            print(f"Saved to {save_path}")

        if show:
            plt.show()

        plt.close()

    def run(self, save_path: Optional[str] = None, show: bool = True) -> None:
        self.load_model()
        data, labels = self.load_data('test')
        manifold_data = self.extract_manifolds(data, labels)
        filtered = self.filter_samples(manifold_data)
        self.fit_pca(filtered)
        selected = self.select_samples(filtered)
        projected = self.project_3d(selected)
        stats = self.compute_stats(projected)
        self.plot_dual_modal(projected, stats, save_path=save_path, show=show)


def main():
    parser = argparse.ArgumentParser(description='Dual-Modal Visualization with 2D Slice Option')
    parser.add_argument('--model_path', type=str,
                        default='student_model_multi_gpu/best_f1_score_0.8646_student.pt')
    parser.add_argument('--data_path', type=str, default='data/newdataset2.h5')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--confidence', type=float, default=0.9)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--ellipsoid_scale', type=float, default=3.0)
    parser.add_argument('--n_typical', type=int, default=3)
    parser.add_argument('--n_boundary', type=int, default=2)


    parser.add_argument('--ellipsoid_mode', type=str, default='3d',
                        choices=['3d', '2d'],
                        help='Visualization mode:\n'
                             '  3d: Full 3D ellipsoids (default)\n'
                             '  2d: 2D ellipse slices in 3D space (cleaner)')
    parser.add_argument('--slice_plane', type=str, default='xy',
                        choices=['xy', 'xz', 'yz', 'max_var'],
                        help='Slice plane for 2d mode:\n'
                             '  xy: XY plane (Z fixed)\n'
                             '  xz: XZ plane (Y fixed)\n'
                             '  yz: YZ plane (X fixed)\n'
                             '  max_var: Maximum variance plane (recommended)')

    parser.add_argument('--save_path', type=str, default='visual/dual_modal_slice.png')
    parser.add_argument('--no_show', action='store_true')

    args = parser.parse_args()

    print("\n" + "="*60)
    print("VISUALIZATION CONFIGURATION")
    print("="*60)
    print(f"Ellipsoid mode: {args.ellipsoid_mode.upper()}")
    if args.ellipsoid_mode == '2d':
        print(f"Slice plane: {args.slice_plane.upper()}")
    print(f"Scale: {args.ellipsoid_scale}x")
    print(f"Samples: {args.n_typical} typical + {args.n_boundary} boundary per class")
    print("="*60 + "\n")

    visualizer = DualModalSliceVisualizer(
        model_path=args.model_path,
        data_path=args.data_path,
        device=args.device,
        confidence_threshold=args.confidence,
        batch_size=args.batch_size,
        ellipsoid_scale=args.ellipsoid_scale,
        n_typical=args.n_typical,
        n_boundary=args.n_boundary,
        ellipsoid_mode=args.ellipsoid_mode,
        slice_plane=args.slice_plane,
    )

    visualizer.run(save_path=args.save_path, show=not args.no_show)


if __name__ == '__main__':
    main()
