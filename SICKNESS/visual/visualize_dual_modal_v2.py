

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
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from matplotlib.patches import Patch, FancyBboxPatch
from matplotlib.lines import Line2D
from typing import Dict, List, Tuple, Optional
import argparse
import gc

from models.Student import StudentModel
from utils.Config import NetworkConfig


class DualModalVisualizerV2:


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

        print(f"Loading model from {self.model_path}...")

        self.config = NetworkConfig()
        self.model = StudentModel(self.config)

        checkpoint = torch.load(self.model_path, map_location=self.device, weights_only=False)

        if isinstance(checkpoint, dict):
            state_dict = checkpoint.get('model_state_dict',
                        checkpoint.get('state_dict', checkpoint))
        else:
            state_dict = checkpoint

        new_state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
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
        results = {k: [] for k in ['video_mu', 'video_L', 'motion_mu', 'motion_L',
                                   'predictions', 'confidences']}

        for i in range(0, n_samples, self.batch_size):
            end_idx = min(i + self.batch_size, n_samples)
            batch = {
                'video': data['video'][i:end_idx].to(self.device),
                'motion': data['motion'][i:end_idx].to(self.device),
            }

            output = self.model(batch)
            probs = F.softmax(output['prediction'], dim=-1)

            results['predictions'].append(probs.argmax(dim=-1).cpu().numpy())
            results['confidences'].append(probs.max(dim=-1).values.cpu().numpy())
            results['video_mu'].append(output['video_manifold'].mu.detach().cpu().numpy())
            results['video_L'].append(output['video_manifold'].L.detach().cpu().numpy())
            results['motion_mu'].append(output['motion_manifold'].mu.detach().cpu().numpy())
            results['motion_L'].append(output['motion_manifold'].L.detach().cpu().numpy())

            output['video_manifold'].clear_cache()
            output['motion_manifold'].clear_cache()
            if 'eeg_manifold' in output:
                output['eeg_manifold'].clear_cache()

            del batch, output

            if (i // self.batch_size) % 5 == 0 and torch.cuda.is_available():
                torch.cuda.empty_cache()

        gc.collect()

        return {k: np.concatenate(v, axis=0) for k, v in results.items()} | {'labels': labels}

    def filter_samples(self, manifold_data: Dict) -> Dict:

        print("Filtering samples...")

        predictions = manifold_data['predictions']
        confidences = manifold_data['confidences']
        labels = manifold_data['labels']

        valid_mask = (predictions == labels) & (confidences > self.confidence_threshold)
        print(f"  Valid: {valid_mask.sum()}/{len(labels)}")

        if valid_mask.sum() < 10:
            valid_mask = (predictions == labels) & (confidences > 0.7)
            print(f"  Adjusted: {valid_mask.sum()}/{len(labels)}")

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
                dists = np.array([mahalanobis(x, mean, cov_inv) for x in cls_mu])
                threshold = np.percentile(dists, 100 - self.outlier_percentile)
                filtered_indices.extend(cls_indices[dists <= threshold].tolist())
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
            'labels': labels[filtered_indices],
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

    def compute_class_statistics(self, projected_data: Dict) -> Dict:

        stats = {}

        for cls in [0, 1]:
            mask = projected_data['labels'] == cls
            v_mu = projected_data['video_mu'][mask]
            m_mu = projected_data['motion_mu'][mask]


            v_centroid = v_mu.mean(axis=0)
            m_centroid = m_mu.mean(axis=0)
            combined_centroid = (v_centroid + m_centroid) / 2


            all_points = np.concatenate([v_mu, m_mu], axis=0)
            class_cov = np.cov(all_points.T) + np.eye(3) * 1e-6


            v_spread = np.linalg.norm(v_mu - v_centroid, axis=1).mean()
            m_spread = np.linalg.norm(m_mu - m_centroid, axis=1).mean()


            vm_distances = np.linalg.norm(v_mu - m_mu, axis=1)

            stats[cls] = {
                'video_centroid': v_centroid,
                'motion_centroid': m_centroid,
                'combined_centroid': combined_centroid,
                'class_cov': class_cov,
                'video_spread': v_spread,
                'motion_spread': m_spread,
                'vm_alignment': vm_distances.mean(),
            }


        c0 = stats[0]['combined_centroid']
        c1 = stats[1]['combined_centroid']
        stats['inter_class_distance'] = np.linalg.norm(c1 - c0)

        return stats

    def create_ellipsoid_surface(
        self, center: np.ndarray, sigma: np.ndarray,
        n_points: int = 25, scale: float = 1.0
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

    def create_ellipsoid_wireframe(
        self, center: np.ndarray, sigma: np.ndarray,
        n_circles: int = 8, n_points: int = 50, scale: float = 1.0
    ) -> List[np.ndarray]:

        eigenvalues, eigenvectors = np.linalg.eigh(sigma)
        eigenvalues = np.maximum(eigenvalues, 1e-8)
        scales = np.sqrt(eigenvalues) * scale

        curves = []


        for i in range(n_circles):
            phi = np.pi * (i + 1) / (n_circles + 1)
            theta = np.linspace(0, 2 * np.pi, n_points)

            x = np.sin(phi) * np.cos(theta)
            y = np.sin(phi) * np.sin(theta)
            z = np.cos(phi) * np.ones_like(theta)

            pts = np.stack([x, y, z], axis=1) * scales
            pts = pts @ eigenvectors.T + center
            curves.append(pts)


        for i in range(n_circles // 2):
            theta = np.pi * i / (n_circles // 2)
            phi = np.linspace(0, 2 * np.pi, n_points)

            x = np.sin(phi) * np.cos(theta)
            y = np.sin(phi) * np.sin(theta)
            z = np.cos(phi)

            pts = np.stack([x, y, z], axis=1) * scales
            pts = pts @ eigenvectors.T + center
            curves.append(pts)

        return curves

    def sample_gaussian_points(self, mu: np.ndarray, sigma: np.ndarray, n: int = 20):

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
        projected_data: Dict,
        stats: Dict,
        save_path: Optional[str] = None,
        show: bool = True
    ) -> None:

        print("Creating visualization...")

        fig = plt.figure(figsize=(16, 14))
        ax = fig.add_subplot(111, projection='3d')


        all_mus = np.concatenate([projected_data['video_mu'], projected_data['motion_mu']])
        norm_scale = 0.6 / (np.abs(all_mus).max() + 1e-6)

        v_mu = projected_data['video_mu'] * norm_scale
        m_mu = projected_data['motion_mu'] * norm_scale
        v_sigma = projected_data['video_sigma'] * (norm_scale ** 2)
        m_sigma = projected_data['motion_sigma'] * (norm_scale ** 2)

        labels = projected_data['labels']
        stypes = projected_data['sample_type']


        self._draw_background_sphere(ax, radius=1.0)


        for cls in [0, 1]:
            centroid = stats[cls]['combined_centroid'] * norm_scale
            class_cov = stats[cls]['class_cov'] * (norm_scale ** 2)


            bX, bY, bZ = self.create_ellipsoid_surface(
                centroid, class_cov, n_points=30, scale=2.0
            )
            ax.plot_surface(
                bX, bY, bZ,
                color=self.centroid_colors[cls],
                alpha=0.03,
                linewidth=0,
                zorder=0
            )


        for i, (vm, mm, vs, ms, lbl, st) in enumerate(zip(
            v_mu, m_mu, v_sigma, m_sigma, labels, stypes
        )):
            v_color = self.colors[(lbl, 'video')]
            m_color = self.colors[(lbl, 'motion')]


            ax.plot(
                [vm[0], mm[0]], [vm[1], mm[1]], [vm[2], mm[2]],
                color='gray', linestyle=':', linewidth=1.0, alpha=0.6, zorder=1
            )


            vX, vY, vZ = self.create_ellipsoid_surface(
                vm, vs, n_points=20, scale=self.ellipsoid_scale
            )
            ax.plot_surface(
                vX, vY, vZ,
                color=v_color,
                alpha=0.35,
                linewidth=0,
                antialiased=True,
                zorder=2
            )


            wireframe_curves = self.create_ellipsoid_wireframe(
                mm, ms, n_circles=6, n_points=40, scale=self.ellipsoid_scale
            )
            for curve in wireframe_curves:
                ax.plot(
                    curve[:, 0], curve[:, 1], curve[:, 2],
                    color=m_color, linewidth=1.2, alpha=0.7, zorder=3
                )


            vs_scaled = vs * (self.ellipsoid_scale ** 2)
            ms_scaled = ms * (self.ellipsoid_scale ** 2)

            v_samples = self.sample_gaussian_points(vm, vs_scaled, self.n_gaussian_samples)
            m_samples = self.sample_gaussian_points(mm, ms_scaled, self.n_gaussian_samples)

            ax.scatter(v_samples[:, 0], v_samples[:, 1], v_samples[:, 2],
                      c=v_color, s=2, alpha=0.5, marker='.', zorder=4)
            ax.scatter(m_samples[:, 0], m_samples[:, 1], m_samples[:, 2],
                      c=m_color, s=2, alpha=0.4, marker='x', zorder=4)


            marker = 's' if st == 'typical' else 'd'
            size = 60 if st == 'typical' else 50

            ax.scatter([vm[0]], [vm[1]], [vm[2]],
                      c=v_color, s=size, alpha=1.0, marker=marker,
                      edgecolors='white', linewidths=1.0, zorder=6)
            ax.scatter([mm[0]], [mm[1]], [mm[2]],
                      c=m_color, s=size, alpha=1.0, marker=marker,
                      edgecolors='black', linewidths=1.0, zorder=6)


        for cls in [0, 1]:
            v_cent = stats[cls]['video_centroid'] * norm_scale
            m_cent = stats[cls]['motion_centroid'] * norm_scale
            comb_cent = stats[cls]['combined_centroid'] * norm_scale


            ax.scatter([comb_cent[0]], [comb_cent[1]], [comb_cent[2]],
                      c=self.centroid_colors[cls], s=300, alpha=0.9,
                      marker='*', edgecolors='white', linewidths=1.5,
                      zorder=10, label=f'Class {cls} Centroid')


        c0 = stats[0]['combined_centroid'] * norm_scale
        c1 = stats[1]['combined_centroid'] * norm_scale
        ax.plot([c0[0], c1[0]], [c0[1], c1[1]], [c0[2], c1[2]],
               color='black', linewidth=2.5, linestyle='-', alpha=0.8, zorder=9)


        mid = (c0 + c1) / 2
        ax.text(mid[0], mid[1], mid[2] + 0.1,
               f'd={stats["inter_class_distance"]*norm_scale:.2f}',
               fontsize=10, ha='center', fontweight='bold')


        ax.set_xlabel('PC1', fontsize=12, labelpad=10)
        ax.set_ylabel('PC2', fontsize=12, labelpad=10)
        ax.set_zlabel('PC3', fontsize=12, labelpad=10)

        title = (f'Dual-Modal Gaussian Manifolds\n'
                f'Video: Solid | Motion: Wireframe | Scale: {self.ellipsoid_scale}x')
        ax.set_title(title, fontsize=14, fontweight='bold', pad=20)

        ax.set_box_aspect([1, 1, 1])


        legend_elements = [

            Patch(facecolor=self.colors[(0, 'video')], alpha=0.6,
                  edgecolor='none', label='Class 0 Video (solid)'),
            Line2D([0], [0], color=self.colors[(0, 'motion')], linewidth=2,
                   label='Class 0 Motion (wire)'),

            Patch(facecolor=self.colors[(1, 'video')], alpha=0.6,
                  edgecolor='none', label='Class 1 Video (solid)'),
            Line2D([0], [0], color=self.colors[(1, 'motion')], linewidth=2,
                   label='Class 1 Motion (wire)'),

            Line2D([0], [0], marker='*', color='w', markerfacecolor='gray',
                   markersize=15, label='Class Centroid'),
            Line2D([0], [0], marker='s', color='w', markerfacecolor='gray',
                   markersize=10, label='Typical (■)'),
            Line2D([0], [0], marker='d', color='w', markerfacecolor='gray',
                   markersize=10, label='Boundary (◆)'),
            Line2D([0], [0], color='gray', linestyle=':', linewidth=1.5,
                   label='V-M Alignment'),
            Line2D([0], [0], color='black', linewidth=2.5,
                   label='Inter-class Distance'),
        ]

        ax.legend(handles=legend_elements, loc='upper left', fontsize=9,
                 framealpha=0.95, ncol=1)


        stats_text = (
            f"Class Statistics:\n"
            f"━━━━━━━━━━━━━━━━━━\n"
            f"Class 0:\n"
            f"  V spread: {stats[0]['video_spread']*norm_scale:.3f}\n"
            f"  M spread: {stats[0]['motion_spread']*norm_scale:.3f}\n"
            f"  V-M align: {stats[0]['vm_alignment']*norm_scale:.3f}\n"
            f"Class 1:\n"
            f"  V spread: {stats[1]['video_spread']*norm_scale:.3f}\n"
            f"  M spread: {stats[1]['motion_spread']*norm_scale:.3f}\n"
            f"  V-M align: {stats[1]['vm_alignment']*norm_scale:.3f}\n"
            f"━━━━━━━━━━━━━━━━━━\n"
            f"Inter-class dist: {stats['inter_class_distance']*norm_scale:.3f}"
        )


        fig.text(0.02, 0.02, stats_text, fontsize=9, family='monospace',
                verticalalignment='bottom',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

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
        filtered_data = self.filter_samples(manifold_data)
        self.fit_unified_pca(filtered_data)
        selected_data = self.select_representative_samples(filtered_data)
        projected_data = self.project_to_3d(selected_data)
        stats = self.compute_class_statistics(projected_data)


        print("\n" + "="*50)
        print("CLASS STATISTICS (in PCA space)")
        print("="*50)
        for cls in [0, 1]:
            print(f"\nClass {cls}:")
            print(f"  Video spread: {stats[cls]['video_spread']:.4f}")
            print(f"  Motion spread: {stats[cls]['motion_spread']:.4f}")
            print(f"  V-M alignment (avg dist): {stats[cls]['vm_alignment']:.4f}")
        print(f"\nInter-class distance: {stats['inter_class_distance']:.4f}")
        print("="*50 + "\n")

        self.plot_dual_modal(projected_data, stats, save_path=save_path, show=show)


def main():
    parser = argparse.ArgumentParser(description='Dual-Modal Visualization V2')
    parser.add_argument('--model_path', type=str,
                        default='student_model_multi_gpu/best_f1_score_0.8646_student.pt')
    parser.add_argument('--data_path', type=str, default='data/newdataset2.h5')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--confidence', type=float, default=0.9)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--ellipsoid_scale', type=float, default=3.0)
    parser.add_argument('--n_typical', type=int, default=3)
    parser.add_argument('--n_boundary', type=int, default=2)
    parser.add_argument('--save_path', type=str, default='visual/dual_modal_v2.png')
    parser.add_argument('--no_show', action='store_true')

    args = parser.parse_args()

    visualizer = DualModalVisualizerV2(
        model_path=args.model_path,
        data_path=args.data_path,
        device=args.device,
        confidence_threshold=args.confidence,
        batch_size=args.batch_size,
        ellipsoid_scale=args.ellipsoid_scale,
        n_typical=args.n_typical,
        n_boundary=args.n_boundary,
    )

    visualizer.run(save_path=args.save_path, show=not args.no_show)


if __name__ == '__main__':
    main()
