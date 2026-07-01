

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


class DualModalVisualizer:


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
    def extract_manifolds(self, data: Dict, labels: np.ndarray) -> Dict:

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

            predictions.append(probs.argmax(dim=-1).cpu().numpy())
            confidences.append(probs.max(dim=-1).values.cpu().numpy())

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

            if (i // self.batch_size) % 20 == 0:
                print(f"  Processed {end_idx}/{n_samples} samples")

        if torch.cuda.is_available():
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


        correct_mask = predictions == labels
        confident_mask = confidences > self.confidence_threshold
        valid_mask = correct_mask & confident_mask

        n_valid = valid_mask.sum()
        print(f"  Correct & confident (>{self.confidence_threshold}): {n_valid}/{len(labels)}")

        if n_valid < 10:
            print("  Warning: Too few samples. Lowering threshold to 0.7")
            confident_mask = confidences > 0.7
            valid_mask = correct_mask & confident_mask
            n_valid = valid_mask.sum()
            print(f"  After adjustment: {n_valid}/{len(labels)}")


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
                print(f"  Class {cls}: Only {len(cls_indices)} samples, keeping all")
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
                print(f"  Class {cls}: {keep_mask.sum()}/{len(cls_indices)} after outlier removal")
            except np.linalg.LinAlgError:
                print(f"  Class {cls}: Singular covariance, keeping all")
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
            'indices': filtered_indices,
        }

    def fit_unified_pca(self, filtered_data: Dict) -> None:

        print("Fitting unified PCA on combined Video+Motion means...")


        all_mus = np.concatenate([
            filtered_data['video_mu'],
            filtered_data['motion_mu']
        ], axis=0)

        self.pca = PCA(n_components=3)
        self.pca.fit(all_mus)

        explained_var = self.pca.explained_variance_ratio_
        print(f"  PCA explained variance: {explained_var}")
        print(f"  Total explained: {explained_var.sum():.2%}")

    def select_representative_samples(self, filtered_data: Dict) -> Dict:

        print("Selecting representative samples in PCA space...")


        video_mu_3d = self.pca.transform(filtered_data['video_mu'])
        motion_mu_3d = self.pca.transform(filtered_data['motion_mu'])


        combined_3d = (video_mu_3d + motion_mu_3d) / 2

        selected = {
            'video_mu': [], 'video_sigma': [],
            'motion_mu': [], 'motion_sigma': [],
            'labels': [], 'sample_type': [], 'confidences': [],
        }

        samples_per_class = self.n_typical + self.n_boundary

        for cls in [0, 1]:
            cls_mask = filtered_data['labels'] == cls
            n_cls = cls_mask.sum()

            if n_cls < samples_per_class:
                print(f"  Class {cls}: Only {n_cls} samples, using all")
                indices = np.where(cls_mask)[0]
                sample_types = ['typical'] * len(indices)
            else:
                cls_combined = combined_3d[cls_mask]
                center = cls_combined.mean(axis=0)
                distances = np.linalg.norm(cls_combined - center, axis=1)


                typical_indices = np.argsort(distances)[:self.n_typical]

                boundary_indices = np.argsort(distances)[-self.n_boundary:]

                cls_indices = np.where(cls_mask)[0]
                indices = np.concatenate([
                    cls_indices[typical_indices],
                    cls_indices[boundary_indices]
                ])
                sample_types = ['typical'] * self.n_typical + ['boundary'] * self.n_boundary

                print(f"  Class {cls}: Selected {len(indices)} samples "
                      f"({self.n_typical} typical, {self.n_boundary} boundary)")

            for idx, stype in zip(indices, sample_types):
                selected['video_mu'].append(filtered_data['video_mu'][idx])
                selected['video_sigma'].append(filtered_data['video_sigma'][idx])
                selected['motion_mu'].append(filtered_data['motion_mu'][idx])
                selected['motion_sigma'].append(filtered_data['motion_sigma'][idx])
                selected['labels'].append(filtered_data['labels'][idx])
                selected['sample_type'].append(stype)
                selected['confidences'].append(filtered_data['confidences'][idx])


        for key in ['video_mu', 'video_sigma', 'motion_mu', 'motion_sigma',
                    'labels', 'confidences']:
            selected[key] = np.array(selected[key])

        print(f"  Total selected: {len(selected['labels'])} samples "
              f"({len(selected['labels']) * 2} ellipsoids)")
        return selected

    def project_to_3d(self, selected_data: Dict) -> Dict:

        print("Projecting to unified 3D PCA space...")


        W = self.pca.components_.T

        projected = {
            'labels': selected_data['labels'],
            'sample_type': selected_data['sample_type'],
            'confidences': selected_data['confidences'],
        }


        projected['video_mu'] = self.pca.transform(selected_data['video_mu'])
        projected['motion_mu'] = self.pca.transform(selected_data['motion_mu'])


        projected['video_sigma'] = np.array([
            W.T @ sigma @ W for sigma in selected_data['video_sigma']
        ])
        projected['motion_sigma'] = np.array([
            W.T @ sigma @ W for sigma in selected_data['motion_sigma']
        ])

        print(f"  Projected {len(projected['labels'])} samples to 3D")
        return projected

    def create_ellipsoid_mesh(
        self,
        center: np.ndarray,
        sigma: np.ndarray,
        n_points: int = 30,
        scale: float = 1.0
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:


        eigenvalues, eigenvectors = np.linalg.eigh(sigma)
        eigenvalues = np.maximum(eigenvalues, 1e-8)


        u = np.linspace(0, 2 * np.pi, n_points)
        v = np.linspace(0, np.pi, n_points)

        x = np.outer(np.cos(u), np.sin(v))
        y = np.outer(np.sin(u), np.sin(v))
        z = np.outer(np.ones_like(u), np.cos(v))


        sphere_points = np.stack([x, y, z], axis=-1)
        original_shape = sphere_points.shape
        sphere_points = sphere_points.reshape(-1, 3)


        scales = np.sqrt(eigenvalues) * scale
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


        sigma_reg = sigma + np.eye(3) * 1e-8
        return np.random.multivariate_normal(mu, sigma_reg, size=n_samples)

    def _draw_background_sphere(self, ax, radius: float = 1.0, alpha: float = 0.03):

        u = np.linspace(0, 2 * np.pi, 40)
        v = np.linspace(0, np.pi, 40)

        x = radius * np.outer(np.cos(u), np.sin(v))
        y = radius * np.outer(np.sin(u), np.sin(v))
        z = radius * np.outer(np.ones_like(u), np.cos(v))

        ax.plot_surface(
            x, y, z,
            color='lightgray',
            alpha=alpha,
            linewidth=0,
            antialiased=True,
            zorder=0
        )

    def plot_dual_modal(
        self,
        projected_data: Dict,
        save_path: Optional[str] = None,
        show: bool = True
    ) -> None:

        print("Creating dual-modal visualization...")

        fig = plt.figure(figsize=(14, 12))
        ax = fig.add_subplot(111, projection='3d')


        all_mus = np.concatenate([
            projected_data['video_mu'],
            projected_data['motion_mu']
        ])
        max_extent = np.abs(all_mus).max()
        norm_scale = 0.7 / (max_extent + 1e-6)

        video_mu_norm = projected_data['video_mu'] * norm_scale
        motion_mu_norm = projected_data['motion_mu'] * norm_scale

        video_sigma_norm = projected_data['video_sigma'] * (norm_scale ** 2)
        motion_sigma_norm = projected_data['motion_sigma'] * (norm_scale ** 2)


        self._draw_background_sphere(ax, radius=1.0, alpha=0.03)

        labels = projected_data['labels']
        sample_types = projected_data['sample_type']


        for i, (v_mu, m_mu, v_sigma, m_sigma, label, stype) in enumerate(zip(
            video_mu_norm, motion_mu_norm, video_sigma_norm, motion_sigma_norm,
            labels, sample_types
        )):
            v_color = self.colors[(label, 'video')]
            m_color = self.colors[(label, 'motion')]
            v_alpha = self.alphas['video']
            m_alpha = self.alphas['motion']


            ax.plot(
                [v_mu[0], m_mu[0]],
                [v_mu[1], m_mu[1]],
                [v_mu[2], m_mu[2]],
                color='gray',
                linestyle='--',
                linewidth=0.5,
                alpha=0.5,
                zorder=1
            )


            vX, vY, vZ = self.create_ellipsoid_mesh(
                v_mu, v_sigma, n_points=25, scale=self.ellipsoid_scale
            )
            ax.plot_surface(
                vX, vY, vZ,
                color=v_color,
                alpha=v_alpha,
                linewidth=0,
                antialiased=True,
                zorder=2
            )


            mX, mY, mZ = self.create_ellipsoid_mesh(
                m_mu, m_sigma, n_points=25, scale=self.ellipsoid_scale
            )
            ax.plot_surface(
                mX, mY, mZ,
                color=m_color,
                alpha=m_alpha,
                linewidth=0,
                antialiased=True,
                zorder=2
            )


            v_sigma_scaled = v_sigma * (self.ellipsoid_scale ** 2)
            m_sigma_scaled = m_sigma * (self.ellipsoid_scale ** 2)

            v_samples = self.sample_gaussian_points(v_mu, v_sigma_scaled, self.n_gaussian_samples)
            m_samples = self.sample_gaussian_points(m_mu, m_sigma_scaled, self.n_gaussian_samples)

            ax.scatter(
                v_samples[:, 0], v_samples[:, 1], v_samples[:, 2],
                c=v_color, s=1, alpha=0.4, marker='.', zorder=3
            )
            ax.scatter(
                m_samples[:, 0], m_samples[:, 1], m_samples[:, 2],
                c=m_color, s=1, alpha=0.3, marker='.', zorder=3
            )


            marker = 's' if stype == 'typical' else 'd'
            marker_size = 40 if stype == 'typical' else 35

            ax.scatter(
                [v_mu[0]], [v_mu[1]], [v_mu[2]],
                c=v_color, s=marker_size, alpha=1.0,
                marker=marker, edgecolors='white', linewidths=0.8,
                zorder=5
            )
            ax.scatter(
                [m_mu[0]], [m_mu[1]], [m_mu[2]],
                c=m_color, s=marker_size, alpha=1.0,
                marker=marker, edgecolors='white', linewidths=0.8,
                zorder=5
            )


        ax.set_xlabel('PC1', fontsize=11, labelpad=10)
        ax.set_ylabel('PC2', fontsize=11, labelpad=10)
        ax.set_zlabel('PC3', fontsize=11, labelpad=10)

        title = (f'Dual-Modal Gaussian Manifolds (Video + Motion)\n'
                 f'Ellipsoid Scale: {self.ellipsoid_scale}x | '
                 f'Samples: {len(labels)} pairs ({len(labels)*2} ellipsoids)')
        ax.set_title(title, fontsize=13, fontweight='bold', pad=20)


        ax.set_box_aspect([1, 1, 1])


        legend_elements = [

            Patch(facecolor=self.colors[(0, 'video')], alpha=0.6,
                  label='Class 0 Video'),
            Patch(facecolor=self.colors[(0, 'motion')], alpha=0.4,
                  label='Class 0 Motion'),

            Patch(facecolor=self.colors[(1, 'video')], alpha=0.6,
                  label='Class 1 Video'),
            Patch(facecolor=self.colors[(1, 'motion')], alpha=0.4,
                  label='Class 1 Motion'),

            Line2D([0], [0], marker='s', color='w', markerfacecolor='gray',
                   markersize=10, label='Typical (■)'),
            Line2D([0], [0], marker='d', color='w', markerfacecolor='gray',
                   markersize=10, label='Boundary (◆)'),

            Line2D([0], [0], color='gray', linestyle='--', linewidth=1,
                   label='V-M Alignment'),
        ]

        ax.legend(
            handles=legend_elements,
            loc='upper left',
            fontsize=9,
            framealpha=0.9,
            ncol=1
        )


        ax.view_init(elev=20, azim=45)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight',
                       facecolor='white', edgecolor='none')
            print(f"Saved to {save_path}")

        if show:
            plt.show()

        plt.close()

    def run(
        self,
        save_path: Optional[str] = None,
        show: bool = True
    ) -> None:


        self.load_model()


        data, labels = self.load_data(split='test')


        manifold_data = self.extract_manifolds(data, labels)


        filtered_data = self.filter_samples(manifold_data)


        self.fit_unified_pca(filtered_data)


        selected_data = self.select_representative_samples(filtered_data)


        projected_data = self.project_to_3d(selected_data)


        self.plot_dual_modal(projected_data, save_path=save_path, show=show)


def main():
    parser = argparse.ArgumentParser(
        description='Dual-Modal Gaussian Manifold Visualization'
    )
    parser.add_argument(
        '--model_path', type=str,
        default='student_model_multi_gpu/best_f1_score_0.8646_student.pt',
        help='Path to student model checkpoint'
    )
    parser.add_argument(
        '--data_path', type=str,
        default='data/newdataset2.h5',
        help='Path to HDF5 dataset'
    )
    parser.add_argument(
        '--device', type=str, default='cuda',
        help='Device (cuda/cpu)'
    )
    parser.add_argument(
        '--confidence', type=float, default=0.9,
        help='Minimum confidence threshold'
    )
    parser.add_argument(
        '--outlier_pct', type=float, default=5.0,
        help='Percentile of outliers to remove'
    )
    parser.add_argument(
        '--batch_size', type=int, default=16,
        help='Batch size for inference (reduce if OOM)'
    )
    parser.add_argument(
        '--ellipsoid_scale', type=float, default=2.0,
        help='Uniform scale factor for ellipsoid visibility (default: 2.0x)'
    )
    parser.add_argument(
        '--n_typical', type=int, default=3,
        help='Number of typical samples per class'
    )
    parser.add_argument(
        '--n_boundary', type=int, default=2,
        help='Number of boundary samples per class'
    )
    parser.add_argument(
        '--save_path', type=str,
        default='visual/dual_modal_manifolds.png',
        help='Path to save visualization'
    )
    parser.add_argument(
        '--no_show', action='store_true',
        help='Do not display the plot'
    )

    args = parser.parse_args()

    visualizer = DualModalVisualizer(
        model_path=args.model_path,
        data_path=args.data_path,
        device=args.device,
        confidence_threshold=args.confidence,
        outlier_percentile=args.outlier_pct,
        batch_size=args.batch_size,
        ellipsoid_scale=args.ellipsoid_scale,
        n_typical=args.n_typical,
        n_boundary=args.n_boundary,
    )

    visualizer.run(
        save_path=args.save_path,
        show=not args.no_show
    )


if __name__ == '__main__':
    main()
