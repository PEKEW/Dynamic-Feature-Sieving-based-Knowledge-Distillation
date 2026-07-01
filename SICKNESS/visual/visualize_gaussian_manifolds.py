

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
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from typing import Dict, List, Tuple, Optional
import argparse

from models.Student import StudentModel
from utils.Config import NetworkConfig
from utils.Manifold import GaussianManifold


class ManifoldVisualizer:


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
        self.batch_size = batch_size


        self.class_colors = {
            0: '#3498db',
            1: '#e74c3c',
        }
        self.modality_markers = {
            'video': 'o',
            'motion': '^',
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

        print(f"Model loaded successfully. Manifold dim: {self.config.manifold_dim}")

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
        predictions = []
        confidences = []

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

            if (i // self.batch_size) % 10 == 0:
                print(f"  Processed {end_idx}/{n_samples} samples")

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

        n_correct = correct_mask.sum()
        n_confident = confident_mask.sum()
        n_valid = valid_mask.sum()

        print(f"  Correct predictions: {n_correct}/{len(labels)}")
        print(f"  High confidence (>{self.confidence_threshold}): {n_confident}/{len(labels)}")
        print(f"  Both criteria: {n_valid}/{len(labels)}")

        if n_valid < 10:
            print("  Warning: Too few valid samples. Lowering confidence threshold to 0.7")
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
                continue

            cls_mu = combined_mu[cls_mask]
            mean = np.mean(cls_mu, axis=0)
            cov = np.cov(cls_mu.T)


            cov += np.eye(cov.shape[0]) * 1e-6

            try:
                cov_inv = np.linalg.inv(cov)
                distances = np.array([
                    mahalanobis(x, mean, cov_inv) for x in cls_mu
                ])


                threshold = np.percentile(distances, 100 - self.outlier_percentile)
                keep_mask = distances <= threshold
                filtered_indices.extend(cls_indices[keep_mask].tolist())

                print(f"  Class {cls}: {keep_mask.sum()}/{len(cls_indices)} after outlier removal")
            except np.linalg.LinAlgError:
                print(f"  Class {cls}: Singular covariance, keeping all samples")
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
            'labels': [], 'sample_type': [],
        }

        for cls in [0, 1]:
            cls_mask = filtered_data['labels'] == cls
            n_cls = cls_mask.sum()

            if n_cls < self.samples_per_class:
                print(f"  Class {cls}: Only {n_cls} samples available, using all")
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
                indices = np.concatenate([
                    cls_indices[typical_indices],
                    cls_indices[boundary_indices]
                ])
                sample_types = ['typical'] * self.n_typical + ['boundary'] * self.n_boundary

                print(f"  Class {cls}: Selected {len(indices)} samples "
                      f"({self.n_typical} typical, {self.n_boundary} boundary)")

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

        for key in selected:
            if key not in ['sample_type']:
                selected[key] = np.array(selected[key])

        print(f"  Total selected: {len(selected['labels'])} samples")
        return selected

    def project_to_3d(self, selected_data: Dict) -> Dict:

        manifold_dim = self.config.manifold_dim

        if manifold_dim == 3:
            print("Manifold already in 3D, skipping projection")
            return selected_data

        print(f"Projecting {manifold_dim}D manifolds to 3D...")


        all_mus = np.concatenate([
            selected_data['video_mu'],
            selected_data['motion_mu']
        ], axis=0)

        self.pca = PCA(n_components=3)
        self.pca.fit(all_mus)

        print(f"  PCA explained variance ratio: {self.pca.explained_variance_ratio_}")

        projected = {
            'labels': selected_data['labels'],
            'sample_type': selected_data['sample_type'],
        }


        projected['video_mu'] = self.pca.transform(selected_data['video_mu'])
        projected['motion_mu'] = self.pca.transform(selected_data['motion_mu'])


        P = self.pca.components_

        projected['video_sigma'] = np.array([
            P @ sigma @ P.T for sigma in selected_data['video_sigma']
        ])
        projected['motion_sigma'] = np.array([
            P @ sigma @ P.T for sigma in selected_data['motion_sigma']
        ])

        return projected

    def create_ellipsoid_mesh(
        self,
        center: np.ndarray,
        sigma: np.ndarray,
        n_points: int = 30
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

    def plot_manifolds(
        self,
        projected_data: Dict,
        save_path: Optional[str] = None,
        show: bool = True
    ) -> None:

        print("Creating visualization...")

        fig = plt.figure(figsize=(16, 8))


        ax1 = fig.add_subplot(121, projection='3d')
        self._plot_modality(ax1, projected_data, 'video', 'Video Manifolds')


        ax2 = fig.add_subplot(122, projection='3d')
        self._plot_modality(ax2, projected_data, 'motion', 'Motion Manifolds')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved to {save_path}")

        if show:
            plt.show()

    def _plot_modality(
        self,
        ax: Axes3D,
        data: Dict,
        modality: str,
        title: str
    ) -> None:


        mus = data[f'{modality}_mu']
        sigmas = data[f'{modality}_sigma']
        labels = data['labels']
        sample_types = data['sample_type']


        self._draw_background_sphere(ax, radius=1.5, alpha=0.05)


        all_points = mus.copy()
        scale = 1.0 / (np.abs(all_points).max() + 1e-6) * 0.8
        mus_scaled = mus * scale
        sigmas_scaled = sigmas * (scale ** 2)


        for i, (mu, sigma, label, stype) in enumerate(zip(mus_scaled, sigmas_scaled, labels, sample_types)):
            color = self.class_colors[label]
            alpha = 0.6 if stype == 'typical' else 0.3


            X, Y, Z = self.create_ellipsoid_mesh(mu, sigma, n_points=20)
            ax.plot_surface(
                X, Y, Z,
                color=color,
                alpha=alpha,
                linewidth=0,
                antialiased=True
            )


            samples = self.sample_gaussian_points(mu, sigma, self.n_gaussian_samples)
            ax.scatter(
                samples[:, 0], samples[:, 1], samples[:, 2],
                c=color, s=3, alpha=0.3, marker='.'
            )


            marker = 's' if stype == 'typical' else 'd'
            ax.scatter(
                [mu[0]], [mu[1]], [mu[2]],
                c=color, s=30, alpha=1.0, marker=marker,
                edgecolors='white', linewidths=0.5
            )


        ax.set_xlabel('PC1', fontsize=10)
        ax.set_ylabel('PC2', fontsize=10)
        ax.set_zlabel('PC3', fontsize=10)
        ax.set_title(title, fontsize=12, fontweight='bold')


        ax.set_box_aspect([1, 1, 1])


        from matplotlib.patches import Patch
        from matplotlib.lines import Line2D
        legend_elements = [
            Patch(facecolor=self.class_colors[0], alpha=0.6, label='Class 0 (Negative)'),
            Patch(facecolor=self.class_colors[1], alpha=0.6, label='Class 1 (Positive)'),
            Line2D([0], [0], marker='s', color='w', markerfacecolor='gray',
                   markersize=8, label='Typical sample'),
            Line2D([0], [0], marker='d', color='w', markerfacecolor='gray',
                   markersize=8, label='Boundary sample'),
        ]
        ax.legend(handles=legend_elements, loc='upper left', fontsize=8)

    def _draw_background_sphere(
        self,
        ax: Axes3D,
        radius: float = 1.0,
        alpha: float = 0.05
    ) -> None:

        u = np.linspace(0, 2 * np.pi, 30)
        v = np.linspace(0, np.pi, 30)

        x = radius * np.outer(np.cos(u), np.sin(v))
        y = radius * np.outer(np.sin(u), np.sin(v))
        z = radius * np.outer(np.ones_like(u), np.cos(v))

        ax.plot_surface(
            x, y, z,
            color='lightgray',
            alpha=alpha,
            linewidth=0,
            antialiased=True
        )

    def run(
        self,
        save_path: Optional[str] = None,
        show: bool = True
    ) -> None:


        self.load_model()


        data, labels = self.load_data(split='test')


        manifold_data = self.extract_manifolds(data, labels)


        filtered_data = self.filter_samples(manifold_data)


        selected_data = self.select_representative_samples(filtered_data)


        projected_data = self.project_to_3d(selected_data)


        self.plot_manifolds(projected_data, save_path=save_path, show=show)


def main():
    parser = argparse.ArgumentParser(description='Visualize Gaussian Manifolds')
    parser.add_argument(
        '--model_path',
        type=str,
        default='student_model_multi_gpu/best_f1_score_0.8646_student.pt',
        help='Path to student model checkpoint'
    )
    parser.add_argument(
        '--data_path',
        type=str,
        default='data/newdataset2.h5',
        help='Path to HDF5 dataset'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cuda',
        help='Device to use (cuda/cpu)'
    )
    parser.add_argument(
        '--confidence',
        type=float,
        default=0.9,
        help='Minimum confidence threshold for sample selection'
    )
    parser.add_argument(
        '--outlier_pct',
        type=float,
        default=5.0,
        help='Percentile of outliers to remove'
    )
    parser.add_argument(
        '--batch_size',
        type=int,
        default=16,
        help='Batch size for inference (reduce if OOM)'
    )
    parser.add_argument(
        '--save_path',
        type=str,
        default='visual/gaussian_manifolds.png',
        help='Path to save the visualization'
    )
    parser.add_argument(
        '--no_show',
        action='store_true',
        help='Do not display the plot'
    )

    args = parser.parse_args()

    visualizer = ManifoldVisualizer(
        model_path=args.model_path,
        data_path=args.data_path,
        device=args.device,
        confidence_threshold=args.confidence,
        outlier_percentile=args.outlier_pct,
        batch_size=args.batch_size,
    )

    visualizer.run(
        save_path=args.save_path,
        show=not args.no_show
    )


if __name__ == '__main__':
    main()
