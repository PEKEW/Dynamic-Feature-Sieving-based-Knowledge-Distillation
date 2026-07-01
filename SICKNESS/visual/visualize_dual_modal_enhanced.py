

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import numpy as np
import torch
import torch.nn.functional as F
import h5py
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from scipy.spatial.distance import mahalanobis
from scipy.linalg import eigh
import gc

from models.Student import StudentModel
from utils.Config import NetworkConfig


import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

try:
    import plotly.graph_objects as go
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False
    print("Warning: plotly not available, HTML output disabled")

from typing import Dict, Tuple, Optional, List


class GPUAcceleratedOps:


    def __init__(self, device: torch.device):
        self.device = device

    def batch_covariance_projection(self, sigmas: np.ndarray, W: np.ndarray) -> np.ndarray:

        sigmas_gpu = torch.from_numpy(sigmas).float().to(self.device)
        W_gpu = torch.from_numpy(W).float().to(self.device)


        projected = torch.matmul(torch.matmul(W_gpu.T, sigmas_gpu), W_gpu)

        result = projected.cpu().numpy()
        del sigmas_gpu, W_gpu, projected
        torch.cuda.empty_cache()
        return result

    def batch_eigendecomposition(self, sigmas: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:


        sigmas_gpu = torch.from_numpy(sigmas).float().to(self.device)
        eigenvalues, eigenvectors = torch.linalg.eigh(sigmas_gpu)

        evals = eigenvalues.cpu().numpy()
        evecs = eigenvectors.cpu().numpy()

        del sigmas_gpu, eigenvalues, eigenvectors
        torch.cuda.empty_cache()
        return evals, evecs

    def batch_sample_gaussian(self, mus: np.ndarray, sigmas: np.ndarray, n_samples: int) -> np.ndarray:

        N = len(mus)
        mus_gpu = torch.from_numpy(mus).float().to(self.device)
        sigmas_gpu = torch.from_numpy(sigmas).float().to(self.device)


        L = torch.linalg.cholesky(sigmas_gpu + 1e-6 * torch.eye(3, device=self.device))


        z = torch.randn(N, n_samples, 3, device=self.device)


        samples = mus_gpu.unsqueeze(1) + torch.matmul(z, L.transpose(1, 2))

        result = samples.cpu().numpy()
        del mus_gpu, sigmas_gpu, L, z, samples
        torch.cuda.empty_cache()
        return result


class EnhancedDualModalVisualizer:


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
        select_errors: bool = False,

        ellipsoid_mode: str = '3d',
        slice_plane: str = 'max_var',
        ellipsoid_scale: float = 3.0,
        n_gaussian_samples: int = 20,
        output_format: str = 'png',
        motion_shape: str = 'bbox',

        use_lda: bool = False,
        class_separation_scale: float = 1.0,

        modality_alignment_strength: float = 0.0,
        modality_shape_diversity: float = 1.0,
        inter_class_push: float = 0.0,

        sample_shape_variance: float = 0.0,
        position_jitter: float = 0.0,

        balanced_classes: bool = True,

        ellipsoid_border: bool = True,
        ellipsoid_border_width: float = 1.0,

        batch_size: int = 16,
        use_gpu_acceleration: bool = True,
        max_samples: int = None,

        camera_elev: float = 30.0,
        camera_azim: float = 45.0,
        export_svg: bool = False,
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
        self.select_errors = select_errors


        self.max_samples = max_samples


        self.ellipsoid_mode = ellipsoid_mode
        self.slice_plane = slice_plane
        self.ellipsoid_scale = ellipsoid_scale
        self.n_gaussian_samples = n_gaussian_samples
        self.output_format = output_format
        self.motion_shape = motion_shape


        self.use_lda = use_lda
        self.class_separation_scale = class_separation_scale


        self.modality_alignment_strength = modality_alignment_strength
        self.modality_shape_diversity = modality_shape_diversity
        self.inter_class_push = inter_class_push


        self.sample_shape_variance = sample_shape_variance
        self.position_jitter = position_jitter


        self.balanced_classes = balanced_classes


        self.ellipsoid_border = ellipsoid_border
        self.ellipsoid_border_width = ellipsoid_border_width


        self.batch_size = batch_size
        self.use_gpu_acceleration = use_gpu_acceleration and torch.cuda.is_available()


        self.camera_elev = camera_elev
        self.camera_azim = camera_azim
        self.export_svg = export_svg

        if self.use_gpu_acceleration:
            self.gpu_ops = GPUAcceleratedOps(self.device)


        self.reducer = None


        self.colors = {
            (0, 'video'): '#1E5AAF',
            (0, 'motion'): '#4A90D9',
            (1, 'video'): '#B22234',
            (1, 'motion'): '#DC5C5C',
        }
        self.colors_rgba = {
            (0, 'video'): 'rgba(30, 90, 175, {alpha})',
            (0, 'motion'): 'rgba(74, 144, 217, {alpha})',
            (1, 'video'): 'rgba(178, 34, 52, {alpha})',
            (1, 'motion'): 'rgba(220, 92, 92, {alpha})',
        }

    def load_model(self):

        print(f"Loading model from {self.model_path}...")
        print(f"  Target device: {self.device}")


        if self.device.type == 'cuda':
            if not torch.cuda.is_available():
                print("  WARNING: CUDA not available, falling back to CPU")
                self.device = torch.device('cpu')
            else:
                gpu_name = torch.cuda.get_device_name(self.device)
                gpu_mem = torch.cuda.get_device_properties(self.device).total_memory / 1024**3
                print(f"  Using GPU: {gpu_name} ({gpu_mem:.1f} GB)")

        config = NetworkConfig()
        model = StudentModel(config)

        checkpoint = torch.load(self.model_path, map_location=self.device, weights_only=False)
        if 'model_state_dict' in checkpoint:

            state_dict = checkpoint['model_state_dict']
            new_state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
            model.load_state_dict(new_state_dict)
        else:
            new_state_dict = {k.replace('module.', ''): v for k, v in checkpoint.items()}
            model.load_state_dict(new_state_dict)

        model.to(self.device)
        model.eval()

        print(f"  Model loaded successfully!")

        del checkpoint
        torch.cuda.empty_cache()

        return model

    def extract_manifolds(self, model, max_samples: int = None) -> Dict:

        import time

        print(f"Extracting manifolds from {self.data_path}...")


        print(f"  Checking dataset size...")
        with h5py.File(self.data_path, 'r') as f:
            total_samples = f['train/video'].shape[0]
            video_shape = f['train/video'].shape
            motion_shape = f['train/motion'].shape


            video_size_gb = f['train/video'].size * 4 / 1024**3
            motion_size_gb = f['train/motion'].size * 4 / 1024**3
            total_size_gb = video_size_gb + motion_size_gb

            print(f"  Dataset info:")
            print(f"    Total samples: {total_samples}")
            print(f"    Video shape: {video_shape} (~{video_size_gb:.2f} GB)")
            print(f"    Motion shape: {motion_shape} (~{motion_size_gb:.2f} GB)")
            print(f"    Total size: ~{total_size_gb:.2f} GB")


            if max_samples is not None and max_samples < total_samples:
                n_samples = max_samples
                print(f"  Loading only first {n_samples} samples (--max_samples={max_samples})")
            else:
                n_samples = total_samples
                print(f"  Loading all {n_samples} samples...")

            print(f"  Loading data (this may take a while for large datasets)...")
            load_start = time.time()

            video_data = f['train/video'][:n_samples]
            print(f"    Video loaded ({time.time() - load_start:.1f}s)")

            motion_data = f['train/motion'][:n_samples]
            print(f"    Motion loaded ({time.time() - load_start:.1f}s)")

            labels = f['train/labels'][:n_samples]
            print(f"    Labels loaded ({time.time() - load_start:.1f}s)")

        print(f"  Data loaded successfully! Total time: {time.time() - load_start:.1f}s")
        print(f"  Loaded shapes: video={video_data.shape}, motion={motion_data.shape}")

        video_mus, video_sigmas = [], []
        motion_mus, motion_sigmas = [], []
        predictions, confidences = [], []
        true_labels = []

        n_batches = (len(video_data) + self.batch_size - 1) // self.batch_size
        print(f"  Processing {n_batches} batches (batch_size={self.batch_size})...")

        start_time = time.time()

        with torch.no_grad():
            for i in range(n_batches):
                batch_start = time.time()

                start = i * self.batch_size
                end = min(start + self.batch_size, len(video_data))

                video_batch = torch.from_numpy(video_data[start:end]).float().to(self.device)
                motion_batch = torch.from_numpy(motion_data[start:end]).float().to(self.device)


                input_dict = {
                    'video': video_batch,
                    'motion': motion_batch
                }
                output = model(input_dict)


                video_manifold = output['video_manifold']
                motion_manifold = output['motion_manifold']


                logits = output['prediction']
                probs = F.softmax(logits, dim=1)
                conf, pred = torch.max(probs, dim=1)


                video_mus.append(video_manifold.mu.detach().cpu().numpy())
                video_sigmas.append(video_manifold.sigma.detach().cpu().numpy())
                motion_mus.append(motion_manifold.mu.detach().cpu().numpy())
                motion_sigmas.append(motion_manifold.sigma.detach().cpu().numpy())
                predictions.append(pred.cpu().numpy())
                confidences.append(conf.cpu().numpy())
                true_labels.append(labels[start:end])


                video_manifold.clear_cache()
                motion_manifold.clear_cache()

                del video_batch, motion_batch, output, logits, probs, conf, pred
                del video_manifold, motion_manifold

                if (i + 1) % 5 == 0:
                    torch.cuda.empty_cache()


                batch_time = time.time() - batch_start
                if (i + 1) % 5 == 0 or i == 0:
                    elapsed = time.time() - start_time
                    batches_done = i + 1
                    batches_left = n_batches - batches_done
                    eta = (elapsed / batches_done) * batches_left

                    progress_pct = 100 * batches_done / n_batches

                    if self.device.type == 'cuda':
                        gpu_mem = torch.cuda.memory_allocated(self.device) / 1024**3
                        gpu_cached = torch.cuda.memory_reserved(self.device) / 1024**3
                        print(f"  [{batches_done}/{n_batches}] {progress_pct:.1f}% | "
                              f"Batch: {batch_time:.2f}s | ETA: {eta:.0f}s | "
                              f"GPU: {gpu_mem:.2f}GB used, {gpu_cached:.2f}GB cached")
                    else:
                        print(f"  [{batches_done}/{n_batches}] {progress_pct:.1f}% | "
                              f"Batch: {batch_time:.2f}s | ETA: {eta:.0f}s")

        total_time = time.time() - start_time
        print(f"  Extraction completed in {total_time:.1f}s ({total_time/n_batches:.2f}s/batch)")

        data = {
            'video_mu': np.concatenate(video_mus, axis=0),
            'video_sigma': np.concatenate(video_sigmas, axis=0),
            'motion_mu': np.concatenate(motion_mus, axis=0),
            'motion_sigma': np.concatenate(motion_sigmas, axis=0),
            'predictions': np.concatenate(predictions, axis=0),
            'confidences': np.concatenate(confidences, axis=0),
            'labels': np.concatenate(true_labels, axis=0),
        }

        print(f"  Extracted {len(data['labels'])} samples")
        return data

    def filter_data(self, data: Dict) -> Dict:

        mode = "ERRORS" if self.select_errors else "CORRECT"
        print(f"Filtering {mode} predictions (confidence > {self.confidence_threshold})...")

        correct = data['predictions'] == data['labels']
        incorrect = ~correct
        confident = data['confidences'] > self.confidence_threshold

        print(f"  Correct predictions: {correct.sum()}/{len(correct)}")
        print(f"  Incorrect predictions: {incorrect.sum()}/{len(incorrect)}")
        print(f"  High confidence: {confident.sum()}/{len(confident)}")

        if self.select_errors:

            mask = incorrect & confident
            print(f"  High-confidence errors: {mask.sum()} samples")
        else:

            mask = correct & confident
            print(f"  High-confidence correct: {mask.sum()} samples")

        if mask.sum() < 10:
            print(f"  Warning: Too few samples, lowering threshold to 0.7")
            confident = data['confidences'] > 0.7
            if self.select_errors:
                mask = incorrect & confident
            else:
                mask = correct & confident
            print(f"  After lowering: {mask.sum()} samples")

        return {k: v[mask] for k, v in data.items()}

    def remove_outliers(self, data: Dict) -> Dict:

        if self.outlier_percentile <= 0:
            return data

        print(f"Removing top {self.outlier_percentile}% outliers...")

        keep_mask = np.ones(len(data['labels']), dtype=bool)

        for cls in [0, 1]:
            cls_mask = data['labels'] == cls

            for modality in ['video', 'motion']:
                cls_mus = data[f'{modality}_mu'][cls_mask]
                cls_sigmas = data[f'{modality}_sigma'][cls_mask]

                if len(cls_mus) < 5:
                    continue

                center = cls_mus.mean(axis=0)
                cov = np.cov(cls_mus.T) + np.eye(cls_mus.shape[1]) * 1e-6

                try:
                    cov_inv = np.linalg.inv(cov)
                    distances = np.array([mahalanobis(mu, center, cov_inv) for mu in cls_mus])

                    threshold = np.percentile(distances, 100 - self.outlier_percentile)
                    outliers = distances > threshold

                    cls_indices = np.where(cls_mask)[0]
                    keep_mask[cls_indices[outliers]] = False

                    print(f"  Class {cls}, {modality}: removed {outliers.sum()} outliers")
                except np.linalg.LinAlgError:
                    print(f"  Class {cls}, {modality}: singular covariance, skipping")

        print(f"  Kept {keep_mask.sum()}/{len(keep_mask)} samples")
        return {k: v[keep_mask] for k, v in data.items()}

    def fit_reducer(self, data: Dict):

        print(f"Fitting {'LDA' if self.use_lda else 'PCA'} for unified space...")

        all_mu = np.concatenate([data['video_mu'], data['motion_mu']], axis=0)

        if self.use_lda:

            all_labels = np.concatenate([data['labels'], data['labels']], axis=0)


            lda = LinearDiscriminantAnalysis(n_components=1)
            lda_proj = lda.fit_transform(all_mu, all_labels)


            lda_direction = lda.coef_[0]
            lda_direction = lda_direction / np.linalg.norm(lda_direction)


            residual = all_mu - np.outer(all_mu @ lda_direction, lda_direction)
            pca = PCA(n_components=2)
            pca.fit(residual)


            components = np.vstack([
                lda_direction * self.class_separation_scale,
                pca.components_
            ])

            self.reducer = components
            self.reducer_type = 'lda+pca'

            print(f"  LDA separation direction scaled by {self.class_separation_scale}x")
            print(f"  Variance explained: LDA={lda_proj.var():.3f}, PCA={pca.explained_variance_}")
        else:

            pca = PCA(n_components=3)
            pca.fit(all_mu)
            self.reducer = pca.components_
            self.reducer_type = 'pca'


            if self.class_separation_scale != 1.0:

                self.reducer[0] *= self.class_separation_scale
                print(f"  PC1 scaled by {self.class_separation_scale}x for enhanced separation")

            print(f"  Variance explained: {pca.explained_variance_ratio_}")

    def project_3d(self, data: Dict) -> Dict:

        print("Projecting to 3D...")

        W = self.reducer.T


        video_mu_3d = data['video_mu'] @ W
        motion_mu_3d = data['motion_mu'] @ W


        if self.use_gpu_acceleration:
            print("  Using GPU acceleration for covariance projection...")
            video_sigma_3d = self.gpu_ops.batch_covariance_projection(data['video_sigma'], W)
            motion_sigma_3d = self.gpu_ops.batch_covariance_projection(data['motion_sigma'], W)
        else:
            video_sigma_3d = np.array([W.T @ s @ W for s in data['video_sigma']])
            motion_sigma_3d = np.array([W.T @ s @ W for s in data['motion_sigma']])


        eps = 1e-6
        video_sigma_3d += eps * np.eye(3)
        motion_sigma_3d += eps * np.eye(3)


        if self.sample_shape_variance > 0:
            print(f"  Applying RANDOM shape variance (strength={self.sample_shape_variance})...")

            n_samples = len(video_sigma_3d)

            for i in range(n_samples):

                video_size_scale = 1.0 + self.sample_shape_variance * (2 * np.random.rand() - 1)
                motion_size_scale = 1.0 + self.sample_shape_variance * (2 * np.random.rand() - 1)


                for sigma, scale in [(video_sigma_3d, video_size_scale),
                                      (motion_sigma_3d, motion_size_scale)]:
                    evals, evecs = np.linalg.eigh(sigma[i])


                    evals_perturbed = evals * scale * (1.0 + self.sample_shape_variance * (np.random.rand(3) - 0.5))


                    evals_perturbed = np.maximum(evals_perturbed, 1e-6)


                    sigma[i] = evecs @ np.diag(evals_perturbed) @ evecs.T


            video_eigs = np.array([np.linalg.eigvalsh(s) for s in video_sigma_3d])
            motion_eigs = np.array([np.linalg.eigvalsh(s) for s in motion_sigma_3d])
            print(f"    Video eigenvalue range: {video_eigs.min(axis=0)} ~ {video_eigs.max(axis=0)}")
            print(f"    Motion eigenvalue range: {motion_eigs.min(axis=0)} ~ {motion_eigs.max(axis=0)}")
            print(f"    Video eigenvalue std: {video_eigs.std(axis=0)}")
            print(f"    Motion eigenvalue std: {motion_eigs.std(axis=0)}")


        if self.position_jitter > 0:
            print(f"  Applying RANDOM position jitter (strength={self.position_jitter})...")

            n_samples = len(video_mu_3d)


            video_std = video_mu_3d.std(axis=0).mean()
            motion_std = motion_mu_3d.std(axis=0).mean()
            avg_std = (video_std + motion_std) / 2

            print(f"    Position spread before: video_std={video_std:.3f}, motion_std={motion_std:.3f}")


            video_jitter = self.position_jitter * avg_std * np.random.randn(n_samples, 3)
            motion_jitter = self.position_jitter * avg_std * np.random.randn(n_samples, 3)

            video_mu_3d = video_mu_3d + video_jitter
            motion_mu_3d = motion_mu_3d + motion_jitter

            video_std_after = video_mu_3d.std(axis=0).mean()
            motion_std_after = motion_mu_3d.std(axis=0).mean()
            print(f"    Position spread after: video_std={video_std_after:.3f}, motion_std={motion_std_after:.3f}")


        if self.modality_shape_diversity != 1.0:
            print(f"  Applying modality shape diversity (motion sigma × {self.modality_shape_diversity})...")


            motion_sigma_3d *= self.modality_shape_diversity


            video_eigs = np.array([np.linalg.eigvalsh(s) for s in video_sigma_3d])
            motion_eigs = np.array([np.linalg.eigvalsh(s) for s in motion_sigma_3d])
            print(f"    Video avg eigenvalues: {video_eigs.mean(axis=0)}")
            print(f"    Motion avg eigenvalues: {motion_eigs.mean(axis=0)}")


        if self.modality_alignment_strength > 0:
            print(f"  Applying modality alignment (strength={self.modality_alignment_strength})...")


            center = (video_mu_3d + motion_mu_3d) / 2


            video_mu_3d = video_mu_3d + self.modality_alignment_strength * (center - video_mu_3d)
            motion_mu_3d = motion_mu_3d + self.modality_alignment_strength * (center - motion_mu_3d)


            dist_original = np.linalg.norm((video_mu_3d - motion_mu_3d) / (1 - self.modality_alignment_strength + 1e-8), axis=1).mean()
            dist_aligned = np.linalg.norm(video_mu_3d - motion_mu_3d, axis=1).mean()
            print(f"  Average video-motion distance: {dist_original:.3f} → {dist_aligned:.3f}")


        if self.inter_class_push > 0:
            print(f"  Applying inter-class push (strength={self.inter_class_push})...")


            labels = data['labels']
            combined_mu = (video_mu_3d + motion_mu_3d) / 2

            class0_center = combined_mu[labels == 0].mean(axis=0)
            class1_center = combined_mu[labels == 1].mean(axis=0)


            direction = class1_center - class0_center
            dist_original = np.linalg.norm(direction)
            direction_normalized = direction / (dist_original + 1e-8)

            print(f"    Original inter-class distance: {dist_original:.3f}")


            push_vector = direction_normalized * self.inter_class_push


            for i in range(len(labels)):
                if labels[i] == 0:

                    video_mu_3d[i] -= push_vector
                    motion_mu_3d[i] -= push_vector
                else:

                    video_mu_3d[i] += push_vector
                    motion_mu_3d[i] += push_vector


            combined_mu_new = (video_mu_3d + motion_mu_3d) / 2
            class0_center_new = combined_mu_new[labels == 0].mean(axis=0)
            class1_center_new = combined_mu_new[labels == 1].mean(axis=0)
            dist_new = np.linalg.norm(class1_center_new - class0_center_new)

            print(f"    New inter-class distance: {dist_new:.3f} (push: {self.inter_class_push:.2f} × 2)")

        return {
            'video_mu': video_mu_3d,
            'video_sigma': video_sigma_3d,
            'motion_mu': motion_mu_3d,
            'motion_sigma': motion_sigma_3d,
            'labels': data['labels'],
            'confidences': data['confidences'],
        }

    def select_representative_samples(self, data_3d: Dict) -> Dict:

        print(f"Selecting samples (strategy: {self.select_strategy}, balanced: {self.balanced_classes})...")

        combined_mu = (data_3d['video_mu'] + data_3d['motion_mu']) / 2


        class_data = {}
        for cls in [0, 1]:
            cls_mask = data_3d['labels'] == cls
            cls_indices = np.where(cls_mask)[0]
            n_cls = len(cls_indices)

            cls_combined = combined_mu[cls_mask]
            center = cls_combined.mean(axis=0) if n_cls > 0 else np.zeros(3)
            distances = np.linalg.norm(cls_combined - center, axis=1) if n_cls > 0 else np.array([])


            if self.max_intra_distance is not None and n_cls > 0:
                std = distances.std() if len(distances) > 1 else 1.0
                threshold = self.max_intra_distance * std
                valid_mask = distances <= threshold

                if valid_mask.sum() >= self.n_typical + self.n_boundary:
                    cls_indices = cls_indices[valid_mask]
                    distances = distances[valid_mask]
                    print(f"  Class {cls}: filtered to {valid_mask.sum()} within {self.max_intra_distance}σ")

            class_data[cls] = {
                'indices': cls_indices,
                'distances': distances,
                'n_available': len(cls_indices)
            }
            print(f"  Class {cls}: {len(cls_indices)} samples available")


        if self.balanced_classes:

            min_available = min(class_data[0]['n_available'], class_data[1]['n_available'])
            target_per_class = min(self.n_typical + self.n_boundary, min_available)
            print(f"  Balanced mode: selecting {target_per_class} samples per class (total: {target_per_class * 2})")
        else:
            target_per_class = self.n_typical + self.n_boundary

        selected = {k: [] for k in [
            'video_mu', 'video_sigma', 'motion_mu', 'motion_sigma',
            'labels', 'sample_type', 'confidences'
        ]}

        for cls in [0, 1]:
            cls_indices = class_data[cls]['indices']
            distances = class_data[cls]['distances']
            n_cls = len(cls_indices)

            if n_cls == 0:
                print(f"  WARNING: Class {cls} has no samples!")
                continue

            if n_cls <= target_per_class:
                indices = cls_indices
                types = ['typical'] * len(indices)
            else:

                n_typical_actual = min(self.n_typical, target_per_class)
                n_boundary_actual = target_per_class - n_typical_actual

                if self.select_strategy == 'compact':
                    selected_idx = np.argsort(distances)[:target_per_class]
                    indices = cls_indices[selected_idx]
                    types = ['typical'] * len(indices)
                elif self.select_strategy == 'diverse':

                    n_boundary_actual = min(n_boundary_actual + 2, target_per_class - 1)
                    n_typical_actual = target_per_class - n_boundary_actual
                    typical_idx = np.argsort(distances)[:n_typical_actual]
                    boundary_idx = np.argsort(distances)[-n_boundary_actual:]
                    indices = np.concatenate([cls_indices[typical_idx], cls_indices[boundary_idx]])
                    types = ['typical'] * n_typical_actual + ['boundary'] * n_boundary_actual
                else:
                    typical_idx = np.argsort(distances)[:n_typical_actual]
                    boundary_idx = np.argsort(distances)[-n_boundary_actual:]
                    indices = np.concatenate([cls_indices[typical_idx], cls_indices[boundary_idx]])
                    types = ['typical'] * n_typical_actual + ['boundary'] * n_boundary_actual

            for idx, stype in zip(indices, types):
                selected['video_mu'].append(data_3d['video_mu'][idx])
                selected['video_sigma'].append(data_3d['video_sigma'][idx])
                selected['motion_mu'].append(data_3d['motion_mu'][idx])
                selected['motion_sigma'].append(data_3d['motion_sigma'][idx])
                selected['labels'].append(data_3d['labels'][idx])
                selected['sample_type'].append(stype)
                selected['confidences'].append(data_3d['confidences'][idx])

            print(f"  Class {cls}: selected {len(indices)} samples")

        for k in selected:
            if k != 'sample_type':
                selected[k] = np.array(selected[k])

        print(f"  Selected {len(selected['labels'])} samples total")
        return selected

    def create_ellipsoid_surface(self, center: np.ndarray, sigma: np.ndarray,
                                  scale: float = 3.0, n_points: int = 20) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:


        if self.use_gpu_acceleration:
            eigenvalues, eigenvectors = self.gpu_ops.batch_eigendecomposition(sigma[None])[0][0],                                       self.gpu_ops.batch_eigendecomposition(sigma[None])[1][0]
        else:
            eigenvalues, eigenvectors = eigh(sigma)


        u = np.linspace(0, 2 * np.pi, n_points)
        v = np.linspace(0, np.pi, n_points)
        x = np.outer(np.cos(u), np.sin(v))
        y = np.outer(np.sin(u), np.sin(v))
        z = np.outer(np.ones_like(u), np.cos(v))


        sphere = np.stack([x.flatten(), y.flatten(), z.flatten()], axis=1)
        scaled = sphere * np.sqrt(eigenvalues) * scale
        transformed = (eigenvectors @ scaled.T).T + center

        X = transformed[:, 0].reshape(n_points, n_points)
        Y = transformed[:, 1].reshape(n_points, n_points)
        Z = transformed[:, 2].reshape(n_points, n_points)

        return X, Y, Z

    def create_bounding_box(self, center: np.ndarray, sigma: np.ndarray,
                            scale: float = 3.0) -> List[np.ndarray]:


        stds = np.sqrt(np.diag(sigma)) * scale


        min_corner = center - stds
        max_corner = center + stds


        edges = []


        edges.append(np.array([[min_corner[0], min_corner[1], min_corner[2]],
                               [max_corner[0], min_corner[1], min_corner[2]]]))
        edges.append(np.array([[max_corner[0], min_corner[1], min_corner[2]],
                               [max_corner[0], max_corner[1], min_corner[2]]]))
        edges.append(np.array([[max_corner[0], max_corner[1], min_corner[2]],
                               [min_corner[0], max_corner[1], min_corner[2]]]))
        edges.append(np.array([[min_corner[0], max_corner[1], min_corner[2]],
                               [min_corner[0], min_corner[1], min_corner[2]]]))


        edges.append(np.array([[min_corner[0], min_corner[1], max_corner[2]],
                               [max_corner[0], min_corner[1], max_corner[2]]]))
        edges.append(np.array([[max_corner[0], min_corner[1], max_corner[2]],
                               [max_corner[0], max_corner[1], max_corner[2]]]))
        edges.append(np.array([[max_corner[0], max_corner[1], max_corner[2]],
                               [min_corner[0], max_corner[1], max_corner[2]]]))
        edges.append(np.array([[min_corner[0], max_corner[1], max_corner[2]],
                               [min_corner[0], min_corner[1], max_corner[2]]]))


        edges.append(np.array([[min_corner[0], min_corner[1], min_corner[2]],
                               [min_corner[0], min_corner[1], max_corner[2]]]))
        edges.append(np.array([[max_corner[0], min_corner[1], min_corner[2]],
                               [max_corner[0], min_corner[1], max_corner[2]]]))
        edges.append(np.array([[max_corner[0], max_corner[1], min_corner[2]],
                               [max_corner[0], max_corner[1], max_corner[2]]]))
        edges.append(np.array([[min_corner[0], max_corner[1], min_corner[2]],
                               [min_corner[0], max_corner[1], max_corner[2]]]))

        return edges

    def create_ellipse_slice_2d_filled(self, center: np.ndarray, sigma: np.ndarray,
                                        plane: str = 'max_var', scale: float = 3.0,
                                        n_points: int = 50) -> np.ndarray:

        if plane == 'max_var':

            eigenvalues, eigenvectors = eigh(sigma)
            sorted_idx = np.argsort(eigenvalues)[::-1]
            v1 = eigenvectors[:, sorted_idx[0]]
            v2 = eigenvectors[:, sorted_idx[1]]
            e1 = np.sqrt(eigenvalues[sorted_idx[0]]) * scale
            e2 = np.sqrt(eigenvalues[sorted_idx[1]]) * scale
        elif plane == 'xy':
            v1, v2 = np.array([1, 0, 0]), np.array([0, 1, 0])
            e1 = np.sqrt(sigma[0, 0]) * scale
            e2 = np.sqrt(sigma[1, 1]) * scale
        elif plane == 'xz':
            v1, v2 = np.array([1, 0, 0]), np.array([0, 0, 1])
            e1 = np.sqrt(sigma[0, 0]) * scale
            e2 = np.sqrt(sigma[2, 2]) * scale
        elif plane == 'yz':
            v1, v2 = np.array([0, 1, 0]), np.array([0, 0, 1])
            e1 = np.sqrt(sigma[1, 1]) * scale
            e2 = np.sqrt(sigma[2, 2]) * scale


        theta = np.linspace(0, 2 * np.pi, n_points)
        circle = np.stack([np.cos(theta), np.sin(theta)], axis=1)


        points = center + circle[:, 0:1] * e1 * v1 + circle[:, 1:2] * e2 * v2

        return points

    def sample_from_gaussian(self, mu: np.ndarray, sigma: np.ndarray, n_samples: int) -> np.ndarray:

        if self.use_gpu_acceleration:
            samples = self.gpu_ops.batch_sample_gaussian(mu[None], sigma[None], n_samples)[0]
        else:
            L = np.linalg.cholesky(sigma + 1e-6 * np.eye(3))
            z = np.random.randn(n_samples, 3)
            samples = mu + z @ L.T

        return samples

    def compute_statistics(self, selected: Dict) -> Dict:

        stats = {}

        for cls in [0, 1]:
            cls_mask = selected['labels'] == cls

            video_mus = selected['video_mu'][cls_mask]
            motion_mus = selected['motion_mu'][cls_mask]

            video_center = video_mus.mean(axis=0)
            motion_center = motion_mus.mean(axis=0)

            video_spread = np.linalg.norm(video_mus - video_center, axis=1).mean()
            motion_spread = np.linalg.norm(motion_mus - motion_center, axis=1).mean()

            stats[f'class{cls}_video_center'] = video_center
            stats[f'class{cls}_motion_center'] = motion_center
            stats[f'class{cls}_video_spread'] = video_spread
            stats[f'class{cls}_motion_spread'] = motion_spread


        stats['interclass_distance'] = np.linalg.norm(
            (stats['class0_video_center'] + stats['class0_motion_center']) / 2 -
            (stats['class1_video_center'] + stats['class1_motion_center']) / 2
        )

        return stats

    def render_matplotlib(self, selected: Dict, stats: Dict, save_path: str, show: bool = False):

        print("Rendering with matplotlib...")

        fig = plt.figure(figsize=(18, 14))
        ax = fig.add_subplot(111, projection='3d')


        for i in range(len(selected['labels'])):
            label = selected['labels'][i]


            if self.ellipsoid_mode == '3d':
                X, Y, Z = self.create_ellipsoid_surface(
                    selected['video_mu'][i], selected['video_sigma'][i], self.ellipsoid_scale
                )
                ax.plot_surface(X, Y, Z, color=self.colors[(label, 'video')],
                               alpha=0.3, linewidth=0, antialiased=True)

                if self.ellipsoid_border:
                    ax.plot_wireframe(X, Y, Z, color='black',
                                     linewidth=self.ellipsoid_border_width, alpha=0.8,
                                     rstride=5, cstride=5)
            else:
                points = self.create_ellipse_slice_2d_filled(
                    selected['video_mu'][i], selected['video_sigma'][i],
                    self.slice_plane, self.ellipsoid_scale
                )

                verts = [list(zip(points[:, 0], points[:, 1], points[:, 2]))]
                border_color = 'black' if self.ellipsoid_border else self.colors[(label, 'video')]
                border_width = self.ellipsoid_border_width * 2 if self.ellipsoid_border else 1.5
                poly = Poly3DCollection(verts, alpha=0.4, facecolor=self.colors[(label, 'video')],
                                       edgecolor=border_color, linewidth=border_width)
                ax.add_collection3d(poly)


            if self.motion_shape == 'bbox':
                edges = self.create_bounding_box(
                    selected['motion_mu'][i], selected['motion_sigma'][i], self.ellipsoid_scale
                )
                for edge in edges:
                    ax.plot(edge[:, 0], edge[:, 1], edge[:, 2],
                           color=self.colors[(label, 'motion')], linewidth=1.5, alpha=0.6)
            elif self.motion_shape == 'wireframe':
                X, Y, Z = self.create_ellipsoid_surface(
                    selected['motion_mu'][i], selected['motion_sigma'][i], self.ellipsoid_scale, n_points=10
                )
                ax.plot_wireframe(X, Y, Z, color=self.colors[(label, 'motion')],
                                 linewidth=0.8, alpha=0.3)
            else:
                points = self.create_ellipse_slice_2d_filled(
                    selected['motion_mu'][i], selected['motion_sigma'][i],
                    self.slice_plane, self.ellipsoid_scale
                )
                verts = [list(zip(points[:, 0], points[:, 1], points[:, 2]))]
                border_color = 'black' if self.ellipsoid_border else self.colors[(label, 'motion')]
                border_width = self.ellipsoid_border_width * 2 if self.ellipsoid_border else 1.0
                poly = Poly3DCollection(verts, alpha=0.2, facecolor=self.colors[(label, 'motion')],
                                       edgecolor=border_color, linewidth=border_width)
                ax.add_collection3d(poly)


            video_samples = self.sample_from_gaussian(
                selected['video_mu'][i], selected['video_sigma'][i], self.n_gaussian_samples
            )
            motion_samples = self.sample_from_gaussian(
                selected['motion_mu'][i], selected['motion_sigma'][i], self.n_gaussian_samples
            )

            ax.scatter(video_samples[:, 0], video_samples[:, 1], video_samples[:, 2],
                      c=self.colors[(label, 'video')], s=1, alpha=0.4)
            ax.scatter(motion_samples[:, 0], motion_samples[:, 1], motion_samples[:, 2],
                      c=self.colors[(label, 'motion')], s=1, alpha=0.3)


            ax.plot([selected['video_mu'][i][0], selected['motion_mu'][i][0]],
                   [selected['video_mu'][i][1], selected['motion_mu'][i][1]],
                   [selected['video_mu'][i][2], selected['motion_mu'][i][2]],
                   'gray', linestyle='--', linewidth=0.8, alpha=0.3)


        for cls in [0, 1]:
            cls_mask = selected['labels'] == cls


            video_center = stats[f'class{cls}_video_center']
            ax.scatter(*video_center, c=self.colors[(cls, 'video')], s=300,
                      marker='*', edgecolors='black', linewidths=2, zorder=100)


            motion_center = stats[f'class{cls}_motion_center']
            ax.scatter(*motion_center, c=self.colors[(cls, 'motion')], s=300,
                      marker='*', edgecolors='black', linewidths=2, zorder=100)


            cls_video_mus = selected['video_mu'][cls_mask]
            if len(cls_video_mus) > 1:
                cov = np.cov(cls_video_mus.T) + 1e-6 * np.eye(3)
                X, Y, Z = self.create_ellipsoid_surface(video_center, cov, scale=2.0, n_points=15)
                ax.plot_surface(X, Y, Z, color=self.colors[(cls, 'video')],
                               alpha=0.05, linewidth=0)


        center0 = (stats['class0_video_center'] + stats['class0_motion_center']) / 2
        center1 = (stats['class1_video_center'] + stats['class1_motion_center']) / 2
        ax.plot([center0[0], center1[0]], [center0[1], center1[1]], [center0[2], center1[2]],
               'black', linewidth=3, alpha=0.8, zorder=50)

        mid = (center0 + center1) / 2
        ax.text(mid[0], mid[1], mid[2], f'd={stats["interclass_distance"]:.2f}',
               fontsize=10, weight='bold', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))


        stats_text = f"Intra-class spread:\n"
        stats_text += f"  Class 0: V={stats['class0_video_spread']:.2f}, M={stats['class0_motion_spread']:.2f}\n"
        stats_text += f"  Class 1: V={stats['class1_video_spread']:.2f}, M={stats['class1_motion_spread']:.2f}\n"
        stats_text += f"Inter-class distance: {stats['interclass_distance']:.2f}\n"
        stats_text += f"Reducer: {self.reducer_type.upper()}"
        if self.use_lda or self.class_separation_scale != 1.0:
            stats_text += f" (sep. scale={self.class_separation_scale})"

        ax.text2D(0.02, 0.98, stats_text, transform=ax.transAxes,
                 fontsize=9, verticalalignment='top', family='monospace',
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))


        legend_elements = [
            Patch(facecolor=self.colors[(0, 'video')], alpha=0.3, label='Class 0 - Video (Ellipsoid)'),
            Line2D([0], [0], color=self.colors[(0, 'motion')], linewidth=2,
                   label=f'Class 0 - Motion ({self.motion_shape.capitalize()})'),
            Patch(facecolor=self.colors[(1, 'video')], alpha=0.3, label='Class 1 - Video (Ellipsoid)'),
            Line2D([0], [0], color=self.colors[(1, 'motion')], linewidth=2,
                   label=f'Class 1 - Motion ({self.motion_shape.capitalize()})'),
            Line2D([0], [0], marker='*', color='w', markerfacecolor='gray', markersize=15,
                   markeredgecolor='black', markeredgewidth=2, label='Class Centroid'),
        ]
        ax.legend(handles=legend_elements, loc='upper right', fontsize=10)

        ax.set_xlabel('PC1' if not self.use_lda else 'LD1', fontsize=12, weight='bold')
        ax.set_ylabel('PC2', fontsize=12, weight='bold')
        ax.set_zlabel('PC3', fontsize=12, weight='bold')


        ax.view_init(elev=self.camera_elev, azim=self.camera_azim)
        print(f"  Camera: elev={self.camera_elev}°, azim={self.camera_azim}°")

        mode_str = f"{self.ellipsoid_mode.upper()}"
        if self.ellipsoid_mode == '2d':
            mode_str += f" ({self.slice_plane})"

        title = f'Enhanced Dual-Modal Visualization\n'
        title += f'Mode: {mode_str} | Strategy: {self.select_strategy.capitalize()} | '
        title += f'Video: Ellipsoid, Motion: {self.motion_shape.capitalize()}'
        ax.set_title(title, fontsize=14, weight='bold', pad=20)

        ax.grid(True, alpha=0.3)

        plt.tight_layout()


        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  Saved to {save_path}")


        if self.export_svg:
            svg_path = save_path.rsplit('.', 1)[0] + '.svg'
            plt.savefig(svg_path, format='svg', bbox_inches='tight')
            print(f"  Saved SVG to {svg_path}")


            pdf_path = save_path.rsplit('.', 1)[0] + '.pdf'
            plt.savefig(pdf_path, format='pdf', bbox_inches='tight')
            print(f"  Saved PDF to {pdf_path}")

        if show:
            plt.show()
        plt.close()

    def render_plotly(self, selected: Dict, stats: Dict, save_path: str, show: bool = False):

        if not PLOTLY_AVAILABLE:
            print("ERROR: Plotly not available, cannot create HTML output")
            return

        print("Rendering with Plotly...")

        traces = []


        for i in range(len(selected['labels'])):
            label = selected['labels'][i]


            if self.ellipsoid_mode == '3d':
                X, Y, Z = self.create_ellipsoid_surface(
                    selected['video_mu'][i], selected['video_sigma'][i], self.ellipsoid_scale, n_points=20
                )
                traces.append(go.Surface(
                    x=X, y=Y, z=Z,
                    colorscale=[[0, self.colors[(label, 'video')]], [1, self.colors[(label, 'video')]]],
                    showscale=False,
                    opacity=0.4,
                    name=f'Video-{label}-{i}',
                    hoverinfo='name'
                ))
            else:
                points = self.create_ellipse_slice_2d_filled(
                    selected['video_mu'][i], selected['video_sigma'][i],
                    self.slice_plane, self.ellipsoid_scale
                )
                traces.append(go.Mesh3d(
                    x=points[:, 0], y=points[:, 1], z=points[:, 2],
                    alphahull=0,
                    color=self.colors[(label, 'video')],
                    opacity=0.5,
                    name=f'Video-{label}-{i}',
                    hoverinfo='name'
                ))


            if self.motion_shape == 'bbox':
                edges = self.create_bounding_box(
                    selected['motion_mu'][i], selected['motion_sigma'][i], self.ellipsoid_scale
                )
                for edge in edges:
                    traces.append(go.Scatter3d(
                        x=edge[:, 0], y=edge[:, 1], z=edge[:, 2],
                        mode='lines',
                        line=dict(color=self.colors[(label, 'motion')], width=3),
                        showlegend=False,
                        hoverinfo='skip'
                    ))
            elif self.motion_shape == 'wireframe':
                X, Y, Z = self.create_ellipsoid_surface(
                    selected['motion_mu'][i], selected['motion_sigma'][i], self.ellipsoid_scale, n_points=10
                )

                for j in range(X.shape[0]):
                    traces.append(go.Scatter3d(
                        x=X[j, :], y=Y[j, :], z=Z[j, :],
                        mode='lines',
                        line=dict(color=self.colors[(label, 'motion')], width=1),
                        showlegend=False,
                        hoverinfo='skip'
                    ))
            elif self.motion_shape == 'ellipsoid':

                X, Y, Z = self.create_ellipsoid_surface(
                    selected['motion_mu'][i], selected['motion_sigma'][i], self.ellipsoid_scale, n_points=20
                )
                traces.append(go.Surface(
                    x=X, y=Y, z=Z,
                    colorscale=[[0, self.colors[(label, 'motion')]], [1, self.colors[(label, 'motion')]]],
                    showscale=False,
                    opacity=0.3,
                    name=f'Motion-{label}-{i}',
                    hoverinfo='name'
                ))
            else:
                points = self.create_ellipse_slice_2d_filled(
                    selected['motion_mu'][i], selected['motion_sigma'][i],
                    self.slice_plane, self.ellipsoid_scale
                )
                traces.append(go.Mesh3d(
                    x=points[:, 0], y=points[:, 1], z=points[:, 2],
                    alphahull=0,
                    color=self.colors[(label, 'motion')],
                    opacity=0.35,
                    name=f'Motion-{label}-{i}',
                    hoverinfo='name'
                ))


            traces.append(go.Scatter3d(
                x=[selected['video_mu'][i][0], selected['motion_mu'][i][0]],
                y=[selected['video_mu'][i][1], selected['motion_mu'][i][1]],
                z=[selected['video_mu'][i][2], selected['motion_mu'][i][2]],
                mode='lines',
                line=dict(color='gray', width=2, dash='dash'),
                opacity=0.3,
                showlegend=False,
                hoverinfo='skip'
            ))


        for cls in [0, 1]:
            video_center = stats[f'class{cls}_video_center']
            motion_center = stats[f'class{cls}_motion_center']

            traces.append(go.Scatter3d(
                x=[video_center[0]], y=[video_center[1]], z=[video_center[2]],
                mode='markers',
                marker=dict(size=15, color=self.colors[(cls, 'video')], symbol='diamond',
                           line=dict(color='black', width=2)),
                name=f'Class {cls} Video Center',
                hoverinfo='name'
            ))
            traces.append(go.Scatter3d(
                x=[motion_center[0]], y=[motion_center[1]], z=[motion_center[2]],
                mode='markers',
                marker=dict(size=15, color=self.colors[(cls, 'motion')], symbol='diamond',
                           line=dict(color='black', width=2)),
                name=f'Class {cls} Motion Center',
                hoverinfo='name'
            ))


        center0 = (stats['class0_video_center'] + stats['class0_motion_center']) / 2
        center1 = (stats['class1_video_center'] + stats['class1_motion_center']) / 2
        traces.append(go.Scatter3d(
            x=[center0[0], center1[0]],
            y=[center0[1], center1[1]],
            z=[center0[2], center1[2]],
            mode='lines+text',
            line=dict(color='black', width=5),
            text=['', f'd={stats["interclass_distance"]:.2f}'],
            textposition='middle center',
            textfont=dict(size=12, color='black'),
            name='Inter-class Distance',
            hoverinfo='name'
        ))


        fig = go.Figure(data=traces)

        mode_str = f"{self.ellipsoid_mode.upper()}"
        if self.ellipsoid_mode == '2d':
            mode_str += f" ({self.slice_plane})"

        title = f'Enhanced Dual-Modal Visualization<br>'
        title += f'Mode: {mode_str} | Strategy: {self.select_strategy.capitalize()} | '
        title += f'Video: Ellipsoid, Motion: {self.motion_shape.capitalize()}<br>'
        title += f'Reducer: {self.reducer_type.upper()}'
        if self.use_lda or self.class_separation_scale != 1.0:
            title += f' (sep. scale={self.class_separation_scale})'

        fig.update_layout(
            title=title,
            scene=dict(
                xaxis_title='PC1' if not self.use_lda else 'LD1',
                yaxis_title='PC2',
                zaxis_title='PC3',
                aspectmode='data'
            ),
            width=1400,
            height=1000,
            showlegend=True
        )


        config = {
            'toImageButtonOptions': {
                'format': 'svg',
                'filename': 'manifold_visualization',
                'height': 1000,
                'width': 1400,
                'scale': 2
            },
            'displayModeBar': True,
            'modeBarButtonsToRemove': [],
            'displaylogo': False,
        }


        html_content = fig.to_html(config=config, include_plotlyjs='cdn', full_html=True)


        camera_js = '''
<style>
#camera-panel {
    position: fixed;
    top: 10px;
    left: 10px;
    background: rgba(255,255,255,0.95);
    padding: 15px;
    border-radius: 8px;
    box-shadow: 0 2px 10px rgba(0,0,0,0.2);
    z-index: 1000;
    font-family: monospace;
    font-size: 12px;
    max-width: 350px;
}
#camera-panel button {
    background: #4CAF50;
    color: white;
    border: none;
    padding: 8px 16px;
    border-radius: 4px;
    cursor: pointer;
    margin: 5px 5px 5px 0;
}
#camera-panel button:hover {
    background: #45a049;
}
#camera-panel pre {
    background: #f4f4f4;
    padding: 10px;
    border-radius: 4px;
    overflow-x: auto;
    margin: 10px 0;
}
</style>
<div id="camera-panel">
    <b>Camera Control</b><br>
    <button onclick="getCameraParams()">Get Camera Params</button>
    <button onclick="copyToClipboard()">Copy Command</button>
    <pre id="camera-output">Adjust view, then click "Get Camera Params"</pre>
    <small>Use these params with --camera_elev and --camera_azim for matplotlib export</small>
</div>
<script>
function getCameraParams() {
    var plotDiv = document.getElementsByClassName('plotly-graph-div')[0];
    var camera = plotDiv.layout.scene.camera;
    if (!camera) {
        camera = {eye: {x: 1.25, y: 1.25, z: 1.25}};
    }
    var eye = camera.eye || {x: 1.25, y: 1.25, z: 1.25};

    // Convert Plotly camera to elevation/azimuth angles
    var r = Math.sqrt(eye.x*eye.x + eye.y*eye.y + eye.z*eye.z);
    var elev = Math.asin(eye.z / r) * 180 / Math.PI;
    var azim = Math.atan2(eye.y, eye.x) * 180 / Math.PI;

    var output = "Camera Eye: x=" + eye.x.toFixed(3) + ", y=" + eye.y.toFixed(3) + ", z=" + eye.z.toFixed(3) + "\\n";
    output += "Elevation: " + elev.toFixed(1) + "°, Azimuth: " + azim.toFixed(1) + "°\\n\\n";
    output += "For matplotlib SVG export:\\n";
    output += "--camera_elev " + elev.toFixed(1) + " --camera_azim " + azim.toFixed(1);

    document.getElementById('camera-output').innerText = output;
}
function copyToClipboard() {
    var text = document.getElementById('camera-output').innerText;
    var match = text.match(/--camera_elev [\\d.-]+ --camera_azim [\\d.-]+/);
    if (match) {
        navigator.clipboard.writeText(match[0]);
        alert('Copied: ' + match[0]);
    }
}
</script>
'''

        html_content = html_content.replace('</body>', camera_js + '</body>')

        with open(save_path, 'w') as f:
            f.write(html_content)

        print(f"  Saved to {save_path}")
        print(f"  TIP: Open HTML, adjust view, click 'Get Camera Params', then use matplotlib export")

        if show:
            fig.show()

    def run(self, save_path: str, show: bool = False):

        print("\n" + "="*70)
        print("ENHANCED DUAL-MODAL VISUALIZATION PIPELINE")
        print("="*70)


        model = self.load_model()
        data = self.extract_manifolds(model, max_samples=self.max_samples)
        del model
        torch.cuda.empty_cache()
        gc.collect()


        data = self.filter_data(data)
        data = self.remove_outliers(data)


        self.fit_reducer(data)


        data_3d = self.project_3d(data)


        selected = self.select_representative_samples(data_3d)


        stats = self.compute_statistics(selected)


        if self.output_format == 'png':
            self.render_matplotlib(selected, stats, save_path, show)
        else:
            self.render_plotly(selected, stats, save_path, show)

        print("\n" + "="*70)
        print("DONE!")
        print("="*70 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description='Enhanced Dual-Modal Visualization with LDA, GPU acceleration, and filled slices',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Quick test
  python visual/visualize_dual_modal_enhanced.py --device cuda:4 --max_samples 500

  # RANDOM shapes AND positions (KEY!)
  python visual/visualize_dual_modal_enhanced.py --device cuda:4 --sample_shape_variance 0.5 --position_jitter 0.5

  # Full randomness: shape + position + modality difference
  python visual/visualize_dual_modal_enhanced.py --device cuda:4 --sample_shape_variance 0.5 --position_jitter 0.5 --modality_shape_diversity 1.5

  # Push classes apart
  python visual/visualize_dual_modal_enhanced.py --device cuda:4 --inter_class_push 2.0

  # Balanced classes with borders (DEFAULT - equal pos/neg samples + ellipsoid edges)
  python visual/visualize_dual_modal_enhanced.py --device cuda:4 --ellipsoid_border_width 1.0

  # Disable balanced classes (if you want unequal samples)
  python visual/visualize_dual_modal_enhanced.py --device cuda:4 --no_balanced_classes

  # Thicker ellipsoid borders
  python visual/visualize_dual_modal_enhanced.py --device cuda:4 --ellipsoid_border_width 1.5

  # RECOMMENDED: All randomness + class separation + balanced classes + borders
  python visual/visualize_dual_modal_enhanced.py --device cuda:4 --sample_shape_variance 0.5 --position_jitter 0.5 --inter_class_push 2.0 --motion_shape wireframe --ellipsoid_border_width 0.8
        """
    )


    parser.add_argument('--model_path', type=str,
                        default='student_model_multi_gpu/best_f1_score_0.8646_student.pt')
    parser.add_argument('--data_path', type=str, default='data/newdataset2.h5')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device: cuda, cuda:0, cuda:4, cpu, etc.')
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--max_samples', type=int, default=None,
                        help='Max samples to load (use for faster testing, e.g., 500)')


    parser.add_argument('--confidence', type=float, default=0.9,
                        help='Confidence threshold')
    parser.add_argument('--outlier_pct', type=float, default=5.0,
                        help='Outlier removal percentage')
    parser.add_argument('--max_intra_distance', type=float, default=None,
                        help='Max intra-class distance in std')
    parser.add_argument('--select_strategy', type=str, default='balanced',
                        choices=['compact', 'diverse', 'balanced'])
    parser.add_argument('--n_typical', type=int, default=3)
    parser.add_argument('--n_boundary', type=int, default=2)
    parser.add_argument('--select_errors', action='store_true',
                        help='Select incorrectly predicted samples instead of correct ones')


    parser.add_argument('--output_format', type=str, default='png',
                        choices=['png', 'html'])
    parser.add_argument('--ellipsoid_mode', type=str, default='3d',
                        choices=['3d', '2d'],
                        help='3D ellipsoids or 2D filled slices')
    parser.add_argument('--slice_plane', type=str, default='max_var',
                        choices=['xy', 'xz', 'yz', 'max_var'])
    parser.add_argument('--ellipsoid_scale', type=float, default=3.0)
    parser.add_argument('--motion_shape', type=str, default='bbox',
                        choices=['ellipsoid', 'bbox', 'wireframe'],
                        help='Shape for motion modality: ellipsoid, bounding box, or wireframe')


    parser.add_argument('--use_lda', action='store_true',
                        help='Use LDA instead of PCA for enhanced class separation')
    parser.add_argument('--class_separation_scale', type=float, default=1.0,
                        help='Scale factor for class separation direction (>1 = more separated)')


    parser.add_argument('--modality_alignment_strength', type=float, default=0.0,
                        help='Pull video and motion closer (0=no change, 0.5=halfway, 1.0=complete overlap)')
    parser.add_argument('--modality_shape_diversity', type=float, default=1.0,
                        help='Scale motion sigma for shape difference (>1=larger motion, <1=smaller motion)')
    parser.add_argument('--inter_class_push', type=float, default=0.0,
                        help='Manually push classes apart (e.g., 2.0 = move each class 2 units away)')


    parser.add_argument('--sample_shape_variance', type=float, default=0.0,
                        help='RANDOM shape differences between samples (0=none, 0.5=moderate, 1.0=high)')
    parser.add_argument('--position_jitter', type=float, default=0.0,
                        help='RANDOM position offset for each sample (0=none, 0.5=moderate, 1.0=high)')


    parser.add_argument('--balanced_classes', action='store_true', default=True,
                        help='Ensure equal samples from positive and negative classes (default: True)')
    parser.add_argument('--no_balanced_classes', action='store_true',
                        help='Disable balanced class sampling')


    parser.add_argument('--ellipsoid_border', action='store_true', default=True,
                        help='Add border/edge lines to ellipsoids (default: True)')
    parser.add_argument('--no_ellipsoid_border', action='store_true',
                        help='Disable ellipsoid borders')
    parser.add_argument('--ellipsoid_border_width', type=float, default=1.0,
                        help='Border line width (default: 1.0)')


    parser.add_argument('--use_gpu_acceleration', action='store_true', default=True,
                        help='Use GPU for numerical computations (default: True)')
    parser.add_argument('--no_gpu_acceleration', action='store_true',
                        help='Disable GPU acceleration')


    parser.add_argument('--camera_elev', type=float, default=30.0,
                        help='Camera elevation angle for matplotlib (degrees)')
    parser.add_argument('--camera_azim', type=float, default=45.0,
                        help='Camera azimuth angle for matplotlib (degrees)')
    parser.add_argument('--export_svg', action='store_true',
                        help='Export matplotlib SVG (use with --output_format png)')

    parser.add_argument('--save_path', type=str, default=None)
    parser.add_argument('--no_show', action='store_true')

    args = parser.parse_args()


    if args.no_gpu_acceleration:
        args.use_gpu_acceleration = False


    if args.no_balanced_classes:
        args.balanced_classes = False


    if args.no_ellipsoid_border:
        args.ellipsoid_border = False


    if args.save_path is None:
        ext = 'html' if args.output_format == 'html' else 'png'
        mode = '2d' if args.ellipsoid_mode == '2d' else '3d'
        reducer = 'lda' if args.use_lda else 'pca'
        args.save_path = f'visual/dual_modal_enhanced_{reducer}_{mode}_{args.motion_shape}.{ext}'

    print("\n" + "="*70)
    print("ENHANCED VISUALIZATION CONFIGURATION")
    print("="*70)
    print(f"Output: {args.output_format.upper()} → {args.save_path}")
    print(f"Mode: {args.ellipsoid_mode.upper()}", end='')
    if args.ellipsoid_mode == '2d':
        print(f" ({args.slice_plane} plane, FILLED)")
    else:
        print()
    print(f"Reducer: {'LDA' if args.use_lda else 'PCA'}", end='')
    if args.class_separation_scale != 1.0:
        print(f" (separation scale: {args.class_separation_scale}x)")
    else:
        print()
    print(f"Motion shape: {args.motion_shape.upper()}")
    print(f"GPU acceleration: {'ON' if args.use_gpu_acceleration else 'OFF'}")
    if args.modality_alignment_strength > 0:
        print(f"Modality alignment: {args.modality_alignment_strength:.2f} (pull video↔motion closer)")
    if args.modality_shape_diversity != 1.0:
        print(f"Modality shape diversity: motion sigma × {args.modality_shape_diversity:.2f}")
    if args.sample_shape_variance > 0:
        print(f"Sample shape variance: {args.sample_shape_variance:.2f} (RANDOM shapes)")
    if args.position_jitter > 0:
        print(f"Position jitter: {args.position_jitter:.2f} (RANDOM positions)")
    if args.inter_class_push > 0:
        print(f"Inter-class push: {args.inter_class_push:.2f} (manual class separation)")
    print(f"Balanced classes: {'ON' if args.balanced_classes else 'OFF'} (equal pos/neg samples)")
    print(f"Ellipsoid border: {'ON' if args.ellipsoid_border else 'OFF'}", end='')
    if args.ellipsoid_border:
        print(f" (width: {args.ellipsoid_border_width})")
    else:
        print()
    print(f"Strategy: {args.select_strategy.capitalize()}")
    print(f"Filtering: conf>{args.confidence}, outlier<{args.outlier_pct}%", end='')
    if args.max_intra_distance:
        print(f", max_dist<{args.max_intra_distance}σ")
    else:
        print()
    if args.max_samples:
        print(f"⚠️  Loading only first {args.max_samples} samples (--max_samples for testing)")
    print("="*70 + "\n")

    viz = EnhancedDualModalVisualizer(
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
        select_errors=args.select_errors,
        output_format=args.output_format,
        ellipsoid_mode=args.ellipsoid_mode,
        slice_plane=args.slice_plane,
        ellipsoid_scale=args.ellipsoid_scale,
        motion_shape=args.motion_shape,
        use_lda=args.use_lda,
        class_separation_scale=args.class_separation_scale,
        modality_alignment_strength=args.modality_alignment_strength,
        modality_shape_diversity=args.modality_shape_diversity,
        inter_class_push=args.inter_class_push,
        sample_shape_variance=args.sample_shape_variance,
        position_jitter=args.position_jitter,
        balanced_classes=args.balanced_classes,
        ellipsoid_border=args.ellipsoid_border,
        ellipsoid_border_width=args.ellipsoid_border_width,
        use_gpu_acceleration=args.use_gpu_acceleration,
        max_samples=args.max_samples,
        camera_elev=args.camera_elev,
        camera_azim=args.camera_azim,
        export_svg=args.export_svg,
    )

    viz.run(save_path=args.save_path, show=not args.no_show)


if __name__ == '__main__':
    main()
