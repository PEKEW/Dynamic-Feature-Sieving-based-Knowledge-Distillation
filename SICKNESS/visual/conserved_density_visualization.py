

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import torch
import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from matplotlib import cm
from matplotlib.colors import Normalize
from scipy.stats import multivariate_normal
from sklearn.decomposition import PCA
from typing import Dict, List, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')


from models.Teacher import TeacherModel
from models.Student import StudentModel
from utils.Config import NetworkConfig
from utils.Manifold import GaussianManifold


def load_models(teacher_ckpt: str, student_ckpt: str, config: NetworkConfig, device: torch.device):


    teacher_model = TeacherModel(config).to(device)
    student_model = StudentModel(config).to(device)

    if teacher_ckpt and os.path.exists(teacher_ckpt):
        print(f"Loading teacher from {teacher_ckpt}")
        ckpt = torch.load(teacher_ckpt, map_location=device, weights_only=False)
        state_dict = ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt
        state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
        teacher_model.load_state_dict(state_dict)
        print("Teacher loaded successfully")
    else:
        print(f"Warning: Teacher checkpoint not found at {teacher_ckpt}")

    if student_ckpt and os.path.exists(student_ckpt):
        print(f"Loading student from {student_ckpt}")
        ckpt = torch.load(student_ckpt, map_location=device, weights_only=False)
        state_dict = ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt
        state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
        student_model.load_state_dict(state_dict)
        print("Student loaded successfully")
    else:
        print(f"Warning: Student checkpoint not found at {student_ckpt}")

    return teacher_model, student_model


def get_sample_batch(data_path: str, split: str = 'val', device: torch.device = None,
                     sample_idx: int = 0):

    from torch.utils.data import DataLoader
    from data.dataloader.hdf5_dataloader import HDF5MultiModalDataset, _collate_batch

    dataset = HDF5MultiModalDataset(hdf5_file=data_path, split=split)
    dataloader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=_collate_batch
    )

    for i, (batch, labels) in enumerate(dataloader):
        if i == sample_idx:
            input_dict = {
                'video': batch['video'].to(device),
                'eeg': batch['eeg'].to(device),
                'motion': batch['motion'].to(device)
            }
            return input_dict, labels.to(device)


    for batch, labels in dataloader:
        input_dict = {
            'video': batch['video'].to(device),
            'eeg': batch['eeg'].to(device),
            'motion': batch['motion'].to(device)
        }
        return input_dict, labels.to(device)


def collect_manifolds_under_different_alpha(
    teacher_model: TeacherModel,
    input_dict: Dict[str, torch.Tensor],
    alpha_values: List[float] = None,
    n_alpha: int = 10
) -> List[Dict]:

    teacher_model.eval()

    if alpha_values is None:
        alpha_values = np.linspace(0.1, 1.0, n_alpha)


    original_alpha = teacher_model.alpha.data.clone()

    manifolds = []

    with torch.no_grad():
        for alpha_val in alpha_values:

            teacher_model.alpha.data.fill_(alpha_val)


            outputs = teacher_model(input_dict)


            eeg_manifold = outputs['eeg_manifold']

            manifolds.append({
                'alpha': alpha_val,
                'mu': eeg_manifold.mu.cpu().numpy().squeeze(),
                'L': eeg_manifold.L.cpu().numpy().squeeze(),
                'sigma': (eeg_manifold.L @ eeg_manifold.L.transpose(-1, -2)).cpu().numpy().squeeze()
            })


    teacher_model.alpha.data = original_alpha

    return manifolds


def get_student_manifold(
    student_model: StudentModel,
    input_dict: Dict[str, torch.Tensor]
) -> Dict:

    student_model.eval()

    with torch.no_grad():
        outputs = student_model(input_dict)
        eeg_manifold = outputs['eeg_manifold']

        return {
            'mu': eeg_manifold.mu.cpu().numpy().squeeze(),
            'L': eeg_manifold.L.cpu().numpy().squeeze(),
            'sigma': (eeg_manifold.L @ eeg_manifold.L.transpose(-1, -2)).cpu().numpy().squeeze()
        }


def compute_conserved_score_per_dimension(manifolds: List[Dict]) -> np.ndarray:


    mus = np.stack([m['mu'] for m in manifolds])


    variance_per_dim = np.var(mus, axis=0)


    max_var = variance_per_dim.max() + 1e-8
    conserved_score = 1.0 - (variance_per_dim / max_var)

    return conserved_score, variance_per_dim


def compute_density_at_point(point: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> float:

    try:
        return multivariate_normal.pdf(point, mean=mu, cov=sigma)
    except:

        sigma_diag = np.diag(np.diag(sigma) + 1e-6)
        return multivariate_normal.pdf(point, mean=mu, cov=sigma_diag)


def compute_conserved_density_field(
    manifolds: List[Dict],
    grid_points: np.ndarray,
    pca: PCA = None,
    method: str = 'cv'
) -> Tuple[np.ndarray, np.ndarray]:

    n_points = grid_points.shape[0]
    n_alpha = len(manifolds)

    densities = np.zeros((n_alpha, n_points))

    for i, m in enumerate(manifolds):
        mu_2d = m['mu_2d'] if 'mu_2d' in m else m['mu'][:2]
        sigma_2d = m['sigma_2d'] if 'sigma_2d' in m else m['sigma'][:2, :2]

        for j, point in enumerate(grid_points):
            densities[i, j] = compute_density_at_point(point, mu_2d, sigma_2d)


    mean_density = densities.mean(axis=0)

    if method == 'cv':


        std_density = densities.std(axis=0)
        cv = std_density / (mean_density + 1e-10)

        cv_normalized = cv / (cv.max() + 1e-10)
        conserved_score = 1.0 - cv_normalized

    elif method == 'std':

        std_density = densities.std(axis=0)

        log_std = np.log1p(std_density)
        log_std_normalized = log_std / (log_std.max() + 1e-10)
        conserved_score = 1.0 - log_std_normalized

    else:
        min_density = densities.min(axis=0)
        max_density = densities.max(axis=0)
        conserved_score = min_density / (max_density + 1e-10)

    return conserved_score, mean_density


def visualize_conserved_dimensions(
    manifolds: List[Dict],
    student_manifold: Dict,
    save_path: Optional[str] = None
) -> plt.Figure:

    conserved_score, variance = compute_conserved_score_per_dimension(manifolds)
    d = len(conserved_score)


    teacher_mean_mu = np.mean([m['mu'] for m in manifolds], axis=0)
    student_mu = student_manifold['mu']
    alignment_error = np.abs(student_mu - teacher_mean_mu)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))


    colors = plt.cm.RdYlGn(conserved_score)
    axes[0, 0].bar(range(d), conserved_score, color=colors)
    axes[0, 0].set_xlabel('Dimension')
    axes[0, 0].set_ylabel('Conserved Score')
    axes[0, 0].set_title('Per-Dimension Conserved Score\n(1.0 = fully conserved, 0.0 = varies with α)')
    axes[0, 0].axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
    axes[0, 0].set_ylim(0, 1.1)


    mus = np.stack([m['mu'] for m in manifolds])
    alphas = [m['alpha'] for m in manifolds]


    top_conserved = np.argsort(conserved_score)[-5:]
    least_conserved = np.argsort(conserved_score)[:5]

    for dim in top_conserved:
        axes[0, 1].plot(alphas, mus[:, dim], 'g-', alpha=0.7, linewidth=2)
    for dim in least_conserved:
        axes[0, 1].plot(alphas, mus[:, dim], 'r-', alpha=0.7, linewidth=2)

    axes[0, 1].set_xlabel('Alpha (α)')
    axes[0, 1].set_ylabel('μ value')
    axes[0, 1].set_title('μ Trajectories Across α\n(Green = Conserved, Red = Varying)')
    axes[0, 1].legend(['Conserved dims', 'Varying dims'], loc='upper right')


    x = np.arange(d)
    width = 0.35

    axes[1, 0].bar(x - width/2, teacher_mean_mu, width, label='Teacher (mean μ)', color='blue', alpha=0.7)
    axes[1, 0].bar(x + width/2, student_mu, width, label='Student μ', color='orange', alpha=0.7)
    axes[1, 0].set_xlabel('Dimension')
    axes[1, 0].set_ylabel('μ value')
    axes[1, 0].set_title('Teacher vs Student μ Comparison')
    axes[1, 0].legend()


    axes[1, 1].scatter(conserved_score, alignment_error, c=conserved_score,
                       cmap='RdYlGn', s=100, alpha=0.7)
    axes[1, 1].set_xlabel('Conserved Score (higher = more stable)')
    axes[1, 1].set_ylabel('|Student μ - Teacher μ|')
    axes[1, 1].set_title('Student Alignment vs Conservedness\n(Good: low error on conserved dims)')


    axes[1, 1].axhline(y=np.median(alignment_error), color='gray', linestyle='--', alpha=0.5)
    axes[1, 1].axvline(x=0.5, color='gray', linestyle='--', alpha=0.5)

    plt.suptitle('Conserved Distributional Representation Analysis', fontsize=14, fontweight='bold')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved to {save_path}")

    return fig


def visualize_2d_density_field(
    manifolds: List[Dict],
    student_manifold: Dict,
    dims: Tuple[int, int] = (0, 1),
    save_path: Optional[str] = None,
    grid_resolution: int = 100
) -> plt.Figure:

    d1, d2 = dims


    for m in manifolds:
        m['mu_2d'] = np.array([m['mu'][d1], m['mu'][d2]])
        m['sigma_2d'] = np.array([
            [m['sigma'][d1, d1], m['sigma'][d1, d2]],
            [m['sigma'][d2, d1], m['sigma'][d2, d2]]
        ])

    student_manifold['mu_2d'] = np.array([student_manifold['mu'][d1], student_manifold['mu'][d2]])
    student_manifold['sigma_2d'] = np.array([
        [student_manifold['sigma'][d1, d1], student_manifold['sigma'][d1, d2]],
        [student_manifold['sigma'][d2, d1], student_manifold['sigma'][d2, d2]]
    ])


    all_mus = np.stack([m['mu_2d'] for m in manifolds])

    max_std = max(np.sqrt(m['sigma_2d'].diagonal().max()) for m in manifolds)
    margin = max(3 * max_std, 1.0)

    mu_center = all_mus.mean(axis=0)
    mu_spread = all_mus.std(axis=0) + margin

    mu_min = mu_center - mu_spread * 2
    mu_max = mu_center + mu_spread * 2

    x = np.linspace(mu_min[0], mu_max[0], grid_resolution)
    y = np.linspace(mu_min[1], mu_max[1], grid_resolution)
    X, Y = np.meshgrid(x, y)
    grid_points = np.stack([X.ravel(), Y.ravel()], axis=1)


    conserved_scores, mean_density = compute_conserved_density_field(manifolds, grid_points, method='cv')
    conserved_field = conserved_scores.reshape(grid_resolution, grid_resolution)
    density_field = mean_density.reshape(grid_resolution, grid_resolution)


    density_threshold = np.percentile(mean_density, 10)
    mask = density_field < density_threshold


    fig, axes = plt.subplots(1, 3, figsize=(18, 6))


    ax0 = axes[0]
    density_log = np.log1p(density_field * 1000)
    im0 = ax0.contourf(X, Y, density_log, levels=20, cmap='Blues', alpha=0.8)
    plt.colorbar(im0, ax=ax0, label='Log Density', shrink=0.8)


    colors = plt.cm.Oranges(np.linspace(0.4, 1.0, len(manifolds)))
    for i, m in enumerate(manifolds):
        ax0.plot(*m['mu_2d'], 'o', color=colors[i], markersize=10, markeredgecolor='white')
    ax0.plot(*student_manifold['mu_2d'], '*', color='red', markersize=20,
             markeredgecolor='white', markeredgewidth=2)

    ax0.set_xlabel(f'Dimension {d1}')
    ax0.set_ylabel(f'Dimension {d2}')
    ax0.set_title('Mean Density Field\n(Where distributions are located)')


    ax1 = axes[1]


    conserved_masked = np.ma.array(conserved_field, mask=mask)

    im1 = ax1.contourf(X, Y, conserved_masked, levels=20, cmap='RdYlGn', alpha=0.9, vmin=0, vmax=1)
    plt.colorbar(im1, ax=ax1, label='Conserved Score', shrink=0.8)


    ax1.contour(X, Y, conserved_field, levels=[0.3, 0.5, 0.7], colors='black',
                linewidths=0.5, linestyles='--', alpha=0.5)


    ellipse_colors = plt.cm.Blues(np.linspace(0.3, 0.9, len(manifolds)))
    for i, m in enumerate(manifolds):
        try:
            ellipse = _create_confidence_ellipse(m['mu_2d'], m['sigma_2d'], n_std=2.0,
                                                 facecolor='none', edgecolor=ellipse_colors[i],
                                                 linewidth=1.5, linestyle='-', alpha=0.7)
            ax1.add_patch(ellipse)
        except:
            pass
        ax1.plot(*m['mu_2d'], 'o', color=ellipse_colors[i], markersize=6)


    try:
        student_ellipse = _create_confidence_ellipse(
            student_manifold['mu_2d'], student_manifold['sigma_2d'], n_std=2.0,
            facecolor='none', edgecolor='red', linewidth=2.5, linestyle='--'
        )
        ax1.add_patch(student_ellipse)
    except:
        pass
    ax1.plot(*student_manifold['mu_2d'], '*', color='red', markersize=18,
             markeredgecolor='white', markeredgewidth=2)

    ax1.set_xlabel(f'Dimension {d1}')
    ax1.set_ylabel(f'Dimension {d2}')
    ax1.set_title('Conserved Score Field\n(Green = Stable, Red = Varies with α)')


    ax2 = axes[2]


    densities_all = np.zeros((len(manifolds), grid_resolution * grid_resolution))
    for i, m in enumerate(manifolds):
        for j, point in enumerate(grid_points):
            densities_all[i, j] = compute_density_at_point(point, m['mu_2d'], m['sigma_2d'])

    std_field = densities_all.std(axis=0).reshape(grid_resolution, grid_resolution)
    std_log = np.log1p(std_field * 1000)

    im2 = ax2.contourf(X, Y, std_log, levels=20, cmap='hot_r', alpha=0.9)
    plt.colorbar(im2, ax=ax2, label='Log(Density Std)', shrink=0.8)


    teacher_mus = np.stack([m['mu_2d'] for m in manifolds])
    ax2.plot(teacher_mus[:, 0], teacher_mus[:, 1], 'b-', linewidth=2, alpha=0.7,
             label='Teacher μ trajectory')
    ax2.plot(*student_manifold['mu_2d'], '*', color='lime', markersize=18,
             markeredgecolor='black', markeredgewidth=2, label='Student')

    ax2.set_xlabel(f'Dimension {d1}')
    ax2.set_ylabel(f'Dimension {d2}')
    ax2.set_title('Density Variation\n(Dark = Low variation = Conserved)')
    ax2.legend(loc='upper right', fontsize=9)

    plt.suptitle(f'Conserved Gaussian Density Analysis (dims {d1}, {d2})',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved to {save_path}")

    return fig


def visualize_pca_density_field(
    manifolds: List[Dict],
    student_manifold: Dict,
    save_path: Optional[str] = None,
    grid_resolution: int = 80
) -> plt.Figure:


    all_mus = np.stack([m['mu'] for m in manifolds] + [student_manifold['mu']])


    pca = PCA(n_components=2)
    pca.fit(all_mus)


    for m in manifolds:
        m['mu_2d'] = pca.transform(m['mu'].reshape(1, -1)).squeeze()

        sigma_proj = pca.components_ @ m['sigma'] @ pca.components_.T
        m['sigma_2d'] = sigma_proj

    student_manifold['mu_2d'] = pca.transform(student_manifold['mu'].reshape(1, -1)).squeeze()
    sigma_proj = pca.components_ @ student_manifold['sigma'] @ pca.components_.T
    student_manifold['sigma_2d'] = sigma_proj


    all_mus_2d = np.stack([m['mu_2d'] for m in manifolds])
    max_std = max(np.sqrt(np.abs(m['sigma_2d']).diagonal().max()) for m in manifolds)
    margin = max(3 * max_std, 0.5)

    mu_center = all_mus_2d.mean(axis=0)
    mu_spread = all_mus_2d.std(axis=0) + margin

    mu_min = mu_center - mu_spread * 2.5
    mu_max = mu_center + mu_spread * 2.5

    x = np.linspace(mu_min[0], mu_max[0], grid_resolution)
    y = np.linspace(mu_min[1], mu_max[1], grid_resolution)
    X, Y = np.meshgrid(x, y)
    grid_points = np.stack([X.ravel(), Y.ravel()], axis=1)


    conserved_scores, mean_density = compute_conserved_density_field(manifolds, grid_points, method='cv')
    conserved_field = conserved_scores.reshape(grid_resolution, grid_resolution)
    density_field = mean_density.reshape(grid_resolution, grid_resolution)


    density_threshold = np.percentile(mean_density, 15)
    mask = density_field < density_threshold


    fig, axes = plt.subplots(1, 2, figsize=(16, 7))


    ax = axes[0]


    conserved_masked = np.ma.array(conserved_field, mask=mask)
    im = ax.contourf(X, Y, conserved_masked, levels=15, cmap='RdYlGn', alpha=0.85, vmin=0, vmax=1)
    cbar = plt.colorbar(im, ax=ax, label='Conserved Score', shrink=0.8)


    ax.contour(X, Y, conserved_field, levels=[0.3, 0.5, 0.7, 0.9], colors='black',
               linewidths=0.8, linestyles='--', alpha=0.6)


    colors = plt.cm.Blues(np.linspace(0.3, 1.0, len(manifolds)))
    for i, m in enumerate(manifolds):
        try:
            ellipse = _create_confidence_ellipse(m['mu_2d'], m['sigma_2d'], n_std=2.0,
                                                 facecolor='none', edgecolor=colors[i],
                                                 linewidth=1.5, alpha=0.8)
            ax.add_patch(ellipse)
        except:
            pass
        ax.plot(*m['mu_2d'], 'o', color=colors[i], markersize=8, markeredgecolor='white')


    teacher_mus = np.stack([m['mu_2d'] for m in manifolds])
    ax.plot(teacher_mus[:, 0], teacher_mus[:, 1], 'b-', linewidth=2, alpha=0.6,
            label='Teacher μ path (α: 0.1→1.0)')


    try:
        student_ellipse = _create_confidence_ellipse(
            student_manifold['mu_2d'], student_manifold['sigma_2d'], n_std=2.0,
            facecolor='none', edgecolor='red', linewidth=3, linestyle='--'
        )
        ax.add_patch(student_ellipse)
    except:
        pass

    ax.plot(*student_manifold['mu_2d'], '*', color='red', markersize=22,
            markeredgecolor='white', markeredgewidth=2, label='Student', zorder=10)

    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)')
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)')
    ax.set_title('Conserved Score Field\n(Green = Stable across α)', fontsize=12)
    ax.legend(loc='upper right', fontsize=9)


    ax2 = axes[1]


    densities_all = np.zeros((len(manifolds), grid_resolution * grid_resolution))
    for i, m in enumerate(manifolds):
        for j, point in enumerate(grid_points):
            densities_all[i, j] = compute_density_at_point(point, m['mu_2d'], m['sigma_2d'])

    std_field = densities_all.std(axis=0).reshape(grid_resolution, grid_resolution)


    std_normalized = std_field / (std_field.max() + 1e-10)

    im2 = ax2.contourf(X, Y, std_normalized, levels=15, cmap='YlOrRd', alpha=0.9)
    plt.colorbar(im2, ax=ax2, label='Normalized Density Std', shrink=0.8)


    ax2.contour(X, Y, std_normalized, levels=[0.2, 0.4, 0.6, 0.8], colors='black',
                linewidths=0.5, linestyles='-', alpha=0.4)


    for i, m in enumerate(manifolds):
        ax2.plot(*m['mu_2d'], 'o', color='blue', markersize=6, alpha=0.6)

    ax2.plot(teacher_mus[:, 0], teacher_mus[:, 1], 'b-', linewidth=2, alpha=0.6)
    ax2.plot(*student_manifold['mu_2d'], '*', color='lime', markersize=22,
             markeredgecolor='black', markeredgewidth=2, label='Student', zorder=10)

    ax2.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)')
    ax2.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)')
    ax2.set_title('Density Variation Field\n(Yellow/Red = High variation, not conserved)', fontsize=12)
    ax2.legend(loc='upper right', fontsize=9)

    plt.suptitle('Conserved Gaussian Density Analysis (PCA Projection)\n'
                 'Student should be in green (conserved) / dark (low variation) regions',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved to {save_path}")

    return fig


def _create_confidence_ellipse(mean, cov, n_std=2.0, **kwargs):


    eigenvalues, eigenvectors = np.linalg.eigh(cov)


    order = eigenvalues.argsort()[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]


    angle = np.degrees(np.arctan2(*eigenvectors[:, 0][::-1]))


    width, height = 2 * n_std * np.sqrt(np.maximum(eigenvalues, 1e-6))

    return Ellipse(xy=mean, width=width, height=height, angle=angle, **kwargs)


def run_conserved_visualization(args):


    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)


    config = NetworkConfig()


    teacher_model, student_model = load_models(
        args.teacher_ckpt, args.student_ckpt, config, device
    )


    print(f"\nLoading sample from {args.data_path}...")
    input_dict, labels = get_sample_batch(args.data_path, 'val', device, sample_idx=args.sample_idx)
    print(f"Sample label: {labels.item()}")


    print(f"\nCollecting Teacher manifolds under {args.n_alpha} different α configurations...")
    alpha_values = np.linspace(0.1, 1.0, args.n_alpha)
    teacher_manifolds = collect_manifolds_under_different_alpha(
        teacher_model, input_dict, alpha_values=alpha_values
    )
    print(f"Collected {len(teacher_manifolds)} manifolds")


    print("Getting Student manifold...")
    student_manifold = get_student_manifold(student_model, input_dict)


    print("\n" + "="*60)
    print("Generating Conserved Density Visualizations...")
    print("="*60)


    print("\n1. Per-dimension conserved analysis...")
    fig = visualize_conserved_dimensions(
        teacher_manifolds, student_manifold,
        save_path=str(output_dir / 'conserved_dimensions.png')
    )
    plt.close(fig)


    print("\n2. 2D density field (dims 0, 1)...")
    fig = visualize_2d_density_field(
        teacher_manifolds, student_manifold, dims=(0, 1),
        save_path=str(output_dir / 'conserved_density_2d_dim01.png')
    )
    plt.close(fig)


    print("\n3. 2D density field (dims 2, 3)...")
    fig = visualize_2d_density_field(
        teacher_manifolds, student_manifold, dims=(2, 3),
        save_path=str(output_dir / 'conserved_density_2d_dim23.png')
    )
    plt.close(fig)


    print("\n4. PCA projection density field...")
    fig = visualize_pca_density_field(
        teacher_manifolds, student_manifold,
        save_path=str(output_dir / 'conserved_density_pca.png')
    )
    plt.close(fig)

    print("\n" + "="*60)
    print("Visualization Complete!")
    print("="*60)
    print(f"\nAll visualizations saved to: {output_dir}")
    print("\nGenerated files:")
    for f in sorted(output_dir.glob('conserved*.png')):
        print(f"  - {f.name}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Conserved Density Visualization')

    parser.add_argument('--teacher_ckpt', type=str,
                       default='/home/wangpeike/SICKNESSKD/overfit_test_results/teacher_single_gpu/overfit.pt',
                       help='Path to teacher model checkpoint')
    parser.add_argument('--student_ckpt', type=str,
                       default='/home/wangpeike/SICKNESSKD/student_model_multi_gpu/best_auc_0.9764_student.pt',
                       help='Path to student model checkpoint')
    parser.add_argument('--data_path', type=str,
                       default='data/newdataset2.h5',
                       help='Path to HDF5 dataset')
    parser.add_argument('--output_dir', type=str,
                       default='visual/outputs',
                       help='Output directory for visualizations')
    parser.add_argument('--n_alpha', type=int, default=10,
                       help='Number of alpha configurations to test')
    parser.add_argument('--sample_idx', type=int, default=0,
                       help='Sample index to visualize')

    args = parser.parse_args()
    run_conserved_visualization(args)
