

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from sklearn.decomposition import PCA
from typing import Dict, List, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')


from models.Teacher import TeacherModel
from models.Student import StudentModel
from utils.Config import NetworkConfig, LossConfig
from utils.Manifold import GaussianManifold
from utils.Loss import ConservedManifoldLoss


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

    if student_ckpt and os.path.exists(student_ckpt):
        print(f"Loading student from {student_ckpt}")
        ckpt = torch.load(student_ckpt, map_location=device, weights_only=False)
        state_dict = ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt
        state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
        student_model.load_state_dict(state_dict)
        print("Student loaded successfully")


    if teacher_model.eeg_encoder.alpha is None:
        teacher_model.eeg_encoder.alpha = teacher_model.alpha
        print("[Fix] Connected alpha to EEGEncoder")

    return teacher_model, student_model


def get_sample_batch(data_path: str, split: str = 'train', device: torch.device = None,
                     batch_size: int = 8):

    from torch.utils.data import DataLoader
    from data.dataloader.hdf5_dataloader import HDF5MultiModalDataset, _collate_batch

    dataset = HDF5MultiModalDataset(hdf5_file=data_path, split=split)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=_collate_batch
    )

    for batch, labels in dataloader:
        input_dict = {
            'video': batch['video'].to(device),
            'eeg': batch['eeg'].to(device),
            'motion': batch['motion'].to(device)
        }
        return input_dict, labels.to(device)


def sample_from_manifold(manifold, n_samples: int = 100) -> np.ndarray:

    mu = manifold.mu.detach().cpu().numpy()
    L = manifold.L.detach().cpu().numpy()

    samples = []
    for i in range(mu.shape[0]):

        sigma = L[i] @ L[i].T
        try:
            s = np.random.multivariate_normal(mu[i], sigma + np.eye(mu.shape[1])*0.001, n_samples)
        except:
            s = np.random.multivariate_normal(mu[i], np.eye(mu.shape[1])*0.1, n_samples)
        samples.append(s)

    return np.concatenate(samples, axis=0)


def simulate_training_step(
    teacher_model: TeacherModel,
    student_model: StudentModel,
    input_dict: Dict[str, torch.Tensor],
    labels: torch.Tensor,
    loss_config: LossConfig,
    lr: float = 0.001
) -> Dict:

    device = next(teacher_model.parameters()).device


    student_model.train()


    teacher_model.train()
    for name, param in teacher_model.named_parameters():
        if name != 'alpha':
            param.requires_grad = False
        else:
            param.requires_grad = True


    print(f"[Debug] alpha.requires_grad = {teacher_model.alpha.requires_grad}")

    teacher_optimizer = torch.optim.AdamW([teacher_model.alpha], lr=lr*10)

    conserved_loss_obj = ConservedManifoldLoss(loss_config)


    alpha_before = teacher_model.alpha.data.clone()


    teacher_model.alpha.data.fill_(1.0)

    student_optimizer.zero_grad()
    teacher_optimizer.zero_grad()


    with torch.no_grad():
        teacher_outputs_t0 = teacher_model(input_dict)

    t0_manifold = {
        'mu': teacher_outputs_t0['eeg_manifold'].mu.detach().clone(),
        'L': teacher_outputs_t0['eeg_manifold'].L.detach().clone(),
    }


    conserved_loss_obj.register_t0(teacher_outputs_t0)


    teacher_model.alpha.data = alpha_before.clone()


    teacher_outputs = teacher_model(input_dict)


    prediction = teacher_outputs['prediction']
    direct_loss = nn.CrossEntropyLoss()(prediction, labels)


    teacher_optimizer.zero_grad()
    direct_loss.backward()


    if teacher_model.alpha.grad is not None:
        grad_norm = teacher_model.alpha.grad.norm().item()
        print(f"[Debug] alpha.grad exists, norm = {grad_norm:.6f}")
        print(f"[Debug] alpha.grad (first 8): {teacher_model.alpha.grad.flatten()[:8].tolist()}")


        torch.nn.utils.clip_grad_norm_([teacher_model.alpha], max_norm=1.0)
        teacher_optimizer.step()
    else:
        print("[Debug] alpha.grad is None! Using synthetic update for visualization.")

        noise = torch.randn_like(teacher_model.alpha) * 0.1
        teacher_model.alpha.data = alpha_before + noise

    alpha_after = teacher_model.alpha.data.clone()
    alpha_change = (alpha_after - alpha_before).abs().mean().item()
    print(f"[Debug] alpha changed: {alpha_change:.6f}")


    with torch.no_grad():
        teacher_outputs_t1 = teacher_model(input_dict)
        student_outputs_final = student_model(input_dict)

    t1_manifold = {
        'mu': teacher_outputs_t1['eeg_manifold'].mu.detach().clone(),
        'L': teacher_outputs_t1['eeg_manifold'].L.detach().clone(),
    }

    student_manifold = {
        'mu': student_outputs_final['eeg_manifold'].mu.detach().clone(),
        'L': student_outputs_final['eeg_manifold'].L.detach().clone(),
    }


    conserved_loss_obj.register_t1(teacher_outputs_t1, student_outputs_final)
    conserved_loss_obj.step(debug=True)

    return {
        't0_manifold': t0_manifold,
        't1_manifold': t1_manifold,
        'student_manifold': student_manifold,
        'alpha_before': alpha_before.cpu().numpy(),
        'alpha_after': alpha_after.cpu().numpy(),
        'conserved_loss': conserved_loss_obj.weighted_loss
    }


def visualize_3d_point_cloud(
    t0_manifold: Dict,
    t1_manifold: Dict,
    student_manifold: Dict,
    alpha_before: np.ndarray,
    alpha_after: np.ndarray,
    save_path: Optional[str] = None,
    n_samples: int = 200
) -> plt.Figure:


    from utils.Manifold import GaussianManifold

    t0_gm = GaussianManifold(mu=t0_manifold['mu'], L=t0_manifold['L'])
    t1_gm = GaussianManifold(mu=t1_manifold['mu'], L=t1_manifold['L'])
    student_gm = GaussianManifold(mu=student_manifold['mu'], L=student_manifold['L'])


    t0_samples = sample_from_manifold(t0_gm, n_samples)
    t1_samples = sample_from_manifold(t1_gm, n_samples)
    student_samples = sample_from_manifold(student_gm, n_samples)


    t0_mu = t0_manifold['mu'].cpu().numpy().mean(axis=0)
    t1_mu = t1_manifold['mu'].cpu().numpy().mean(axis=0)
    student_mu = student_manifold['mu'].cpu().numpy().mean(axis=0)


    all_samples = np.vstack([t0_samples, t1_samples, student_samples])
    all_means = np.vstack([t0_mu, t1_mu, student_mu])


    pca = PCA(n_components=3)
    pca.fit(all_samples)

    t0_samples_3d = pca.transform(t0_samples)
    t1_samples_3d = pca.transform(t1_samples)
    student_samples_3d = pca.transform(student_samples)

    t0_mu_3d = pca.transform(t0_mu.reshape(1, -1)).squeeze()
    t1_mu_3d = pca.transform(t1_mu.reshape(1, -1)).squeeze()
    student_mu_3d = pca.transform(student_mu.reshape(1, -1)).squeeze()


    fig = plt.figure(figsize=(16, 6))


    ax1 = fig.add_subplot(131, projection='3d')


    ax1.scatter(t0_samples_3d[:, 0], t0_samples_3d[:, 1], t0_samples_3d[:, 2],
                c='blue', alpha=0.3, s=10, label='t0 (α=1, before)')
    ax1.scatter(t1_samples_3d[:, 0], t1_samples_3d[:, 1], t1_samples_3d[:, 2],
                c='green', alpha=0.3, s=10, label='t1 (after α update)')
    ax1.scatter(student_samples_3d[:, 0], student_samples_3d[:, 1], student_samples_3d[:, 2],
                c='red', alpha=0.3, s=10, label='Student')


    ax1.scatter(*t0_mu_3d, c='blue', s=200, marker='o', edgecolors='white', linewidths=2, zorder=10)
    ax1.scatter(*t1_mu_3d, c='green', s=200, marker='s', edgecolors='white', linewidths=2, zorder=10)
    ax1.scatter(*student_mu_3d, c='red', s=300, marker='*', edgecolors='white', linewidths=2, zorder=10)


    ax1.plot([t0_mu_3d[0], t1_mu_3d[0]], [t0_mu_3d[1], t1_mu_3d[1]], [t0_mu_3d[2], t1_mu_3d[2]],
             'k-', linewidth=2, label='α update direction')

    ax1.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)')
    ax1.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)')
    ax1.set_zlabel(f'PC3 ({pca.explained_variance_ratio_[2]*100:.1f}%)')
    ax1.set_title('3D Point Cloud\n(t0 → t1 → Student)')
    ax1.legend(loc='upper right', fontsize=8)


    ax2 = fig.add_subplot(132)

    ax2.scatter(t0_samples_3d[:, 0], t0_samples_3d[:, 1], c='blue', alpha=0.2, s=15, label='t0')
    ax2.scatter(t1_samples_3d[:, 0], t1_samples_3d[:, 1], c='green', alpha=0.2, s=15, label='t1')
    ax2.scatter(student_samples_3d[:, 0], student_samples_3d[:, 1], c='red', alpha=0.2, s=15, label='Student')


    ax2.scatter(t0_mu_3d[0], t0_mu_3d[1], c='blue', s=150, marker='o', edgecolors='white', linewidths=2, zorder=10)
    ax2.scatter(t1_mu_3d[0], t1_mu_3d[1], c='green', s=150, marker='s', edgecolors='white', linewidths=2, zorder=10)
    ax2.scatter(student_mu_3d[0], student_mu_3d[1], c='red', s=200, marker='*', edgecolors='white', linewidths=2, zorder=10)


    ax2.annotate('', xy=(t1_mu_3d[0], t1_mu_3d[1]), xytext=(t0_mu_3d[0], t0_mu_3d[1]),
                 arrowprops=dict(arrowstyle='->', color='black', lw=2))

    ax2.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)')
    ax2.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)')
    ax2.set_title('2D Projection (PC1 vs PC2)\nArrow: t0 → t1')
    ax2.legend(loc='upper right', fontsize=9)
    ax2.grid(True, alpha=0.3)


    ax3 = fig.add_subplot(133)


    n_alpha = len(alpha_before.flatten())
    x = np.arange(min(n_alpha, 16))

    width = 0.35
    ax3.bar(x - width/2, alpha_before.flatten()[:16], width, label='α before', color='blue', alpha=0.7)
    ax3.bar(x + width/2, alpha_after.flatten()[:16], width, label='α after', color='green', alpha=0.7)

    ax3.set_xlabel('Channel')
    ax3.set_ylabel('Alpha Value')
    ax3.set_title('Alpha Update\n(before vs after)')
    ax3.legend(loc='upper right')
    ax3.axhline(y=0, color='gray', linestyle='--', alpha=0.5)


    d_t0_t1 = np.linalg.norm(t0_mu - t1_mu)
    d_t0_student = np.linalg.norm(t0_mu - student_mu)
    d_t1_student = np.linalg.norm(t1_mu - student_mu)

    info_text = f"Distances:\n|t0 - t1| = {d_t0_t1:.4f}\n|t0 - student| = {d_t0_student:.4f}\n|t1 - student| = {d_t1_student:.4f}"
    ax3.text(0.95, 0.05, info_text, transform=ax3.transAxes, fontsize=9,
             verticalalignment='bottom', horizontalalignment='right',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.suptitle('Conserved Training Step Visualization\n'
                 't0 (blue) → α update → t1 (green), Student (red) should stay close',
                 fontsize=12, fontweight='bold')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved to {save_path}")

    return fig


def visualize_conserved_region(
    t0_manifold: Dict,
    t1_manifold: Dict,
    student_manifold: Dict,
    save_path: Optional[str] = None,
    n_samples: int = 300
) -> plt.Figure:

    from utils.Manifold import GaussianManifold

    t0_gm = GaussianManifold(mu=t0_manifold['mu'], L=t0_manifold['L'])
    t1_gm = GaussianManifold(mu=t1_manifold['mu'], L=t1_manifold['L'])
    student_gm = GaussianManifold(mu=student_manifold['mu'], L=student_manifold['L'])


    t0_samples = sample_from_manifold(t0_gm, n_samples)
    t1_samples = sample_from_manifold(t1_gm, n_samples)
    student_samples = sample_from_manifold(student_gm, n_samples)


    all_samples = np.vstack([t0_samples, t1_samples, student_samples])
    pca = PCA(n_components=2)
    pca.fit(all_samples)

    t0_2d = pca.transform(t0_samples)
    t1_2d = pca.transform(t1_samples)
    student_2d = pca.transform(student_samples)


    t0_mu = t0_manifold['mu'].cpu().numpy().mean(axis=0)
    t1_mu = t1_manifold['mu'].cpu().numpy().mean(axis=0)
    student_mu = student_manifold['mu'].cpu().numpy().mean(axis=0)

    t0_mu_2d = pca.transform(t0_mu.reshape(1, -1)).squeeze()
    t1_mu_2d = pca.transform(t1_mu.reshape(1, -1)).squeeze()
    student_mu_2d = pca.transform(student_mu.reshape(1, -1)).squeeze()


    fig, axes = plt.subplots(1, 3, figsize=(18, 6))


    ax1 = axes[0]
    ax1.scatter(t0_2d[:, 0], t0_2d[:, 1], c='blue', alpha=0.3, s=20, label='t0 (α=1)')
    ax1.scatter(t1_2d[:, 0], t1_2d[:, 1], c='green', alpha=0.3, s=20, label='t1 (after update)')
    ax1.scatter(student_2d[:, 0], student_2d[:, 1], c='red', alpha=0.3, s=20, label='Student')

    ax1.scatter(*t0_mu_2d, c='blue', s=200, marker='o', edgecolors='white', linewidths=2, zorder=10)
    ax1.scatter(*t1_mu_2d, c='green', s=200, marker='s', edgecolors='white', linewidths=2, zorder=10)
    ax1.scatter(*student_mu_2d, c='red', s=250, marker='*', edgecolors='white', linewidths=2, zorder=10)

    ax1.set_xlabel('PC1')
    ax1.set_ylabel('PC2')
    ax1.set_title('Distribution Samples')
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.3)


    ax2 = axes[1]

    from scipy.stats import gaussian_kde


    combined = np.vstack([t0_2d, t1_2d])


    x_min, x_max = combined[:, 0].min() - 1, combined[:, 0].max() + 1
    y_min, y_max = combined[:, 1].min() - 1, combined[:, 1].max() + 1

    xx, yy = np.mgrid[x_min:x_max:100j, y_min:y_max:100j]
    positions = np.vstack([xx.ravel(), yy.ravel()])


    try:
        kde_t0 = gaussian_kde(t0_2d.T)
        density_t0 = kde_t0(positions).reshape(xx.shape)
    except:
        density_t0 = np.zeros(xx.shape)


    try:
        kde_t1 = gaussian_kde(t1_2d.T)
        density_t1 = kde_t1(positions).reshape(xx.shape)
    except:
        density_t1 = np.zeros(xx.shape)


    overlap = np.minimum(density_t0, density_t1)
    overlap_normalized = overlap / (overlap.max() + 1e-10)

    im = ax2.contourf(xx, yy, overlap_normalized, levels=15, cmap='Greens', alpha=0.8)
    plt.colorbar(im, ax=ax2, label='Conserved Score')


    ax2.scatter(*t0_mu_2d, c='blue', s=150, marker='o', edgecolors='white', linewidths=2, zorder=10, label='t0 mean')
    ax2.scatter(*t1_mu_2d, c='blue', s=150, marker='s', edgecolors='white', linewidths=2, zorder=10, label='t1 mean')
    ax2.scatter(*student_mu_2d, c='red', s=200, marker='*', edgecolors='white', linewidths=2, zorder=10, label='Student')

    ax2.set_xlabel('PC1')
    ax2.set_ylabel('PC2')
    ax2.set_title('Conserved Region\n(Overlap of t0 and t1)')
    ax2.legend(loc='upper right', fontsize=9)


    ax3 = axes[2]


    d = t0_mu.shape[0]
    dim_range = min(d, 16)

    t0_t1_diff = np.abs(t0_mu - t1_mu)[:dim_range]
    t0_student_diff = np.abs(t0_mu - student_mu)[:dim_range]
    t1_student_diff = np.abs(t1_mu - student_mu)[:dim_range]

    x = np.arange(dim_range)
    width = 0.25

    ax3.bar(x - width, t0_t1_diff, width, label='|t0 - t1|', color='purple', alpha=0.7)
    ax3.bar(x, t0_student_diff, width, label='|t0 - student|', color='blue', alpha=0.7)
    ax3.bar(x + width, t1_student_diff, width, label='|t1 - student|', color='green', alpha=0.7)

    ax3.set_xlabel('Dimension')
    ax3.set_ylabel('|Δμ|')
    ax3.set_title('Per-Dimension Distance')
    ax3.legend(loc='upper right')


    conserved_dims = t0_t1_diff < np.median(t0_t1_diff)
    for i, is_conserved in enumerate(conserved_dims):
        if is_conserved:
            ax3.axvspan(i - 0.4, i + 0.4, alpha=0.1, color='green')

    plt.suptitle('Conserved Training Step Analysis\n'
                 'Green region = where t0 and t1 overlap (conserved)',
                 fontsize=12, fontweight='bold')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved to {save_path}")

    return fig


def run_visualization(args):


    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)


    network_config = NetworkConfig()
    loss_config = LossConfig()


    teacher_model, student_model = load_models(
        args.teacher_ckpt, args.student_ckpt, network_config, device
    )


    print(f"\nLoading sample batch from {args.data_path}...")
    input_dict, labels = get_sample_batch(args.data_path, 'train', device, batch_size=args.batch_size)
    print(f"Batch size: {labels.shape[0]}, Labels: {labels.cpu().numpy()}")


    print("\nSimulating training step...")
    result = simulate_training_step(
        teacher_model, student_model, input_dict, labels, loss_config, lr=args.lr
    )

    print(f"\nAlpha change: {np.abs(result['alpha_after'] - result['alpha_before']).mean():.6f}")
    print(f"Conserved loss: {result['conserved_loss']}")


    print("\n" + "="*60)
    print("Generating Visualizations...")
    print("="*60)


    print("\n1. 3D Point Cloud Visualization...")
    fig1 = visualize_3d_point_cloud(
        result['t0_manifold'],
        result['t1_manifold'],
        result['student_manifold'],
        result['alpha_before'],
        result['alpha_after'],
        save_path=str(output_dir / 'training_step_3d.png')
    )
    plt.close(fig1)


    print("\n2. Conserved Region Visualization...")
    fig2 = visualize_conserved_region(
        result['t0_manifold'],
        result['t1_manifold'],
        result['student_manifold'],
        save_path=str(output_dir / 'training_step_conserved.png')
    )
    plt.close(fig2)

    print("\n" + "="*60)
    print("Visualization Complete!")
    print("="*60)
    print(f"\nSaved to: {output_dir}")
    for f in sorted(output_dir.glob('training_step*.png')):
        print(f"  - {f.name}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Conserved Training Step Visualization')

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
                       help='Output directory')
    parser.add_argument('--batch_size', type=int, default=8,
                       help='Batch size for visualization')
    parser.add_argument('--lr', type=float, default=0.001,
                       help='Learning rate for simulated training step')

    args = parser.parse_args()
    run_visualization(args)
