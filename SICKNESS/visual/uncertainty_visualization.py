

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Optional, Tuple
from matplotlib.patches import Ellipse
import matplotlib.transforms as transforms


def compute_uncertainty_metrics(manifold) -> Dict[str, torch.Tensor]:

    L = manifold.L


    total_variance = torch.sum(L ** 2, dim=(-2, -1))


    L_diag = torch.diagonal(L, dim1=-2, dim2=-1)
    per_dim_variance = L_diag ** 2


    log_det = 2.0 * torch.sum(torch.log(L_diag.clamp(min=1e-6)), dim=-1)


    d = L.shape[-1]
    entropy = 0.5 * d * (1 + np.log(2 * np.pi)) + 0.5 * log_det


    uncertainty_score = total_variance / d

    return {
        'total_variance': total_variance,
        'per_dim_variance': per_dim_variance,
        'log_det': log_det,
        'entropy': entropy,
        'uncertainty_score': uncertainty_score,
        'mu': manifold.mu,
        'L': L
    }


def visualize_modality_uncertainty(
    model: nn.Module,
    input_dict: Dict[str, torch.Tensor],
    save_path: Optional[str] = None
) -> plt.Figure:

    model.eval()

    with torch.no_grad():
        outputs = model(input_dict)


    modalities = ['video', 'eeg', 'motion']
    manifold_keys = ['video_manifold', 'eeg_manifold', 'motion_manifold']

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    for i, (mod, key) in enumerate(zip(modalities, manifold_keys)):
        if key not in outputs:
            continue

        manifold = outputs[key]
        metrics = compute_uncertainty_metrics(manifold)


        per_dim_var = metrics['per_dim_variance'].squeeze(0).cpu().numpy()
        axes[0, i].bar(range(len(per_dim_var)), per_dim_var, color='steelblue', alpha=0.7)
        axes[0, i].set_title(f'{mod.upper()} - Per-dim Variance')
        axes[0, i].set_xlabel('Dimension')
        axes[0, i].set_ylabel('Variance')
        axes[0, i].axhline(y=per_dim_var.mean(), color='red', linestyle='--',
                          label=f'Mean: {per_dim_var.mean():.4f}')
        axes[0, i].legend()


        mu = metrics['mu'].squeeze(0).cpu().numpy()
        std = np.sqrt(per_dim_var)

        x = range(len(mu))
        axes[1, i].plot(x, mu, 'b-', label='μ (mean)', linewidth=2)
        axes[1, i].fill_between(x, mu - std, mu + std, alpha=0.3, color='blue',
                                label='±1σ uncertainty')
        axes[1, i].fill_between(x, mu - 2*std, mu + 2*std, alpha=0.15, color='blue',
                                label='±2σ uncertainty')
        axes[1, i].set_title(f'{mod.upper()} - μ with Uncertainty Bands')
        axes[1, i].set_xlabel('Dimension')
        axes[1, i].set_ylabel('Value')
        axes[1, i].legend(loc='upper right')

    plt.suptitle('Distributional Uncertainty Visualization\n'
                 '(Low variance = High confidence, High variance = Low confidence)',
                 fontsize=14)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved uncertainty visualization to {save_path}")

    return fig


def visualize_confidence_ellipse(
    model: nn.Module,
    input_dict: Dict[str, torch.Tensor],
    dims: Tuple[int, int] = (0, 1),
    n_std: float = 2.0,
    save_path: Optional[str] = None
) -> plt.Figure:

    model.eval()

    with torch.no_grad():
        outputs = model(input_dict)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    modalities = ['video', 'eeg', 'motion']
    colors = ['blue', 'green', 'red']

    for i, (mod, color) in enumerate(zip(modalities, colors)):
        key = f'{mod}_manifold'
        if key not in outputs:
            continue

        manifold = outputs[key]
        mu = manifold.mu.squeeze(0).cpu().numpy()
        L = manifold.L.squeeze(0).cpu().numpy()


        sigma = L @ L.T


        d1, d2 = dims
        mean_2d = np.array([mu[d1], mu[d2]])
        cov_2d = np.array([
            [sigma[d1, d1], sigma[d1, d2]],
            [sigma[d2, d1], sigma[d2, d2]]
        ])


        ax = axes[i]


        ax.scatter(*mean_2d, c=color, s=100, marker='x', linewidths=2, label='Mean (μ)')


        _draw_ellipse(mean_2d, cov_2d, ax, n_std=n_std, edgecolor=color, facecolor='none',
                     linewidth=2, label=f'{n_std}σ ellipse')


        _draw_ellipse(mean_2d, cov_2d, ax, n_std=1.0, edgecolor=color, facecolor=color,
                     alpha=0.2, linewidth=1)

        ax.set_xlabel(f'Dimension {d1}')
        ax.set_ylabel(f'Dimension {d2}')
        ax.set_title(f'{mod.upper()} Confidence Ellipse')
        ax.legend()
        ax.set_aspect('equal', adjustable='datalim')
        ax.grid(True, alpha=0.3)

    plt.suptitle(f'2D Confidence Ellipses (dims {dims[0]} vs {dims[1]})\n'
                 'Larger ellipse = Higher uncertainty', fontsize=14)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved ellipse visualization to {save_path}")

    return fig


def _draw_ellipse(mean, cov, ax, n_std=2.0, **kwargs):


    eigenvalues, eigenvectors = np.linalg.eigh(cov)


    order = eigenvalues.argsort()[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]


    angle = np.degrees(np.arctan2(*eigenvectors[:, 0][::-1]))


    width, height = 2 * n_std * np.sqrt(eigenvalues)

    ellipse = Ellipse(xy=mean, width=width, height=height, angle=angle, **kwargs)
    ax.add_patch(ellipse)

    return ellipse


def visualize_conserved_vs_varying(
    model: nn.Module,
    input_dicts: List[Dict[str, torch.Tensor]],
    save_path: Optional[str] = None
) -> plt.Figure:

    model.eval()

    all_mus = {'video': [], 'eeg': [], 'motion': []}
    all_vars = {'video': [], 'eeg': [], 'motion': []}

    with torch.no_grad():
        for input_dict in input_dicts:
            outputs = model(input_dict)

            for mod in ['video', 'eeg', 'motion']:
                key = f'{mod}_manifold'
                if key in outputs:
                    manifold = outputs[key]
                    metrics = compute_uncertainty_metrics(manifold)
                    all_mus[mod].append(metrics['mu'].squeeze(0).cpu().numpy())
                    all_vars[mod].append(metrics['per_dim_variance'].squeeze(0).cpu().numpy())

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    for i, mod in enumerate(['video', 'eeg', 'motion']):
        if len(all_mus[mod]) == 0:
            continue

        mus = np.stack(all_mus[mod])
        vars_ = np.stack(all_vars[mod])


        mu_variance_across_samples = np.var(mus, axis=0)


        avg_within_variance = np.mean(vars_, axis=0)


        axes[0, i].bar(range(len(mu_variance_across_samples)), mu_variance_across_samples,
                      color='purple', alpha=0.7)
        axes[0, i].set_title(f'{mod.upper()} - Cross-Sample μ Variance\n(Low = Conserved)')
        axes[0, i].set_xlabel('Dimension')
        axes[0, i].set_ylabel('Variance of μ across samples')


        threshold = np.percentile(mu_variance_across_samples, 25)
        conserved_dims = np.where(mu_variance_across_samples < threshold)[0]
        for dim in conserved_dims:
            axes[0, i].axvline(x=dim, color='green', alpha=0.3, linewidth=3)


        axes[1, i].scatter(mu_variance_across_samples, avg_within_variance,
                          c='steelblue', alpha=0.7, s=50)
        axes[1, i].set_xlabel('Cross-sample μ variance (conservedness)')
        axes[1, i].set_ylabel('Average within-sample Σ variance')
        axes[1, i].set_title(f'{mod.upper()} - Conservedness vs Uncertainty')


        xlim = axes[1, i].get_xlim()
        ylim = axes[1, i].get_ylim()
        xmid = (xlim[0] + xlim[1]) / 2
        ymid = (ylim[0] + ylim[1]) / 2

        axes[1, i].axhline(y=ymid, color='gray', linestyle='--', alpha=0.5)
        axes[1, i].axvline(x=xmid, color='gray', linestyle='--', alpha=0.5)


        axes[1, i].annotate('Conserved\n& Confident', (xlim[0], ylim[0]),
                           fontsize=9, color='green', ha='left')
        axes[1, i].annotate('Conserved\n& Uncertain', (xlim[0], ylim[1]),
                           fontsize=9, color='orange', ha='left', va='top')

    plt.suptitle('Conserved Distributional Representation Analysis\n'
                 'Identifying stable dimensions across samples', fontsize=14)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved conserved analysis to {save_path}")

    return fig


if __name__ == '__main__':
    print("Uncertainty Visualization Module")
    print("Usage:")
    print("  from visual.uncertainty_visualization import visualize_modality_uncertainty")
    print("  fig = visualize_modality_uncertainty(model, input_dict)")
