

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Optional, Tuple
import seaborn as sns


EEG_CHANNEL_NAMES = [
    'Fp1', 'Fp2', 'Fz', 'F3', 'F4', 'F7', 'F8',
    'FC1', 'FC2', 'FC5', 'FC6',
    'Cz', 'C3', 'C4',
    'T7', 'T8',
    'CP1', 'CP2', 'CP5', 'CP6',
    'Pz', 'P3', 'P4', 'P8',
    'Po3', 'Po4',
    'Oz', 'O1', 'O2'
]


def get_alpha_from_model(model: nn.Module) -> torch.Tensor:

    if hasattr(model, 'alpha'):
        return model.alpha.detach().squeeze()
    elif hasattr(model, 'module') and hasattr(model.module, 'alpha'):

        return model.module.alpha.detach().squeeze()
    else:
        raise ValueError("Model does not have alpha parameter")


def visualize_alpha_bar(
    model: nn.Module,
    channel_names: Optional[List[str]] = None,
    save_path: Optional[str] = None,
    threshold: float = 0.01
) -> plt.Figure:

    alpha = get_alpha_from_model(model).cpu().numpy()
    n_channels = len(alpha)

    if channel_names is None:
        channel_names = [f'Ch{i}' for i in range(n_channels)]


    sorted_indices = np.argsort(np.abs(alpha))[::-1]
    sorted_alpha = alpha[sorted_indices]
    sorted_names = [channel_names[i] if i < len(channel_names) else f'Ch{i}'
                   for i in sorted_indices]


    fig, axes = plt.subplots(1, 2, figsize=(14, 6))


    colors = ['green' if abs(a) > threshold else 'gray' for a in sorted_alpha]
    axes[0].barh(range(n_channels), sorted_alpha, color=colors, alpha=0.7)
    axes[0].set_yticks(range(n_channels))
    axes[0].set_yticklabels(sorted_names, fontsize=8)
    axes[0].axvline(x=0, color='black', linewidth=0.5)
    axes[0].axvline(x=threshold, color='red', linestyle='--', alpha=0.5, label=f'Threshold={threshold}')
    axes[0].axvline(x=-threshold, color='red', linestyle='--', alpha=0.5)
    axes[0].set_xlabel('Alpha Weight')
    axes[0].set_title('Channel Importance (Sorted)')
    axes[0].legend()
    axes[0].invert_yaxis()


    alpha_2d = alpha.reshape(-1, 1)
    im = axes[1].imshow(alpha_2d, cmap='RdYlGn', aspect='auto',
                        vmin=-np.abs(alpha).max(), vmax=np.abs(alpha).max())
    axes[1].set_yticks(range(n_channels))
    axes[1].set_yticklabels(channel_names[:n_channels] if len(channel_names) >= n_channels
                            else [f'Ch{i}' for i in range(n_channels)], fontsize=8)
    axes[1].set_xticks([])
    axes[1].set_title('Channel Weights Heatmap')
    plt.colorbar(im, ax=axes[1], label='Alpha')


    active_count = np.sum(np.abs(alpha) > threshold)
    total_count = len(alpha)
    fig.suptitle(f'EEG Channel Importance (α)\n'
                f'Active channels: {active_count}/{total_count} '
                f'(sparsity: {1 - active_count/total_count:.1%})',
                fontsize=14)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved alpha visualization to {save_path}")

    return fig


def visualize_alpha_topography(
    model: nn.Module,
    save_path: Optional[str] = None
) -> plt.Figure:

    alpha = get_alpha_from_model(model).cpu().numpy()


    electrode_positions = {
        'Fp1': (-0.31, 0.95), 'Fp2': (0.31, 0.95),
        'F7': (-0.81, 0.59), 'F3': (-0.39, 0.59), 'Fz': (0.0, 0.59),
        'F4': (0.39, 0.59), 'F8': (0.81, 0.59),
        'T3': (-1.0, 0.0), 'C3': (-0.5, 0.0), 'Cz': (0.0, 0.0),
        'C4': (0.5, 0.0), 'T4': (1.0, 0.0),
        'T5': (-0.81, -0.59), 'P3': (-0.39, -0.59), 'Pz': (0.0, -0.59),
        'P4': (0.39, -0.59), 'T6': (0.81, -0.59),
        'O1': (-0.31, -0.95), 'Oz': (0.0, -1.0), 'O2': (0.31, -0.95),
    }


    n_channels = min(len(alpha), len(electrode_positions))

    fig, ax = plt.subplots(figsize=(10, 10))


    head_circle = plt.Circle((0, 0), 1.0, fill=False, linewidth=2, color='black')
    ax.add_patch(head_circle)


    nose_x = [0.0, -0.1, 0.1]
    nose_y = [1.15, 1.0, 1.0]
    ax.plot(nose_x, nose_y, 'k-', linewidth=2)


    ear_left = plt.Circle((-1.08, 0), 0.08, fill=False, linewidth=2, color='black')
    ear_right = plt.Circle((1.08, 0), 0.08, fill=False, linewidth=2, color='black')
    ax.add_patch(ear_left)
    ax.add_patch(ear_right)


    alpha_norm = (alpha[:n_channels] - alpha[:n_channels].min()) /                 (alpha[:n_channels].max() - alpha[:n_channels].min() + 1e-8)


    positions = list(electrode_positions.items())[:n_channels]
    cmap = plt.cm.RdYlGn

    for i, (name, (x, y)) in enumerate(positions):
        color = cmap(alpha_norm[i])
        size = 300 + 500 * np.abs(alpha[i])

        ax.scatter(x, y, c=[color], s=size, edgecolors='black', linewidths=1, zorder=5)
        ax.annotate(name, (x, y), fontsize=8, ha='center', va='center', zorder=10)


    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(alpha[:n_channels].min(),
                                                              alpha[:n_channels].max()))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, shrink=0.6)
    cbar.set_label('Alpha Weight')

    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.3, 1.3)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title('EEG Channel Importance Topography\n'
                '(Size = importance, Color = weight)',
                fontsize=14)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved topography to {save_path}")

    return fig


def visualize_alpha_evolution(
    alpha_history: List[torch.Tensor],
    epochs: Optional[List[int]] = None,
    save_path: Optional[str] = None
) -> plt.Figure:


    alphas = np.stack([a.cpu().numpy().flatten() for a in alpha_history])
    n_epochs, n_channels = alphas.shape

    if epochs is None:
        epochs = list(range(n_epochs))

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))


    im = axes[0].imshow(alphas.T, aspect='auto', cmap='RdYlGn',
                        vmin=-np.abs(alphas).max(), vmax=np.abs(alphas).max())
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Channel')
    axes[0].set_title('Alpha Evolution During Training')
    axes[0].set_xticks(range(0, n_epochs, max(1, n_epochs//10)))
    axes[0].set_xticklabels([epochs[i] for i in range(0, n_epochs, max(1, n_epochs//10))])
    plt.colorbar(im, ax=axes[0], label='Alpha')


    threshold = 0.1
    sparsity = [1 - np.mean(np.abs(a) > threshold) for a in alphas]
    active_count = [np.sum(np.abs(a) > threshold) for a in alphas]

    ax2 = axes[1].twinx()
    l1, = axes[1].plot(epochs, sparsity, 'b-', linewidth=2, label='Sparsity')
    l2, = ax2.plot(epochs, active_count, 'r--', linewidth=2, label='Active Channels')

    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Sparsity', color='blue')
    ax2.set_ylabel('Active Channels', color='red')
    axes[1].set_title('Channel Selection Progress')
    axes[1].legend(handles=[l1, l2], loc='center right')

    plt.suptitle('Bilevel Optimization: Channel Weight Evolution', fontsize=14)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved evolution plot to {save_path}")

    return fig


def visualize_alpha_gradient(
    model: nn.Module,
    input_dict: Dict[str, torch.Tensor],
    save_path: Optional[str] = None
) -> plt.Figure:

    model.train()


    outputs = model(input_dict)


    prediction = outputs['prediction']
    loss = prediction.sum()


    model.zero_grad()
    loss.backward()


    if hasattr(model, 'alpha'):
        alpha_grad = model.alpha.grad.detach().squeeze().cpu().numpy()
        alpha = model.alpha.detach().squeeze().cpu().numpy()
    else:
        raise ValueError("Model does not have alpha parameter")

    n_channels = len(alpha)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))


    x = np.arange(n_channels)
    width = 0.35

    axes[0].bar(x - width/2, alpha, width, label='Alpha', color='blue', alpha=0.7)
    axes[0].bar(x + width/2, alpha_grad, width, label='Gradient', color='red', alpha=0.7)
    axes[0].set_xlabel('Channel')
    axes[0].set_ylabel('Value')
    axes[0].set_title('Alpha Values vs Gradients')
    axes[0].legend()
    axes[0].axhline(y=0, color='black', linewidth=0.5)


    colors = ['green' if g < 0 else 'red' for g in alpha_grad]
    axes[1].scatter(alpha, alpha_grad, c=colors, s=100, alpha=0.7)
    axes[1].axhline(y=0, color='black', linewidth=0.5, linestyle='--')
    axes[1].axvline(x=0, color='black', linewidth=0.5, linestyle='--')
    axes[1].set_xlabel('Current Alpha')
    axes[1].set_ylabel('Gradient (negative = should increase)')
    axes[1].set_title('Channel Adjustment Direction')


    for i, (a, g) in enumerate(zip(alpha, alpha_grad)):
        axes[1].annotate(f'{i}', (a, g), fontsize=8, ha='center', va='bottom')

    plt.suptitle('Alpha Gradient Analysis (Bilevel Optimization)', fontsize=14)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved gradient analysis to {save_path}")

    return fig


if __name__ == '__main__':
    print("Alpha (EEG Channel Importance) Visualization Module")
    print("Usage:")
    print("  from visual.alpha_visualization import visualize_alpha_bar")
    print("  fig = visualize_alpha_bar(teacher_model)")
