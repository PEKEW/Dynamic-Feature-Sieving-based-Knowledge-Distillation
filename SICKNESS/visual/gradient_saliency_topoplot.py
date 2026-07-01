

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Wedge
from matplotlib.collections import PatchCollection
from scipy.interpolate import CloughTocher2DInterpolator, griddata
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import argparse
from tqdm import tqdm

from data.dataloader.hdf5_dataloader import create_dataloader
from models.Student import StudentModel
from models.Teacher import TeacherModel
from utils.Config import NetworkConfig


EEG_CHANNEL_NAMES = [
    'Fp1', 'Fp2', 'Fz', 'F3', 'F4', 'F7', 'F8', 'Fc1', 'Fc2', 'Fc5',
    'Fc6', 'Cz', 'C3', 'C4', 'T7', 'T8', 'Cp1', 'Cp2', 'Cp5', 'Cp6',
    'Pz', 'P3', 'P4', 'P7', 'P8', 'Po3', 'Po4', 'Oz', 'O1', 'O2'
]


EEG_CHANNEL_POSITIONS = {

    'Fp1': (-0.22, 0.90), 'Fp2': (0.22, 0.90), 'Fpz': (0.0, 0.95),
    'F7': (-0.70, 0.55), 'F3': (-0.35, 0.55), 'Fz': (0.0, 0.55),
    'F4': (0.35, 0.55), 'F8': (0.70, 0.55),

    'Fc5': (-0.55, 0.30), 'Fc1': (-0.18, 0.30), 'Fc2': (0.18, 0.30), 'Fc6': (0.55, 0.30),

    'T7': (-0.85, 0.0), 'C3': (-0.42, 0.0), 'Cz': (0.0, 0.0),
    'C4': (0.42, 0.0), 'T8': (0.85, 0.0),

    'Cp5': (-0.55, -0.30), 'Cp1': (-0.18, -0.30), 'Cp2': (0.18, -0.30), 'Cp6': (0.55, -0.30),

    'P7': (-0.70, -0.55), 'P3': (-0.35, -0.55), 'Pz': (0.0, -0.55),
    'P4': (0.35, -0.55), 'P8': (0.70, -0.55),

    'Po3': (-0.25, -0.75), 'Po4': (0.25, -0.75),

    'O1': (-0.22, -0.90), 'Oz': (0.0, -0.90), 'O2': (0.22, -0.90),
}


def get_channel_positions(channel_names: List[str]) -> np.ndarray:

    positions = []
    for name in channel_names:
        name_upper = name.capitalize()
        if name_upper in EEG_CHANNEL_POSITIONS:
            positions.append(EEG_CHANNEL_POSITIONS[name_upper])
        else:
            print(f"Warning: Unknown channel {name}, using (0,0)")
            positions.append((0, 0))
    return np.array(positions)


def compute_gradient_saliency(
    model: nn.Module,
    input_dict: Dict[str, torch.Tensor],
    target_class: Optional[int] = None
) -> np.ndarray:

    model.eval()


    eeg = input_dict['eeg'].clone().requires_grad_(True)
    input_dict_grad = {
        'video': input_dict['video'],
        'eeg': eeg,
        'motion': input_dict['motion']
    }


    outputs = model(input_dict_grad)
    prediction = outputs['prediction']


    if target_class is None:
        target_class = prediction.argmax(dim=1).item()


    model.zero_grad()
    one_hot = torch.zeros_like(prediction)
    one_hot[0, target_class] = 1
    prediction.backward(gradient=one_hot)


    grad = eeg.grad.detach()


    saliency = torch.abs(grad).mean(dim=(0, 1, 3))

    return saliency.cpu().numpy()


def collect_gradient_saliency_by_class(
    model: nn.Module,
    dataloader,
    device: torch.device,
    num_samples: int = 100
) -> Dict[str, np.ndarray]:

    pos_saliency = np.zeros(30)
    neg_saliency = np.zeros(30)
    pos_count = 0
    neg_count = 0

    model.eval()

    print(f"Collecting gradient saliency (target: {num_samples} samples per class)...")

    for batch_data, labels in tqdm(dataloader, desc="Computing gradients"):
        video = batch_data['video'].to(device)
        eeg = batch_data['eeg'].to(device)
        motion = batch_data['motion'].to(device)
        labels = labels.to(device)


        for i in range(video.shape[0]):
            label = labels[i].item()


            if label == 1 and pos_count >= num_samples:
                continue
            if label == 0 and neg_count >= num_samples:
                continue

            input_dict = {
                'video': video[i:i+1],
                'eeg': eeg[i:i+1],
                'motion': motion[i:i+1]
            }

            with torch.enable_grad():
                saliency = compute_gradient_saliency(model, input_dict, target_class=label)

            if label == 1:
                pos_saliency += saliency
                pos_count += 1
            else:
                neg_saliency += saliency
                neg_count += 1


        if pos_count >= num_samples and neg_count >= num_samples:
            break


    if pos_count > 0:
        pos_saliency /= pos_count
    if neg_count > 0:
        neg_saliency /= neg_count

    print(f"  Collected: {pos_count} positive, {neg_count} negative samples")

    return {
        'pos_saliency': pos_saliency,
        'neg_saliency': neg_saliency,
        'pos_count': pos_count,
        'neg_count': neg_count
    }


def plot_topoplot(
    values: np.ndarray,
    channel_names: List[str],
    ax: plt.Axes,
    title: str = '',
    cmap: str = 'RdBu_r',
    vmin: float = None,
    vmax: float = None,
    show_colorbar: bool = True,
    show_channel_names: bool = False,
    contour_levels: int = 6
) -> plt.cm.ScalarMappable:


    positions = get_channel_positions(channel_names)
    x, y = positions[:, 0], positions[:, 1]


    if vmin is None:
        vmin = values.min()
    if vmax is None:
        vmax = values.max()


    if 'RdBu' in cmap or 'coolwarm' in cmap:
        abs_max = max(abs(vmin), abs(vmax))
        vmin, vmax = -abs_max, abs_max


    grid_resolution = 100
    xi = np.linspace(-1.1, 1.1, grid_resolution)
    yi = np.linspace(-1.1, 1.1, grid_resolution)
    Xi, Yi = np.meshgrid(xi, yi)


    zi = griddata((x, y), values, (Xi, Yi), method='cubic')


    head_radius = 1.0
    mask = np.sqrt(Xi**2 + Yi**2) > head_radius
    zi[mask] = np.nan


    contour = ax.contourf(Xi, Yi, zi, levels=contour_levels * 4, cmap=cmap,
                          vmin=vmin, vmax=vmax, extend='both')


    ax.contour(Xi, Yi, zi, levels=contour_levels, colors='gray',
               linewidths=0.5, alpha=0.5)


    head_circle = Circle((0, 0), head_radius, fill=False, linewidth=2, color='black')
    ax.add_patch(head_circle)


    nose_x = [0.0, -0.1, 0.1, 0.0]
    nose_y = [1.0, 1.15, 1.15, 1.0]
    ax.fill(nose_x, nose_y, color='black')


    left_ear = Wedge((-1.0, 0), 0.12, 90, 270, fill=True, color='black')
    right_ear = Wedge((1.0, 0), 0.12, -90, 90, fill=True, color='black')
    ax.add_patch(left_ear)
    ax.add_patch(right_ear)


    ax.scatter(x, y, c='black', s=15, zorder=5)


    if show_channel_names:
        for i, name in enumerate(channel_names):
            ax.annotate(name, (x[i], y[i]), fontsize=5, ha='center', va='bottom',
                       xytext=(0, 2), textcoords='offset points')


    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-1.2, 1.3)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title(title, fontsize=11, fontweight='bold', pad=10)

    return contour


def visualize_gradient_saliency(
    model: nn.Module,
    model_name: str,
    dataloader,
    device: torch.device,
    output_dir: str,
    num_samples: int = 100,
    export_formats: List[str] = ['png', 'svg']
):

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)


    results = collect_gradient_saliency_by_class(model, dataloader, device, num_samples)

    pos_saliency = results['pos_saliency']
    neg_saliency = results['neg_saliency']
    diff_saliency = pos_saliency - neg_saliency


    all_values = np.concatenate([pos_saliency, neg_saliency])
    vmax = np.percentile(np.abs(all_values), 98)


    fig, axes = plt.subplots(2, 2, figsize=(12, 11))


    c1 = plot_topoplot(
        pos_saliency, EEG_CHANNEL_NAMES, axes[0, 0],
        title=f'Positive Class (n={results["pos_count"]})\nGradient Saliency',
        cmap='hot', vmin=0, vmax=vmax, show_colorbar=False
    )


    c2 = plot_topoplot(
        neg_saliency, EEG_CHANNEL_NAMES, axes[0, 1],
        title=f'Negative Class (n={results["neg_count"]})\nGradient Saliency',
        cmap='hot', vmin=0, vmax=vmax, show_colorbar=False
    )


    cbar_ax1 = fig.add_axes([0.92, 0.55, 0.02, 0.35])
    sm1 = plt.cm.ScalarMappable(cmap='hot', norm=plt.Normalize(vmin=0, vmax=vmax))
    sm1.set_array([])
    cbar1 = fig.colorbar(sm1, cax=cbar_ax1)
    cbar1.set_label('Saliency', fontsize=10)


    diff_vmax = np.percentile(np.abs(diff_saliency), 98)
    c3 = plot_topoplot(
        diff_saliency, EEG_CHANNEL_NAMES, axes[1, 0],
        title='Difference (Positive - Negative)\nRed: Higher in Positive',
        cmap='RdBu_r', vmin=-diff_vmax, vmax=diff_vmax, show_colorbar=False
    )


    cbar_ax2 = fig.add_axes([0.48, 0.08, 0.25, 0.02])
    sm2 = plt.cm.ScalarMappable(cmap='RdBu_r', norm=plt.Normalize(vmin=-diff_vmax, vmax=diff_vmax))
    sm2.set_array([])
    cbar2 = fig.colorbar(sm2, cax=cbar_ax2, orientation='horizontal')
    cbar2.set_label('Δ Saliency', fontsize=10)


    ax_bar = axes[1, 1]
    sorted_indices = np.argsort(pos_saliency + neg_saliency)[::-1]
    top_n = 15

    top_indices = sorted_indices[:top_n]
    top_names = [EEG_CHANNEL_NAMES[i] for i in top_indices]
    top_pos = pos_saliency[top_indices]
    top_neg = neg_saliency[top_indices]

    x_pos = np.arange(top_n)
    width = 0.35

    bars1 = ax_bar.barh(x_pos + width/2, top_pos, width, label='Positive', color='#e74c3c', alpha=0.8)
    bars2 = ax_bar.barh(x_pos - width/2, top_neg, width, label='Negative', color='#3498db', alpha=0.8)

    ax_bar.set_yticks(x_pos)
    ax_bar.set_yticklabels(top_names)
    ax_bar.invert_yaxis()
    ax_bar.set_xlabel('Gradient Saliency', fontsize=10)
    ax_bar.set_title(f'Top {top_n} Important Channels', fontsize=11, fontweight='bold')
    ax_bar.legend(loc='lower right')
    ax_bar.grid(axis='x', alpha=0.3)


    fig.suptitle(f'EEG Gradient Saliency Analysis - {model_name}',
                 fontsize=14, fontweight='bold', y=0.98)

    plt.tight_layout(rect=[0, 0.05, 0.90, 0.95])


    for fmt in export_formats:
        save_path = output_dir / f'gradient_saliency_topoplot_{model_name}.{fmt}'
        fig.savefig(save_path, dpi=200, bbox_inches='tight', format=fmt)
        print(f"Saved: {save_path}")

    plt.close(fig)


    results_file = output_dir / f'gradient_saliency_values_{model_name}.txt'
    with open(results_file, 'w') as f:
        f.write(f"EEG Gradient Saliency Analysis - {model_name}\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Samples: {results['pos_count']} positive, {results['neg_count']} negative\n\n")
        f.write("Channel Saliency Values:\n")
        f.write("-" * 60 + "\n")
        f.write(f"{'Channel':<10} {'Positive':>12} {'Negative':>12} {'Difference':>12}\n")
        f.write("-" * 60 + "\n")
        for i, name in enumerate(EEG_CHANNEL_NAMES):
            f.write(f"{name:<10} {pos_saliency[i]:>12.6f} {neg_saliency[i]:>12.6f} {diff_saliency[i]:>12.6f}\n")
    print(f"Saved: {results_file}")

    return results


def load_model(model_path: str, model_type: str, device: torch.device) -> nn.Module:

    config = NetworkConfig()

    if model_type == 'teacher':
        model = TeacherModel(config)
    else:
        model = StudentModel(config)

    print(f"Loading {model_type} from {model_path}...")
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)

    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    else:
        state_dict = checkpoint

    new_state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
    model.load_state_dict(new_state_dict, strict=False)
    model.to(device)
    model.eval()

    return model


def main():
    parser = argparse.ArgumentParser(
        description='EEG Gradient Saliency Topoplot Visualization'
    )
    parser.add_argument('--model', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--model_type', type=str, default='student',
                        choices=['student', 'teacher'],
                        help='Model type')
    parser.add_argument('--data_path', type=str, default='data/newdataset3.h5',
                        help='Path to dataset')
    parser.add_argument('--num_samples', type=int, default=100,
                        help='Number of samples per class')
    parser.add_argument('--batch_size', type=int, default=8,
                        help='Batch size')
    parser.add_argument('--output_dir', type=str,
                        default='visual_outputs/gradient_saliency',
                        help='Output directory')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device')
    parser.add_argument('--export_svg', action='store_true',
                        help='Export SVG')
    parser.add_argument('--export_pdf', action='store_true',
                        help='Export PDF')

    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")


    model = load_model(args.model, args.model_type, device)


    print(f"Loading dataset from {args.data_path}")
    dataloader = create_dataloader(
        hdf5_file=args.data_path,
        split='test',
        batch_size=args.batch_size,
        num_workers=4,
        shuffle=True
    )


    formats = ['png']
    if args.export_svg:
        formats.append('svg')
    if args.export_pdf:
        formats.append('pdf')

    model_name = args.model_type
    visualize_gradient_saliency(
        model, model_name, dataloader, device,
        args.output_dir, args.num_samples, formats
    )

    print(f"\nAll visualizations saved to {args.output_dir}")


if __name__ == '__main__':
    main()
