

import os
import sys
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
from scipy import stats
import matplotlib

matplotlib.rcParams['font.family'] = ['DejaVu Sans', 'sans-serif']
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.Student import StudentModel
from data.dataloader.hdf5_dataloader import create_dataloader
from utils.Config import NetworkConfig


CHANNEL_MAP = {
    'time': 0,
    'pos_x': 1,
    'pos_y': 2,
    'pos_z': 3,
    'speed': 4,
    'acceleration': 5,
    'rotation_speed': 6
}

class MotionProbCorrelationAnalyzer:
    def __init__(self, model_path, data_path, device='cuda', batch_size=32, num_samples=None, split='train'):
        self.model_path = model_path
        self.data_path = data_path
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.batch_size = batch_size
        self.num_samples = num_samples
        self.split = split
        self.model = None
        self.dataloader = None
        self._load_model()
        self._load_data()

    def _load_model(self):
        print(f"Loading model from {self.model_path}")
        checkpoint = torch.load(self.model_path, map_location=self.device, weights_only=False)
        config = checkpoint.get('config', NetworkConfig())
        self.model = StudentModel(config)
        state_dict = checkpoint.get('model_state_dict', checkpoint.get('state_dict', checkpoint))
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()

    def _load_data(self):
        print(f"Loading data from {self.data_path}")
        self.dataloader = create_dataloader(
            hdf5_file=self.data_path,
            split=self.split,
            batch_size=self.batch_size,
            num_workers=4,
            shuffle=False,
            pin_memory=True
        )

    @staticmethod
    def compute_motion_physics(motion_data: torch.Tensor) -> dict:

        B, T, C = motion_data.shape


        speed = motion_data[:, :, CHANNEL_MAP['speed']]
        accel = motion_data[:, :, CHANNEL_MAP['acceleration']]
        rot_speed = motion_data[:, :, CHANNEL_MAP['rotation_speed']]


        pos_y = motion_data[:, :, CHANNEL_MAP['pos_y']]


        stats = {
            'velocity_mean': speed.mean(dim=1),
            'velocity_max': speed.max(dim=1)[0],
            'velocity_std': speed.std(dim=1),

            'acceleration_mean': accel.mean(dim=1),
            'acceleration_max': accel.max(dim=1)[0],
            'acceleration_std': accel.std(dim=1),

            'angular_mean': rot_speed.abs().mean(dim=1),
            'angular_max': rot_speed.abs().max(dim=1)[0],
            'angular_std': rot_speed.std(dim=1),

            'height_mean': pos_y.mean(dim=1),
            'height_std': pos_y.std(dim=1),
        }


        accel_diff = accel[:, 1:] - accel[:, :-1]
        stats['jerk'] = accel_diff.abs().mean(dim=1)

        return stats

    def remove_outliers(self, motion_stats, probs, labels, threshold=3.0):
        if threshold <= 0: return motion_stats, probs, labels
        print(f"\n[OUTLIER REMOVAL] Threshold: {threshold} std")

        n_original = len(probs)
        keep_mask = np.ones(n_original, dtype=bool)

        for key, values in motion_stats.items():

            if np.std(values) < 1e-6:
                continue

            z_scores = np.abs(stats.zscore(values))
            feature_mask = z_scores < threshold
            keep_mask = keep_mask & feature_mask

        new_stats = {k: v[keep_mask] for k, v in motion_stats.items()}
        new_probs = probs[keep_mask]
        new_labels = labels[keep_mask]

        print(f"  - Removed: {n_original - keep_mask.sum()} samples")
        return new_stats, new_probs, new_labels

    def collect_data(self):
        stats_keys = [
            'velocity_mean', 'velocity_max', 'velocity_std',
            'acceleration_mean', 'acceleration_max',
            'angular_mean', 'angular_max',
            'jerk', 'height_mean'
        ]

        motion_stats_list = {key: [] for key in stats_keys}
        probs_list = []
        labels_list = []

        sample_count = 0

        target_samples = self.num_samples if self.num_samples else float('inf')

        print("Collecting data...")
        with torch.no_grad():
            for batch_idx, (data, labels) in enumerate(self.dataloader):

                if self.num_samples and sample_count >= self.num_samples:
                    break

                video = data['video'].to(self.device)
                motion = data['motion'].to(self.device)

                stats = self.compute_motion_physics(motion)
                for key in stats_keys:
                    motion_stats_list[key].append(stats[key].cpu().numpy())


                input_dict = {'video': video, 'motion': motion}
                output = self.model(input_dict)


                if 'logits' in output:
                    logits = output['logits']
                elif 'cls_preds' in output:
                    logits = output['cls_preds']
                else:
                    keys = [k for k in output.keys() if 'pred' in k or 'logit' in k]
                    logits = output[keys[0]]


                probs = torch.softmax(logits, dim=1)[:, 1]
                probs_list.append(probs.cpu().numpy())
                labels_list.append(labels.numpy())

                sample_count += len(labels)
                if (batch_idx + 1) % 10 == 0:
                    print(f"  Processed {sample_count} samples...")


        motion_stats = {k: np.concatenate(v) for k, v in motion_stats_list.items()}
        probs = np.concatenate(probs_list)
        labels = np.concatenate(labels_list)

        if self.num_samples is not None:
            limit = int(self.num_samples)
            motion_stats = {k: v[:limit] for k, v in motion_stats.items()}
            probs = probs[:limit]
            labels = labels[:limit]

        return motion_stats, probs, labels

    def analyze_and_plot(self, output_dir, outlier_std=3.0):
        motion_stats, probs, labels = self.collect_data()


        if outlier_std > 0:
            motion_stats, probs, labels = self.remove_outliers(motion_stats, probs, labels, threshold=outlier_std)

        os.makedirs(output_dir, exist_ok=True)


        results = {}
        print("\n" + "="*60)
        print("CORRELATION ANALYSIS (Normalized Data)")
        print("="*60)
        for key, values in motion_stats.items():
            if np.std(values) < 1e-6: continue
            r, p = stats.pearsonr(values, probs)
            results[key] = r
            print(f"{key:<25}: r={r:+.4f} (p={p:.2e})")


        plot_keys = ['velocity_mean', 'velocity_max', 'acceleration_mean', 'acceleration_max', 'angular_max', 'jerk']
        rows = (len(plot_keys) + 2) // 3
        fig, axes = plt.subplots(rows, 3, figsize=(15, 5 * rows))
        axes = axes.flatten()

        colors = {0: '#2E86AB', 1: '#A23B72'}

        for idx, key in enumerate(plot_keys):
            if idx >= len(axes) or key not in motion_stats: continue
            ax = axes[idx]
            x_data = motion_stats[key]

            for lbl in np.unique(labels):
                mask = labels == lbl
                ax.scatter(x_data[mask], probs[mask], c=colors.get(lbl, 'gray'), alpha=0.5, s=15, label=f'Class {lbl}')


            if len(x_data) > 1:
                m, b = np.polyfit(x_data, probs, 1)
                x_range = np.linspace(x_data.min(), x_data.max(), 100)
                ax.plot(x_range, m*x_range + b, 'k--', alpha=0.8)

            ax.set_title(f"{key}\nr={results.get(key, 0):.3f}")
            ax.set_xlabel(f"{key} (Normalized)")
            ax.set_ylabel("Sickness Probability")
            ax.set_ylim(-0.05, 1.05)
            if idx == 0: ax.legend()

        plt.tight_layout()
        save_path = os.path.join(output_dir, 'correlation_final')
        plt.savefig(save_path + '.png', dpi=300, bbox_inches='tight')
        plt.savefig(save_path + '.svg', format='svg', bbox_inches='tight')
        plt.savefig(os.path.join(output_dir, 'correlation_final.png'))
        print(f"\nSaved plot to {os.path.join(output_dir, 'correlation_final.png')}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, required=True)
    parser.add_argument('--data_path', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default='./results_v4')
    parser.add_argument('--outlier_std', type=float, default=3.0)
    args = parser.parse_args()

    analyzer = MotionProbCorrelationAnalyzer(args.model_path, args.data_path)
    analyzer.analyze_and_plot(args.output_dir, args.outlier_std)
