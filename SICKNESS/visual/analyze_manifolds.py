

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F
import numpy as np
import h5py
from scipy.spatial.distance import mahalanobis
from scipy.stats import wasserstein_distance
import matplotlib.pyplot as plt
from typing import Dict, Tuple, Optional
import argparse

from models.Student import StudentModel
from utils.Config import NetworkConfig


class ManifoldAnalyzer:


    def __init__(
        self,
        model_path: str,
        data_path: str,
        device: str = 'cuda',
        batch_size: int = 16,
    ):
        self.model_path = model_path
        self.data_path = data_path
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.batch_size = batch_size

        self.model = None
        self.config = None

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
        video_mus, video_Ls = [], []
        motion_mus, motion_Ls = [], []
        predictions, confidences = [], []

        for i in range(0, n_samples, self.batch_size):
            end_idx = min(i + self.batch_size, n_samples)
            batch = {
                'video': data['video'][i:end_idx].to(self.device),
                'motion': data['motion'][i:end_idx].to(self.device),
            }

            output = self.model(batch)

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


            del batch, output, logits, probs, video_manifold, motion_manifold


            if (i // self.batch_size) % 5 == 0 and torch.cuda.is_available():
                torch.cuda.empty_cache()

        return {
            'video_mu': np.concatenate(video_mus, axis=0),
            'video_L': np.concatenate(video_Ls, axis=0),
            'motion_mu': np.concatenate(motion_mus, axis=0),
            'motion_L': np.concatenate(motion_Ls, axis=0),
            'predictions': np.concatenate(predictions, axis=0),
            'confidences': np.concatenate(confidences, axis=0),
            'labels': labels,
        }

    def compute_metrics(self, manifold_data: Dict) -> Dict:

        print("\nComputing manifold metrics...")

        metrics = {}


        print("\n1. Intra-class Compactness:")
        for modality in ['video', 'motion']:
            mu = manifold_data[f'{modality}_mu']
            L = manifold_data[f'{modality}_L']

            for cls in [0, 1]:
                mask = manifold_data['labels'] == cls
                cls_mu = mu[mask]
                cls_L = L[mask]


                sigmas = np.array([l @ l.T for l in cls_L])
                avg_trace = np.mean([np.trace(s) for s in sigmas])


                center = cls_mu.mean(axis=0)
                center_spread = np.mean(np.linalg.norm(cls_mu - center, axis=1))

                key_trace = f'{modality}_class{cls}_avg_trace'
                key_spread = f'{modality}_class{cls}_center_spread'
                metrics[key_trace] = avg_trace
                metrics[key_spread] = center_spread

                print(f"  {modality.capitalize()} Class {cls}: "
                      f"avg_trace={avg_trace:.4f}, center_spread={center_spread:.4f}")


        print("\n2. Inter-class Separation:")
        for modality in ['video', 'motion']:
            mu = manifold_data[f'{modality}_mu']

            class0_mu = mu[manifold_data['labels'] == 0]
            class1_mu = mu[manifold_data['labels'] == 1]

            center0 = class0_mu.mean(axis=0)
            center1 = class1_mu.mean(axis=0)


            center_distance = np.linalg.norm(center1 - center0)


            within_var = (np.var(class0_mu, axis=0).mean() + np.var(class1_mu, axis=0).mean()) / 2
            between_var = np.linalg.norm(center1 - center0) ** 2
            fisher_ratio = between_var / (within_var + 1e-6)

            metrics[f'{modality}_center_distance'] = center_distance
            metrics[f'{modality}_fisher_ratio'] = fisher_ratio

            print(f"  {modality.capitalize()}: "
                  f"center_distance={center_distance:.4f}, fisher_ratio={fisher_ratio:.4f}")


        print("\n3. Eigenvalue Spectrum:")
        for modality in ['video', 'motion']:
            L = manifold_data[f'{modality}_L']
            sigmas = np.array([l @ l.T for l in L])

            all_eigenvalues = []
            for sigma in sigmas:
                eigs = np.linalg.eigvalsh(sigma)
                all_eigenvalues.append(eigs)

            all_eigenvalues = np.array(all_eigenvalues)
            mean_eigs = np.mean(all_eigenvalues, axis=0)
            std_eigs = np.std(all_eigenvalues, axis=0)


            condition_numbers = all_eigenvalues.max(axis=1) / (all_eigenvalues.min(axis=1) + 1e-8)
            avg_condition = np.mean(condition_numbers)


            for i, eigs in enumerate(all_eigenvalues):
                eigs_norm = eigs / (eigs.sum() + 1e-8)
                entropy = -np.sum(eigs_norm * np.log(eigs_norm + 1e-8))

            metrics[f'{modality}_mean_eigenvalues'] = mean_eigs
            metrics[f'{modality}_avg_condition_number'] = avg_condition

            print(f"  {modality.capitalize()}: "
                  f"mean_eigs={mean_eigs}, avg_condition={avg_condition:.4f}")


        print("\n4. Multi-modal Alignment:")
        video_mu = manifold_data['video_mu']
        motion_mu = manifold_data['motion_mu']


        modality_distances = np.linalg.norm(video_mu - motion_mu, axis=1)
        avg_modality_distance = np.mean(modality_distances)
        std_modality_distance = np.std(modality_distances)


        flat_video = video_mu.flatten()
        flat_motion = motion_mu.flatten()
        correlation = np.corrcoef(flat_video, flat_motion)[0, 1]

        metrics['modality_avg_distance'] = avg_modality_distance
        metrics['modality_std_distance'] = std_modality_distance
        metrics['modality_correlation'] = correlation

        print(f"  Avg distance: {avg_modality_distance:.4f} +/- {std_modality_distance:.4f}")
        print(f"  Correlation: {correlation:.4f}")


        print("\n5. Classification Performance:")
        predictions = manifold_data['predictions']
        labels = manifold_data['labels']
        confidences = manifold_data['confidences']

        accuracy = (predictions == labels).mean()
        avg_confidence = confidences.mean()


        for cls in [0, 1]:
            mask = labels == cls
            cls_acc = (predictions[mask] == labels[mask]).mean()
            metrics[f'class{cls}_accuracy'] = cls_acc
            print(f"  Class {cls} accuracy: {cls_acc:.4f}")

        metrics['overall_accuracy'] = accuracy
        metrics['avg_confidence'] = avg_confidence
        print(f"  Overall accuracy: {accuracy:.4f}")
        print(f"  Avg confidence: {avg_confidence:.4f}")

        return metrics

    def plot_metrics(self, metrics: Dict, manifold_data: Dict, save_path: Optional[str] = None):

        print("\nGenerating metric visualizations...")

        fig, axes = plt.subplots(2, 3, figsize=(15, 10))


        ax = axes[0, 0]
        for modality, color in [('video', 'blue'), ('motion', 'orange')]:
            mean_eigs = metrics[f'{modality}_mean_eigenvalues']
            ax.bar(np.arange(len(mean_eigs)) + (0.2 if modality == 'motion' else -0.2),
                   mean_eigs, width=0.4, label=modality.capitalize(), color=color, alpha=0.7)
        ax.set_xlabel('Eigenvalue Index')
        ax.set_ylabel('Mean Eigenvalue')
        ax.set_title('Eigenvalue Spectrum')
        ax.legend()


        ax = axes[0, 1]
        modalities = ['video', 'motion']
        x = np.arange(len(modalities))
        center_dist = [metrics[f'{m}_center_distance'] for m in modalities]
        fisher = [metrics[f'{m}_fisher_ratio'] for m in modalities]

        ax2 = ax.twinx()
        bars1 = ax.bar(x - 0.2, center_dist, 0.4, label='Center Distance', color='steelblue')
        bars2 = ax2.bar(x + 0.2, fisher, 0.4, label='Fisher Ratio', color='coral')
        ax.set_xticks(x)
        ax.set_xticklabels([m.capitalize() for m in modalities])
        ax.set_ylabel('Center Distance', color='steelblue')
        ax2.set_ylabel('Fisher Ratio', color='coral')
        ax.set_title('Inter-class Separation')
        ax.legend(loc='upper left')
        ax2.legend(loc='upper right')


        ax = axes[0, 2]
        categories = ['Video C0', 'Video C1', 'Motion C0', 'Motion C1']
        traces = [
            metrics['video_class0_avg_trace'],
            metrics['video_class1_avg_trace'],
            metrics['motion_class0_avg_trace'],
            metrics['motion_class1_avg_trace'],
        ]
        spreads = [
            metrics['video_class0_center_spread'],
            metrics['video_class1_center_spread'],
            metrics['motion_class0_center_spread'],
            metrics['motion_class1_center_spread'],
        ]

        x = np.arange(len(categories))
        ax.bar(x - 0.2, traces, 0.4, label='Avg Trace', color='green', alpha=0.7)
        ax.bar(x + 0.2, spreads, 0.4, label='Center Spread', color='purple', alpha=0.7)
        ax.set_xticks(x)
        ax.set_xticklabels(categories, rotation=45)
        ax.set_ylabel('Value')
        ax.set_title('Intra-class Compactness')
        ax.legend()


        ax = axes[1, 0]
        video_mu = manifold_data['video_mu']
        motion_mu = manifold_data['motion_mu']
        distances = np.linalg.norm(video_mu - motion_mu, axis=1)

        for cls, color in [(0, 'blue'), (1, 'red')]:
            mask = manifold_data['labels'] == cls
            ax.hist(distances[mask], bins=30, alpha=0.5, label=f'Class {cls}', color=color)

        ax.axvline(metrics['modality_avg_distance'], color='black', linestyle='--', label='Mean')
        ax.set_xlabel('Video-Motion Distance')
        ax.set_ylabel('Count')
        ax.set_title('Multi-modal Alignment')
        ax.legend()


        ax = axes[1, 1]
        confidences = manifold_data['confidences']
        predictions = manifold_data['predictions']
        labels = manifold_data['labels']

        correct = predictions == labels
        ax.hist(confidences[correct], bins=30, alpha=0.5, label='Correct', color='green')
        ax.hist(confidences[~correct], bins=30, alpha=0.5, label='Incorrect', color='red')
        ax.set_xlabel('Confidence')
        ax.set_ylabel('Count')
        ax.set_title('Confidence Distribution')
        ax.legend()


        ax = axes[1, 2]
        ax.axis('off')

        summary_text = [
            f"Overall Accuracy: {metrics['overall_accuracy']:.2%}",
            f"Avg Confidence: {metrics['avg_confidence']:.2%}",
            f"",
            f"Class 0 Accuracy: {metrics['class0_accuracy']:.2%}",
            f"Class 1 Accuracy: {metrics['class1_accuracy']:.2%}",
            f"",
            f"Modality Correlation: {metrics['modality_correlation']:.4f}",
            f"Avg Modality Distance: {metrics['modality_avg_distance']:.4f}",
            f"",
            f"Video Fisher Ratio: {metrics['video_fisher_ratio']:.4f}",
            f"Motion Fisher Ratio: {metrics['motion_fisher_ratio']:.4f}",
        ]

        ax.text(0.1, 0.9, '\n'.join(summary_text),
                transform=ax.transAxes, fontsize=11,
                verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        ax.set_title('Summary Metrics')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved metrics visualization to {save_path}")

        plt.show()

    def run(self, save_path: Optional[str] = None) -> Dict:

        self.load_model()
        data, labels = self.load_data(split='test')
        manifold_data = self.extract_manifolds(data, labels)
        metrics = self.compute_metrics(manifold_data)
        self.plot_metrics(metrics, manifold_data, save_path=save_path)
        return metrics


def main():
    parser = argparse.ArgumentParser(description='Analyze Gaussian Manifolds')
    parser.add_argument('--model_path', type=str,
                        default='student_model_multi_gpu/best_f1_score_0.8646_student.pt')
    parser.add_argument('--data_path', type=str, default='data/newdataset2.h5')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--save_path', type=str, default='visual/manifold_metrics.png')

    args = parser.parse_args()

    analyzer = ManifoldAnalyzer(
        model_path=args.model_path,
        data_path=args.data_path,
        device=args.device,
        batch_size=args.batch_size,
    )

    analyzer.run(save_path=args.save_path)


if __name__ == '__main__':
    main()
