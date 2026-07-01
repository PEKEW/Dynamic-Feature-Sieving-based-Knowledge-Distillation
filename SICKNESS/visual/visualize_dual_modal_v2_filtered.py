

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import numpy as np


from visualize_dual_modal_v2 import DualModalVisualizerV2
from visualize_dual_modal_v2_interactive import InteractiveDualModalV2


class FilteredVisualizerMixin:


    def __init__(self, max_intra_distance=None, select_strategy='balanced', **kwargs):
        super().__init__(**kwargs)
        self.max_intra_distance = max_intra_distance
        self.select_strategy = select_strategy

    def select_representative_samples(self, filtered_data):

        print(f"Selecting samples (strategy: {self.select_strategy})...")

        video_mu_3d = self.pca.transform(filtered_data['video_mu'])
        motion_mu_3d = self.pca.transform(filtered_data['motion_mu'])
        combined_3d = (video_mu_3d + motion_mu_3d) / 2

        selected = {k: [] for k in [
            'video_mu', 'video_sigma', 'motion_mu', 'motion_sigma',
            'labels', 'sample_type', 'confidences'
        ]}

        for cls in [0, 1]:
            cls_mask = filtered_data['labels'] == cls
            cls_indices = np.where(cls_mask)[0]
            n_cls = len(cls_indices)

            if n_cls < self.n_typical + self.n_boundary:
                indices = cls_indices
                types = ['typical'] * len(indices)
            else:
                cls_combined = combined_3d[cls_mask]
                center = cls_combined.mean(axis=0)
                distances = np.linalg.norm(cls_combined - center, axis=1)


                if self.max_intra_distance is not None:
                    std = distances.std()
                    threshold = self.max_intra_distance * std
                    valid_mask = distances <= threshold

                    if valid_mask.sum() < self.n_typical + self.n_boundary:
                        print(f"  Warning: Class {cls} has only {valid_mask.sum()} samples "
                              f"within {self.max_intra_distance} std, using all")
                    else:
                        cls_indices = cls_indices[valid_mask]
                        distances = distances[valid_mask]
                        print(f"  Class {cls}: Filtered to {valid_mask.sum()} samples "
                              f"within {self.max_intra_distance} std from center")


                if self.select_strategy == 'compact':

                    n_select = self.n_typical + self.n_boundary
                    selected_idx = np.argsort(distances)[:n_select]
                    indices = cls_indices[selected_idx]
                    types = ['typical'] * len(indices)
                    print(f"  Class {cls}: Compact strategy - {len(indices)} nearest samples")

                elif self.select_strategy == 'diverse':

                    n_boundary_extra = min(self.n_boundary + 2, len(cls_indices) - self.n_typical)
                    typical_idx = np.argsort(distances)[:self.n_typical]
                    boundary_idx = np.argsort(distances)[-n_boundary_extra:]
                    indices = np.concatenate([cls_indices[typical_idx], cls_indices[boundary_idx]])
                    types = ['typical'] * self.n_typical + ['boundary'] * n_boundary_extra
                    print(f"  Class {cls}: Diverse strategy - {self.n_typical} typical + {n_boundary_extra} boundary")

                else:
                    typical_idx = np.argsort(distances)[:self.n_typical]
                    boundary_idx = np.argsort(distances)[-self.n_boundary:]
                    indices = np.concatenate([cls_indices[typical_idx], cls_indices[boundary_idx]])
                    types = ['typical'] * self.n_typical + ['boundary'] * self.n_boundary
                    print(f"  Class {cls}: Balanced strategy - {self.n_typical} typical + {self.n_boundary} boundary")

            for idx, stype in zip(indices, types):
                selected['video_mu'].append(filtered_data['video_mu'][idx])
                selected['video_sigma'].append(filtered_data['video_sigma'][idx])
                selected['motion_mu'].append(filtered_data['motion_mu'][idx])
                selected['motion_sigma'].append(filtered_data['motion_sigma'][idx])
                selected['labels'].append(filtered_data['labels'][idx])
                selected['sample_type'].append(stype)
                selected['confidences'].append(filtered_data['confidences'][idx])

        for k in selected:
            if k != 'sample_type':
                selected[k] = np.array(selected[k])

        return selected


class FilteredStaticVisualizer(FilteredVisualizerMixin, DualModalVisualizerV2):

    pass


class FilteredInteractiveVisualizer(FilteredVisualizerMixin, InteractiveDualModalV2):

    pass


def main():
    parser = argparse.ArgumentParser(
        description='Dual-Modal Visualization V2 with Advanced Filtering'
    )
    parser.add_argument('--model_path', type=str,
                        default='student_model_multi_gpu/best_f1_score_0.8646_student.pt')
    parser.add_argument('--data_path', type=str, default='data/newdataset2.h5')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--confidence', type=float, default=0.9,
                        help='Min confidence threshold (higher = more compact classes)')
    parser.add_argument('--outlier_pct', type=float, default=5.0,
                        help='Outlier removal percentage (higher = tighter clusters)')
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--ellipsoid_scale', type=float, default=3.0)


    parser.add_argument('--max_intra_distance', type=float, default=None,
                        help='Max distance from class center in std (e.g., 2.0 = only samples within 2σ)')
    parser.add_argument('--select_strategy', type=str, default='balanced',
                        choices=['compact', 'diverse', 'balanced'],
                        help='Sample selection strategy:\n'
                             '  compact: Only show tight cluster near center\n'
                             '  diverse: Show wider spread including boundaries\n'
                             '  balanced: Mix of both (default)')

    parser.add_argument('--n_typical', type=int, default=3,
                        help='Number of typical (near-center) samples per class')
    parser.add_argument('--n_boundary', type=int, default=2,
                        help='Number of boundary (far-center) samples per class')


    parser.add_argument('--output_format', type=str, default='png',
                        choices=['png', 'html'],
                        help='Output format: png (matplotlib) or html (interactive Plotly)')
    parser.add_argument('--save_path', type=str, default=None,
                        help='Output file path (auto-generated if not specified)')
    parser.add_argument('--no_show', action='store_true')

    args = parser.parse_args()


    if args.save_path is None:
        if args.output_format == 'png':
            args.save_path = f'visual/dual_modal_v2_filtered_{args.select_strategy}.png'
        else:
            args.save_path = f'visual/dual_modal_v2_filtered_{args.select_strategy}.html'

    print("\n" + "="*60)
    print("FILTERING CONFIGURATION")
    print("="*60)
    print(f"Output format: {args.output_format.upper()}")
    print(f"Strategy: {args.select_strategy}")
    print(f"Confidence threshold: {args.confidence} (higher → tighter)")
    print(f"Outlier removal: {args.outlier_pct}% (higher → tighter)")
    if args.max_intra_distance:
        print(f"Max intra-class distance: {args.max_intra_distance}σ")
    print(f"Samples per class: {args.n_typical} typical + {args.n_boundary} boundary")
    print(f"Output: {args.save_path}")
    print("="*60 + "\n")


    if args.output_format == 'png':
        visualizer = FilteredStaticVisualizer(
            model_path=args.model_path,
            data_path=args.data_path,
            device=args.device,
            confidence_threshold=args.confidence,
            outlier_percentile=args.outlier_pct,
            batch_size=args.batch_size,
            ellipsoid_scale=args.ellipsoid_scale,
            n_typical=args.n_typical,
            n_boundary=args.n_boundary,
            max_intra_distance=args.max_intra_distance,
            select_strategy=args.select_strategy,
        )
        visualizer.run(save_path=args.save_path, show=not args.no_show)

    else:
        visualizer = FilteredInteractiveVisualizer(
            model_path=args.model_path,
            data_path=args.data_path,
            device=args.device,
            confidence_threshold=args.confidence,
            outlier_percentile=args.outlier_pct,
            batch_size=args.batch_size,
            ellipsoid_scale=args.ellipsoid_scale,
            n_typical=args.n_typical,
            n_boundary=args.n_boundary,
            max_intra_distance=args.max_intra_distance,
            select_strategy=args.select_strategy,
        )
        visualizer.run(save_html=args.save_path, show=not args.no_show)


if __name__ == '__main__':
    main()
