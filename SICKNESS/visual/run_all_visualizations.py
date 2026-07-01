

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


from gradcam_visualization import (
    visualize_video_gradcam,
    GradCAM
)
from uncertainty_visualization import (
    visualize_modality_uncertainty,
    visualize_confidence_ellipse,
    visualize_conserved_vs_varying
)
from alpha_visualization import (
    visualize_alpha_bar,
    visualize_alpha_topography,
    visualize_alpha_gradient
)


from models.Teacher import TeacherModel
from models.Student import StudentModel
from utils.Config import NetworkConfig


def save_figure_multiple_formats(fig, base_path: str, export_svg: bool = False, export_pdf: bool = False, dpi: int = 150):


    fig.savefig(base_path, dpi=dpi, bbox_inches='tight')


    if export_svg:
        svg_path = base_path.rsplit('.', 1)[0] + '.svg'
        fig.savefig(svg_path, format='svg', bbox_inches='tight')


    if export_pdf:
        pdf_path = base_path.rsplit('.', 1)[0] + '.pdf'
        fig.savefig(pdf_path, format='pdf', bbox_inches='tight')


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

    teacher_model.eval()
    student_model.eval()

    return teacher_model, student_model


def get_sample_batch(data_path: str, split: str = 'val', device: torch.device = None):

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

    for batch, labels in dataloader:
        input_dict = {
            'video': batch['video'].to(device),
            'eeg': batch['eeg'].to(device),
            'motion': batch['motion'].to(device)
        }
        return input_dict, labels.to(device)


def get_multiple_samples(data_path: str, n_samples: int = 5, split: str = 'val',
                        device: torch.device = None):

    from torch.utils.data import DataLoader
    from data.dataloader.hdf5_dataloader import HDF5MultiModalDataset, _collate_batch


    dataset = HDF5MultiModalDataset(hdf5_file=data_path, split=split)
    dataloader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=True,
        num_workers=0,
        collate_fn=_collate_batch
    )

    samples = []
    for i, (batch, labels) in enumerate(dataloader):
        if i >= n_samples:
            break
        input_dict = {
            'video': batch['video'].to(device),
            'eeg': batch['eeg'].to(device),
            'motion': batch['motion'].to(device)
        }
        samples.append(input_dict)

    return samples


def run_all_visualizations(args):


    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {output_dir}")


    export_svg = args.export_svg
    export_pdf = args.export_pdf
    if export_svg or export_pdf:
        formats = []
        if export_svg:
            formats.append('SVG')
        if export_pdf:
            formats.append('PDF')
        print(f"Export formats: PNG + {', '.join(formats)}")


    config = NetworkConfig()


    teacher_model, student_model = load_models(
        args.teacher_ckpt, args.student_ckpt, config, device
    )


    print("\nLoading sample data...")
    input_dict, labels = get_sample_batch(args.data_path, 'val', device)
    print(f"Loaded sample with label: {labels.item()}")


    print("\n" + "="*60)
    print("1. Generating Grad-CAM Visualizations...")
    print("="*60)

    try:

        teacher_layer = teacher_model.video_encoder.conv_layers[-3]
        fig = visualize_video_gradcam(
            teacher_model, input_dict, teacher_layer,
            save_path=None,
            num_frames=30
        )
        save_figure_multiple_formats(fig, str(output_dir / '01_gradcam_teacher.png'), export_svg, export_pdf)
        plt.close(fig)


        student_layer = student_model.video_encoder.conv_layers[-3]
        fig = visualize_video_gradcam(
            student_model, input_dict, student_layer,
            save_path=None,
            num_frames=30
        )
        save_figure_multiple_formats(fig, str(output_dir / '02_gradcam_student.png'), export_svg, export_pdf)
        plt.close(fig)

    except Exception as e:
        print(f"✗ Grad-CAM failed: {e}")


    print("\n" + "="*60)
    print("2. Generating Uncertainty (Σ) Visualizations...")
    print("="*60)

    try:

        fig = visualize_modality_uncertainty(
            teacher_model, input_dict,
            save_path=None
        )
        save_figure_multiple_formats(fig, str(output_dir / '04_uncertainty_teacher.png'), export_svg, export_pdf)
        plt.close(fig)


        fig = visualize_modality_uncertainty(
            student_model, input_dict,
            save_path=None
        )
        save_figure_multiple_formats(fig, str(output_dir / '05_uncertainty_student.png'), export_svg, export_pdf)
        plt.close(fig)


        fig = visualize_confidence_ellipse(
            teacher_model, input_dict, dims=(0, 1),
            save_path=None
        )
        save_figure_multiple_formats(fig, str(output_dir / '07_confidence_ellipse.png'), export_svg, export_pdf)
        plt.close(fig)


        print("Loading multiple samples for conserved analysis...")
        samples = get_multiple_samples(args.data_path, n_samples=10, device=device)
        fig = visualize_conserved_vs_varying(
            teacher_model, samples,
            save_path=None
        )
        save_figure_multiple_formats(fig, str(output_dir / '08_conserved_analysis.png'), export_svg, export_pdf)
        plt.close(fig)

    except Exception as e:
        print(f"✗ Uncertainty visualization failed: {e}")


    print("\n" + "="*60)
    print("3. Generating Alpha (Channel Importance) Visualizations...")
    print("="*60)

    try:

        fig = visualize_alpha_bar(
            teacher_model,
            save_path=None
        )
        save_figure_multiple_formats(fig, str(output_dir / '09_alpha_bar.png'), export_svg, export_pdf)
        plt.close(fig)


        fig = visualize_alpha_topography(
            teacher_model,
            save_path=None
        )
        save_figure_multiple_formats(fig, str(output_dir / '10_alpha_topography.png'), export_svg, export_pdf)
        plt.close(fig)


        fig = visualize_alpha_gradient(
            teacher_model, input_dict,
            save_path=None
        )
        save_figure_multiple_formats(fig, str(output_dir / '11_alpha_gradient.png'), export_svg, export_pdf)
        plt.close(fig)

    except Exception as e:
        print(f"✗ Alpha visualization failed: {e}")


    print("\n" + "="*60)
    print("Visualization Complete!")
    print("="*60)
    print(f"\nAll visualizations saved to: {output_dir}")


    png_files = sorted(output_dir.glob('*.png'))
    svg_files = sorted(output_dir.glob('*.svg'))
    pdf_files = sorted(output_dir.glob('*.pdf'))

    print(f"\nGenerated {len(png_files)} PNG files:")
    for f in png_files[:5]:
        print(f"  - {f.name}")
    if len(png_files) > 5:
        print(f"  ... and {len(png_files) - 5} more")

    if svg_files:
        print(f"\nGenerated {len(svg_files)} SVG files:")
        for f in svg_files[:3]:
            print(f"  - {f.name}")
        if len(svg_files) > 3:
            print(f"  ... and {len(svg_files) - 3} more")

    if pdf_files:
        print(f"\nGenerated {len(pdf_files)} PDF files:")
        for f in pdf_files[:3]:
            print(f"  - {f.name}")
        if len(pdf_files) > 3:
            print(f"  ... and {len(pdf_files) - 3} more")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate all SICKNESSKD visualizations')

    parser.add_argument('--teacher_ckpt', type=str, default=None,
                       help='Path to teacher model checkpoint')
    parser.add_argument('--student_ckpt', type=str, default=None,
                       help='Path to student model checkpoint')
    parser.add_argument('--data_path', type=str, default='data/newdataset3.h5',
                       help='Path to HDF5 dataset')
    parser.add_argument('--output_dir', type=str, default='visual/outputs',
                       help='Output directory for visualizations')
    parser.add_argument('--export_svg', action='store_true',
                       help='Export as SVG (vector format)')
    parser.add_argument('--export_pdf', action='store_true',
                       help='Export as PDF (vector format)')

    args = parser.parse_args()

    run_all_visualizations(args)
