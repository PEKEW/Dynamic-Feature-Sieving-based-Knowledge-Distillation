

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
from models.Student import StudentModel
from utils.Config import NetworkConfig


def format_bytes(bytes_val):

    for unit in ['B', 'KB', 'MB', 'GB']:
        if bytes_val < 1024:
            return f"{bytes_val:.2f} {unit}"
        bytes_val /= 1024
    return f"{bytes_val:.2f} TB"


def print_gpu_memory(stage=""):

    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated()
        reserved = torch.cuda.memory_reserved()
        print(f"  [{stage}] Allocated: {format_bytes(allocated)}, "
              f"Reserved: {format_bytes(reserved)}")
    else:
        print("  [CUDA not available]")


def test_batch_inference(model, batch_size, device):

    print(f"\nTesting batch_size={batch_size}...")


    video = torch.randn(batch_size, 30, 3, 224, 224).to(device)
    motion = torch.randn(batch_size, 30, 7).to(device)

    print_gpu_memory("Before inference")

    try:
        with torch.no_grad():
            output = model({'video': video, 'motion': motion})

        print_gpu_memory("After inference")


        video_manifold = output['video_manifold']
        motion_manifold = output['motion_manifold']

        print_gpu_memory("After manifold extraction")


        video_manifold.clear_cache()
        motion_manifold.clear_cache()
        if 'eeg_manifold' in output:
            output['eeg_manifold'].clear_cache()


        del video, motion, output, video_manifold, motion_manifold

        print_gpu_memory("After deletion")


        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        print_gpu_memory("After cache clear")

        print(f"  ✓ SUCCESS with batch_size={batch_size}")
        return True

    except RuntimeError as e:
        if "out of memory" in str(e):
            print(f"  ✗ OOM with batch_size={batch_size}")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return False
        else:
            raise e


def main():
    print("=" * 60)
    print("GPU Memory Test for Gaussian Manifold Visualization")
    print("=" * 60)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")

    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        total_memory = torch.cuda.get_device_properties(0).total_memory
        print(f"Total GPU Memory: {format_bytes(total_memory)}")


    print("\nLoading model...")
    config = NetworkConfig()
    model = StudentModel(config)
    model.to(device)
    model.eval()

    print_gpu_memory("After model load")


    batch_sizes = [32, 16, 8, 4]

    successful_batch_size = None
    for bs in batch_sizes:
        success = test_batch_inference(model, bs, device)
        if success and successful_batch_size is None:
            successful_batch_size = bs


    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)

    if successful_batch_size is not None:
        print(f"✓ Recommended batch_size: {successful_batch_size}")
        print(f"\nRun visualization with:")
        print(f"  python visual/visualize_gaussian_manifolds.py --batch_size {successful_batch_size}")
    else:
        print("✗ All batch sizes failed. Consider:")
        print("  1. Using CPU: --device cpu")
        print("  2. Using a smaller model")
        print("  3. Freeing up GPU memory")

    if torch.cuda.is_available():
        print(f"\nFinal GPU memory:")
        print_gpu_memory("End")


if __name__ == '__main__':
    main()
