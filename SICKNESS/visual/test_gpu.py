


import torch
import sys

print("="*70)
print("GPU AVAILABILITY CHECK")
print("="*70)


print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"CUDA version: {torch.version.cuda}")
    print(f"Number of GPUs: {torch.cuda.device_count()}")
    print()


    print("Available GPUs:")
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
        print(f"    Memory: {props.total_memory / 1024**3:.1f} GB")
        print(f"    Compute Capability: {props.major}.{props.minor}")


        try:
            device = torch.device(f'cuda:{i}')
            test_tensor = torch.randn(10, 10, device=device)
            print(f"    Status: ✓ Working")
            del test_tensor
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"    Status: ✗ Error - {str(e)[:50]}")
        print()


    if len(sys.argv) > 1:
        device_str = sys.argv[1]
        print(f"Testing device: {device_str}")
        try:
            device = torch.device(device_str)
            test_tensor = torch.randn(100, 100, device=device)
            print(f"  ✓ Successfully created tensor on {device}")
            print(f"  ✓ Tensor shape: {test_tensor.shape}")
            print(f"  ✓ Device: {test_tensor.device}")


            mem_alloc = torch.cuda.memory_allocated(device) / 1024**2
            mem_reserved = torch.cuda.memory_reserved(device) / 1024**2
            print(f"  ✓ Memory allocated: {mem_alloc:.1f} MB")
            print(f"  ✓ Memory reserved: {mem_reserved:.1f} MB")

            del test_tensor
            torch.cuda.empty_cache()

        except Exception as e:
            print(f"  ✗ Error: {e}")
            sys.exit(1)

else:
    print("CUDA is not available. Please check:")
    print("  1. NVIDIA driver installation")
    print("  2. CUDA toolkit installation")
    print("  3. PyTorch CUDA version match")

print("="*70)


if torch.cuda.is_available():
    print("\nRECOMMENDATION:")
    print("  If GPU 0 doesn't work, use one of these:")
    for i in range(torch.cuda.device_count()):
        print(f"    python script.py --device cuda:{i}")
    print("\n  Or use environment variable:")
    for i in range(torch.cuda.device_count()):
        print(f"    CUDA_VISIBLE_DEVICES={i} python script.py --device cuda")
