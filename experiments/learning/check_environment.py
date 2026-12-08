import sys
import torch
import torchvision
import numpy as np
import matplotlib

print("=== Math2Code Environment Check ===")

print(f"Python: {sys.version.split()[0]}")
print(f"PyTorch: {torch.__version__}")
print(f"Torchvision: {torchvision.__version__}")
print(f"NumPy: {np.__version__}")
print(f"Matplotlib: {matplotlib.__version__}")

print("\n=== GPU Information ===")

print(f"CUDA available: {torch.cuda.is_available()}")
print(f"PyTorch CUDA version: {torch.version.cuda}")

if torch.cuda.is_available():
    gpu = torch.cuda.get_device_properties(0)

    print(f"GPU: {gpu.name}")
    print(f"VRAM: {gpu.total_memory / 1024**3:.2f} GiB")
    print(f"Compute capability: {gpu.major}.{gpu.minor}")

    device = torch.device("cuda")
else:
    device = torch.device("cpu")

print(f"\nSelected device: {device}")

# Test matrix multiplication
X = torch.tensor([[1., 2.], [3., 4.]], device=device)

W = torch.tensor([[5., 6.], [7., 8.]], device=device)

Z = X @ W

print("\n=== Matrix Multiplication Test ===")
print(Z)
print(f"Tensor device: {Z.device}")
