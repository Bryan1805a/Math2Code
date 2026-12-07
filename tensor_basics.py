import torch

scalar = torch.tensor(5.0)
vector = torch.tensor([1., 2., 3., 4.])
matrix = torch.tensor([
    [1., 2., 3.],
    [4., 5., 6.,],
    [7., 8., 9.,]
])

tensor = torch.rand(3, 3, 3)

for name, t in [
    ("Scalar", scalar),
    ("Vector", vector),
    ("Matrix", matrix),
    ("Tensor", tensor)
]:
    print(f"\n{name}")
    print(f"Shape: {t.shape}")
    print(f"Dimensions: {t.ndim}")
    print(f"Data type: {t.dtype}")
    print(f"Elements: {t.numel()}")
    print(f"Device: {t.device}")