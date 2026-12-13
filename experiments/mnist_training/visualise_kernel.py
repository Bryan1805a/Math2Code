
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from pathlib import Path
from torchvision import datasets, transforms


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"

dataset = datasets.MNIST(root=DATA_DIR, train=True, download=True, transform=transforms.ToTensor())

image, label = dataset[0]

# Shape: (1, 1, 28, 28)
image = image.unsqueeze(0)

kernels = torch.tensor([
    [
        [-1., 0., 1.],
        [-1., 0., 1.],
        [-1., 0., 1.]
    ],
    [
        [-1., -1., -1.],
        [ 0.,  0.,  0.],
        [ 1.,  1.,  1.]
    ],
    [
        [ 0., -1.,  0.],
        [-1.,  4., -1.],
        [ 0., -1.,  0.]
    ],
    [
        [1., 1., 1.],
        [1., 1., 1.],
        [1., 1., 1.]
    ]
])

# Convert the last kernel to an averaging filter
kernels[3] /= 9.0

# Shape: (4, 1, 3, 3)
kernels = kernels.unsqueeze(1)

feature_maps = F.conv2d(
    image,
    kernels,
    stride=1,
    padding=1
)

print("Input shape:", image.shape)
print("Kernel shape:", kernels.shape)
print("Output shape:", feature_maps.shape)

titles = [
    "Vertical edges",
    "Horizontal edges",
    "Laplacian",
    "Average / blur"
]

fig, axes = plt.subplots(
    1, 5,
    figsize=(14, 3)
)

axes[0].imshow(
    image[0, 0],
    cmap="gray",
    vmin=0,
    vmax=1
)
axes[0].set_title(f"Original: {label}")

for i in range(4):
    feature = feature_maps[0, i]

    if i < 3:
        # Symmetric color limits for signed responses
        limit = max(feature.abs().max().item(), 1e-8)

        axes[i + 1].imshow(
            feature,
            cmap="coolwarm",
            vmin=-limit,
            vmax=limit
        )
    else:
        axes[i + 1].imshow(
            feature,
            cmap="gray",
            vmin=0,
            vmax=1
        )

    axes[i + 1].set_title(titles[i])

for ax in axes:
    ax.axis("off")

plt.tight_layout()
plt.show()
