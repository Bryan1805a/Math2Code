import torch
import matplotlib.pyplot

from torchvision import datasets, transforms
from pathlib import Path

# Project root
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"

# Convert image to float32 tensor
transforms = transforms.ToTensor()

# Download training dataset
train_dataset = datasets.MNIST(root=DATA_DIR, train=True, download=True, transform=transforms)

# Download testing dataset
test_dataset = datasets.MNIST(root=DATA_DIR, train=False, download=True, transform=transforms)

# Check
print("MNIST Dataset:")
print("Training samples: ", len(train_dataset))
print("Test samples: ", len(test_dataset))
print("Classes: ", train_dataset.classes)

# Inspect the first sample
image, label = train_dataset[0]

print("Image type:", type(image))
print("Image shape:", image.shape)
print("Image dtype:", image.dtype)
print("Image device:", image.device)
print("Minimum pixel:", image.min().item())
print("Maximum pixel:", image.max().item())
print("Label:", label)

# Visualise the image
matplotlib.pyplot.imshow(image.squeeze(0), cmap="gray")
matplotlib.pyplot.title(f"Label: {label}")
matplotlib.pyplot.colorbar()
matplotlib.pyplot.show()

# Visualise multiple samples
fig, axes = matplotlib.pyplot.subplots(3, 5, figsize=(10, 6))

for i, ax in enumerate(axes.flat):
    image, label = train_dataset[i]

    ax.imshow(image.squeeze(0), cmap="gray")
    ax.set_title(f"Label: {label}")
    ax.axis("off")

matplotlib.pyplot.tight_layout()
matplotlib.pyplot.show()