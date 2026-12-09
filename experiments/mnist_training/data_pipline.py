import torch
import matplotlib.pyplot

from pathlib import Path
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"

BATCH_SIZE = 64
SEED = 42

def main():
    # Select computation device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Image preprocessing
    transform = transforms.ToTensor()

    # Load data
    full_train_dataset = datasets.MNIST(root=DATA_DIR, train=True, download=True, transform=transform)

    test_dataset = datasets.MNIST(root=DATA_DIR, train=False, download=True, transform=transform)

    # Reproduciable train/validation split
    generator = torch.Generator().manual_seed(SEED)

    train_dataset, val_dataset = random_split(full_train_dataset, [55000, 5000], generator=generator)

    # Create training Dataloader
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=torch.cuda.is_available(), drop_last=False, generator=torch.Generator().manual_seed(SEED))

    # Create validation Dataloader
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=torch.cuda.is_available())

    # Create test Dataloader
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=torch.cuda.is_available())

    # Display result
    print("Dataset Information:")
    print("Training samples:", len(train_dataset))
    print("Validation samples:", len(val_dataset))
    print("Testing samples:", len(test_dataset))
    print()
    print(" DataLoader Information")
    print("Training batches:", len(train_loader))
    print("Validation batches:", len(val_loader))
    print("Testing batches:", len(test_loader))

    # Retrieve one batch
    images, labels = next(iter(train_loader))
    print()
    print("First Training Batch")
    print("Image shape:", images.shape)
    print("Label shape:", labels.shape)
    print("Image dtype:", images.dtype)
    print("Label dtype:", labels.dtype)
    print("Image device:", images.device)
    print("Labels:", labels[:10])

    # Visualise 16 images
    fig, axes = matplotlib.pyplot.subplots(4, 4, figsize=(7, 7))

    for i, ax in enumerate(axes.flat):
        ax.imshow(images[i].squeeze(0), cmap="gray")
        ax.set_title(f"Label: {labels[i].item()}")
        ax.axis("off")

    matplotlib.pyplot.tight_layout()
    matplotlib.pyplot.show()

    # Transfer the batch to GPU
    images = images.to(device, non_blocking=True)
    labels = labels.to(device, non_blocking=True)

    print()
    print("After Device Transfer")
    print("Image device:", images.device)
    print("Label device:", labels.device)

    # Calculate image memory
    memory = images.numel() * images.element_size()

    print("Image memory:", memory, "bytes")
    print("Image memory:", memory / 1024**2, "MiB")

if __name__ == "__main__":
    main()

