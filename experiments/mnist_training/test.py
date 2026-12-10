import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"


def main():
    # Select computation device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Create transform instance for image preprocessing
    transform = transforms.ToTensor()

    # Load dataset
    full_train_dataset = datasets.MNIST(root=DATA_DIR, train=True, download=True, transform=transform)

    # Select one image (shape: [1, 28, 28])
    img_tensor, label = full_train_dataset[0]

    # 2. Apply Normalize() to that same image tensor
    normalize = transforms.Normalize(mean=(0.1307,), std=(0.3081,))
    img_normalized = normalize(img_tensor)

    # 3. Helper function to compute and print stats
    def print_stats(name, tensor):
        print(f"--- {name} ---")
        print(f"Min:  {tensor.min().item():.4f}")
        print(f"Max:  {tensor.max().item():.4f}")
        print(f"Mean: {tensor.mean().item():.4f}")
        print(f"Std:  {tensor.std().item():.4f}\n")

    print_stats("Original (ToTensor only)", img_tensor)
    print_stats("Normalized (ToTensor + Normalize)", img_normalized)

if __name__ == "__main__":
    main()