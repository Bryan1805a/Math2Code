import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"

# Select computation device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Create transform instance for image preprocessing
transform = transforms.ToTensor()

# Load dataset
full_train_dataset = datasets.MNIST(root=DATA_DIR, train=True, download=True, transform=transform)
test_dataset = datasets.MNIST(root=DATA_DIR, train=False, download=True, transform=transform)

# Create dataset Dataloader
full_train_dataset_loader = DataLoader(full_train_dataset, shuffle=False, num_workers=0, pin_memory=torch.cuda.is_available())
test_dataset_loader = DataLoader(test_dataset, shuffle=False, num_workers=0, pin_memory=torch.cuda.is_available())

images, labels = next(iter(full_train_dataset_loader))
print(labels)

# # Counting images belong to each digit class
# for digit_class in range(10):
#     count = 0

#     images, labels = next(iter(full_train_dataset_loader))
#     for label in labels:
#         print(label)
#         if (label == digit_class):
#             count += 1

#     print("Class " + str(digit_class) + ": " + str(count))