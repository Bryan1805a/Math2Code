import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

import matplotlib.pyplot

from pathlib import Path
import numpy

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"


def main():
    # Select computation device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Create transform instance for image preprocessing
    transform = transforms.ToTensor()

    # Load dataset
    full_train_dataset = datasets.MNIST(root=DATA_DIR, train=True, download=True, transform=transform)

    BATCH_SIZE = len(full_train_dataset)

    # Create dataset Dataloader
    full_train_dataset_loader = DataLoader(full_train_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=torch.cuda.is_available())

    images, labels = next(iter(full_train_dataset_loader))

    # Classification and percentage calculation
    classes = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    counting_each_class = []
    for i in classes:
        count = 0
        for j in labels:
            if (j == i):
                count += 1
        counting_each_class.append(count)
        percent = (count / len(labels)) * 100

        print("Class " + str(i) + ": " + str(count) + " - " + "Percent: " + str(percent))

    # Display distribution bar chart
    matplotlib.pyplot.bar(classes, counting_each_class)
    matplotlib.pyplot.title("Class distribution")
    matplotlib.pyplot.xlabel(classes)
    matplotlib.pyplot.ylabel(counting_each_class)
    matplotlib.pyplot.show()

    # Calculate the mean and standard deviation
    mean = images.mean(dim=[0, 2, 3])
    std = images.std(dim=[0, 2, 3])
    print(f"Mean: {mean.item():.4f}, Std: {std.item():.4f}")
    

if __name__ == "__main__":
    main()