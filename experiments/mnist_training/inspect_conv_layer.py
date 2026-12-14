import torch
from torch import nn

# Select device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

conv1 = nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, padding=1).to(device)
conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1).to(device)

# Create images layer
images = torch.randn(64, 1, 28, 28, device=device)

print("Input: ", images.shape)

x = conv1(images)
print("Conv1: ", x.shape)

x = torch.relu(x)
x = torch.nn.functional.max_pool2d(x, 2)
print("Pool1:", x.shape)

x = conv2(x)
print("Conv2: ", x.shape)

x = torch.relu(x)
x = torch.nn.functional.max_pool2d(x, 2)
print("Pool2: ", x.shape)

x = torch.flatten(x, start_dim=1)
print("Flatten:", x.shape)

print("\nConv1 weight:", conv1.weight.shape)
print("Conv1 bias:", conv1.bias.shape)

print("\nConv2 weight:", conv2.weight.shape)
print("Conv2 bias:", conv2.bias.shape)

print("\nConv1 parameters:", sum(p.numel() for p in conv1.parameters()))

print("Conv2 parameters:", sum(p.numel() for p in conv2.parameters()))