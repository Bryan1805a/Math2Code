import torch

# Use GPU if possible
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Dataset
X = torch.tensor(3.0, device=device)
Y = torch.tensor(15.0, device=device)

# Init trainabel parameters
w = torch.tensor(2.0, device=device, requires_grad=True)
b = torch.tensor(1.0, device=device, requires_grad=True)

# Training config params
learning_rate = 0.05
epochs = 1

# Training loop
for epoch in range(epochs):
    # Forward propagation
    predictions = w * X + b

    # Calculate loss
    loss = 0.5 * ((predictions - Y) ** 2).mean()

    # Backpropagation
    loss.backward()

    # Update params
    with torch.no_grad():
        w -= learning_rate * w.grad
        b -= learning_rate * b.grad

    # Reset grad
    w.grad.zero_()
    b.grad.zero_()

    # Print result
    if (epoch + 1) % 10 == 0:
        print(f"Epoch: {epoch+1:3d}")
        print(f"Loss: {loss.item():.6f}")
        print(f"w: {w.item():.4f}")
        print(f"b: {b.item():.4f}")

# Final params after training
print()
print("Final Params")
print("Weight: ", w.item())
print("Bias: ", b.item())