import torch
import matplotlib.pyplot

# Use GPU if possible
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Dataset
X = torch.tensor([1., 2., 3., 4., 5.], device=device)
Y = torch.tensor([3., 5., 7., 9., 11.], device=device)

# Init trainable parameters
w = torch.tensor(0.0, device=device, requires_grad=True)
b = torch.tensor(0.0, device=device, requires_grad=True)

# Config params
learning_rate = 0.05
epochs = 500

# loss array for plotting
loss_history = []

# Training loop
for epoch in range(epochs):
    # Forward propagation
    predictions = w * X + b

    # Calculate mean squared error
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

    # Add current loss to history array
    loss_history.append(loss.item())

    # Print result every 50 epochs
    if (epoch + 1) % 50 == 0:
        print(
            f"Epoch {epoch+1:3d} | "
            f"Loss: {loss.item():.6f} | "
            f"w: {w.item():.4f} | "
            f"b: {b.item():.4f}"
        )

# Final params after all epochs
print("\nFinal Parameters:")
print("Weight:", w.item())
print("Bias:", b.item())

# Test unseen data
test_x = torch.tensor(10.0, device=device)

with torch.no_grad():
    test_y = w * test_x + b

print("Prediction for x=10:", test_y.item())

# Plotting loss history
matplotlib.pyplot.plot(loss_history)
matplotlib.pyplot.xlabel("Epoch")
matplotlib.pyplot.ylabel("Loss")
matplotlib.pyplot.title("Training loss")
matplotlib.pyplot.grid(True)
matplotlib.pyplot.show()