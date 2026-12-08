import torch

# Use GPU if possible
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Training sample
x = torch.tensor(2.0, device=device)
y = torch.tensor(10.0, device=device)

# Trainable parameters
w = torch.tensor(3.0, device=device, requires_grad=True)
b = torch.tensor(1.0, device=device, requires_grad=True)

# Forward propagation
y_hat = w * x + b

# Loss function
loss = 0.5 * (y_hat - y) ** 2

# Backpropagation
loss.backward()

# Result
print("Prediction:", y_hat.item())
print("Loss:", loss.item())
print("Weight gradient:", w.grad.item())
print("Bias gradient:", b.grad.item())

# Update parameters
learning_rate = 0.1

with torch.no_grad():
    w -= learning_rate * w.grad
    b -= learning_rate * b.grad

w.grad.zero_()
b.grad.zero_()

# Forward propagation after updating
new_y_hat = w * x + b
new_loss = 0.5 * (new_y_hat - y) ** 2

print("\nAfter gradient descent:")
print("Updated weight:", w.item())
print("Updated bias:", b.item())
print("New prediction:", new_y_hat.item())
print("New loss:", new_loss.item())