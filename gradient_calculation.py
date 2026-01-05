import torch
from torch import optim
from torch.utils.data import TensorDataset, DataLoader
import torch.nn as nn
import torch.optim as optim

# 1. Dummy Data (Batch Size = 3, Features = 1)
x = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
y = [10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0, 24.0, 26.0]
tensor_x = torch.tensor(x)
tensor_y = torch.tensor(y)
dataset = TensorDataset(tensor_x, tensor_y)
dataloader = DataLoader(dataset, batch_size=3, shuffle=False)

# 2. Define hyper-parameters
lr = 0.01 # learning rate
epochs = 1

# 3. Define Model (1 linear layer: y = wx + b)
class Simple_model(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1))
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, xb):
        return xb * self.weight + self.bias

#def model(xb):
 #   return xb * weight + bias

model = Simple_model()

# Define loss metric and optimizer
criterion = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr=lr)

# 3. Training Loop
for epoch in range(epochs):
    for batch_idx, (data, target) in enumerate(dataloader):
        # Print initial weight and bias for the present batch
        print(f"--------------------- Epoch {epoch}, Batch {batch_idx} ---------------------")
        print(f"Starting W_grad: {model.weight.grad}, "
              f"Starting B_grad: {model.bias.grad}, "
              f"Starting Weight: {model.weight.item():.4f}, "
              f"Starting Bias: {model.bias.item():.4f}")

        # Forward Pass
        output = model(data)
        loss = criterion(output, target)

        # Backward Pass (Gradient Calculation)
        loss.backward()

        # Update weights
        optimizer.step()

        # Access gradients for this batch
        weight_grad = model.weight.grad
        bias_grad = model.bias.grad

        print(f"Updated W_grad: {weight_grad.item():.4f}, "
              f"Updated B_grad: {bias_grad.item():.4f}, "
              f"Loss: {loss.item():.4f}, "
              f"Updated Weight: {model.weight.item():.4f}, "
              f"Updated Bias: {model.bias.item():.4f}")

        # Zero gradients from previous step
        optimizer.zero_grad()

