import torch
import torch.nn as nn
import torch.optim as optim

# 1. Training data
X = torch.tensor(
    [[1.0], [2.0], [3.0], [4.0], [5.0]]
)

y = torch.tensor(
    [[3.0], [5.0], [7.0], [9.0], [11.0]]
)

# 2. Define neural network
model = nn.Sequential(
    nn.Linear(1, 16),
    nn.ReLU(),
    nn.Linear(16, 1)
)

# 3. Define loss function
criterion = nn.MSELoss()

# 4. Define optimizer
optimizer = optim.Adam(
    model.parameters(),
    lr=0.01
)

# 5. Training loop
epochs = 1000

for epoch in range(epochs):

    # Forward propagation
    predictions = model(X)

    # Calculate loss
    loss = criterion(predictions, y)

    # Reset old gradients
    optimizer.zero_grad()

    # Backpropagation
    loss.backward()

    # Update weights
    optimizer.step()

    if (epoch + 1) % 100 == 0:
        print(
            f"Epoch {epoch + 1}, "
            f"Loss: {loss.item():.6f}"
        )

# 6. Test model
model.eval()

with torch.no_grad():
    test_input = torch.tensor([[6.0]])
    prediction = model(test_input)

    print("Prediction:", prediction.item())