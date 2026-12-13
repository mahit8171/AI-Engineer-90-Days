import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import numpy as np

# 1. Dataset
X = np.array([
    [1, 50],
    [2, 60],
    [3, 70],
    [4, 80],
    [5, 90],
    [6, 95],
    [2, 55],
    [4, 75],
    [5, 85],
    [3, 65],
], dtype=np.float32)

y = np.array([
    [30], [40], [55], [70], [85],
    [92], [35], [65], [80], [50]
], dtype=np.float32)

# 2. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# 3. Feature scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 4. Convert into tensors
X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)

y_train = torch.tensor(y_train, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.float32)

# 5. Define model
model = nn.Sequential(
    nn.Linear(2, 16),
    nn.ReLU(),
    nn.Linear(16, 8),
    nn.ReLU(),
    nn.Linear(8, 1)
)

# 6. Loss function
criterion = nn.MSELoss()

# 7. Optimizer
optimizer = optim.Adam(
    model.parameters(),
    lr=0.01
)

# 8. Training
epochs = 500

for epoch in range(epochs):

    model.train()

    predictions = model(X_train)

    loss = criterion(predictions, y_train)

    optimizer.zero_grad()

    loss.backward()

    optimizer.step()

    if (epoch + 1) % 100 == 0:
        print(
            f"Epoch {epoch+1}, "
            f"Loss: {loss.item():.4f}"
        )

# 9. Evaluation
model.eval()

with torch.no_grad():

    predictions = model(X_test)

    test_loss = criterion(
        predictions,
        y_test
    )

    mae = torch.mean(
        torch.abs(predictions - y_test)
    )

    print("Test MSE:", test_loss.item())
    print("Test MAE:", mae.item())

# 10. New prediction
new_student = np.array([[5, 88]], dtype=np.float32)

new_student = scaler.transform(new_student)

new_student = torch.tensor(
    new_student,
    dtype=torch.float32
)

with torch.no_grad():
    result = model(new_student)

print("Predicted Marks:", result.item())