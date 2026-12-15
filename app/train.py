import torch
import torch.nn as nn

from app.model import SimpleClassifier


# 1. Reproducibility
torch.manual_seed(42)


# 2. Generate synthetic training data
X = torch.randn(1000, 4)

# Create labels based on input features
y = (
    (X[:, 0] + X[:, 1] > 0)
    .long()
)


# 3. Create model
model = SimpleClassifier()


# 4. Define loss function
criterion = nn.CrossEntropyLoss()


# 5. Define optimizer
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.01
)


# 6. Training loop
for epoch in range(100):

    # Forward pass
    outputs = model(X)

    # Calculate loss
    loss = criterion(outputs, y)

    # Clear old gradients
    optimizer.zero_grad()

    # Backpropagation
    loss.backward()

    # Update weights
    optimizer.step()

    if (epoch + 1) % 20 == 0:

        print(
            f"Epoch [{epoch + 1}/100], "
            f"Loss: {loss.item():.4f}"
        )


# 7. Switch to evaluation mode
model.eval()


# 8. Save model weights
torch.save(
    model.state_dict(),
    "artifacts/model.pth"
)

print("Model training completed.")