# import torch
# import torch.nn as nn

# from app.model import SimpleClassifier


# # 1. Reproducibility
# torch.manual_seed(42)


# # 2. Generate synthetic training data
# X = torch.randn(1000, 4)

# # Create labels based on input features
# y = (
#     (X[:, 0] + X[:, 1] > 0)
#     .long()
# )


# # 3. Create model
# model = SimpleClassifier()


# # 4. Define loss function
# criterion = nn.CrossEntropyLoss()


# # 5. Define optimizer
# optimizer = torch.optim.Adam(
#     model.parameters(),
#     lr=0.01
# )


# # 6. Training loop
# for epoch in range(100):

#     # Forward pass
#     outputs = model(X)

#     # Calculate loss
#     loss = criterion(outputs, y)

#     # Clear old gradients
#     optimizer.zero_grad()

#     # Backpropagation
#     loss.backward()

#     # Update weights
#     optimizer.step()

#     if (epoch + 1) % 20 == 0:

#         print(
#             f"Epoch [{epoch + 1}/100], "
#             f"Loss: {loss.item():.4f}"
#         )


# # 7. Switch to evaluation mode
# model.eval()


# # 8. Save model weights
# torch.save(
#     model.state_dict(),
#     "artifacts/model.pth"
# )

# print("Model training completed.")





from pathlib import Path

import torch
import torch.nn as nn

from app.model import SimpleClassifier


def generate_training_data(
    num_samples: int = 1000,
    seed: int = 42
):

    generator = torch.Generator()

    generator.manual_seed(seed)

    X = torch.randn(
        num_samples,
        4,
        generator=generator
    )

    y = (
        (X[:, 0] + X[:, 1] > 0)
        .long()
    )

    return X, y


def train_model(
    epochs: int = 100,
    num_samples: int = 1000,
    output_path: str | Path = "artifacts/model.pth",
    seed: int = 42
):

    if epochs <= 0:
        raise ValueError("Epochs must be greater than zero.")

    if num_samples <= 0:
        raise ValueError("Number of samples must be greater than zero.")

    torch.manual_seed(seed)

    X, y = generate_training_data(
        num_samples=num_samples,
        seed=seed
    )

    model = SimpleClassifier()

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.01
    )

    for epoch in range(epochs):

        outputs = model(X)

        loss = criterion(outputs, y)

        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

        if (epoch + 1) % 20 == 0:

            print(
                f"Epoch [{epoch + 1}/{epochs}], "
                f"Loss: {loss.item():.4f}"
            )

    model.eval()

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    torch.save(
        model.state_dict(),
        output_path
    )

    print("Model training completed.")

    return model


if __name__ == "__main__":

    train_model()
