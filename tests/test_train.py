import subprocess
import sys
import torch

from app.train import (
    generate_training_data,
    train_model
)


def test_training_data_shapes():

    X, y = generate_training_data(
        num_samples=20
    )

    assert X.shape == (20, 4)

    assert y.shape == (20,)


def test_training_data_contains_valid_labels():

    X, y = generate_training_data(
        num_samples=50
    )

    assert torch.all(
        (y == 0) | (y == 1)
    )

    expected_labels = (
        (X[:, 0] + X[:, 1] > 0)
        .long()
    )

    assert torch.equal(y, expected_labels)


def test_training_data_reproducibility():

    X1, y1 = generate_training_data(
        num_samples=20,
        seed=42
    )

    X2, y2 = generate_training_data(
        num_samples=20,
        seed=42
    )

    assert torch.equal(X1, X2)

    assert torch.equal(y1, y2)


def test_training_saves_model(tmp_path):

    output_path = tmp_path / "trained" / "model.pth"

    model = train_model(
        epochs=2,
        num_samples=20,
        output_path=output_path
    )

    assert output_path.is_file()

    assert isinstance(model, torch.nn.Module)

    state_dict = torch.load(
        output_path,
        map_location="cpu",
        weights_only=True
    )

    assert "fc1.weight" in state_dict

    assert "fc2.weight" in state_dict


def test_training_rejects_invalid_epochs(tmp_path):

    import pytest

    with pytest.raises(ValueError):

        train_model(
            epochs=0,
            output_path=tmp_path / "model.pth"
        )


def test_training_rejects_invalid_sample_count(tmp_path):

    import pytest

    with pytest.raises(ValueError):

        train_model(
            num_samples=0,
            output_path=tmp_path / "model.pth"
        )


def test_training_progress_logging(tmp_path, capsys):

    output_path = tmp_path / "model.pth"

    train_model(
        epochs=20,
        num_samples=20,
        output_path=output_path
    )

    captured = capsys.readouterr()

    assert "Epoch [20/20]" in captured.out
    assert "Loss:" in captured.out
    assert "Model training completed." in captured.out

    assert output_path.is_file()


def test_training_cli_execution(tmp_path):

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "app.train"
        ],
        capture_output=True,
        text=True,
        cwd="."
    )

    assert result.returncode == 0
    assert "Model training completed." in result.stdout
