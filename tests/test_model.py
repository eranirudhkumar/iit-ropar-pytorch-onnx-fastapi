
import torch

from app.model import SimpleClassifier


def test_model_initialization():

    model = SimpleClassifier()

    assert isinstance(model, torch.nn.Module)

    assert isinstance(model.fc1, torch.nn.Linear)

    assert isinstance(model.relu, torch.nn.ReLU)

    assert isinstance(model.fc2, torch.nn.Linear)


def test_model_layer_dimensions():

    model = SimpleClassifier()

    assert model.fc1.in_features == 4
    assert model.fc1.out_features == 16

    assert model.fc2.in_features == 16
    assert model.fc2.out_features == 2


def test_model_single_sample_prediction():

    model = SimpleClassifier()

    features = torch.randn(1, 4)

    output = model(features)

    assert output.shape == (1, 2)


def test_model_batch_prediction():

    model = SimpleClassifier()

    features = torch.randn(10, 4)

    output = model(features)

    assert output.shape == (10, 2)


def test_model_output_contains_finite_values():

    model = SimpleClassifier()

    features = torch.randn(5, 4)

    output = model(features)

    assert torch.isfinite(output).all()


def test_model_forward_propagation():

    model = SimpleClassifier()

    features = torch.randn(3, 4)

    first_layer_output = model.fc1(features)

    activation_output = model.relu(
        first_layer_output
    )

    final_output = model.fc2(
        activation_output
    )

    assert first_layer_output.shape == (3, 16)

    assert activation_output.shape == (3, 16)

    assert final_output.shape == (3, 2)

    assert torch.all(activation_output >= 0)
