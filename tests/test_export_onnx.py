import subprocess
import sys
import onnx
import pytest
import torch

from app.model import SimpleClassifier
from app.train import train_model
from app.export_onnx import export_model


def test_export_rejects_missing_model(tmp_path):

    with pytest.raises(
        FileNotFoundError,
        match="Trained model not found"
    ):

        export_model(
            model_path=tmp_path / "missing.pth",
            output_path=tmp_path / "model.onnx",
            report_dir=tmp_path / "report"
        )


def test_onnx_export_and_validation(tmp_path):

    model_path = tmp_path / "model.pth"

    onnx_path = tmp_path / "model.onnx"

    report_path = tmp_path / "report"

    train_model(
        epochs=2,
        num_samples=20,
        output_path=model_path
    )

    exported_path = export_model(
        model_path=model_path,
        output_path=onnx_path,
        report_dir=report_path
    )

    assert exported_path.is_file()

    onnx_model = onnx.load(str(exported_path))

    onnx.checker.check_model(onnx_model)

    assert onnx_model.graph.input[0].name == "features"

    assert onnx_model.graph.output[0].name == "logits"


def test_exported_model_supports_batch_inference(tmp_path):

    model_path = tmp_path / "model.pth"

    onnx_path = tmp_path / "model.onnx"

    train_model(
        epochs=2,
        num_samples=20,
        output_path=model_path
    )

    export_model(
        model_path=model_path,
        output_path=onnx_path,
        report_dir=tmp_path / "report"
    )

    import onnxruntime as ort

    session = ort.InferenceSession(
        str(onnx_path),
        providers=["CPUExecutionProvider"]
    )

    features = torch.randn(5, 4).numpy()

    outputs = session.run(
        None,
        {
            "features": features
        }
    )

    assert outputs[0].shape == (5, 2)


def test_export_cli_execution():

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "app.export_onnx"
        ],
        capture_output=True,
        text=True,
        cwd="."
    )

    assert result.returncode == 0
    assert "ONNX export successful." in result.stdout
    assert "ONNX model validation successful." in result.stdout
