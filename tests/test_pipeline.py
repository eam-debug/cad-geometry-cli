from __future__ import annotations

import json
from pathlib import Path

import pytest

from inference.formatter import InferenceResult
from inference.pipeline import run_inference
from main import main


# ---------------------------------------------------------------------------
# Unit: run_inference error paths (no mock_model needed)
# ---------------------------------------------------------------------------

def test_run_inference_file_not_found() -> None:
    with pytest.raises(FileNotFoundError):
        run_inference(input_path="nonexistent.stl")


def test_run_inference_unsupported_format(tmp_path: Path) -> None:
    bad = tmp_path / "model.xyz"
    bad.write_text("x")
    with pytest.raises(ValueError, match="Unsupported format"):
        run_inference(input_path=bad)


# ---------------------------------------------------------------------------
# Integration: full pipeline with mocked model
# ---------------------------------------------------------------------------

def test_pipeline_mvcnn_returns_inference_result(
    sample_stl_path: Path,
    mock_model: None,
) -> None:
    result = run_inference(
        input_path=sample_stl_path,
        model_name="mvcnn",
        n_views=2,
        image_size=32,
        num_classes=5,
    )
    assert isinstance(result, InferenceResult)
    assert 0.0 <= result.confidence <= 1.0
    assert result.model_name == "mvcnn"


def test_pipeline_yolo_returns_inference_result(
    sample_stl_path: Path,
    mock_model: None,
) -> None:
    result = run_inference(
        input_path=sample_stl_path,
        model_name="yolo",
        n_views=1,
        image_size=32,
        num_classes=5,
    )
    assert isinstance(result, InferenceResult)
    assert result.model_name == "yolo"


def test_pipeline_saves_renders(
    sample_stl_path: Path,
    mock_model: None,
    tmp_path: Path,
) -> None:
    renders_dir = tmp_path / "renders"
    run_inference(
        input_path=sample_stl_path,
        model_name="mvcnn",
        n_views=2,
        image_size=32,
        num_classes=5,
        save_renders_dir=renders_dir,
    )
    assert renders_dir.exists()
    assert len(list(renders_dir.glob("*.png"))) == 2


def test_pipeline_scores_sum_to_one(
    sample_stl_path: Path,
    mock_model: None,
) -> None:
    result = run_inference(
        input_path=sample_stl_path,
        n_views=2,
        image_size=32,
        num_classes=4,
    )
    assert sum(result.all_scores.values()) == pytest.approx(1.0, abs=1e-5)


# ---------------------------------------------------------------------------
# CLI integration via main()
# ---------------------------------------------------------------------------

def test_cli_text_output_exit_zero(
    sample_stl_path: Path,
    mock_model: None,
) -> None:
    ret = main([
        "--input", str(sample_stl_path),
        "--model", "mvcnn",
        "--num-classes", "5",
        "--views", "2",
        "--image-size", "32",
        "--quiet",
    ])
    assert ret == 0


def test_cli_json_output(
    sample_stl_path: Path,
    mock_model: None,
    capsys: pytest.CaptureFixture,
) -> None:
    ret = main([
        "--input", str(sample_stl_path),
        "--model", "mvcnn",
        "--num-classes", "5",
        "--views", "2",
        "--image-size", "32",
        "--output-format", "json",
        "--quiet",
    ])
    assert ret == 0
    captured = capsys.readouterr()
    data = json.loads(captured.out)
    assert "predicted_class" in data
    assert "confidence" in data
    assert 0.0 <= data["confidence"] <= 1.0


def test_cli_verbose_output(
    sample_stl_path: Path,
    mock_model: None,
    capsys: pytest.CaptureFixture,
) -> None:
    ret = main([
        "--input", str(sample_stl_path),
        "--model", "mvcnn",
        "--num-classes", "3",
        "--views", "2",
        "--image-size", "32",
        "--verbose",
    ])
    assert ret == 0
    captured = capsys.readouterr()
    assert "All class scores" in captured.out


def test_cli_missing_file_returns_error_code() -> None:
    ret = main(["--input", "no_such_file.stl", "--quiet"])
    assert ret == 1


def test_cli_save_renders(
    sample_stl_path: Path,
    mock_model: None,
    tmp_path: Path,
) -> None:
    renders_dir = tmp_path / "out_renders"
    ret = main([
        "--input", str(sample_stl_path),
        "--model", "mvcnn",
        "--num-classes", "5",
        "--views", "2",
        "--image-size", "32",
        "--save-renders", str(renders_dir),
        "--quiet",
    ])
    assert ret == 0
    assert len(list(renders_dir.glob("*.png"))) == 2
