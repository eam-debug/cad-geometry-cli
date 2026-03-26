from __future__ import annotations

import json

import pytest
import torch

from inference.formatter import (
    InferenceResult,
    build_result,
    format_output,
    DEFAULT_CLASS_LABELS,
)


# ---------------------------------------------------------------------------
# build_result
# ---------------------------------------------------------------------------

def test_build_result_top_class(sample_result: InferenceResult) -> None:
    logits = torch.tensor([[2.0, 0.5, 0.1]])
    result = build_result(logits, "mvcnn", "model.stl",
                          class_labels=["cube", "sphere", "cylinder"])
    assert result.predicted_class == "cube"
    assert result.predicted_index == 0
    assert 0.0 <= result.confidence <= 1.0


def test_build_result_scores_sum_to_one() -> None:
    logits = torch.randn(1, 5)
    labels = [f"part_{i}" for i in range(5)]
    result = build_result(logits, "yolo", "test.stl", class_labels=labels)
    assert sum(result.all_scores.values()) == pytest.approx(1.0, abs=1e-5)


def test_build_result_uses_default_labels_when_none() -> None:
    logits = torch.zeros(1, 3)
    result = build_result(logits, "mvcnn", "test.stl", class_labels=None)
    for key in result.all_scores:
        assert key.startswith("class_")


def test_build_result_1d_logits() -> None:
    logits = torch.tensor([1.0, 0.5, 0.1])
    result = build_result(logits, "mvcnn", "test.stl",
                          class_labels=["a", "b", "c"])
    assert result.predicted_class == "a"


# ---------------------------------------------------------------------------
# format_output — text
# ---------------------------------------------------------------------------

def test_format_text_contains_prediction(sample_result: InferenceResult) -> None:
    out = format_output(sample_result, mode="text")
    assert "cube" in out
    assert "80.0%" in out


def test_format_text_contains_model_name(sample_result: InferenceResult) -> None:
    out = format_output(sample_result, mode="text")
    assert "mvcnn" in out


def test_format_text_non_verbose_hides_all_scores(sample_result: InferenceResult) -> None:
    out = format_output(sample_result, mode="text", verbose=False)
    assert "sphere" not in out


def test_format_text_verbose_shows_all_scores(sample_result: InferenceResult) -> None:
    out = format_output(sample_result, mode="text", verbose=True)
    assert "sphere" in out
    assert "cylinder" in out


def test_format_text_verbose_sorted_descending(sample_result: InferenceResult) -> None:
    out = format_output(sample_result, mode="text", verbose=True)
    lines = [l for l in out.splitlines() if "%" in l]
    scores = [float(l.split()[-1].rstrip("%")) for l in lines]
    assert scores == sorted(scores, reverse=True)


# ---------------------------------------------------------------------------
# format_output — JSON
# ---------------------------------------------------------------------------

def test_format_json_is_valid(sample_result: InferenceResult) -> None:
    out = format_output(sample_result, mode="json")
    data = json.loads(out)
    assert data["predicted_class"] == "cube"


def test_format_json_confidence_in_range(sample_result: InferenceResult) -> None:
    out = format_output(sample_result, mode="json")
    data = json.loads(out)
    assert 0.0 <= data["confidence"] <= 1.0


def test_format_json_all_scores_present(sample_result: InferenceResult) -> None:
    out = format_output(sample_result, mode="json")
    data = json.loads(out)
    assert set(data["all_scores"].keys()) == {"cube", "sphere", "cylinder"}


def test_format_json_has_required_keys(sample_result: InferenceResult) -> None:
    out = format_output(sample_result, mode="json")
    data = json.loads(out)
    for key in ("predicted_class", "predicted_index", "confidence", "all_scores",
                "model_name", "input_path"):
        assert key in data, f"Missing key: {key}"


# ---------------------------------------------------------------------------
# format_output — unknown mode
# ---------------------------------------------------------------------------

def test_format_unknown_mode_raises(sample_result: InferenceResult) -> None:
    with pytest.raises(ValueError, match="Unknown output mode"):
        format_output(sample_result, mode="xml")
