from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

import numpy as np
import torch

# Placeholder class labels — replace with real dataset labels when available.
DEFAULT_CLASS_LABELS: list[str] = [f"class_{i:02d}" for i in range(40)]


@dataclass
class InferenceResult:
    """Output of a single CAD geometry inference run."""

    predicted_class: str
    predicted_index: int
    confidence: float
    all_scores: dict[str, float]
    model_name: str
    input_path: str


def build_result(
    logits: torch.Tensor,
    model_name: str,
    input_path: str,
    class_labels: list[str] | None = None,
) -> InferenceResult:
    """Convert raw model logits to an InferenceResult.

    Args:
        logits: Tensor of shape (1, num_classes) or (num_classes,).
        model_name: Name of the model that produced the logits.
        input_path: Path to the input CAD file (for reporting).
        class_labels: Optional list of class name strings. Falls back to
            DEFAULT_CLASS_LABELS if not provided.

    Returns:
        An InferenceResult with confidence scores and top prediction.
    """
    logits = logits.squeeze(0)  # (num_classes,)
    probs: np.ndarray = torch.softmax(logits, dim=0).detach().cpu().numpy()

    num_classes = len(probs)
    labels = class_labels if class_labels is not None else DEFAULT_CLASS_LABELS[:num_classes]
    if len(labels) < num_classes:
        labels = labels + [f"class_{i}" for i in range(len(labels), num_classes)]

    predicted_index = int(np.argmax(probs))
    return InferenceResult(
        predicted_class=labels[predicted_index],
        predicted_index=predicted_index,
        confidence=float(probs[predicted_index]),
        all_scores={labels[i]: float(probs[i]) for i in range(num_classes)},
        model_name=model_name,
        input_path=str(input_path),
    )


def format_output(
    result: InferenceResult,
    mode: str = "text",
    verbose: bool = False,
) -> str:
    """Serialise an InferenceResult to a human-readable or machine-readable string.

    Args:
        result: The inference result to format.
        mode: 'text' for plain text or 'json' for JSON.
        verbose: If True (text mode only), include all class scores sorted by
            confidence descending.

    Returns:
        Formatted output string.

    Raises:
        ValueError: If mode is not 'text' or 'json'.
    """
    if mode == "json":
        return json.dumps(asdict(result), indent=2)

    if mode == "text":
        lines = [
            f"Input:      {result.input_path}",
            f"Model:      {result.model_name}",
            f"Prediction: {result.predicted_class}",
            f"Confidence: {result.confidence:.1%}",
        ]
        if verbose:
            lines.append("\nAll class scores (descending):")
            for cls, score in sorted(result.all_scores.items(), key=lambda kv: kv[1], reverse=True):
                lines.append(f"  {cls:<35} {score:.1%}")
        return "\n".join(lines)

    raise ValueError(f"Unknown output mode '{mode}'. Choose 'text' or 'json'.")
