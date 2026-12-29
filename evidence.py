from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from cv_module.cv_metrics import describe, load_thresholds, measure


def _to_python(value: Any) -> Any:
    """Recursively convert NumPy-like scalar/container values to JSON values."""
    if hasattr(value, "item"):
        try:
            return _to_python(value.item())
        except (ValueError, TypeError):
            pass
    if isinstance(value, dict):
        return {str(k): _to_python(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_python(v) for v in value]
    return value


def _objects_by_position(det: Any, size: Any) -> list[dict] | None:
    """Summarize Florence boxes by label and horizontal thirds of the image."""
    if det is None or not isinstance(det, dict):
        return None
    if not isinstance(size, (list, tuple)) or not size or not size[0]:
        return None
    width = size[0]
    grouped: dict[str, list[str]] = {}
    for box, label in zip(det.get("bboxes", []), det.get("labels", [])):
        if len(box) < 4:
            continue
        center_x = (box[0] + box[2]) / 2 / width
        position = "left" if center_x < 1 / 3 else "right" if center_x > 2 / 3 else "middle"
        grouped.setdefault(str(label), []).append(position)
    return [
        {"label": label, "count": len(positions), "positions": positions}
        for label, positions in grouped.items()
    ]


def _cv_text(labels: dict) -> str:
    """Render describe() labels in plain English, without raw measurements."""
    parts = []
    if labels.get("is_gray"):
        parts.append("The image is black-and-white, so it has no color saturation.")
    for key, label in labels.items():
        if key == "is_gray" or (key == "mean_sat" and labels.get("is_gray")):
            continue
        if key == "laplacian_var":
            parts.append(f"Amount of edges/detail: {label}.")
        elif key in {"highlight_clip_pct", "shadow_clip_pct"}:
            names = {
                "highlight_clip_pct": "Clipped highlights",
                "shadow_clip_pct": "Clipped shadows",
            }
            parts.append(f"{names[key]}: {label}%.")
        else:
            names = {
                "mean_luma": "Mean brightness",
                "rms_contrast": "Contrast",
                "mean_sat": "Color saturation",
                "noise_sigma": "Estimated noise/grain",
                "highlight_clip_pct": "Clipped highlights",
                "shadow_clip_pct": "Clipped shadows",
            }
            parts.append(f"{names.get(key, key)}: {label}.")
    return " ".join(parts)


def build_evidence(image_path, use_florence=True, device="cpu") -> dict:
    """Return CV measurements and optional Florence detections/OCR for an image."""
    m = measure(image_path)
    if m is None:
        raise ValueError(f"Could not read image: {image_path}")
    labels = describe(m, load_thresholds(), "en")
    cv = {"measurements": _to_python(m), "labels": _to_python(labels)}

    objects = None
    ocr = None
    if use_florence:
        from subject_module import florence

        try:
            result = florence.analyze(
                image_path,
                tasks=["det", "ocr"],
                device=device,
                cache_dir="cache/florence",
            )
        except florence.FlorenceUnavailable as exc:
            print(str(exc), file=sys.stderr)
            result = None
        if result is not None:
            objects = _objects_by_position(result.get("det"), result.get("size"))
            ocr = _to_python(result.get("ocr"))

    text_parts = ["CV evidence: " + _cv_text(labels)]
    if not use_florence or (objects is None and ocr is None):
        text_parts.append("Florence evidence: unavailable or disabled; objects and OCR are unknown.")
    else:
        text_parts.append(
            "Florence evidence: objects (detections): "
            + json.dumps(objects, ensure_ascii=False)
            + "; OCR text: "
            + json.dumps(ocr, ensure_ascii=False)
            + "."
        )

    return _to_python({"cv": cv, "objects": objects, "ocr": ocr, "text": " ".join(text_parts)})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", help="Path to an image")
    parser.add_argument("--no-florence", action="store_true", help="Skip Florence inference")
    args = parser.parse_args()
    try:
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        device = "cpu"
    result = build_evidence(args.image, use_florence=not args.no_florence, device=device)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
