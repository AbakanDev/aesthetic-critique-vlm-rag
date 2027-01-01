from __future__ import annotations

import argparse
import json
import math
import sys
import unicodedata
from pathlib import Path
from typing import Any

from cv_module.cv_metrics import describe, load_thresholds, measure

# Composition cutoffs are temporary and need to be checked against real images.
_COMPOSITION_MIN_AREA = 0.01  # tạm, cần kiểm tra
_COMPOSITION_SIZE_SMALL = 0.10  # tạm, cần kiểm tra
_COMPOSITION_SIZE_MEDIUM = 0.35  # tạm, cần kiểm tra
_COMPOSITION_SIZE_LARGE = 0.70  # tạm, cần kiểm tra
_COMPOSITION_CENTER_TOLERANCE = 0.06  # tạm, cần kiểm tra
_COMPOSITION_EDGE_TOLERANCE = 0.01  # tạm, cần kiểm tra
_COMPOSITION_SQUARE_TOLERANCE = 0.05  # tạm, cần kiểm tra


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


def _clean_ocr(text: Any) -> str:
    """Keep OCR strings with at least two Latin letters or ASCII digits."""
    if not isinstance(text, str):
        return ""
    count = sum(
        char.isascii() and (char.isalpha() or char.isdigit())
        or (unicodedata.category(char).startswith("L") and "LATIN" in unicodedata.name(char, ""))
        for char in text
    )
    return text if count >= 2 else ""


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


def _axis_position(value: float, axis: str = "horizontal") -> str:
    """Describe a normalized center coordinate using center and thirds."""
    tol = _COMPOSITION_CENTER_TOLERANCE
    if abs(value - 0.5) <= tol:
        return "centered"
    near_first = "near top third" if axis == "vertical" else "near left third"
    near_second = "near bottom third" if axis == "vertical" else "near right third"
    far_first = "far top" if axis == "vertical" else "far left"
    far_second = "far bottom" if axis == "vertical" else "far right"
    if abs(value - 1 / 3) <= tol:
        return near_first
    if abs(value - 2 / 3) <= tol:
        return near_second
    if value < 1 / 3:
        return far_first
    if value > 2 / 3:
        return far_second
    return "between center and third"


def _composition(det: Any, size: Any) -> dict | None:
    """Describe the largest valid detected box; this is a main-subject heuristic."""
    if not isinstance(det, dict) or not isinstance(size, (list, tuple)) or len(size) < 2:
        return None
    try:
        width, height = float(size[0]), float(size[1])
    except (TypeError, ValueError):
        return None
    if width <= 0 or height <= 0:
        return None

    best = None
    best_area = 0.0
    for box, label in zip(det.get("bboxes", []), det.get("labels", [])):
        try:
            if len(box) < 4:
                continue
            x1, y1, x2, y2 = (float(v) for v in box[:4])
        except (TypeError, ValueError, OverflowError):
            continue
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
            continue
        x1, x2 = max(0.0, min(width, x1)), max(0.0, min(width, x2))
        y1, y2 = max(0.0, min(height, y1)), max(0.0, min(height, y2))
        box_width, box_height = x2 - x1, y2 - y1
        if box_width <= 0 or box_height <= 0:
            continue
        area = box_width * box_height
        if area > best_area:
            best_area = area
            best = (x1, y1, x2, y2, str(label))

    if best is None:
        return None
    x1, y1, x2, y2, label = best
    area_ratio = best_area / (width * height)
    if area_ratio < _COMPOSITION_MIN_AREA:
        return None
    center_x = ((x1 + x2) / 2) / width
    center_y = ((y1 + y2) / 2) / height
    if area_ratio < _COMPOSITION_SIZE_SMALL:
        subject_size = "small"
    elif area_ratio < _COMPOSITION_SIZE_MEDIUM:
        subject_size = "medium"
    elif area_ratio < _COMPOSITION_SIZE_LARGE:
        subject_size = "large"
    else:
        subject_size = "fills the frame"

    aspect_ratio = width / height
    if abs(aspect_ratio - 1) <= _COMPOSITION_SQUARE_TOLERANCE:
        orientation = "square"
    elif aspect_ratio > 1:
        orientation = "landscape"
    else:
        orientation = "portrait"

    edge_tol = _COMPOSITION_EDGE_TOLERANCE
    return {
        "main_label": label,
        "area_ratio": area_ratio,
        "size": subject_size,
        "center_x": center_x,
        "center_y": center_y,
        "horizontal": _axis_position(center_x),
        "vertical": _axis_position(center_y, "vertical"),
        "touches_edges": [
            edge
            for edge, touches in (
                ("left", x1 / width <= edge_tol),
                ("right", (width - x2) / width <= edge_tol),
                ("top", y1 / height <= edge_tol),
                ("bottom", (height - y2) / height <= edge_tol),
            )
            if touches
        ],
        "orientation": orientation,
    }


def _composition_text(composition: dict | None) -> str:
    if composition is None:
        return "Composition: unknown."
    edges = composition["touches_edges"]
    subject = composition["main_label"]
    size = composition["size"]
    horizontal = composition["horizontal"]
    vertical = composition["vertical"]
    def describe_position(value: str, axis: str) -> str:
        if value == "centered":
            return f"centered {axis}"
        if value.startswith("near "):
            return f"near the {value.removeprefix('near ')} {axis}"
        if value.startswith("far "):
            direction = value.removeprefix("far ")
            return f"far toward the {direction}"
        return f"{value} {axis}"

    position = (
        f"{describe_position(horizontal, 'horizontally')} and "
        f"{describe_position(vertical, 'vertically')}"
    )
    size_text = "fills the frame" if size == "fills the frame" else f"{size}-sized"
    sentence = f"The largest detected object ({subject}) is {size_text}, {position}."
    if edges:
        sentence += f" It touches the {' and '.join(edges)} edges."
    else:
        sentence += " It touches no image edges."
    return sentence + f" The image is {composition['orientation']}."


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
    composition = None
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
            composition = _composition(result.get("det"), result.get("size"))
            raw_ocr = _to_python(result.get("ocr"))
            ocr = None if raw_ocr is None else _clean_ocr(raw_ocr)

    text_parts = ["CV evidence: " + _cv_text(labels), _composition_text(composition)]
    # This filter drops non-Latin scripts, a known limitation.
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

    return _to_python({"cv": cv, "objects": objects, "ocr": ocr, "composition": composition, "text": " ".join(text_parts)})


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
