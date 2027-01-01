"""Validation helpers for structured photo critique output."""
from __future__ import annotations

import re
from typing import Any


ASPECTS = (
    "subject_of_photo",
    "use_of_camera",
    "depth_of_field",
    "focus",
    "color_lighting",
    "composition",
    "general_impression",
)
_OUTPUT_KEYS = {"image_id", "aspects", "overall_score", "priority_fixes"}
_ASPECT_KEYS = {"status", "assessment", "score", "observation", "sources", "suggestion"}
_SUGGESTION_KEYS = {"text", "rag_id"}


def _valid_score(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and 1 <= value <= 10


def validate(output: Any, evidence: Any, retrieved_ids: dict) -> list[str]:
    """Return human-readable errors for a critique response and its evidence."""
    errors: list[str] = []
    if not isinstance(output, dict):
        return ["output must be an object"]
    if set(output) != _OUTPUT_KEYS:
        errors.append("output must have exactly image_id, aspects, overall_score, priority_fixes")
    aspects = output.get("aspects")
    if not isinstance(aspects, dict):
        errors.append("aspects must be an object")
        aspects = {}
    if set(aspects) != set(ASPECTS):
        errors.append("aspects must contain exactly the seven required aspect keys")
    evidence = evidence if isinstance(evidence, dict) else {}
    retrieved_ids = retrieved_ids if isinstance(retrieved_ids, dict) else {}

    for name in ASPECTS:
        aspect = aspects.get(name)
        if not isinstance(aspect, dict):
            errors.append(f"{name}: aspect must be an object")
            continue
        if set(aspect) != _ASPECT_KEYS:
            errors.append(f"{name}: must have exactly status, assessment, score, observation, sources, suggestion")
        status = aspect.get("status")
        assessment = aspect.get("assessment")
        score = aspect.get("score")
        observation = aspect.get("observation")
        sources = aspect.get("sources")
        suggestion = aspect.get("suggestion")
        if not isinstance(status, str) or status not in {"ok", "insufficient"}:
            errors.append(f"{name}: status must be ok or insufficient")
        if not isinstance(observation, str) or not observation.strip():
            errors.append(f"{name}: observation must be a non-empty string")
        if not isinstance(sources, list):
            errors.append(f"{name}: sources must be a list")
        else:
            if any(not isinstance(source, str) or source not in {"image", "cv", "det", "rag"} for source in sources):
                errors.append(f"{name}: sources contain an unsupported source")
            if "cv" in sources and not evidence.get("cv"):
                errors.append(f"{name}: source cv requires CV evidence")
            if "det" in sources and not (evidence.get("objects") or evidence.get("ocr")):
                errors.append(f"{name}: source det requires Florence objects or OCR")
            if "rag" in sources and not retrieved_ids.get(name):
                errors.append(f"{name}: source rag requires a retrieved passage")
        if status == "ok":
            if not isinstance(assessment, str) or assessment not in {"strength", "weakness", "neutral"}:
                errors.append(f"{name}: ok assessment must be strength, weakness, or neutral")
            if not _valid_score(score):
                errors.append(f"{name}: ok score must be an integer from 1 to 10")
            if isinstance(sources, list) and not sources:
                errors.append(f"{name}: ok sources must be a non-empty list")
        elif status == "insufficient":
            if assessment is not None or score is not None or suggestion is not None:
                errors.append(f"{name}: insufficient requires null assessment, score, and suggestion")
        elif assessment is not None and (
            not isinstance(assessment, str) or assessment not in {"strength", "weakness", "neutral"}
        ):
            errors.append(f"{name}: invalid assessment")

        if status == "ok" and assessment == "weakness" and name != "general_impression":
            if retrieved_ids.get(name):
                if not isinstance(suggestion, dict):
                    errors.append(f"{name}: weakness needs a suggestion when a passage was retrieved")
            elif suggestion is not None:
                errors.append(f"{name}: weakness without a retrieved passage needs a null suggestion")
        elif status == "ok" and (assessment in {"strength", "neutral"} or name == "general_impression"):
            if suggestion is not None:
                errors.append(f"{name}: suggestion must be null")

        if isinstance(suggestion, dict):
            if set(suggestion) != _SUGGESTION_KEYS:
                errors.append(f"{name}: suggestion must have exactly text and rag_id")
            if not isinstance(suggestion.get("text"), str) or not suggestion["text"].strip():
                errors.append(f"{name}: suggestion text must be a non-empty string")
            rag_id = suggestion.get("rag_id")
            ids = retrieved_ids.get(name, set())
            if not isinstance(ids, (set, list, tuple)) or not isinstance(rag_id, str) or rag_id not in ids:
                errors.append(f"{name}: rag_id must be retrieved for this aspect")
        if name == "use_of_camera":
            camera_text = [text for text in (observation, suggestion.get("text") if isinstance(suggestion, dict) else None) if isinstance(text, str)]
            banned = re.compile(r"\b(?:ISO|aperture|lens|camera\s+model|shutter\s+speed|DSLR|tripod|f/\d+(?:\.\d+)?)\b", re.IGNORECASE)
            if any(banned.search(text) for text in camera_text):
                errors.append("use_of_camera: text mentions prohibited camera metadata")

    overall = output.get("overall_score")
    if overall is not None and not (
        isinstance(overall, (int, float)) and not isinstance(overall, bool) and 1 <= overall <= 10
    ):
        errors.append("overall_score must be a number from 1 to 10 or null")
    return errors


def priority_fixes(output: dict) -> list[str]:
    """Return weakness aspect names, lowest score first, excluding general impression."""
    aspects = output.get("aspects", {}) if isinstance(output, dict) else {}
    names = [
        name for name in ASPECTS[:-1]
        if isinstance(aspects.get(name), dict) and aspects[name].get("status") == "ok"
        and aspects[name].get("assessment") == "weakness" and _valid_score(aspects[name].get("score"))
    ]
    return sorted(names, key=lambda name: (aspects[name]["score"], ASPECTS.index(name)))


def fallback_aspect() -> dict:
    """Conservative aspect value to use after generation retries fail."""
    return {
        "status": "insufficient",
        "assessment": None,
        "score": None,
        "observation": "This aspect could not be judged because critique generation failed after retries.",
        "sources": [],
        "suggestion": None,
    }
