"""Prompt construction and validated critique generation."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable

from schema import ASPECTS, fallback_aspect, priority_fixes, validate

_ROOT = Path(__file__).resolve().parents[1]
_OUTPUT_KEYS = {"image_id", "aspects", "overall_score", "priority_fixes"}


def build_prompt(evidence, passages_by_aspect, errors=None) -> str:
    """Build the user and evidence prompt for one critique attempt."""
    status = (_ROOT / "prompts" / "critique_status.txt").read_text(encoding="utf-8")
    template = (_ROOT / "templates" / "critique_output_template.json").read_text(encoding="utf-8")
    evidence = evidence if isinstance(evidence, dict) else {}
    passages_by_aspect = passages_by_aspect if isinstance(passages_by_aspect, dict) else {}
    grouped = {}
    for aspect in ASPECTS:
        grouped[aspect] = [
            {"id": item.get("id"), "content": item.get("content")}
            for item in passages_by_aspect.get(aspect, [])
            if isinstance(item, dict)
        ]
    previous_errors = "\n".join(f"- {item}" for item in (errors or [])) or "None."
    return f"""Generate a photo critique as one JSON object.

Critique status instructions (full text):
{status}

Required JSON shape:
{template}
Values such as \"ok|insufficient\" are placeholders describing allowed values; do not copy these placeholder strings. Replace every placeholder with a valid value.

Evidence text:
{evidence.get('text', '')}

Retrieved passages grouped by aspect (only id and content are provided):
{json.dumps(grouped, ensure_ascii=False, indent=2)}

Rules:
- suggestion is an object {{"text": ..., "rag_id": ...}} only when status is ok, assessment is weakness, the aspect is not general_impression, and that aspect has passages; otherwise suggestion must be null.
- rag_id must come from the same aspect's passages.
- sources must be a subset of ["image", "cv", "det", "rag"], and non-empty when status is ok.
- Use "det" only if evidence has objects or OCR. Use "rag" only if that aspect has passages.
- Do not write numbers in observations unless they appear in the evidence text.
- CV labels (saturation, contrast, clipping, noise) are measurements, not faults. Use "weakness" only if you can also point to where it visibly hurts this photo.
- Do not claim background blur or softness unless it is clearly visible in the image.
- Return JSON only with the exact required keys.

Validation errors from the previous attempt (fix these):
{previous_errors}
- Do not switch an aspect to "insufficient" just to avoid a rule; correct its values while preserving a justified "ok" status.
- Return the full JSON object, including every required aspect.
"""


def _normalize_suggestions(output: dict, retrieved_ids: dict) -> list[str]:
    """Null suggestions wherever the schema requires null, returning changed aspects."""
    changed = []
    aspects = output.get("aspects")
    if not isinstance(aspects, dict):
        return changed
    for name, aspect in aspects.items():
        if not isinstance(aspect, dict):
            continue
        status, assessment = aspect.get("status"), aspect.get("assessment")
        must_be_null = (
            status == "insufficient"
            or (status == "ok" and assessment in {"strength", "neutral"})
            or (status == "ok" and name == "general_impression")
            or (status == "ok" and assessment == "weakness" and not retrieved_ids.get(name))
        )
        if must_be_null and aspect.get("suggestion") is not None:
            aspect["suggestion"] = None
            changed.append(name)
    return changed


def _extract_json(raw: str) -> dict:
    """Find and decode the first JSON object in a model response."""
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", raw):
        try:
            value, _ = decoder.raw_decode(raw[match.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    raise ValueError("response does not contain a JSON object")


def _errors(output: Any, evidence: dict, retrieved_ids: dict) -> list[str]:
    errors = validate(output, evidence, retrieved_ids)
    if isinstance(output, dict) and isinstance(output.get("aspects"), dict):
        text = evidence.get("text", "")
        text = text if isinstance(text, str) else str(text)
        for name in ASPECTS:
            aspect = output["aspects"].get(name)
            if not isinstance(aspect, dict) or not isinstance(aspect.get("observation"), str):
                continue
            evidence_numbers = set(re.findall(r"\d+(?:\.\d+)?", text))
            absent = sorted(set(re.findall(r"\d+(?:\.\d+)?", aspect["observation"])) - evidence_numbers)
            if absent:
                errors.append(f"{name}: observation contains number(s) absent from evidence text: {', '.join(absent)}")
    return errors


def critique(image_path, image_id, evidence, passages_by_aspect, retrieved_ids, generate_fn, max_retries=2):
    """Generate, validate, retry, and conservatively repair a critique."""
    evidence = evidence if isinstance(evidence, dict) else {}
    retrieved_ids = retrieved_ids if isinstance(retrieved_ids, dict) else {}
    normalized_ids = {
        name: set(values) if isinstance(values, (list, set, tuple)) else set()
        for name, values in retrieved_ids.items()
    }
    attempts = 0
    errors_per_attempt = []
    raw_responses = []
    dropped_keys_per_attempt = []
    accepted_aspects = {}
    unresolved_errors = []
    last_output = None
    suggestion_changes_per_attempt = []

    for attempt in range(max(0, max_retries) + 1):
        prompt = build_prompt(evidence, passages_by_aspect, unresolved_errors)
        raw = generate_fn(prompt, image_path)
        attempts += 1
        raw_responses.append(raw)
        try:
            candidate = _extract_json(raw)
            dropped = {"top_level": sorted(set(candidate) - _OUTPUT_KEYS), "aspects": {}}
            aspects = candidate.get("aspects")
            if isinstance(aspects, dict):
                dropped["aspects"] = sorted(set(aspects) - set(ASPECTS))
                candidate["aspects"] = {name: aspects[name] for name in ASPECTS if name in aspects}
            candidate = {key: value for key, value in candidate.items() if key in _OUTPUT_KEYS}
            dropped_keys_per_attempt.append(dropped)
            candidate["image_id"] = image_id
            candidate["overall_score"] = None
            suggestion_changes = _normalize_suggestions(candidate, normalized_ids)
            suggestion_changes_per_attempt.append(suggestion_changes)
            current_errors = _errors(candidate, evidence, normalized_ids)
            aspect_error_map = {name: [] for name in ASPECTS}
            global_errors = []
            for error in current_errors:
                match = re.match(r"^([a-z_]+):", error)
                if match and match.group(1) in aspect_error_map:
                    aspect_error_map[match.group(1)].append(error)
                else:
                    global_errors.append(error)
            for name in ASPECTS:
                if name not in accepted_aspects and not aspect_error_map[name] and isinstance(candidate.get("aspects", {}).get(name), dict):
                    accepted_aspects[name] = candidate["aspects"][name]
            unresolved_errors = [
                error for name, errors in aspect_error_map.items()
                if name not in accepted_aspects for error in errors
            ] + global_errors
            merged = dict(candidate)
            merged["aspects"] = {**accepted_aspects, **{
                name: value for name, value in candidate.get("aspects", {}).items()
                if name not in accepted_aspects
            }}
            merged["priority_fixes"] = priority_fixes(merged)
            last_output = merged
        except ValueError:
            dropped_keys_per_attempt.append({"top_level": [], "aspects": []})
            current_errors = ["response does not contain a valid JSON object"]
            suggestion_changes_per_attempt.append([])
            unresolved_errors = current_errors
            last_output = None
        errors_per_attempt.append(current_errors)
        if not unresolved_errors:
            return last_output, {
                "attempts": attempts,
                "errors_per_attempt": errors_per_attempt,
                "raw_responses": raw_responses,
                "dropped_keys_per_attempt": dropped_keys_per_attempt,
                "fallback_aspects": [],
                "suggestion_changes_per_attempt": suggestion_changes_per_attempt,
            }

    fallback_names = []
    repaired_aspects = {}
    for name in ASPECTS:
        if name in accepted_aspects:
            repaired_aspects[name] = accepted_aspects[name]
        else:
            repaired_aspects[name] = fallback_aspect()
            fallback_names.append(name)

    output = {
        "image_id": image_id,
        "aspects": repaired_aspects,
        "overall_score": None,
        "priority_fixes": [],
    }
    output["priority_fixes"] = priority_fixes(output)
    final_errors = validate(output, evidence, normalized_ids)
    if final_errors:
        # A fallback should always validate; if surviving aspects interact with
        # evidence in an unexpected way, replace only those aspects.
        for name in ASPECTS:
            if any(error.startswith(name + ":") for error in final_errors):
                output["aspects"][name] = fallback_aspect()
                if name not in fallback_names:
                    fallback_names.append(name)
        output["priority_fixes"] = priority_fixes(output)
    return output, {
        "attempts": attempts,
        "errors_per_attempt": errors_per_attempt,
        "raw_responses": raw_responses,
        "dropped_keys_per_attempt": dropped_keys_per_attempt,
        "fallback_aspects": fallback_names,
        "suggestion_changes_per_attempt": suggestion_changes_per_attempt,
    }
