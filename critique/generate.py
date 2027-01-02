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
- Return JSON only with the exact required keys.

Validation errors from the previous attempt (fix these):
{previous_errors}
"""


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
    last_output = None
    parse_failed = False

    for attempt in range(max(0, max_retries) + 1):
        prompt = build_prompt(evidence, passages_by_aspect, errors_per_attempt[-1] if errors_per_attempt else None)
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
            candidate["priority_fixes"] = priority_fixes(candidate)
            current_errors = _errors(candidate, evidence, normalized_ids)
            last_output = candidate
            parse_failed = False
        except ValueError:
            dropped_keys_per_attempt.append({"top_level": [], "aspects": []})
            current_errors = ["response does not contain a valid JSON object"]
            parse_failed = True
            last_output = None
        errors_per_attempt.append(current_errors)
        if not current_errors:
            return last_output, {
                "attempts": attempts,
                "errors_per_attempt": errors_per_attempt,
                "raw_responses": raw_responses,
                "dropped_keys_per_attempt": dropped_keys_per_attempt,
                "fallback_aspects": [],
            }

    fallback_names = []
    if parse_failed or not isinstance(last_output, dict) or not isinstance(last_output.get("aspects"), dict):
        repaired_aspects = {name: fallback_aspect() for name in ASPECTS}
        fallback_names = list(ASPECTS)
    else:
        aspect_errors = set()
        global_error = False
        for error in errors_per_attempt[-1]:
            match = re.match(r"^([a-z_]+):", error)
            if match and match.group(1) in ASPECTS:
                aspect_errors.add(match.group(1))
            else:
                global_error = True
        if global_error:
            aspect_errors = set(ASPECTS)
        repaired_aspects = {}
        for name in ASPECTS:
            aspect = last_output["aspects"].get(name)
            if name in aspect_errors or not isinstance(aspect, dict):
                repaired_aspects[name] = fallback_aspect()
                fallback_names.append(name)
            else:
                repaired_aspects[name] = aspect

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
    }
