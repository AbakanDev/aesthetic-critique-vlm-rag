"""Plain text presentation for validated photo critiques."""
from __future__ import annotations

from schema import ASPECTS

_LABELS = {
    "en": {
        "subject_of_photo": "Subject", "use_of_camera": "Use of camera",
        "depth_of_field": "Depth of field", "focus": "Focus",
        "color_lighting": "Color and lighting", "composition": "Composition",
        "general_impression": "General impression",
        "strength": "Strength", "weakness": "Weakness", "neutral": "Neutral",
        "score": "Score", "observation": "Observation", "suggestion": "Suggestion",
        "insufficient": "Insufficient evidence", "priority": "Priority fixes",
        "none": "None",
    },
    "vi": {
        "subject_of_photo": "Chủ thể", "use_of_camera": "Cách sử dụng máy ảnh",
        "depth_of_field": "Độ sâu trường ảnh", "focus": "Lấy nét",
        "color_lighting": "Màu sắc và ánh sáng", "composition": "Bố cục",
        "general_impression": "Ấn tượng chung",
        "strength": "Điểm mạnh", "weakness": "Điểm yếu", "neutral": "Trung tính",
        "score": "Điểm", "observation": "Nhận xét", "suggestion": "Gợi ý",
        "insufficient": "Chưa đủ thông tin", "priority": "Ưu tiên chỉnh sửa",
        "none": "Không có",
    },
}


def format_critique(output, lang) -> str:
    """Format an already generated critique without making model calls."""
    labels = _LABELS["vi" if lang == "vi" else "en"]
    aspects = output.get("aspects", {}) if isinstance(output, dict) else {}
    lines = []
    insufficient = []
    for name in ASPECTS:
        aspect = aspects.get(name, {})
        if not isinstance(aspect, dict):
            continue
        title = labels[name]
        if aspect.get("status") == "insufficient":
            insufficient.append(title)
            continue
        if aspect.get("status") != "ok":
            continue
        assessment = labels.get(aspect.get("assessment"), str(aspect.get("assessment", "")))
        lines.append(f"{title} — {assessment}, {labels['score']}: {aspect.get('score')}")
        lines.append(f"  {labels['observation']}: {aspect.get('observation', '')}")
        suggestion = aspect.get("suggestion")
        if isinstance(suggestion, dict) and suggestion.get("text"):
            lines.append(f"  {labels['suggestion']}: {suggestion['text']}")
    if insufficient:
        lines.append(f"{labels['insufficient']}: {', '.join(insufficient)}")
    fixes = output.get("priority_fixes", []) if isinstance(output, dict) else []
    fix_labels = [labels.get(name, name) for name in fixes]
    lines.append(f"{labels['priority']}: {', '.join(fix_labels) if fix_labels else labels['none']}")
    return "\n".join(lines)
