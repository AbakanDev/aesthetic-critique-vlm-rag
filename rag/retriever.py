"""Aspect scoped retrieval over the photography critique knowledge base."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np

from schema import ASPECTS

_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_KB = _ROOT / "data" / "RAG" / "rag_kb.csv"
_ROUTER_MODEL = _ROOT / "router" / "router_lr.joblib"
_COLUMNS = ("id", "aspect", "content", "source_name", "url", "license_note")


def load_passages(path: str | Path = _DEFAULT_KB) -> list[dict[str, str]]:
    """Read and validate the CSV/TSV knowledge base."""
    path = Path(path)
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            sample = handle.read(8192)
            handle.seek(0)
            try:
                dialect = csv.Sniffer().sniff(sample, delimiters=",\t")
            except csv.Error:
                dialect = csv.excel
            reader = csv.DictReader(handle, dialect=dialect)
            headers = reader.fieldnames or []
            missing = [name for name in _COLUMNS if name not in headers]
            if missing:
                raise ValueError(f"{path}: missing required column(s): {', '.join(missing)}")
            rows = list(reader)
    except OSError as exc:
        raise ValueError(f"Cannot read RAG knowledge base {path}: {exc}") from exc

    seen: set[str] = set()
    passages: list[dict[str, str]] = []
    for line, row in enumerate(rows, start=2):
        item = {name: (row.get(name) or "").strip() for name in _COLUMNS}
        if not item["id"]:
            raise ValueError(f"{path}:{line}: id must not be empty")
        if item["id"] in seen:
            raise ValueError(f"{path}:{line}: duplicate id {item['id']!r}")
        seen.add(item["id"])
        if not item["content"]:
            raise ValueError(f"{path}:{line}: content must not be empty (id {item['id']!r})")
        if item["aspect"] not in ASPECTS:
            raise ValueError(
                f"{path}:{line}: invalid aspect {item['aspect']!r} for id {item['id']!r}; "
                f"expected one of: {', '.join(ASPECTS)}"
            )
        passages.append(item)
    return passages


def build_query(aspect: str, evidence: dict[str, Any]) -> str:
    """Build a short, aspect-specific natural language retrieval query."""
    cv = evidence.get("cv") or {}
    labels = cv.get("labels") or {}
    objects = evidence.get("objects") or []
    if isinstance(objects, (list, tuple)):
        object_labels = list(dict.fromkeys(
            str(obj["label"]).strip() for obj in objects
            if isinstance(obj, dict) and obj.get("label") is not None and str(obj["label"]).strip()
        ))
    else:
        object_labels = []
    comp = evidence.get("composition")
    comp = comp if isinstance(comp, dict) else {}
    labels = labels if isinstance(labels, dict) else {}
    measurements = cv.get("measurements") or {}
    measurements = measurements if isinstance(measurements, dict) else {}

    def objects_text() -> str:
        return "The photo shows " + ", ".join(object_labels) + "." if object_labels else "The detected objects are unknown."

    def composition_text(include_orientation: bool = False) -> str:
        if not comp:
            return "Subject size, position, edge contact, and orientation are unknown."
        pieces = []
        if comp.get("size"):
            pieces.append(f"main subject is {comp['size']}")
        position = [str(comp[k]) for k in ("horizontal", "vertical") if comp.get(k)]
        if position:
            pieces.append("positioned " + " and ".join(position))
        sentence = "The " + ", ".join(pieces) + "." if pieces else "Subject size and position are unknown."
        edges = comp.get("touches_edges")
        if isinstance(edges, (list, tuple)):
            sentence += (" It touches the " + " and ".join(map(str, edges)) + " edges." if edges else " It touches no image edges.")
        if include_orientation and comp.get("orientation"):
            sentence += f" The image is {comp['orientation']}."
        return sentence

    if aspect == "subject_of_photo":
        separation = comp.get("background_separation")
        extra = f" Background separation is {separation}." if separation else " Background separation is unknown."
        return f"{objects_text()} {composition_text()}{extra}"
    if aspect == "use_of_camera":
        problems = []
        for key, name in (("highlight_clip_pct", "overexposed bright areas with lost detail"), ("shadow_clip_pct", "underexposed dark areas with lost detail")):
            value = measurements.get(key, labels.get(key))
            try:
                if value is not None and float(value) >= 1:
                    problems.append(name)
            except (TypeError, ValueError):
                pass
        noise = str(labels.get("noise_sigma", "")).lower()
        if noise in {"moderate", "high", "very high"}:
            problems.append(f"{noise} image noise")
        exposure = labels.get("mean_luma")
        if exposure in {"very dark", "very bright"}:
            problems.append(f"{exposure} exposure")
        # The 1% clipping thresholds are temporary, needs checking.
        return ("The image has " + ", ".join(problems) + ".") if problems else "The exposure is balanced and clean."
    if aspect == "depth_of_field":
        sharpness = labels.get("laplacian_var", "unknown")
        return f"{objects_text()} Overall edge detail is {sharpness}; subject versus background sharpness is unknown."
    if aspect == "focus":
        sharpness = labels.get("laplacian_var", "unknown")
        return f"{objects_text()} Overall subject detail is {sharpness}."
    if aspect == "color_lighting":
        parts = [f"Brightness is {labels['mean_luma']}" for _ in [0] if labels.get("mean_luma")]
        if labels.get("rms_contrast"):
            parts.append(f"Contrast is {labels['rms_contrast']}")
        if labels.get("is_gray"):
            parts.append("The image is black-and-white")
        elif labels.get("mean_sat"):
            parts.append(f"Saturation is {labels['mean_sat']}")
        return ". ".join(parts) + "." if parts else "Brightness, contrast, saturation, and color mode are unknown."
    if aspect == "composition":
        return composition_text(include_orientation=True)
    if aspect == "general_impression":
        parts = []
        if object_labels:
            parts.append("The photo shows " + ", ".join(object_labels))
        if labels.get("mean_luma"):
            parts.append(f"brightness is {labels['mean_luma']}")
        if labels.get("is_gray"):
            parts.append("the image is black-and-white")
        elif labels.get("mean_sat"):
            parts.append(f"saturation is {labels['mean_sat']}")
        return ". ".join(parts) + "." if parts else "The objects, brightness, and saturation are unknown."
    return "A photographic critique query."


def _normalize(matrix: Any) -> np.ndarray:
    values = np.asarray(matrix, dtype=np.float32)
    if values.ndim == 1:
        values = values.reshape(1, -1)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return np.divide(values, norms, out=np.zeros_like(values), where=norms != 0)


class Retriever:
    """Reusable retriever. Inject ``embedder`` to avoid loading a model in tests."""

    def __init__(self, kb_path: str | Path = _DEFAULT_KB, embedder: Any = None):
        self.passages = load_passages(kb_path)
        self.embedder = embedder
        self._passage_vectors: np.ndarray | None = None
        self._by_aspect = {
            aspect: [p for p in self.passages if p["aspect"] == aspect]
            for aspect in ASPECTS
        }

    def _get_embedder(self):
        if self.embedder is None:
            import joblib
            model_name = joblib.load(_ROUTER_MODEL)["model_name"]
            from sentence_transformers import SentenceTransformer
            self.embedder = SentenceTransformer(model_name, device="cpu")
        return self.embedder

    def _encode(self, texts: list[str]) -> np.ndarray:
        embedder = self._get_embedder()
        if hasattr(embedder, "encode"):
            raw = embedder.encode(texts, show_progress_bar=False)
        else:
            raw = embedder(texts)
        return _normalize(raw)

    def _ensure_passage_vectors(self) -> None:
        if self._passage_vectors is None:
            if self.passages:
                self._passage_vectors = self._encode(["passage: " + p["content"] for p in self.passages])
            else:
                self._passage_vectors = np.empty((0, 0), dtype=np.float32)

    def retrieve(self, evidence: dict[str, Any], top_k: int = 2):
        if top_k < 0:
            raise ValueError("top_k must be non-negative")
        self._ensure_passage_vectors()
        passages_by_aspect: dict[str, list[dict[str, Any]]] = {}
        retrieved_ids: dict[str, set[str]] = {}
        for aspect in ASPECTS:
            candidates = self._by_aspect[aspect]
            query = build_query(aspect, evidence)
            if not candidates or top_k == 0:
                passages_by_aspect[aspect] = []
                retrieved_ids[aspect] = set()
                continue
            query_vector = self._encode(["query: " + query])[0]
            indices = [self.passages.index(item) for item in candidates]
            scores = self._passage_vectors[indices] @ query_vector
            order = np.argsort(-scores, kind="stable")[:top_k]
            results = [
                {"id": candidates[int(i)]["id"], "content": candidates[int(i)]["content"], "score": float(scores[i])}
                for i in order
            ]
            passages_by_aspect[aspect] = results
            retrieved_ids[aspect] = {item["id"] for item in results}
        return passages_by_aspect, retrieved_ids


_default_retriever: Retriever | None = None


def retrieve(evidence: dict[str, Any], top_k: int = 2):
    """Retrieve the best passages for every schema aspect."""
    global _default_retriever
    if _default_retriever is None:
        _default_retriever = Retriever()
    return _default_retriever.retrieve(evidence, top_k=top_k)
