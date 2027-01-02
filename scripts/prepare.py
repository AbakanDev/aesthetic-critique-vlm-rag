"""Step A: prepare evidence and aspect-scoped retrieval bundles."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import torch

from evidence import build_evidence
from rag.retriever import Retriever


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", help="Image paths to prepare")
    parser.add_argument("--out", required=True, type=Path, help="Output bundle directory")
    parser.add_argument("--top-k", type=int, default=2)
    args = parser.parse_args()
    if args.top_k < 0:
        parser.error("--top-k must be non-negative")

    router_path = ROOT / "router" / "router_lr.joblib"
    model_name = joblib.load(router_path)["model_name"]
    print(f"Embedding model: {model_name}")
    retriever = Retriever()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    args.out.mkdir(parents=True, exist_ok=True)

    for given_path in args.images:
        image_path = Path(given_path).expanduser().resolve()
        evidence = build_evidence(str(image_path), device=device)
        if evidence.get("objects") is None and evidence.get("ocr") is None:
            raise SystemExit(
                f"Error: Florence did not run for {image_path}; both evidence objects and OCR are None. "
                "Check Florence availability and rerun preparation."
            )
        passages_by_aspect, retrieved_ids = retriever.retrieve(evidence, top_k=args.top_k)
        bundle = {
            "image_id": image_path.stem,
            "image_path": str(image_path),
            "evidence": evidence,
            "passages_by_aspect": passages_by_aspect,
            "retrieved_ids": {name: sorted(ids) for name, ids in retrieved_ids.items()},
        }
        out_path = args.out / f"{image_path.stem}.json"
        out_path.write_text(json.dumps(bundle, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Prepared {image_path} -> {out_path}")


if __name__ == "__main__":
    main()
