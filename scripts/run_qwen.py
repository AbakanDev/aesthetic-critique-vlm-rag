"""Step B: generate critiques from prepared bundles with Qwen3-VL."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from critique.generate import critique
from critique.qwen import generate_fn


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in", dest="input_dir", required=True, type=Path, help="Prepared bundle directory")
    parser.add_argument("--out", required=True, type=Path, help="Critique output directory")
    args = parser.parse_args()
    if not args.input_dir.is_dir():
        parser.error(f"input directory does not exist: {args.input_dir}")
    args.out.mkdir(parents=True, exist_ok=True)

    for bundle_path in sorted(args.input_dir.glob("*.json")):
        bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
        started = time.perf_counter()
        output, log = critique(
            bundle["image_path"],
            bundle["image_id"],
            bundle["evidence"],
            bundle["passages_by_aspect"],
            bundle["retrieved_ids"],
            generate_fn,
        )
        elapsed = time.perf_counter() - started
        stem = bundle_path.stem
        (args.out / f"{stem}.output.json").write_text(
            json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        (args.out / f"{stem}.log.json").write_text(
            json.dumps(log, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(
            f"{stem}: attempts={log['attempts']}, fallbacks={log['fallback_aspects']}, "
            f"seconds={elapsed:.2f}"
        )


if __name__ == "__main__":
    main()
