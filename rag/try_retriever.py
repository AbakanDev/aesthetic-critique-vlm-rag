"""Print evidence and aspect-wise retrieval results for one or more images."""
import argparse

from evidence import build_evidence
from rag.retriever import Retriever, build_query
from schema import ASPECTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", help="Image paths to inspect")
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--no-florence", action="store_true")
    args = parser.parse_args()
    retriever = Retriever()
    for image_path in args.images:
        evidence = build_evidence(image_path, use_florence=not args.no_florence, device="cpu")
        passages, _ = retriever.retrieve(evidence, top_k=args.top_k)
        print(f"\n=== {image_path} ===")
        print("Evidence:")
        print(evidence["text"])
        for aspect in ASPECTS:
            query = build_query(aspect, evidence)
            print(f"\n[{aspect}]\nQuery: {query}")
            if not passages[aspect]:
                print("IDs: (none)")
            for item in passages[aspect]:
                print(f"ID: {item['id']}  Score: {item['score']:.6f}")
                print(f"Content: {item['content']}")


if __name__ == "__main__":
    main()
