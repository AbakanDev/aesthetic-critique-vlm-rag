"""Retriever tests using a deterministic fake embedder."""
import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from rag.retriever import Retriever, build_query, load_passages
from schema import ASPECTS


class FakeEmbedder:
    def __init__(self):
        self.calls = []

    def encode(self, texts, **kwargs):
        self.calls.append(list(texts))
        vectors = []
        for text in texts:
            low = text.lower()
            vectors.append([
                float("composition" in low),
                float("focus" in low),
                float("person" in low),
                float("rule" in low),
            ])
        return np.asarray(vectors, dtype=np.float32)


def write_kb(path, rows, delimiter=","):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "aspect", "content", "source_name", "url", "license_note"], delimiter=delimiter)
        writer.writeheader()
        writer.writerows(rows)


def row(id, aspect, content="A useful rule"):
    return {"id": id, "aspect": aspect, "content": content, "source_name": "src", "url": "", "license_note": ""}


class RetrieverTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "kb.csv"
        write_kb(self.path, [row("c1", "composition", "composition rule"), row("c2", "composition", "composition person"), row("f1", "focus", "focus rule")])
        self.embedder = FakeEmbedder()
        self.retriever = Retriever(self.path, embedder=self.embedder)

    def tearDown(self):
        self.temp.cleanup()

    def test_queries_use_only_aspect_relevant_signals(self):
        evidence = {
            "cv": {"labels": {
                "mean_luma": "very dark", "rms_contrast": "high", "mean_sat": "vivid",
                "is_gray": False, "noise_sigma": "moderate", "laplacian_var": "many edges",
                "highlight_clip_pct": 0.4, "shadow_clip_pct": 1.2,
            }, "measurements": {"highlight_clip_pct": 0.4, "shadow_clip_pct": 1.2}},
            "objects": [{"label": "person", "positions": ["left"]}, {"label": "bicycle"}],
            "composition": {"size": "medium", "horizontal": "near left third", "vertical": "centered",
                            "touches_edges": ["left"], "orientation": "landscape"},
        }
        subject = build_query("subject_of_photo", evidence).lower()
        self.assertIn("person, bicycle", subject)
        self.assertIn("medium", subject)
        self.assertIn("background separation", subject)
        self.assertNotIn("very dark", subject)
        camera = build_query("use_of_camera", evidence).lower()
        self.assertIn("underexposed dark areas with lost detail", camera)
        self.assertIn("moderate image noise", camera)
        self.assertIn("very dark exposure", camera)
        self.assertNotIn("temporary, needs checking", camera)
        self.assertNotIn("overexposed bright areas with lost detail", camera)
        highlight = build_query("use_of_camera", {"cv": {"measurements": {"highlight_clip_pct": 1.0}}}).lower()
        self.assertEqual(highlight, "the image has overexposed bright areas with lost detail.")
        depth = build_query("depth_of_field", evidence).lower()
        self.assertIn("person, bicycle", depth)
        self.assertIn("subject versus background sharpness", depth)
        focus = build_query("focus", evidence).lower()
        self.assertIn("overall subject detail is many edges", focus)
        color = build_query("color_lighting", evidence).lower()
        self.assertIn("brightness is very dark", color)
        self.assertIn("high", color)
        self.assertIn("vivid", color)
        self.assertNotIn("person", color)
        composition = build_query("composition", evidence).lower()
        self.assertIn("left edge", composition)
        self.assertIn("landscape", composition)
        self.assertNotIn("the the", composition)
        general = build_query("general_impression", evidence).lower()
        self.assertIn("person, bicycle", general)
        self.assertIn("very dark", general)
        self.assertNotIn("high", general)
        self.assertNotIn("the the", subject)
        self.assertNotIn("the image has brightness", color)
        for query in (subject, camera, depth, focus, color, composition, general):
            self.assertNotIn("false", query)
            self.assertNotIn("subject_of_photo", query)

    def test_queries_handle_missing_objects_labels_and_composition(self):
        evidence = {"cv": {"labels": None}, "objects": None, "composition": None}
        self.assertIn("objects are unknown", build_query("subject_of_photo", evidence))
        self.assertIn("position, edge contact", build_query("composition", evidence))
        self.assertEqual(build_query("use_of_camera", evidence), "The exposure is balanced and clean.")

    def test_retrieval_is_aspect_scoped_and_has_all_aspects(self):
        evidence = {"cv": {"labels": {"sharpness": "high"}}, "objects": [{"label": "person"}]}
        results, ids = self.retriever.retrieve(evidence, top_k=2)
        self.assertEqual(set(results), set(ASPECTS))
        self.assertEqual(set(ids), set(ASPECTS))
        self.assertEqual({item["id"] for item in results["composition"]}, {"c1", "c2"})
        self.assertEqual({item["id"] for item in results["focus"]}, {"f1"})
        self.assertEqual(results["subject_of_photo"], [])
        self.assertEqual(ids["subject_of_photo"], set())
        self.assertTrue(all("score" in item and "content" in item for item in results["composition"]))

    def test_passages_are_embedded_once_and_objects_may_be_none(self):
        self.retriever.retrieve({"cv": {"labels": {}}, "objects": None})
        self.retriever.retrieve({"cv": {"labels": {}}, "objects": []})
        self.assertEqual(len(self.embedder.calls[0]), 3)
        # Only aspects with candidates issue queries: composition and focus.
        self.assertEqual(sum(len(call) for call in self.embedder.calls[1:]), 4)

    def test_tab_delimited_and_validation_errors(self):
        tsv = Path(self.temp.name) / "kb.tsv"
        write_kb(tsv, [row("x", ASPECTS[0])], delimiter="\t")
        self.assertEqual(load_passages(tsv)[0]["id"], "x")
        bad = Path(self.temp.name) / "bad.csv"
        write_kb(bad, [row("x", "not_an_aspect")])
        with self.assertRaisesRegex(ValueError, "invalid aspect"):
            load_passages(bad)
        write_kb(bad, [row("x", ASPECTS[0]), row("x", ASPECTS[0])])
        with self.assertRaisesRegex(ValueError, "duplicate id"):
            load_passages(bad)
        write_kb(bad, [row("x", ASPECTS[0], " ")])
        with self.assertRaisesRegex(ValueError, "content must not be empty"):
            load_passages(bad)
        write_kb(bad, [{**row("", ASPECTS[0]), "id": " "}])
        with self.assertRaisesRegex(ValueError, "id must not be empty"):
            load_passages(bad)

    def test_missing_column_is_reported_and_empty_kb_returns_all_aspects(self):
        bad = Path(self.temp.name) / "missing.csv"
        with bad.open("w", encoding="utf-8", newline="") as handle:
            handle.write("id,aspect,content\nx,focus,rule\n")
        with self.assertRaisesRegex(ValueError, "missing required column.*source_name"):
            load_passages(bad)
        empty = Path(self.temp.name) / "empty.csv"
        write_kb(empty, [])
        results, ids = Retriever(empty, embedder=self.embedder).retrieve({"cv": {}, "objects": None})
        self.assertEqual(set(results), set(ASPECTS))
        self.assertTrue(all(not results[name] and not ids[name] for name in ASPECTS))


if __name__ == "__main__":
    unittest.main()
