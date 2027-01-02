"""Presentation and handler tests with model-facing functions replaced."""
import unittest
from unittest.mock import patch

import main
from critique.present import format_critique
from schema import ASPECTS


def sample_output():
    aspects = {
        name: {
            "status": "ok", "assessment": "neutral", "score": 6,
            "observation": "The model's observation stays unchanged.", "suggestion": None,
        }
        for name in ASPECTS
    }
    aspects["composition"].update(
        assessment="weakness", suggestion={"text": "Try a tighter crop.", "rag_id": "p1"}
    )
    aspects["focus"]["status"] = "insufficient"
    aspects["focus"]["assessment"] = None
    aspects["focus"]["score"] = None
    aspects["focus"]["suggestion"] = None
    return {"aspects": aspects, "priority_fixes": ["composition"]}


class CritiquePresentTests(unittest.TestCase):
    def test_presenter_formats_ok_insufficient_and_priority(self):
        rendered = format_critique(sample_output(), "en")
        self.assertIn("Composition — Weakness, Score: 6", rendered)
        self.assertIn("Observation: The model's observation stays unchanged.", rendered)
        self.assertIn("Suggestion: Try a tighter crop.", rendered)
        self.assertIn("Insufficient evidence: Focus", rendered)
        self.assertIn("Priority fixes: Composition", rendered)

    def test_handler_uses_pipeline_and_adds_detection_note(self):
        evidence = {"objects": None, "ocr": None}
        with (
            patch("evidence.build_evidence", return_value=evidence) as build,
            patch("rag.retriever.retrieve", return_value=({}, {})) as retrieve,
            patch("critique.generate.critique", return_value=(sample_output(), {})) as generate,
            patch("critique.qwen.generate_fn") as model_fn,
        ):
            result = main.handle_critique("/tmp/photo.png", "", "en")
        build.assert_called_once_with("/tmp/photo.png", device=main.DEVICE)
        retrieve.assert_called_once_with(evidence, top_k=2)
        self.assertEqual(generate.call_args.args[:5], ("/tmp/photo.png", "photo", evidence, {}, {}))
        self.assertIs(generate.call_args.args[5], model_fn)
        self.assertIn("object detection did not run", result)

    def test_handler_returns_short_error(self):
        with patch("evidence.build_evidence", side_effect=ValueError("bad image")):
            result = main.handle_critique("photo.png", "", "en")
        self.assertIn("Could not generate photo critique: bad image", result)


if __name__ == "__main__":
    unittest.main()
