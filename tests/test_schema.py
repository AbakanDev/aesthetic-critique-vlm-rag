"""Unit tests for the critique output contract; no model calls are made."""
import copy
import unittest

from schema import ASPECTS, fallback_aspect, priority_fixes, validate


def valid_output():
    aspects = {}
    for name in ASPECTS:
        aspects[name] = {
            "status": "ok",
            "assessment": "neutral",
            "score": 6,
            "observation": "A visible detail supports this assessment.",
            "sources": ["image"],
            "suggestion": None,
        }
    aspects["composition"].update(assessment="weakness", score=3)
    aspects["composition"]["suggestion"] = {"text": "Try a tighter crop.", "rag_id": "r1"}
    return {"image_id": "img1", "aspects": aspects, "overall_score": 6, "priority_fixes": []}


class CritiqueSchemaTests(unittest.TestCase):
    def setUp(self):
        self.output = valid_output()
        self.evidence = {"cv": {"labels": {}}, "objects": [{"label": "person"}], "ocr": None}
        self.ids = {"composition": {"r1"}}

    def errors(self, output=None, evidence=None, ids=None):
        return validate(output or self.output, self.evidence if evidence is None else evidence,
                        self.ids if ids is None else ids)

    def test_valid_output(self):
        self.assertEqual(self.errors(), [])

    def test_output_and_aspects_require_exact_keys(self):
        output = copy.deepcopy(self.output)
        output["extra"] = True
        output["aspects"].pop("focus")
        self.assertTrue(self.errors(output))

    def test_aspect_fields_require_exact_keys(self):
        output = copy.deepcopy(self.output)
        output["aspects"]["focus"]["extra"] = 1
        self.assertTrue(self.errors(output))

    def test_observation_must_be_non_empty(self):
        output = copy.deepcopy(self.output)
        output["aspects"]["focus"]["observation"] = "  "
        self.assertTrue(self.errors(output))

    def test_ok_requires_assessment_integer_score_and_sources(self):
        for key, value in (("assessment", None), ("score", True), ("sources", [])):
            with self.subTest(key=key):
                output = copy.deepcopy(self.output)
                output["aspects"]["focus"][key] = value
                self.assertTrue(self.errors(output))

    def test_insufficient_requires_null_fields(self):
        output = copy.deepcopy(self.output)
        output["aspects"]["focus"].update(status="insufficient", assessment=None, score=None,
                                               suggestion={"text": "x", "rag_id": "r1"})
        self.assertTrue(self.errors(output))

    def test_weakness_suggestion_required_only_with_passage(self):
        output = copy.deepcopy(self.output)
        output["aspects"]["composition"]["suggestion"] = None
        self.assertTrue(self.errors(output))
        output["aspects"]["composition"]["suggestion"] = None
        self.assertEqual(self.errors(output, ids={}), [])

    def test_strength_neutral_and_general_impression_need_null_suggestion(self):
        output = copy.deepcopy(self.output)
        output["aspects"]["focus"]["suggestion"] = {"text": "x", "rag_id": "r1"}
        self.assertTrue(self.errors(output))
        output = copy.deepcopy(self.output)
        output["aspects"]["general_impression"].update(assessment="weakness", suggestion={"text": "x", "rag_id": "r1"})
        self.assertTrue(self.errors(output))

    def test_suggestion_shape_and_aspect_specific_rag_id(self):
        output = copy.deepcopy(self.output)
        output["aspects"]["composition"]["suggestion"]["rag_id"] = "other"
        self.assertTrue(self.errors(output))
        output["aspects"]["composition"]["suggestion"] = {"text": "", "rag_id": "r1", "extra": 1}
        self.assertTrue(self.errors(output))

    def test_cv_det_and_rag_sources_require_evidence(self):
        for source, evidence, ids in (
            ("cv", {}, self.ids), ("det", {"cv": {}}, self.ids), ("rag", self.evidence, {}),
        ):
            with self.subTest(source=source):
                output = copy.deepcopy(self.output)
                output["aspects"]["focus"]["sources"] = [source]
                self.assertTrue(self.errors(output, evidence=evidence, ids=ids))

    def test_camera_banned_terms_are_rejected_in_observation_and_suggestion(self):
        for term in ("ISO", "aperture", "lens", "camera model", "shutter speed", "f/2.8", "DSLR", "tripod"):
            output = copy.deepcopy(self.output)
            output["aspects"]["use_of_camera"]["observation"] = f"Visible {term} effect."
            self.assertTrue(self.errors(output))
            output = copy.deepcopy(self.output)
            camera = output["aspects"]["use_of_camera"]
            camera.update(assessment="weakness", suggestion={"text": f"Adjust the {term}.", "rag_id": "r1"})
            self.assertTrue(self.errors(output, ids={"use_of_camera": {"r1"}}))
        output = copy.deepcopy(self.output)
        output["aspects"]["use_of_camera"]["observation"] = "A close-up shows the subject."
        self.assertEqual(self.errors(output), [])

    def test_insufficient_sources_are_validated(self):
        output = copy.deepcopy(self.output)
        output["aspects"]["focus"].update(status="insufficient", assessment=None, score=None, suggestion=None, sources=[])
        self.assertEqual(self.errors(output), [])
        for sources, evidence, ids in (
            ("image", self.evidence, self.ids),
            (["audio"], self.evidence, self.ids),
            (["cv"], {}, self.ids),
            (["det"], {"cv": {}}, self.ids),
            (["rag"], self.evidence, {}),
        ):
            with self.subTest(sources=sources):
                candidate = copy.deepcopy(output)
                candidate["aspects"]["focus"]["sources"] = sources
                self.assertTrue(self.errors(candidate, evidence=evidence, ids=ids))

    def test_overall_score_range(self):
        for score in (0, 11, "5", True):
            output = copy.deepcopy(self.output)
            output["overall_score"] = score
            self.assertTrue(self.errors(output))

    def test_priority_fixes_sort_low_score_first(self):
        output = copy.deepcopy(self.output)
        output["aspects"]["focus"].update(assessment="weakness", score=2)
        output["aspects"]["general_impression"].update(assessment="weakness", score=1)
        self.assertEqual(priority_fixes(output), ["focus", "composition"])

    def test_fallback_aspect_is_insufficient(self):
        fallback = fallback_aspect()
        self.assertEqual(fallback["status"], "insufficient")
        self.assertIsNone(fallback["assessment"])
        self.assertIsNone(fallback["score"])
        self.assertIsNone(fallback["suggestion"])
        self.assertTrue(fallback["observation"])


if __name__ == "__main__":
    unittest.main()
