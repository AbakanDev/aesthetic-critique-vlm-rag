"""Critique generation tests using a deterministic fake model callback."""
import copy
import json
import unittest

from critique.generate import critique
from schema import ASPECTS, fallback_aspect, priority_fixes, validate


def valid_output():
    aspects = {
        name: {
            "status": "ok", "assessment": "neutral", "score": 6,
            "observation": "A visible detail supports this assessment.",
            "sources": ["image"], "suggestion": None,
        }
        for name in ASPECTS
    }
    return {"image_id": "ignored", "aspects": aspects, "overall_score": 4, "priority_fixes": []}


class FakeGenerate:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.prompts = []

    def __call__(self, prompt, image_path):
        self.prompts.append(prompt)
        return self.responses.pop(0)


class CritiqueGenerateTests(unittest.TestCase):
    def setUp(self):
        self.evidence = {"text": "CV evidence: balanced light. A sign reads 12.", "cv": {"labels": {}}, "objects": None, "ocr": None}
        self.passages = {name: [] for name in ASPECTS}
        self.passages["composition"] = [{"id": "c1", "content": "Keep the subject balanced.", "score": 0.8}]
        self.ids = {name: set() for name in ASPECTS}
        self.ids["composition"] = {"c1"}

    def run_critique(self, response, *, ids=None, retries=0):
        fake = response if isinstance(response, FakeGenerate) else FakeGenerate(response)
        output, log = critique("photo.jpg", "photo-1", self.evidence, self.passages,
                               self.ids if ids is None else ids, fake, max_retries=retries)
        self.assertEqual(output["image_id"], "photo-1")
        self.assertIsNone(output["overall_score"])
        return output, log, fake

    def test_valid_output(self):
        output, log, _ = self.run_critique(json.dumps(valid_output()))
        self.assertEqual(log["attempts"], 1)
        self.assertEqual(validate(output, self.evidence, self.ids), [])

    def test_invalid_json_uses_fallback_for_every_aspect(self):
        output, log, _ = self.run_critique("not json")
        self.assertEqual(set(log["fallback_aspects"]), set(ASPECTS))
        self.assertTrue(all(output["aspects"][name] == fallback_aspect() for name in ASPECTS))
        self.assertEqual(validate(output, self.evidence, self.ids), [])

    def test_one_bad_aspect_is_replaced_after_retries(self):
        bad = valid_output()
        bad["aspects"]["focus"]["score"] = 11
        output, log, _ = self.run_critique(json.dumps(bad), retries=0)
        self.assertEqual(log["fallback_aspects"], ["focus"])
        self.assertEqual(output["aspects"]["focus"], fallback_aspect())
        self.assertEqual(output["aspects"]["composition"]["status"], "ok")
        self.assertEqual(validate(output, self.evidence, self.ids), [])

    def test_weakness_without_suggestion_is_retried(self):
        bad = valid_output()
        bad["aspects"]["composition"].update(assessment="weakness", suggestion=None)
        good = valid_output()
        good["aspects"]["composition"].update(
            assessment="weakness", suggestion={"text": "Rebalance the frame.", "rag_id": "c1"}
        )
        fake = FakeGenerate(json.dumps(bad), "```json\n" + json.dumps(good) + "\n```")
        output, log, _ = self.run_critique(fake, retries=1)
        self.assertEqual(log["attempts"], 2)
        self.assertTrue(log["errors_per_attempt"][0])
        self.assertEqual(validate(output, self.evidence, self.ids), [])

    def test_number_absent_from_evidence_is_rejected(self):
        bad = valid_output()
        bad["aspects"]["focus"]["observation"] = "There are 7 visible details."
        output, log, _ = self.run_critique(json.dumps(bad))
        self.assertTrue(any("focus: observation contains number" in e for e in log["errors_per_attempt"][0]))
        self.assertEqual(output["aspects"]["focus"], fallback_aspect())

    def test_extra_top_level_key_is_dropped_without_fallback(self):
        value = valid_output()
        value["unexpected"] = "discard me"
        output, log, _ = self.run_critique(json.dumps(value))
        self.assertEqual(log["fallback_aspects"], [])
        self.assertEqual(log["dropped_keys_per_attempt"][0]["top_level"], ["unexpected"])
        self.assertNotIn("unexpected", output)

    def test_extra_aspect_is_dropped_without_fallback(self):
        value = valid_output()
        value["aspects"]["unexpected_aspect"] = copy.deepcopy(value["aspects"]["focus"])
        output, log, _ = self.run_critique(json.dumps(value))
        self.assertEqual(log["fallback_aspects"], [])
        self.assertEqual(log["dropped_keys_per_attempt"][0]["aspects"], ["unexpected_aspect"])
        self.assertNotIn("unexpected_aspect", output["aspects"])

    def test_number_tokens_do_not_match_as_substrings(self):
        evidence = {**self.evidence, "text": "The sign reads 25."}
        value = valid_output()
        value["aspects"]["focus"]["observation"] = "A sign reads 5."
        fake = FakeGenerate(json.dumps(value))
        output, log = critique("photo.jpg", "photo-1", evidence, self.passages,
                               self.ids, fake, max_retries=0)
        self.assertTrue(any("focus: observation contains number" in e for e in log["errors_per_attempt"][0]))
        self.assertEqual(output["aspects"]["focus"], fallback_aspect())

    def test_retrieved_ids_as_lists(self):
        output_value = valid_output()
        output_value["aspects"]["composition"].update(
            assessment="weakness", suggestion={"text": "Rebalance the frame.", "rag_id": "c1"}
        )
        ids = {name: [] for name in ASPECTS}
        ids["composition"] = ["c1"]
        output, log, _ = self.run_critique(json.dumps(output_value), ids=ids)
        self.assertEqual(log["fallback_aspects"], [])
        self.assertEqual(output["priority_fixes"], priority_fixes(output))

    def test_required_null_suggestions_are_normalized_and_logged(self):
        value = valid_output()
        value["aspects"]["focus"]["suggestion"] = {"text": "discard", "rag_id": "missing"}
        value["aspects"]["color_lighting"].update(
            assessment="weakness", suggestion={"text": "discard", "rag_id": "missing"}
        )
        value["aspects"]["general_impression"]["suggestion"] = {"text": "discard", "rag_id": "missing"}
        output, log, _ = self.run_critique(json.dumps(value))
        self.assertEqual(log["suggestion_changes_per_attempt"][0], ["focus", "color_lighting", "general_impression"])
        self.assertTrue(all(output["aspects"][name]["suggestion"] is None for name in ("focus", "color_lighting", "general_impression")))

    def test_retries_keep_first_accepted_aspects_and_replace_only_invalid_ones(self):
        first = valid_output()
        first["aspects"]["focus"]["score"] = 11
        second = valid_output()
        second["aspects"]["composition"]["observation"] = "Replacement from retry."
        fake = FakeGenerate(json.dumps(first), json.dumps(second))
        output, log, fake = self.run_critique(fake, retries=1)
        self.assertEqual(output["aspects"]["composition"]["observation"], "A visible detail supports this assessment.")
        self.assertEqual(log["fallback_aspects"], [])
        self.assertIn("focus:", fake.prompts[1])
        self.assertIn("score must be an integer", fake.prompts[1])
        self.assertIn("Do not switch an aspect to \"insufficient\"", fake.prompts[1])
        self.assertIn("full JSON", fake.prompts[1])

    def test_parse_failure_preserves_previously_accepted_aspects(self):
        first = valid_output()
        first["aspects"]["focus"]["score"] = 11
        fake = FakeGenerate(json.dumps(first), "not json")
        output, log, _ = self.run_critique(fake, retries=1)
        self.assertEqual(output["aspects"]["composition"], valid_output()["aspects"]["composition"])
        self.assertEqual(output["aspects"]["focus"], fallback_aspect())
        self.assertEqual(set(log["fallback_aspects"]), {"focus"})

    def test_priority_fixes_use_final_merged_aspects(self):
        first = valid_output()
        first["aspects"]["subject_of_photo"].update(assessment="weakness", score=2)
        first["aspects"]["focus"]["score"] = 11
        second = valid_output()
        fake = FakeGenerate(json.dumps(first), json.dumps(second))
        output, log, _ = self.run_critique(fake, retries=1)
        self.assertEqual(log["attempts"], 2)
        self.assertEqual(output["aspects"]["subject_of_photo"]["assessment"], "weakness")
        self.assertEqual(output["priority_fixes"], priority_fixes(output))
        self.assertIn("subject_of_photo", output["priority_fixes"])

    def test_errors_on_accepted_aspects_do_not_trigger_another_retry(self):
        first = valid_output()
        first["aspects"]["focus"]["score"] = 11
        second = valid_output()
        second["aspects"]["composition"]["score"] = 11
        fake = FakeGenerate(json.dumps(first), json.dumps(second))
        output, log, _ = self.run_critique(fake, retries=2)
        self.assertEqual(log["attempts"], 2)
        self.assertEqual(output["aspects"]["composition"], first["aspects"]["composition"])
        self.assertEqual(output["aspects"]["focus"], second["aspects"]["focus"])


if __name__ == "__main__":
    unittest.main()
