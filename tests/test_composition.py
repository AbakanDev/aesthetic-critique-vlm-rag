"""Unit tests for composition summaries; these use fake Florence boxes only."""
import unittest

from evidence import _clean_ocr, _composition, _composition_text


class CompositionTests(unittest.TestCase):
    def test_clean_ocr_filters_non_latin_and_short_text(self):
        self.assertEqual(_clean_ocr("٠٠"), "")
        self.assertEqual(_clean_ocr(""), "")
        self.assertEqual(_clean_ocr("STOP"), "STOP")
        self.assertEqual(_clean_ocr("Đà Lạt"), "Đà Lạt")

    def test_largest_box_is_selected_and_coordinates_are_clipped(self):
        result = _composition(
            {"bboxes": [[-5, 20, 50, 70], [0, 0, 80, 80]], "labels": ["small", "table"]},
            [100, 100],
        )
        self.assertEqual(result["main_label"], "table")
        self.assertEqual(result["area_ratio"], 0.64)
        self.assertEqual(result["size"], "large")
        self.assertAlmostEqual(result["center_x"], 0.4)
        self.assertAlmostEqual(result["center_y"], 0.4)
        self.assertEqual(result["horizontal"], "between center and third")
        self.assertEqual(result["vertical"], "between center and third")
        self.assertEqual(result["touches_edges"], ["left", "top"])
        self.assertEqual(result["orientation"], "square")

    def test_no_touched_edges_returns_empty_list(self):
        result = _composition(
            {"bboxes": [[40, 40, 60, 60]], "labels": ["object"]}, [100, 100]
        )
        self.assertEqual(result["touches_edges"], [])

    def test_area_cutoff_is_strict_and_invalid_boxes_are_ignored(self):
        det = {
            "bboxes": [[0, 0, 9, 10], [20, 20, 20, 40], ["bad", 0, 40, 40]],
            "labels": ["at cutoff", "zero width", "invalid"],
        }
        self.assertIsNone(_composition(det, [100, 100]))

    def test_size_boundaries_and_edge_tolerance(self):
        result = _composition(
            {"bboxes": [[1, 1, 36, 36]], "labels": ["object"]}, [100, 100]
        )
        self.assertEqual(result["size"], "medium")
        self.assertEqual(result["touches_edges"], ["left", "top"])

    def test_vertical_positions_use_top_and_bottom(self):
        top = _composition(
            {"bboxes": [[40, 28, 60, 48]], "labels": ["top object"]}, [100, 100]
        )
        far_top = _composition(
            {"bboxes": [[40, 0, 60, 20]], "labels": ["top object"]}, [100, 100]
        )
        bottom = _composition(
            {"bboxes": [[40, 52, 60, 72]], "labels": ["bottom object"]}, [100, 100]
        )
        far_bottom = _composition(
            {"bboxes": [[40, 80, 60, 100]], "labels": ["bottom object"]}, [100, 100]
        )
        self.assertEqual(top["vertical"], "near top third")
        self.assertEqual(far_top["vertical"], "far top")
        self.assertEqual(bottom["vertical"], "near bottom third")
        self.assertEqual(far_bottom["vertical"], "far bottom")

    def test_composition_text_is_concise(self):
        result = _composition(
            {"bboxes": [[0, 100, 66, 150]], "labels": ["furniture"]}, [100, 150]
        )
        self.assertEqual(
            _composition_text(result),
            "The largest detected object (furniture) is medium-sized, near the left third horizontally and far toward the bottom. "
            "It touches the left and bottom edges. The image is portrait.",
        )

    def test_none_for_missing_or_bad_dimensions(self):
        self.assertIsNone(_composition(None, [100, 100]))
        self.assertIsNone(_composition({"bboxes": [], "labels": []}, [0, 100]))


if __name__ == "__main__":
    unittest.main()
