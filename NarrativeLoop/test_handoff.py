"""Offline checks for the model interface, published indices and group-weighted score."""
from dataclasses import asdict
import json
import unittest

from audit import ROOT, csv_rows
from predict import examples, fewest_lines
from score_pairs import score


class HandoffTest(unittest.TestCase):
    def test_no_labels_or_pair_metadata(self):
        row = {
            "short_context": "Mei: Hi.\nLi: Hi.\nMei: I booked the studio.",
            "factQA": {"question": "Who booked the studio?", "correct_answer": "Mei."},
            "joining_speaker": "Li",
            "set_id": "synthetic",
            "infoAccessibilityQAs_binary": [
                {"correct_answer": "no:long"},
                {"correct_answer": "no", "question": "Does Li know this information?",
                 "missed_info_accessibility": "inaccessible"},
            ],
        }
        sid, index, query = next(examples([row]))
        self.assertEqual((sid, index), ("synthetic", 1))
        self.assertEqual(asdict(query), {
            "context": row["short_context"], "fact_question": "Who booked the studio?",
            "fact_answer": "Mei.", "question": "Does Li know this information?",
        })
        self.assertEqual(fewest_lines(query), "no")
        row["infoAccessibilityQAs_binary"][1]["correct_answer"] = "yes"
        self.assertEqual(next(examples([row]))[2], query)

    def test_group_weighting_and_coverage(self):
        labels = {("a", 0): "yes", ("b", 0): "no", ("c", 0): "no",
                  ("d", 0): "yes", ("e", 0): "no"}
        index = [("first", 1, "a", 0, "b", 0), ("first", 1, "a", 0, "c", 0),
                 ("second", 2, "d", 0, "e", 0)]
        pred = {**labels, ("d", 0): "no"}
        result = score(index, labels, pred)
        self.assertEqual(result["both_correct_group_macro"], 0.5)
        self.assertAlmostEqual(result["both_correct_pair_micro"], 2 / 3)
        with self.assertRaises(ValueError):
            score(index, labels, {})
        with self.assertRaises(ValueError):
            score(index, labels, {**labels, ("a", 0): "maybe"})

    def test_published_indices(self):
        recorded = json.loads((ROOT / "audit.json").read_bytes())
        pairs = csv_rows(ROOT / "pairs.csv")
        groups = {p["group_hash"] for p in pairs}
        contrast = recorded["FANToM"]["contrast"]
        self.assertEqual((len(pairs), len(groups)), (contrast["all_pairs"], contrast["groups"]))
        self.assertEqual((len(pairs), len(groups)), (244, 145))
        candidates = csv_rows(ROOT / "stage_candidates.csv")
        self.assertEqual(len(candidates), recorded["STAGE_v0"]["witnessed_and_told_fact_keys"])
        self.assertEqual(len({(c["film"], c["fact"]) for c in candidates}), 165)


if __name__ == "__main__":
    unittest.main()
