import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree

from src.analysis.story_trends import compare, run, story_representatives


def article(doc_id, group, date, label, platform="youtube", split="train"):
    return {
        "doc_id": doc_id, "duplicate_group": group, "publication_date": date,
        "sentiment_3class": label, "platform": platform, "split": split,
    }


class StoryTrendTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            article("z", "same", "2024-01-01", "Positive"),
            article("a", "same", "2024-01-01", "Negative", split="review_reserved"),
            article("later", "same", "2024-04-01", "Neutral"),
            article("other", "same", "2024-02-01", "Neutral", platform="snapchat"),
            article("undated", "same", None, "Positive"),
            article("undated-only", "missing", None, "Positive"),
            article("new", "unique", "2024-04-02", "Positive"),
        ]

    def test_one_per_platform_story_earliest_date_and_doc_id(self):
        expected = {"a", "other", "new"}
        for rows in (self.rows, list(reversed(self.rows))):
            self.assertEqual({r["doc_id"] for r in story_representatives(rows)}, expected)

    def test_count_before_binning_and_keep_reserved_source_label(self):
        for frequency, jan, apr in (("month", "2024-01", "2024-04"),
                                     ("quarter", "2024-Q1", "2024-Q2")):
            table = {(r["platform"], r["period"], r["label"]): r
                     for r in compare(self.rows, frequency)}
            first = table["youtube", jan, "Negative"]
            self.assertEqual((first["article_count"], first["article_n"]), (1, 2))
            self.assertEqual((first["story_count"], first["story_n"]), (1, 1))
            self.assertEqual(first["delta_pp"], 50)
            later = table["youtube", apr, "Neutral"]
            self.assertEqual((later["article_count"], later["article_n"]), (1, 2))
            self.assertEqual((later["story_count"], later["story_n"]), (0, 1))

    def test_empty_story_bin_is_undefined_not_zero(self):
        rows = self.rows[:-1]
        row = next(r for r in compare(rows, "month")
                   if r["platform"] == "youtube" and r["period"] == "2024-04")
        self.assertEqual(row["story_n"], 0)
        self.assertIsNone(row["story_proportion"])
        self.assertIsNone(row["delta_pp"])
        self.assertTrue(row["story_small_bin"])

    def test_missing_story_group_is_error(self):
        row = dict(self.rows[0])
        del row["duplicate_group"]
        with self.assertRaisesRegex(ValueError, "duplicate_group"):
            story_representatives([row])

    def test_outputs_and_overwrite_guard(self):
        with TemporaryDirectory() as directory:
            output = Path(directory)
            run(self.rows, output)
            for frequency in ("month", "quarter"):
                with (output / f"{frequency}_comparison.csv").open(newline="") as stream:
                    rows = list(csv.DictReader(stream))
                self.assertTrue(rows)
                self.assertIn("story_n", rows[0])
                ElementTree.parse(output / f"{frequency}_comparison.svg")
            with self.assertRaises(FileExistsError):
                run(self.rows, output)


if __name__ == "__main__":
    unittest.main()
