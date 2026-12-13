import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from src.data.preprocess import assign_splits, cross_platform_conflicts, duplicate_groups, parse_date, prepare
from src.analysis.temporal import summarize


class DataTests(unittest.TestCase):
    def test_preprocess_refuses_to_overwrite_an_existing_manifest(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            public = root / "data"
            public.mkdir()
            manifest = public / "split_manifest.csv"
            manifest.write_text("existing manifest\n", encoding="utf-8")
            output = root / "processed"

            with self.assertRaisesRegex(FileExistsError, "Choose an empty output directory"):
                prepare(root / "source", root / "review.csv", output, public)

            self.assertEqual(manifest.read_text(encoding="utf-8"), "existing manifest\n")
            self.assertFalse(output.exists())

    def test_date_failure_is_missing_not_filename_year(self):
        self.assertIsNone(parse_date("not a date"))
        self.assertIsNone(parse_date(None))
        self.assertEqual(parse_date("2024-12-31T23:30:00-05:00"), "2025-01-01")

    def test_similar_texts_group_and_different_text_does_not(self):
        a = " ".join(f"word{i}" for i in range(100))
        groups, _ = duplicate_groups({"a": a, "b": a + " extra", "c": "totally unrelated words"})
        self.assertEqual(groups["a"], groups["b"])
        self.assertNotEqual(groups["a"], groups["c"])

    def test_syndicated_copy_below_old_cutoff_stays_in_one_group(self):
        original = [f"word{i}" for i in range(165)]
        copy = original.copy()
        copy[80:85] = [f"replacement{i}" for i in range(5)]
        groups, _ = duplicate_groups({"original": " ".join(original), "copy": " ".join(copy)})
        self.assertEqual(groups["original"], groups["copy"])

    def test_long_excerpt_groups_with_full_body_but_short_quote_does_not(self):
        excerpt = " ".join(f"word{i}" for i in range(120))
        full_body = excerpt + " " + " ".join(f"extra{i}" for i in range(100))
        groups, _ = duplicate_groups({
            "excerpt": excerpt,
            "full": full_body,
            "quote": " ".join(excerpt.split()[:20]),
        })
        self.assertEqual(groups["excerpt"], groups["full"])
        self.assertNotEqual(groups["quote"], groups["full"])

    def test_exact_text_with_different_platform_stances_is_flagged(self):
        youtube = {
            "doc_id": "youtube", "platform": "youtube", "stance_4class": "Negative",
            "text_sha256": "same", "duplicate_group": "story",
        }
        snapchat = {
            **youtube, "doc_id": "snapchat", "platform": "snapchat", "stance_4class": "Neutral",
        }
        related = {**youtube, "doc_id": "related", "text_sha256": "different"}
        conflicts = cross_platform_conflicts([youtube, snapchat, related])
        self.assertEqual([conflict["story_group"] for conflict in conflicts], ["story"])
        self.assertEqual([row["stance_4class"] for row in conflicts[0]["records"]],
                         ["Negative", "Neutral"])

    def test_verified_excerpt_joins_the_full_story_group(self):
        lead = " ".join(f"word{i}" for i in range(60))
        full = lead + " " + " ".join(f"extra{i}" for i in range(140))
        bodies = {
            "full": full,
            "wire": full + " more words",
            "excerpt": lead + " please subscribe to continue reading",
            "other": lead + " " + " ".join(f"report{i}" for i in range(140)),
        }
        groups, _ = duplicate_groups(bodies, verified_pairs=[("full", "excerpt")])
        self.assertEqual(groups["excerpt"], groups["wire"])
        self.assertNotEqual(groups["other"], groups["wire"])

    def test_group_reservation_and_partition_exclusivity(self):
        rows = [{"duplicate_group": f"{label}-{i}", "sentiment_3class": label}
                for label in ("Positive", "Negative", "Neutral") for i in range(30)]
        rows.append(dict(rows[0]))
        assign_splits(rows, {"Positive-0"})
        self.assertEqual(rows[0]["split"], "review_reserved")
        self.assertEqual(rows[-1]["split"], "review_reserved")
        self.assertEqual({r["split"] for r in rows}, {"train", "validation", "test", "review_reserved"})

    def test_temporal_denominators_and_missing_dates(self):
        rows = [{"platform": "youtube", "publication_date": "2024-01-10", "sentiment_3class": "Negative"},
                {"platform": "youtube", "publication_date": "2024-02-10", "sentiment_3class": "Neutral"},
                {"platform": "youtube", "publication_date": None, "sentiment_3class": "Positive"}]
        result = summarize(rows, "quarter")
        self.assertEqual({r["n"] for r in result}, {2})
        self.assertEqual(sum(r["proportion"] for r in result), 1)


if __name__ == "__main__":
    unittest.main()
