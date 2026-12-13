import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from src.llm.agreement import agreement, read_reviews
from src.topics.prepare_pilot import prepare, select_packet


class TopicPacketTests(unittest.TestCase):
    def test_generated_sheets_can_be_read_and_scored(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "articles.jsonl"
            with dataset.open("w", encoding="utf-8") as stream:
                for index in range(46):
                    row = {
                        "doc_id": f"id-{index}", "duplicate_group": f"group-{index}",
                        "platform": "youtube", "text": "The article discusses anxiety.",
                        "split": "train",
                    }
                    stream.write(json.dumps(row) + "\n")

            packet = root / "packet"
            prepare(dataset, packet)
            for reviewer in ("reviewer_1", "reviewer_2"):
                path = packet / f"training_{reviewer}.csv"
                with path.open(encoding="utf-8", newline="") as stream:
                    reader = csv.DictReader(stream)
                    fields = reader.fieldnames
                    rows = list(reader)
                self.assertIn("reviewer", fields)
                for row in rows:
                    self.assertEqual(row["reviewer"], "")
                    row.update(
                        reviewer=reviewer, relevance="yes", stance="Neutral",
                        topics='["Anxiety"]', evidence="Discusses anxiety.", confidence="high",
                    )
                with path.open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=fields)
                    writer.writeheader()
                    writer.writerows(rows)

            first = read_reviews(packet / "training_reviewer_1.csv")
            second = read_reviews(packet / "training_reviewer_2.csv")
            result = agreement(first, second)
            self.assertEqual(result["paired_items"], 40)
            self.assertEqual(result["topics"]["mean_jaccard"], 1.0)

    def test_packet_uses_distinct_training_groups_and_is_deterministic(self):
        rows = [{"doc_id": f"id-{i:02d}", "platform": "youtube", "text": "anxiety and sleep disruption",
                 "duplicate_group": f"group-{i:02d}", "split": "train"}
                for i in range(52)]
        rows.extend([{"doc_id": "held-out", "platform": "youtube", "text": "anxiety",
                      "duplicate_group": "held-out-group", "split": "test"}])
        pilot, practice = select_packet(rows)
        pilot_again, practice_again = select_packet(rows)
        self.assertEqual([r["doc_id"] for r in pilot], [r["doc_id"] for r in pilot_again])
        self.assertEqual([r["doc_id"] for r in practice], [r["doc_id"] for r in practice_again])
        self.assertEqual((len(pilot), len(practice)), (40, 6))
        self.assertEqual(len({r["duplicate_group"] for r in pilot + practice}), 46)
        self.assertNotIn("held-out", {r["doc_id"] for r in pilot + practice})


if __name__ == "__main__":
    unittest.main()
