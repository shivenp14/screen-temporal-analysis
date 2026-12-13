"""Compare article-version and earliest-story source sentiment trends.

The comparison uses all accepted records, not just model evaluation splits.
Run on processed articles.jsonl or the corresponding public split manifest:
both contain every field needed for this descriptive analysis.
"""
import argparse
import csv
import json
from pathlib import Path
from xml.sax.saxutils import escape

from src.analysis.temporal import LABELS, COLORS, summarize
from src.data import DEFAULT_RUN_DIR

PLATFORMS = ("youtube", "snapchat")
FIELDS = (
    "platform", "period", "label",
    "article_count", "article_n", "article_proportion", "article_small_bin",
    "story_count", "story_n", "story_proportion", "story_small_bin", "delta_pp",
)


def story_representatives(rows):
    """Choose one dated version per platform/story before temporal binning."""
    selected = {}
    for row in rows:
        group = row.get("duplicate_group")
        if not group:
            raise ValueError("Missing duplicate_group; rerun story-level preprocessing")
        date = row.get("publication_date")
        if not date:
            continue
        key = (row["platform"], group)
        order = (date, row["doc_id"])
        current = selected.get(key)
        if current is None or order < (current["publication_date"], current["doc_id"]):
            selected[key] = row
    return list(selected.values())


def compare(rows, frequency):
    """Outer-align both summaries; undefined proportions stay blank, not zero."""
    articles = summarize(rows, frequency)
    stories = summarize(story_representatives(rows), frequency)
    article_lookup = {(r["platform"], r["period"], r["label"]): r for r in articles}
    story_lookup = {(r["platform"], r["period"], r["label"]): r for r in stories}
    result = []
    for key in sorted(article_lookup.keys() | story_lookup.keys()):
        a = article_lookup.get(key)
        s = story_lookup.get(key)
        row = dict(zip(("platform", "period", "label"), key))
        for prefix, entry in (("article", a), ("story", s)):
            row.update({
                f"{prefix}_count": entry["count"] if entry else 0,
                f"{prefix}_n": entry["n"] if entry else 0,
                f"{prefix}_proportion": entry["proportion"] if entry else None,
                f"{prefix}_small_bin": entry["small_bin"] if entry else True,
            })
        row["delta_pp"] = 100 * (s["proportion"] - a["proportion"]) if a and s else None
        result.append(row)
    return result


def write_table(table, path):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        for row in table:
            serialized = dict(row)
            for field in ("article_proportion", "story_proportion", "delta_pp"):
                value = row[field]
                serialized[field] = "" if value is None else f"{value:.6f}"
            writer.writerow(serialized)


def comparison_svg(table, frequency):
    """A compact four-panel chart with sample sizes and gaps for empty bins."""
    periods = sorted({r["period"] for r in table})
    lookup = {(r["platform"], r["period"], r["label"]): r for r in table}
    title = "Monthly" if frequency == "month" else "Quarterly"
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="660" viewBox="0 0 1200 660">',
        '<rect width="1200" height="660" fill="white"/>',
        '<g font-family="Arial,sans-serif" fill="#24303d">',
    ]

    def text(x, y, value, size=12, anchor="middle"):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}">{escape(str(value))}</text>')

    def line(x1, y1, x2, y2, color="#d7dce1"):
        parts.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}"/>')

    text(600, 30, f"{title} source sentiment: article versions vs. earliest story per platform", 21)
    text(600, 51, "Accepted intermediate SCREEN labels; Mixed mapped to Neutral; all splits included", 13)
    for i, (label, color) in enumerate(zip(LABELS, COLORS)):
        x = 420 + i * 130
        line(x, 73, x + 22, 73, color)
        text(x + 28, 77, label, 12, "start")

    for row_index, platform in enumerate(PLATFORMS):
        for col_index, method in enumerate(("article", "story")):
            left = 63 + col_index * 590
            top = 116 + row_index * 265
            width, height = 500, 170
            name = "Article versions" if method == "article" else "Earliest stories"
            text(left + width // 2, top - 13, f"{platform.title()} | {name}", 15)
            for pct in (0, 25, 50, 75, 100):
                y = top + (100 - pct) * height // 100
                line(left, y, left + width, y)
                text(left - 8, y + 4, f"{pct}%", 11, "end")
            def x_for(i):
                return left + (i * width // max(1, len(periods) - 1) if len(periods) > 1 else width // 2)

            for i, period in enumerate(periods):
                x = x_for(i)
                label_row = lookup.get((platform, period, LABELS[0]))
                n = label_row[f"{method}_n"] if label_row else 0
                short = period[5:] if len({p[:4] for p in periods}) == 1 else period
                text(x, top + height + 17, short, 11)
                text(x, top + height + 32, n, 10)
            text(left - 8, top + height + 32, "n:", 10, "end")

            for label, color in zip(LABELS, COLORS):
                commands, points = [], []
                previous = False
                for i, period in enumerate(periods):
                    entry = lookup.get((platform, period, label))
                    if not entry or not entry[f"{method}_n"]:
                        previous = False
                        continue
                    n, count = entry[f"{method}_n"], entry[f"{method}_count"]
                    x, y = x_for(i), top + height - count * height // n
                    commands.append(f'{"L" if previous else "M"}{x},{y}')
                    points.append((x, y))
                    previous = True
                if commands:
                    parts.append(f'<path d="{" ".join(commands)}" fill="none" stroke="{color}" stroke-width="2"/>')
                    for x, y in points:
                        parts.append(f'<circle cx="{x}" cy="{y}" r="3" fill="{color}"/>')
    text(600, 650, "n = dated articles or stories in each period; n < 10 warrants caution. Empty bins have no plotted proportion.", 12)
    parts.extend(["</g>", "</svg>"])
    return "\n".join(parts) + "\n"


def run(rows, output):
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"Choose an empty results folder: {output}")
    tables = {frequency: compare(rows, frequency) for frequency in ("month", "quarter")}
    if not all(tables.values()):
        raise ValueError("No dated records for temporal analysis")
    output.mkdir(parents=True, exist_ok=True)
    for frequency, table in tables.items():
        write_table(table, output / f"{frequency}_comparison.csv")
        (output / f"{frequency}_comparison.svg").write_text(
            comparison_svg(table, frequency), encoding="utf-8"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--dataset", type=Path)
    inputs.add_argument("--manifest", type=Path, help="Public preprocessing split_manifest.csv")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.manifest:
        with args.manifest.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
    else:
        dataset = args.dataset or args.run_dir / "processed" / "articles.jsonl"
        rows = [json.loads(line) for line in dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
    try:
        run(rows, args.output or args.run_dir / "story_trends")
    except (ValueError, FileExistsError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
