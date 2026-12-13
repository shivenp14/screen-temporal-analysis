# SCREEN Temporal Analysis

A CS 584 Natural Language Processing project at Stevens Institute of Technology exploring how news coverage of video-based social media and youth mental health evolves over time.

## Overview

Using the [SCREEN dataset](https://github.com/LEAF-Lab-Stevens/SCREEN-Dataset), containing 1,492 news articles about YouTube, Snapchat, and youth mental health, this project focuses on two main tasks:

- **Temporal Sentiment Analysis:** Classify articles as positive, negative, or neutral and analyze how sentiment changes over time.
- **Temporal Multi-Label Topic Analysis:** Identify mental-health-related topics within articles and examine how their prevalence and relationships with sentiment evolve.

## Planned Methods

- TF-IDF with Logistic Regression
- RoBERTa and DeBERTa
- Zero-shot and few-shot classification
- SetFit and BERTopic
- Temporal trend analysis and visualization

## Python setup

Use Python 3.12 to keep the team's environments consistent. From the repository root:

```sh
python3.12 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

Each team member creates their own `.venv`; the shared `requirements.txt` records project dependencies. Add dependencies to that file when introducing them, and rerun the install command after pulling updates. Run `deactivate` when finished.

## Annotation and midterm coordination

See [the annotation workflow](annotations/README.md), [label guidelines](annotations/guidelines.md),
[midterm draft](reports/midterm/report.md), and [team handoff checklist](reports/midterm/integration_checklist.md).
The proposal maps SCREEN's Mixed stance to Neutral for the main three-class task; keep the original
four-class labels for review and diagnostics. The released CSVs are intermediate stages, so consult
the [release audit](results/metrics/release_audit.json) before constructing training data. Source file SHA-256 hashes are computed over bytes with CRLF line endings normalized to LF; all other bytes are preserved.

The sentiment baseline and temporal summaries are available under `results/`. Human review, live LLM evaluation, and supervised topic scores remain pending. Run the project checks with `python -m unittest discover -s tests -v`.

## Story-level sentiment evaluation

The [updated split and audit](results/story_level/data/preprocessing.json) and
[sentiment results](results/story_level/sentiment/metrics.json) are stored alongside the
midterm outputs. Compare article bodies using five-word sequences. Group a pair at
0.85 Jaccard similarity or when at least 90% of the shorter body's sequences occur in
the longer body, with at least 100 shared sequences for the containment rule. Connected
articles stay in one split. The audit lists the story group for each diagnostic article
and the original labels for each cross-platform conflict.

The three exact-text conflicts cover the same EU inquiry into recommendation
algorithms. In each pair, the source labels Snapchat Neutral and YouTube Negative,
while the article discusses the platforms together. Keep the source labels and reserve
the affected story groups from training, validation, and test, along with groups
linked to the diagnostic packet. This leaves the records available for review and
descriptive analysis. The updated scores measure agreement with intermediate source
labels on a different split. Use the two midterm overlap examples as checks on grouping
and keep the replacement test set out of model selection.

To reproduce the comparison after obtaining the pinned dataset, use fresh output paths.
The following commands keep the saved outputs available for comparison.

```sh
run_dir=$(mktemp -d)
python -m src.data.preprocess --output "$run_dir/articles" --public "$run_dir/data"
python -m src.sentiment.baseline \
  --dataset "$run_dir/articles/articles.jsonl" \
  --manifest "$run_dir/data/split_manifest.csv" \
  --preprocessing "$run_dir/data/preprocessing.json" \
  --output "$run_dir/sentiment" \
  --model "$run_dir/tfidf_logreg.joblib"
```

## Team members

- Collin Vo
- Pranav Goyal
- Shiven Pandya
- Tia Hussain

## Dataset

Singh et al. (2026). *SCREEN: A News Media Stance Dataset for Understanding Youth Mental Health Narratives Around Video-Based Social Media.*

[SCREEN Dataset Repository](https://github.com/LEAF-Lab-Stevens/SCREEN-Dataset)

The raw files are stored locally in `data/raw/` and are excluded from Git. To reproduce the current copy, run from the repository root:

```sh
git clone https://github.com/LEAF-Lab-Stevens/SCREEN-Dataset.git data/raw/screen-source
git -C data/raw/screen-source checkout 246d3d365d5898f6fdf5240264215e49b082d743
```

The source repository supplies two original news JSONL files and four CSV files from intermediate relevance and stance annotation stages. Keep the pinned clone intact: preprocessing checks its commit and reads files directly from `Dataset/`. The files are not a single ready-made 1,492-row labeled table; inspect the annotation pipeline and reconcile records before building the analysis dataset. The source repository provides its data under the MIT license.


## Topic exploration

The released SCREEN CSVs do not include topic labels, so the current topic results are exploratory. To reproduce the training-only TF-IDF/NMF analysis and prepare the local review packet, use the commands in [Shiven's topic report](reports/midterm/shiven_topics.md). The packet contains 40 training articles and six separate practice articles; it has no completed annotations.
