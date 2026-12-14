# SCREEN Temporal Analysis

## Submission verification (December 13, 2026)

**Submission candidate, not final:** the existing report at
`reports/midterm/report.md` is unfinished and still describes the midterm state.
It is preserved for the team to complete. Do not submit it as a verified final report.
See [the verification findings](reports/verification/issue-7.md) for corrected results,
remaining checks, and the CPU-dependent reproduction finding.

For the complete tested pipeline, install Python 3.12 and Git, create/activate a
virtual environment as below, and install `requirements.txt`. The optional
`requirements-verification.txt` records the full dependency versions used for
this verification (including transitive dependencies).

From the project root, after acquiring the pinned dataset below, run:

```sh
python scripts/verify_submission.py --run-dir data/processed/screen/verified
```

This command runs all tests, preprocessing, both sentiment baselines, article and
story temporal tables/plots, topic exploration, and the blank topic pilot packet.
It compares outputs with the committed story-level results and exits nonzero on
a mismatch. Use a new empty run directory for each run. Logs and `verification.json`
are written inside that directory. It does not overwrite committed references.

The submission ZIP includes `data/raw/screen-source.bundle`; the script restores
the dataset clone from that local bundle automatically when the clone is absent,
then checks out the pinned commit. No dataset download is required. Python
dependency installation still requires an available package index or local wheels.
To restore the data manually:

```sh
git clone data/raw/screen-source.bundle data/raw/screen-source
git -C data/raw/screen-source checkout 246d3d365d5898f6fdf5240264215e49b082d743
```

**Reproduction setting:** the wrapper sets `NPY_DISABLE_CPU_FEATURES=X86_V3`
before importing NumPy in each pipeline process. On the verified Windows machine,
default CPU optimizations changed one text-only test prediction despite identical
data and package versions. Disabling this optional feature reproduced all committed
validation/test metrics. For manual pipeline commands, set this environment variable
first (`export NPY_DISABLE_CPU_FEATURES=X86_V3` in Bash, or
`$env:NPY_DISABLE_CPU_FEATURES = "X86_V3"` in PowerShell).
This is an execution setting, not a model hyperparameter change.

Raw dataset and review-manifest hashes can differ on Windows due to CRLF line
endings. The verification checks their LF-normalized hashes against the committed
references while the pipeline continues to validate its own exact artifact hashes.
Split manifest records, metrics, and temporal counts must still match.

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
the longer body, with at least 100 shared sequences for the containment rule. The
pinned release also has three verified pairs of edited or truncated copies that
the automatic rule misses. Group those pairs before splitting, using source IDs
and article text without consulting model predictions. The audit lists these
pairs, the story group for each diagnostic article, and the original labels
for each cross-platform conflict. Connected articles stay in one split.

The three exact-text conflicts cover the same EU inquiry into recommendation
algorithms. In each pair, the source labels Snapchat Neutral and YouTube Negative,
while the article discusses the platforms together. Keep the source labels and reserve
the affected story groups from training, validation, and test, along with groups
linked to the diagnostic packet. This leaves the records available for review and
descriptive analysis. The updated scores measure agreement with intermediate source
labels on a different split. Use the two midterm overlap examples as checks on grouping
and keep the replacement test set out of model selection.

After obtaining the pinned dataset, use the same run directory for each command.
The default is the Git-ignored `data/processed/screen/run/`. To start another
run, pass a fresh directory with `--run-dir`. Generated data, metrics, and trained
models stay inside that directory.

```sh
run_dir=$(mktemp -d)
python -m src.data.preprocess --run-dir "$run_dir"
python -m src.sentiment.baseline --run-dir "$run_dir"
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

The released SCREEN CSVs do not include topic labels, so the current topic results are exploratory. Run `python -m src.topics.baseline` for training-only TF-IDF/NMF analysis and `python -m src.topics.prepare_pilot` for the local review packet. Use the same `--run-dir` as preprocessing if you set one. The packet contains 40 training articles and six separate practice articles. Enter one reviewer name per sheet. If you already filled out a sheet from the old template, add a `reviewer` column with that name before scoring it.

## Story-level temporal sensitivity analysis

Compare the original exact-text-deduplicated article-version analysis with
one dated representative per (platform, duplicate_group). Select the earliest
publication date and break ties by doc_id **before** grouping into months or
quarters. Use all accepted intermediate records, including review_reserved;
retain the representative's source label (Mixed mapped to Neutral).
A story that appears on both platforms can count once on each.

After preprocessing, run both temporal analyses using the same run directory:

```sh
python -m src.analysis.temporal --run-dir "$run_dir"
python -m src.analysis.story_trends --run-dir "$run_dir"
```

The comparison CSVs contain both counts, denominators, proportions,
small-bin flags (n < 10), and the story minus article difference in percentage
points. The SVGs show both methods side by side, with denominators below each
period. Empty bins have undefined proportions, not zero.

The saved comparison outputs can also be regenerated without article bodies
from the public split manifest (use a new, empty output folder):

```sh
python -m src.analysis.story_trends --manifest results/story_level/data/split_manifest.csv --output /tmp/screen-story-trends
```

See [the saved comparison](results/story_level/temporal/README.md) for
findings and limitations. The original results in `results/temporal/` remain
unchanged.

