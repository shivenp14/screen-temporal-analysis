# Issue #7 verification and submission status

Verified for Collin Vo on December 13, 2026 (America/New_York).

**Presentation follow-up:** Collin subsequently requested a read-only slide/results
check and deferred report writing and final packaging until after the presentation.
See [the slide audit](slide-audit.md): the live deck's main metrics match, but slides
5–9 still contain stale captions or notes. No report or slide edits were made.

**Status: computational verification completed; final submission blocked by the
unfinished report.** The existing midterm report is preserved unchanged at Collin's
request. Slides and presentation work are excluded per Collin's clarification.
No final submission or team approval is claimed, and issue #7 must remain open.

## Source and environment

- Fresh Git clone of project commit `9ce5d3650f3e93e68de48c7efed41882be2026f8`,
  after PRs #5 and #8 merged. Issue #6 is closed.
- Clean SCREEN dataset checkout at `246d3d365d5898f6fdf5240264215e49b082d743`.
- Fresh Python 3.12.16 environment with all documented dependency pins installed.
  NumPy 2.5.4, scikit-learn 1.9.1, SciPy 1.18.1, joblib 1.6.0.
- Full installed dependency snapshot: `requirements-verification.txt`.
- Reproduction entry point: `python scripts/verify_submission.py`.

## Results verified

All 29 project tests passed. Preprocessing retains 758 article/platform records,
614 distinct texts, and 364 duplicate groups. Splits contain 310 training,
104 validation, 105 test, and 239 review-reserved records. The split-manifest
SHA-256 is `1b397d043ac084e8fa0a78b1c5ae86c5162f718da379d1c5e8cc9500913a822b`.

The committed model scores are reproduced with the CPU setting described below:

| Test model | n | Accuracy | Macro-F1 |
|---|---:|---:|---:|
| Training-majority baseline | 105 | 75.24% | 0.286 |
| Text only | 105 | 82.86% | 0.739 |
| Text + platform | 105 | 84.76% | 0.768 |

All validation/test metrics and prediction labels match the committed story-level
reference. Positive test support is 11; the text-only model misses 3 and the
platform-aware model misses 2. These scores measure agreement with intermediate
source labels, not independently adjudicated human-gold labels.

Both monthly and quarterly article count tables match. Both story comparison CSVs
and both story comparison SVGs match after line-ending normalization. The analysis
counts 439 story/platform observations (247 YouTube, 192 Snapchat), not 439 globally
distinct stories. Snapchat's story-level Q3 Negative share is 16/26 = 61.5%
(62% rounded), and its Q1-to-Q4 decline is 99/104 minus 21/34 = 33.4 percentage
points (33 rounded). The late-year Neutral majority disappears under story counting.
YouTube's quarterly pattern remains. Temporal summaries use source labels across
all accepted records, including reserved records; they are not model predictions.

Topic exploration uses 261 distinct training texts. Keyword candidate counts are
Policy/Lawsuits/Bans 161, School/Education 149, and Addiction/Overuse 134. These are
overlapping keyword cues, not annotated topic prevalence. No supervised topic F1
is available. The old `results/topics/` files describe the historical split;
the package's verification evidence contains the current rerun.

## Reproduction finding and resolution

The first run with default CPU optimizations gave text-only test accuracy 83.81%
and macro-F1 0.747. A second independent process repeated those results. Exactly
one label differed from the committed predictions:

`snapchat|105|UK could follow Australia in banning social media for young teenagers`

The reference is Negative. The committed text-only prediction is Neutral; the
default local run predicts Negative. The two leading probabilities are close:
committed Negative 0.438237 / Neutral 0.439131, local Negative 0.440528 /
Neutral 0.436722. Platform-aware and majority metrics did not change.

Setting `NPY_DISABLE_CPU_FEATURES=X86_V3` before loading NumPy reproduces every
committed validation/test metric. The wrapper applies this setting to all child
processes. This is an observed CPU-dispatch portability issue; the precise
internal numerical operation responsible has not been established. No data,
labels, split rules, model hyperparameters, or reference scores were changed.
Other hardware/operating systems should run the checks rather than assume equality.

Windows text output uses CRLF. The generated dataset's exact byte hash is
`99cfad4c00be6b97b11e7a5ccb7cfe154582f4cd21485b43fc0b1fcbac014fbd`;
normalizing CRLF to LF yields the committed
`7d629f0dcb9956ae217195310ed1432ece0eaaabd1d49c04b927ebc0c29d0a00`.
The review-manifest hash difference is also fully explained by line endings.
The pipeline validates each run's own exact hashes; comparison normalization
does not bypass input integrity checks.

## Report reconciliation and remaining work

The repository has no final report or release. `reports/midterm/report.md` explicitly
calls itself an incomplete working draft and says baseline/temporal work is pending.
The individual midterm contributions also retain older splits and model scores.
They are historical documents, not final results. Collin requested that the report
be preserved and flagged as unfinished rather than replaced.

Before submission, the team must finish the report using the verified results above,
apply the actual course format, and confirm the final submission requirements.
Slides were not reviewed or modified in this task. Final report/slide alignment and
team sign-off therefore remain outstanding. Do not close issue #7 solely because
the code and package checks pass.

## Package contents and verification

The submission candidate includes the existing report and historical contributions,
tracked project code and reference results, this verification note, the verifier,
dependency versions, and a local Git bundle of the pinned SCREEN source including
its MIT license. It excludes virtual environments, unrelated homework, credentials,
and machine-specific model binaries. The models are regenerated by the pipeline.

`PACKAGE-MANIFEST.json` records every packaged file's SHA-256 and size.
`verification-evidence/` contains logs, metrics, tables, figures, and machine-readable
checks from the fresh checkout. The ZIP is then extracted into a separate directory,
the SCREEN clone restored only from the included bundle, and the complete pipeline
rerun there. The external `package-verification.json` records the extraction and
rerun outcome against the packaged references. A successful computational rerun
does not make the unfinished report submission-ready.
