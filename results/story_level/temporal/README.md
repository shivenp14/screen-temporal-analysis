# 2024 sentiment trends: sensitivity to repeated story versions

## Method

Use the 758 accepted intermediate article/platform records from PR #5's
[updated split manifest](../data/split_manifest.csv), including all 239 review-reserved
records. All have valid 2024 dates. The grouping includes the three manually verified
pairs added in commit fdd2495. Compare article-version counts (after exact-text
deduplication within platform) with the earliest dated version per
(platform, duplicate_group), breaking date ties by doc_id before monthly or quarterly
aggregation. Retain that version's source sentiment label (Mixed mapped to Neutral).
A story on both platforms can count on each platform. The 439 story/platform
observations are not 439 distinct stories globally.

| Platform | Article versions | Story/platform observations | Reduction |
|---|---:|---:|---:|
| YouTube | 417 | 247 | 40.8% |
| Snapchat | 341 | 192 | 43.7% |
| Total | 758 | 439 | 42.1% |

All 96 original monthly and quarterly article counts and denominators match.

## Results

| Platform | Quarter | Negative: articles | Negative: stories | Article n | Story n |
|---|---|---:|---:|---:|---:|
| YouTube | Q1 | 82.9% | 77.0% | 181 | 113 |
| YouTube | Q2 | 47.4% | 44.8% | 38 | 29 |
| YouTube | Q3 | 65.4% | 61.5% | 78 | 39 |
| YouTube | Q4 | 55.0% | 48.5% | 120 | 66 |
| Snapchat | Q1 | 96.7% | 95.2% | 183 | 104 |
| Snapchat | Q2 | 80.0% | 78.6% | 35 | 28 |
| Snapchat | Q3 | 43.5% | 61.5% | 62 | 26 |
| Snapchat | Q4 | 41.0% | 61.8% | 61 | 34 |

**What holds:** Negative is YouTube's largest quarterly class under both methods.
Its negative share falls from Q1 to Q2, rebounds in Q3, then falls in Q4; it
is a plurality rather than a majority in story-level Q2 and Q4. Snapchat's
negative share falls from Q1 to Q4; no positive source labels appear for Snapchat.
February is particularly negative on both platforms (YouTube:
117/129 articles vs. 60/70 stories;
Snapchat: 114/117 vs. 59/61).

**What changes:** Snapchat's apparent neutral majority in Q3 and Q4 disappears.
Negative becomes the majority in both quarters (61.5% and
61.8%, up 18.0 and 20.8 percentage points).
In YouTube August, negative changes from 11/27
(40.7%) to 9/14 (64.3%)
while neutral falls from 48.1% to 14.3%.
YouTube's Q3 positive share rises from 11.5% to 23.1%.

Monthly bins can be small (Snapchat August and December each have two stories).
These are descriptive sensitivity findings, not causal or population-level
estimates, statistical significance tests, or model predictions. The grouping
is heuristic with reviewed exceptions; residual duplicates may remain. The
data are accepted intermediate source annotations, not the final 1,492-row corpus.

## Outputs and presentation handoff

- [Monthly comparison table](month_comparison.csv) and [plot](month_comparison.svg)
- [Quarterly comparison table](quarter_comparison.csv) and [plot](quarter_comparison.svg)

Suggested wording: "We repeated the analysis counting each identified story
once per platform. The 758 article versions became 439 story/platform
observations. YouTube's quarterly pattern remained, but Snapchat's late-year
neutral majority did not survive deduplication. The decline in Snapchat's
negative share shrank from 55.7 to
33.4 percentage points."

The committed tables and figures were computed directly from PR #5's revised
manifest using an independent implementation of the counting rules. All 96 original
article-level counts and denominators were cross-checked. For PR #8 verification,
the exact committed Python analysis, dependency module, and five new tests were
copied into a local environment and their Git blob hashes verified. All five tests
passed. Both the CSV and JSONL CLI paths were executed on a lossless projection of
the 758 manifest records (article IDs replaced by their sorted ranks and group IDs
by unique codes; dates, labels, platforms, and split membership preserved). All
four regenerated CSV/SVG files matched the committed Git blob hashes exactly.
The full pinned-dependency fresh-checkout pipeline and submission packaging
remain the responsibility of issue #7.
