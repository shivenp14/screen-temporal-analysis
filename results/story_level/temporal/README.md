# 2024 sentiment trends: sensitivity to repeated story versions

## Method

Use the 758 accepted intermediate article/platform records from PR #5's
[split manifest](../data/split_manifest.csv), including all 239 review-reserved
records. All have valid 2024 dates. Compare the existing article-version counts
(after exact-text deduplication within platform) with the earliest dated version
per (platform, duplicate_group), breaking date ties by doc_id. Select before
monthly or quarterly aggregation; retain that version's source sentiment label
(Mixed mapped to Neutral). A story on both platforms can count on each platform.
The 443 story/platform observations are not 443 distinct stories globally.

| Platform | Article versions | Story/platform observations | Reduction |
|---|---:|---:|---:|
| YouTube | 417 | 248 | 40.5% |
| Snapchat | 341 | 195 | 42.8% |
| Total | 758 | 443 | 41.6% |

The saved article counts and denominators agree with every row of the original
monthly and quarterly CSVs (72 monthly and 24 quarterly rows).

## Results

| Platform | Quarter | Negative: articles | Negative: stories | Article n | Story n |
|---|---|---:|---:|---:|---:|
| YouTube | Q1 | 82.9% | 77.2% | 181 | 114 |
| YouTube | Q2 | 47.4% | 44.8% | 38 | 29 |
| YouTube | Q3 | 65.4% | 61.5% | 78 | 39 |
| YouTube | Q4 | 55.0% | 48.5% | 120 | 66 |
| Snapchat | Q1 | 96.7% | 95.3% | 183 | 106 |
| Snapchat | Q2 | 80.0% | 78.6% | 35 | 28 |
| Snapchat | Q3 | 43.5% | 63.0% | 62 | 27 |
| Snapchat | Q4 | 41.0% | 61.8% | 61 | 34 |

**What holds:** Negative is YouTube's largest quarterly class under both
methods. Its negative share falls from Q1 to Q2, rebounds in Q3, then falls in
Q4. It is a plurality rather than a majority in story-level Q2 and Q4.
Snapchat's negative share falls from Q1 to Q4, and no positive source labels
appear for Snapchat in either analysis. February is particularly negative
on both platforms under either method (YouTube: 117/129 articles vs. 61/71
stories; Snapchat: 114/117 vs. 60/62).

**What changes:** Snapchat's apparent neutral majority in Q3 and Q4 disappears.
Negative becomes the majority in both quarters (63.0% and 61.8%, up 19.4 and
20.8 percentage points). In YouTube August, negative changes from 11/27
(40.7%) to 9/14 (64.3%) while neutral falls from 13/27 (48.1%) to 2/14 (14.3%).
YouTube's Q3 positive share rises from 9/78 (11.5%) to 9/39 (23.1%).
These are sensitivity findings, not evidence that repeated coverage is
necessarily invalid or that changes are statistically significant.

Monthly bins can be small (e.g. Snapchat August has two stories and December
also has two). Interpret quarterly summaries as the more stable descriptive
view, not as causal or population-level estimates. These are intermediate
source annotations, not model predictions or the final 1,492-row corpus.

## Outputs and presentation handoff

- [Monthly comparison table](month_comparison.csv) and [plot](month_comparison.svg)
- [Quarterly comparison table](quarter_comparison.csv) and [plot](quarter_comparison.svg)

Suggested presentation wording: "We repeated the analysis counting each story
once per platform. The 758 article versions became 443 story/platform
observations. YouTube's quarterly pattern remained, but Snapchat's late-year
neutral majority did not survive deduplication. The overall negative decline
remained on Snapchat. Repeated story versions materially influence some
sentiment percentages."

The committed tables and figures were calculated directly from PR #5's saved
manifest using an independent implementation of the same counting rules.
The original article-level counts were cross-checked. A fresh Python run and
test execution still need verification; see the repository README and issue #7.
