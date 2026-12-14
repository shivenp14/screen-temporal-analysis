# Presentation results audit

Checked the live 13-slide PowerPoint and speaker notes on December 13, 2026
(America/New_York) against the reproduced merged results. This was a read-only
review; no slides or notes were edited. Report writing and final packaging are
deferred until after the presentation, per Collin's instructions. The stated
submission deadline is December 15 at 11:59 p.m.

**Outcome: pipeline verified; slides are not yet fully aligned.** The fresh
checkout and extracted candidate each passed 29 tests and 48 reference checks.
The CPU setting documented in `issue-7.md` is required on the verified machine
to reproduce the committed text-only metrics exactly.

## Required corrections

| Slide | Observed discrepancy | Verified correction |
|---|---|---|
| 5, notes | 311 training records; 104 each for validation and test | 310 training, 104 validation, 105 test; 239 reserved remains correct |
| 6, caption | Adding platform changed none of the test predictions | It changed two predictions, both to the correct label |
| 6, notes | 79/104 negative; both models correct on 88; nine more than majority | 79/105 negative; text only correct on 87, platform-aware on 89; eight and ten more than majority, respectively |
| 7, slide and notes | 5/10 positive test records missed; yoga example presented as a test error | Text only misses 3/11; platform-aware misses 2/11. The yoga article is in validation, not the current test set. Replace the example and remove the old test-set headline-only experiment narrative |
| 8, slide and notes | 264 distinct training texts; policy 166; addiction 144 | 261 texts; policy 161; education 149 (already correct); addiction 134. Update bar lengths if needed, as well as labels and notes |
| 9, notes | 195 Snapchat + 248 YouTube = 443 stories | 192 Snapchat + 247 YouTube = 439 story/platform observations. The visible 439 is already correct |

Suggested slide 6 caption: "Adding platform corrected two test predictions."
Suggested slide 6 notes: "The majority baseline gets 79 of 105 records right.
The text-only model gets 87 right, and the platform-aware model gets 89 right.
Adding platform changes two predictions, both from incorrect to correct."

For a current slide 7 example, use
`youtube|790|YouTube’s new feature for registered health professionals in India to reach people`:
the source label is Positive and both models predict Neutral. Alternatively,
`youtube|1339|How to ‘a.s.k.’ for help on Mental Health Action Day` is Positive;
text only predicts Negative and platform-aware predicts Positive. These are
observed predictions, not explanations of what caused the model decisions.
No headline-only experiment on these replacement examples has been run.

The other corrected platform prediction is
`snapchat|105|UK could follow Australia in banning social media for young teenagers`:
Negative reference, Neutral text-only prediction, Negative platform-aware prediction.

## Checks that match

- Slide 3: 932 accepted rows minus 174 copies = 758 records; 417 YouTube and
  341 Snapchat; 614 distinct texts in notes.
- Slide 4: KVIA is training and Local News 8 is test in the historical manifest;
  both are training in the revised manifest. Under the slide's whitespace-word
  counting convention, 164 of the Local News 8 article's 171 words occur in the
  KVIA article. The revised grouping thresholds described in notes match the code.
- Slide 6 metric table: n=105; majority 75.24% / macro-F1 0.286;
  text only 82.86% / 0.739; platform-aware 84.76% / 0.768.
- Slide 9 visible count: 439, with one earliest representative per platform/story
  chosen before temporal binning and source labels used for both counts.
- Slide 10 displayed quarterly percentages match the reproduced count tables,
  including Snapchat Q3 story share 62% rounded. Q4 comparison is 25/61 article
  records (41%) versus 21/34 story/platform observations (62%).
- Slide 11: October 12/16, November 7/16, December 2/2 negative Snapchat stories;
  the small-sample warning in the notes is appropriate.
- Slide 12 and its notes: Snapchat's decline shrinks from approximately 56 to
  33 percentage points; text only misses 3/11 positive records and platform-aware
  misses 2/11. Both platforms have a smaller negative share in Q4 than Q1.

Slides 1–2 and 13 supply framing, definitions, and acknowledgments rather than
additional benchmark results. The temporal conclusions concern accepted source
labels in the released subset, not causal mental-health effects or predictions.
The topic counts remain overlapping keyword cues, not human-verified prevalence.

## Evidence

- `results/story_level/data/preprocessing.json` and `split_manifest.csv`
- `results/story_level/sentiment/metrics.json` and `predictions.jsonl`
- `results/story_level/temporal/month_comparison.csv` and `quarter_comparison.csv`
- Reproduced `topics/exploration.json` in the verification run and candidate's
  `verification-evidence/topics/` (the old `results/topics/` is historical)
- `results/data/split_manifest.csv` for the slide 4 historical split

This audit records the live deck at review time. Recheck the listed slides and
notes after their owners update them; no full alignment sign-off is claimed yet.
