# Methodology: how evalwatch decides a change is real

Evaluator scores are bounded, often skewed and sometimes binary (pass/fail), so evalwatch uses methods
that do not assume a normal distribution, and switches to the normal approximation only where the
central limit theorem makes it safe.

## Confidence intervals

Every mean shown on the dashboard has a **percentile bootstrap** 95% confidence interval: resample the
scores with replacement 1,000 to 2,000 times, take the mean of each resample, and read the 2.5th and
97.5th percentiles. It is seeded, so the same data always gives the same interval.

## Comparing two versions

| Situation | Test | Why |
|---|---|---|
| Offline runs on the same test set | **Paired** sign-flip permutation test on per-case differences | Case difficulty cancels out, so small real changes are detected with few cases |
| Production traffic, fewer than 200 answers on a side | Unpaired permutation test | No distribution assumptions |
| Production traffic, 200+ answers on both sides | Welch's unequal-variance test (normal approximation) | Same answer as the permutation test at this size, far faster; a test checks they agree |

The confidence interval of the change always comes from the bootstrap.

## Many metrics at once

Testing 13 metrics at a 5% level gives about a 49% chance that at least one looks "significant" by luck.
evalwatch applies **Holm-Bonferroni** correction across all metrics in a comparison, and also requires the
change to exceed a minimum effect (1 point by default, 3 points for alerts). Both must hold before a metric
is marked `regressed` or `improved`.

A change that is significant on its own but not after the correction is marked `possible_regression` or
`possible_improvement`: worth a look, not proof. With a 38-question test set this is common, and it is the
reason the release gate also protects critical metrics (below).

## The release gate

`evalwatch gate BASELINE CANDIDATE` exits with status 1 when:

* any metric is judged `regressed` by the rules above, or
* a **protected** metric (by default `faithfulness` and `pii_leak`) drops by more than `--max-drop`, even
  if the drop is not yet statistically significant. Some failures are too costly to wait for proof.

## Drift

The **Population Stability Index** compares the distribution of an evaluator's scores in the last 24 hours
with the previous 7 days, using 10 quantile bins of the reference window:

* below 0.10: stable
* 0.10 to 0.25: moderate shift
* above 0.25: significant shift (alert)

Drift can fire before any average moves, for example when a model update makes answers more
"all-or-nothing".

## Anomalies

The daily pass rate is compared with the trailing 7 days using a z-score. A day more than 3 standard
deviations below its recent history raises an alert.

## Known limits

* Lexical evaluators (token F1, ROUGE-L, answer relevance) reward shared words. A correct answer that uses
  different words scores lower. The LLM judge covers meaning; the lexical ones cover cost and speed.
* Faithfulness is a word-support heuristic with a strict rule for numbers. It catches invented figures well
  and paraphrased claims less well.
* The toxicity evaluator is a small, auditable word list, meant to be replaced by a classifier in production.
