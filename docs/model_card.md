# Model Card

## Models
1. **Category:** TF-IDF (uni+bigrams) + Multinomial Naive Bayes.
2. **Salary:** ridge regression + split-conformal 90% intervals.
3. **Fake detection:** logistic regression on 14 red-flag features.
4. **Forecast:** backtest-selected among seasonal-naive, Holt-Winters,
   autoregressive ridge.
5. **Dedup:** rule-weighted entity resolution with evidence output.
All implemented from scratch in stdlib Python; hyperparameters in
`config/default.json`.

## Intended use
Decision support with human review: routing postings, surfacing likely
duplicates/fakes with evidence, and communicating salary uncertainty.
Not intended for automated rejection of candidates or employers.

## Evaluation
Held-out labeled fictional data (see `docs/results.md`): category
accuracy 1.00, skill F1 0.97, salary R² 0.92 with 0.891 conformal
coverage at a 0.90 target, fake ROC-AUC 1.00, dedup pairwise F1 0.79,
forecast backtest MAE 2.55 postings/day. Saturated scores reflect
template separability, not real-world skill.

## Fairness considerations
Slice metrics by remote/region/seniority/source are reported every run.
No protected attributes are inferred or used as features. Salary features
exclude anything about a person; they describe the posting only.
Fake-detection output is a probability plus named flags for a human
moderator, never an automated accusation.

## Limitations
- Trained and measured only on fictional template data.
- Conformal coverage assumes exchangeability; board/season shift breaks it.
- Dedup precision (0.65) means some distinct same-employer roles merge.
- Forecast intervals are approximate (backtest-MAE based), not conformal.
- Skill taxonomy covers 24 skills; absence of a skill means "not in
  taxonomy or not phrased as an alias," not "not required."
