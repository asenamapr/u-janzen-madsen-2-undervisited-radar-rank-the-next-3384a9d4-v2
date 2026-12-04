# Undervisited Radar: ensemble breakout ranker (v2)

Ranks the games in one snapshot most likely to pass 100,000 visits within
the next 30 days. Reads `/input/<id>.in`, writes `/output/<id>.out`
(`{"ranked": [...]}`). Pure Python standard library, deterministic,
~0.05 s per case (cap 2 s).

## Method

Ensemble of three models, rank-averaged with equal weights (1, 1, 1):

1. **Logistic regression** on breakout (game passes 100k in 30 days).
2. **Ridge regression** on log10(30-day future visits) → predicted total.
3. **Decayed geometric extrapolation** of the recent level at the robust
   growth rate.

Per-game features: visit levels (log visits / last / 3-day / 7-day means),
robust log-growth slopes (last-7-days excluding the spike day, full
series, positive-days half ratio) **shrunk toward 0 when few positive
days exist** (factor `npos/(npos+1.5)` — noisy few-point slopes are not
trusted), log-linear fit R², last-day spike ratio (capped at 20),
favourites share, session length, age, days with visits, launch flag and
interactions, the week's platform drift, plus three new features in v2:
`launch_level` (log mean positive daily visits), `need_rate` (log of how
many times the current daily rate must multiply to break out),
`pos_frac` (share of days with visits).

List length follows the expected score under the model's own breakout
probabilities (short lists on quiet weeks, long lists on viral weeks).
A nothing-broke-out gate outputs an empty list when platform drift is
≤ −0.018 and no game looks like a breakout — the only answer that
passes a nothing week.

## Validation (12 public practice snapshots)

- House scorer on all 13 examples: **11/13 passed, mean 0.700**
  (v1: 12/13, 0.717). p01 improves 0.296 → 0.387; p06 drops 0.473 → 0.393.
- Leave-one-week-out (honest per-fold refits): **mean 0.711, worst fold
  0.387** (v1 honest LOSO: 0.696, worst fold 0.296). The gain is
  consistent across two fitters (+0.015 / +0.021) but rests on 2–3 folds
  after ~20 variants tested, so it is a small, possibly noisy edge — v2
  trades a little training fit for a little generalization.
- Baselines for reference: last-day ≈ 0.08, visits ≈ 0.05.

## Changes vs v1

1. Slope shrinkage `npos/(npos+1.5)` applied to `s7r`, `s14`, `halfr`.
2. Three new fitted features: `launch_level`, `need_rate`, `pos_frac`.
3. Weights refit on all 12 practice snapshots (sklearn LR C=0.1,
   Ridge α=0.1) and embedded as constants. Everything else identical
   (ensemble 1/1/1, drift gate −0.018, STRONG_P 0.35, expected-score
   length rule).

## Run

```sh
python3 main.py /input/<id>.in /output/<id>.out
```
