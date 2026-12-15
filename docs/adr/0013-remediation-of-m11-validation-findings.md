# 0013: Remediation of the M11 validation findings (EWS calibration and refresh, stress evidence)

- **Status:** Accepted
- **Date:** 2026-12-15
- **Milestone:** M11 (stage 1 follow-up)

## Context
M11 flagged two models for review. The early-warning model's scores were uncalibrated (balanced
class weights; Hosmer-Lemeshow p = 0), its score distribution had drifted since its 2006-2019
training window (PSI 0.12), and one feature had shifted far outside training (unrealised
gains / Tier 1, CSI 2.2, after the 2022 rate rise). The stress satellites missed the 2008
back-test for residential (-85%) and C&I (+79%) after being fitted only to 1991-2006.

These thresholds were set before results were seen (ADR 0010). Remediation must not turn into
tuning a model specification to pass the back-test that found the problem.

## Decision
Early-warning model:
- Add a prior-corrected PD (King and Zeng 2001): the balanced-weight odds are multiplied back by
  pi / (1 - pi), the training failure rate. No new parameter is fitted, so the crisis-tail test
  remains out-of-time. Calibration is now graded (Hosmer-Lemeshow and mean PD vs observed).
- Score current filings with a production refresh trained on 2006-2024, every quarter whose
  four-quarter label is fully observed. The out-of-time evidence still comes from the crisis and
  2023 splits; the refresh is only used for the watchlist.
- The unrealised-gains CSI stays a FAIL. It is a real shift in bank balance sheets, not a
  modelling error, and the feature is the one that ranked SVB-type risk in 2023. It stays
  visible until a feature transform or a longer post-2022 history resolves it.

Stress satellites:
- Keep the specification. Fitting log spreads for C&I narrowed the 2008 error from +79% to +58%,
  but that choice would have been made after seeing the back-test, so it is not adopted.
- Add evidence instead of tuning: a second out-of-time back-test on the 2001 recession (fit to
  1999), graded on relative error or, for low-loss portfolios, absolute error (0.25pp / 0.5pp);
  an informational check showing how far the 2008 path lay outside the pre-2007 training range
  (house prices fell 18% against a training minimum of -1%); and a graded check that the Fed 2026
  severely adverse drivers sit inside the full training range (only house prices exceed it, by 6%
  of the range).

## Alternatives considered
Platt or isotonic recalibration (fits new parameters; would need a further held-out window with
enough failures, which 2010-2012 does not leave); re-specifying the satellites with nonlinear
house-price terms (not identifiable from 1991-2006, which has no national house-price decline);
accepting the findings by management sign-off (not ours to grant).

## Consequences
The early-warning model can now report PDs, and its remaining finding is a documented data shift.
The stress model stays flagged: a time-series satellite fitted before 2007 could not have
foreseen a housing bust that had no precedent in its sample. That limitation is now quantified.
Its production use (fitted through 2025) is inside its training range except for a small house-price tail.
