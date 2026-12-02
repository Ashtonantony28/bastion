# 0009: Top-down stress test before the loan-level credit models exist

- **Status:** Accepted
- **Date:** 2026-12-02
- **Milestone:** M8

## Context
The plan sequences M8 after M3, so losses come from loan-level PD/LGD models. M1-M3 are blocked on
data access (Kaggle, Freddie Mac), while every other M8 input (Fed scenarios, charge-off history,
bank Call Reports, the M6 NII model) is public.

## Decision
- Build M8 in two stages. Stage 1 (now) is top-down. Portfolio net charge-off satellites are fitted
  on FRED all-bank charge-off rates and the Fed's own historic scenario variables, scaled per
  bank by its 2025 loss experience relative to the industry on its loan mix.
- Satellites use an AR(1) term plus a priori drivers with expected signs. Wrong-signed drivers
  are dropped. The fit window excludes 2020Q2-2021Q4.
- The projection engine (allowance, PPNR, tax, CET1, SCB, reverse stress) takes portfolio loss
  rates as an input, so stage 2 can swap in M3's loan-level losses without changing it.

## Consequences
- Results are labelled top-down. Trading, counterparty and operational losses, fee declines and
  dividends are absent, so capital declines are understated. This is stated in the report.
- The 2008 back-test shows residential losses are badly underpredicted by a model fitted on
  pre-2007 data. Stage 2 must report the same back-test for comparison.
