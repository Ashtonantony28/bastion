# 0010: Model validation reports generated from code, with a CI currency gate

- **Status:** Accepted
- **Date:** 2026-12-08
- **Milestone:** M11

## Context
SR 11-7 expects an inventory, documented validation and revalidation after material change.
Hand-written validation documents drift from the code. Results here come from public data that
CI cannot download, so CI cannot rerun the validations.

## Decision
- One YAML per model in `src/bastion/mrm/inventory/` with a fixed schema (purpose, use, tier,
  champion, challenger, source files, inputs, limitations, compensating controls, review cycle).
- One validator per model in `bastion.mrm.validators` reruns the evidence from the lakehouse and
  grades each check against thresholds fixed in code. Ratings: satisfactory, satisfactory with
  findings, flagged for review. A challenger is graded for information only.
- Each report records the sha256 of the model's source files. `bastion mrm check` (run in CI)
  fails if a model has no report, its code changed since validation, or its review is overdue.
- Stage 1 covers the five models built so far. Credit, fraud/AML and the HMDA fair-lending
  analysis join when M1-M3 and M9-M10 land.

## Consequences
- Changing a model's code requires rerunning `bastion validate <id>` with real data before CI
  passes. This is intended.
- The gate is date-dependent: an untouched repo goes red when a review falls due.
- Validators live outside the hashed source files, so editing a threshold does not invalidate the
  report. Thresholds are therefore reviewed in PRs.
