# 0012: Tickforge desk contract is the hash-chained paper log, with a shared limits file

- **Status:** Accepted
- **Date:** 2026-12-09
- **Milestone:** M12
- **Supersedes:** 0006

## Context
ADR 0006 planned a versioned Parquet fill-log schema. Tickforge since shipped live paper trading
(its M6, ADR 0011 there) whose decision log is a SHA-256 hash-chained JSON-lines file, replayable
byte-for-byte from the recorded feed. That log is already the audit record of the desk; a second
Parquet export would be a copy that could drift from it.

## Decision
- Repositories stay separate and `quantval` remains the shared statistics package (unchanged
  from 0006).
- The contract is `tickforge-paper-log/1` (`docs/contracts/tickforge-paper-log-v1.md`): the
  `paper.log` lines exactly as Tickforge writes them. Bastion verifies the hash chain, rejects
  unknown events and missing fields, and rebuilds position and cash from the fills; a mismatch
  with the desk's reported position is a contract error.
- Bastion's desk risk is independent of Tickforge's own numbers: one-minute 99% VaR as the larger
  of an inventory VaR (trailing mid returns times the larger of opening and trailing intra-minute
  peak inventory) and a desk-P&L VaR (trailing realised P&L, which carries adverse selection);
  Kupiec and Christoffersen back-tests; P&L split into spread capture and inventory revaluation.
- Desk limits live once in `docs/contracts/desk_limits.yaml`, keyed to the contract version.
  Tickforge reading the same file is a follow-up change in that repository.
- Logs are data: they stay under `$BASTION_DATA/tickforge/` and are never committed.

## Alternatives considered
Keep the Parquet plan (a second record to keep in sync with the hash-chained log); read
Tickforge's summary output (would trust the desk's own arithmetic, defeating independent risk).

## Consequences
A change to Tickforge's log fields needs a contract version bump here. The CI tests use seeded
synthetic logs in the exact format; real runs are reported in `docs/results/m12-desk.md`.
