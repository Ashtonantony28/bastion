# 0011: Risk service, static dashboard and CRO pack over validated model code

- **Status:** Accepted
- **Date:** 2026-12-09
- **Milestone:** M12

## Context
M4 to M8 and M11 produce validated models, but each is reached through a report command. A risk
function consumes risk through three channels: on-demand calculation (a desk asks for the VaR of
a proposed book), a monitoring view (dashboard), and a periodic governance pack for the CRO and
board, scored against a risk appetite. All three must show the same numbers and must not add
unvalidated modelling of their own.

## Decision
- `bastion.api.service` composes the existing model code (market VaR, SA-CCR, IRRBB, stress) and
  adds no new modelling, so the M11 validation reports cover what the service returns.
- `bastion serve` runs a FastAPI app (OpenAPI at `/docs`) with typed request validation. Market
  and bank endpoints read the dev lakehouse read-only; SA-CCR, back-test statistics and the model
  inventory need no data.
- `bastion dashboard refresh` computes headline numbers from the lakehouse into a committed,
  hashed JSON file (`docs/dashboard/data.json`). `bastion dashboard build` renders a
  self-contained static site from that JSON plus the validation reports, so CI builds it without
  downloaded data and publishes it as a build artifact.
- `bastion cro-pack [--pdf]` renders a print-ready pack (executive summary generated from the
  numbers, risk appetite, each pillar, model risk findings, limitations) and prints a PDF with
  headless Chrome.
- A risk appetite statement (`src/bastion/api/risk_appetite.yaml`) scores headline metrics
  green / amber / red. Thresholds are illustrative policy settings fixed before the numbers.

## Alternatives considered
- A server-rendered web app: needs hosting and live data; the static site is reproducible from
  committed files and reviewable in a pull request.
- A BI tool (Superset, Metabase): heavier, and the numbers would be recomputed outside the tested
  Python code.
- Playwright for the PDF: an extra Python dependency with its own browser download; Chrome's
  `--print-to-pdf` does the same with the browser already on CI runners.

## Consequences
Every number in the dashboard and pack traces to a hashed JSON file. Refreshing the JSON is a
reviewed change, like a fixture. The API is a demonstration service: no authentication, no rate
limiting, and stress results are cached per process.
