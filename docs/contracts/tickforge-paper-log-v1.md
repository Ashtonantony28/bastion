# Contract: `tickforge-paper-log/1`

Producer: Tickforge `python -m tickforge.paper run|replay` (`paper.log` in the run directory).
Consumer: Bastion `bastion.market.desk` (`bastion report desk`, dashboard, CRO pack). ADR 0012.

## Line format
One JSON object per line, UTF-8, no blank lines:

```json
{"h": "<sha256 hex>", "prev": "<previous h>", "b": "<event body as a JSON string>"}
```

- `prev` of the first line is 64 zeros; every later `prev` equals the previous line's `h`.
- `h = sha256(prev + b)` over the UTF-8 bytes. The body string is compact
  (`separators=(",", ":")`) with sorted keys.

## Events (`b`)

| ev | fields | meaning |
|---|---|---|
| `quote` | `t, side, px` | a resting paper quote placed or moved |
| `cancel` | `t, side, why` | quote withdrawn (`why`: e.g. `limit`) |
| `fill` | `t, side, px, qty, why, pos` (+ `mid`) | simulated fill; `pos` is the position after it |
| `mark` | `t, pos, equity, fees, fills, mid, sigma` | one-minute mark |

Units: `t` is the feed record's timestamp in nanoseconds since the Unix epoch (UTC); `px` is USDT
per BTC times 1e8; `qty` and `pos` are BTC times 1e8; `side` is `B` or `S`; `mid`, `equity`,
`fees` are USDT; `sigma` is Tickforge's EWMA mid volatility (USDT per square-root second).

## Consumer rules
A broken hash link, an unknown `ev`, a missing field, timestamps going backwards, or a fill whose
`pos` differs from the position replayed from fills is a contract error and stops processing.
Unknown extra fields are ignored. A change to field meaning or units bumps the version.
