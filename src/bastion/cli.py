"""`bastion` command line: ingest, fixtures, build."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

from bastion import paths


def _cmd_ingest(args: argparse.Namespace) -> int:
    from bastion.ingest.base import HttpClient, Pins, materialise
    from bastion.ingest.registry import CORE, SOURCES

    names = CORE if args.source == "core" else [s.strip() for s in args.source.split(",")]
    unknown = [n for n in names if n not in SOURCES]
    if unknown:
        print(f"unknown source(s): {unknown}; known: {sorted(SOURCES)}", file=sys.stderr)
        return 2
    quarters = [q.strip() for q in args.quarters.split(",")] if args.quarters else []
    client = HttpClient()
    pins = Pins.load()
    raw = paths.raw_root()
    for name in names:
        items = SOURCES[name](client, quarters)
        for res in materialise(items, raw, pins, pin=args.pin, allow_drift=args.allow_drift):
            print(f"{res.status:13s} {res.nbytes:>12,d}  {res.sha256[:16]}  {res.relpath}")
    return 0


def _cmd_fixtures(args: argparse.Namespace) -> int:
    from bastion import fixtures

    if args.check:
        diffs = fixtures.check(paths.FIXTURE_RAW)
        if diffs:
            print("fixtures differ from their generator:", *diffs, sep="\n  ", file=sys.stderr)
            return 1
        print("fixtures match generator")
        return 0
    for rel in fixtures.write_all(paths.FIXTURE_RAW):
        print("wrote", rel)
    return 0


def run_dbt(target: str, command: str = "build", extra: list[str] | None = None) -> bool:
    from dbt.cli.main import dbtRunner

    raw = paths.FIXTURE_RAW if target == "ci" else paths.raw_root()
    db = paths.warehouse_path(target)
    db.parent.mkdir(parents=True, exist_ok=True)
    os.environ["BASTION_DUCKDB_PATH"] = str(db)
    cli_args = [
        command,
        "--project-dir", str(paths.TRANSFORM_DIR),
        "--profiles-dir", str(paths.TRANSFORM_DIR),
        "--target", target,
        "--vars", f"{{raw_root: '{raw.as_posix()}'}}",
        *(extra or []),
    ]  # fmt: skip
    res = dbtRunner().invoke(cli_args)
    return bool(res.success)


def _cmd_build(args: argparse.Namespace) -> int:
    return 0 if run_dbt(args.target, extra=args.dbt_args) else 1


def _cmd_report(args: argparse.Namespace) -> int:
    from bastion.reports import alm, ccr, desk, ews, market, stress, svb

    if args.name == "desk":
        print("wrote", desk.build(Path(args.log) if args.log else None))
        return 0
    if args.name == "alm":
        print("wrote", alm.build())
        return 0
    if args.name == "market":
        print("wrote", market.build())
    if args.name == "ccr":
        print("wrote", ccr.build())
    if args.name == "stress":
        print("wrote", stress.build())
        return 0
    note = ""
    if args.name in ("ews", "m7"):
        out, note = ews.build()
        print("wrote", out)
    if args.name in ("svb", "m7"):
        print("wrote", svb.build(ews_note=note))
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    from datetime import date

    from bastion.mrm import inventory, report
    from bastion.mrm.validators import VALIDATORS

    entries = inventory.load()
    chosen = [e for e in entries if args.model in ("all", e.id)]
    if not chosen:
        print(f"unknown model {args.model}; inventory: {', '.join(e.id for e in entries)}")
        return 2
    for e in chosen:
        if e.id not in VALIDATORS:
            print(f"{e.id}: no validator registered")
            return 1
        v = VALIDATORS[e.id](e)
        md, _ = report.write(v, date.fromisoformat(args.date) if args.date else date.today())
        print(f"wrote {md} ({v.rating})")
    report.write_index(entries)
    return 0


def _cmd_mrm(args: argparse.Namespace) -> int:
    from datetime import date

    from bastion.mrm import inventory, report
    from bastion.mrm.validators import VALIDATORS

    entries = inventory.load()
    missing = [e.id for e in entries if e.id not in VALIDATORS]
    probs = report.currency_problems(entries, date.today()) + [
        f"{m}: no validator registered" for m in missing
    ]
    for p in probs:
        print("FAIL", p)
    if not probs:
        print(f"all {len(entries)} inventory models have current validation reports")
    return 1 if probs else 0


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("bastion.api.app:app", host=args.host, port=args.port)
    return 0


def _cmd_dashboard(args: argparse.Namespace) -> int:
    from bastion.api import dashboard

    if args.action == "refresh":
        print(f"wrote {dashboard.refresh()}")
    else:
        print(f"wrote {dashboard.build()}")
    return 0


def _cmd_cro_pack(args: argparse.Namespace) -> int:
    from bastion.api import cro_pack

    for p in cro_pack.build(pdf=args.pdf):
        print(f"wrote {p}")
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(prog="bastion")
    sub = p.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("ingest", help="download public data into $BASTION_DATA/raw")
    pi.add_argument("--source", default="core", help="comma list of sources, or 'core'")
    pi.add_argument("--quarters", default="", help="report dates for fdic-quarter, YYYYMMDD,...")
    pi.add_argument("--pin", action="store_true", help="record checksums in ingest/pins.json")
    pi.add_argument(
        "--allow-drift", action="store_true", help="warn instead of failing on pin drift"
    )
    pi.set_defaults(func=_cmd_ingest)

    pf = sub.add_parser("fixtures", help="regenerate synthetic CI fixtures")
    pf.add_argument("--check", action="store_true", help="verify committed fixtures are current")
    pf.set_defaults(func=_cmd_fixtures)

    pb = sub.add_parser("build", help="dbt build the lakehouse")
    pb.add_argument("--target", choices=["ci", "dev"], default="dev")
    pb.add_argument("dbt_args", nargs=argparse.REMAINDER, help="extra args passed to dbt")
    pb.set_defaults(func=_cmd_build)

    pr = sub.add_parser("report", help="regenerate a results document under docs/results")
    pr.add_argument(
        "name",
        choices=["svb", "ews", "m7", "alm", "market", "ccr", "stress", "desk"],
        help="m7 = ews then svb (svb cites ews); desk = Tickforge paper log",
    )
    pr.add_argument("--log", default="", help="desk: Tickforge paper.log (default: newest)")
    pr.set_defaults(func=_cmd_report)

    pv = sub.add_parser("validate", help="run model validation and write docs/validation reports")
    pv.add_argument("model", help="inventory model id, or 'all'")
    pv.add_argument("--date", default="", help="validation date YYYY-MM-DD (default today)")
    pv.set_defaults(func=_cmd_validate)

    pm = sub.add_parser("mrm", help="model risk management checks")
    pm.add_argument("action", choices=["check"], help="check: every model has a current report")
    pm.set_defaults(func=_cmd_mrm)

    ps = sub.add_parser("serve", help="run the risk API (OpenAPI docs at /docs)")
    ps.add_argument("--host", default="127.0.0.1")
    ps.add_argument("--port", type=int, default=8000)
    ps.set_defaults(func=_cmd_serve)

    pd_ = sub.add_parser("dashboard", help="risk dashboard")
    pd_.add_argument(
        "action",
        choices=["refresh", "build"],
        help="refresh: recompute docs/dashboard/data.json from the dev lakehouse; build: render site/",
    )
    pd_.set_defaults(func=_cmd_dashboard)

    pc = sub.add_parser("cro-pack", help="write the CRO pack under docs/cro-pack")
    pc.add_argument("--pdf", action="store_true", help="also print a PDF with headless Chrome")
    pc.set_defaults(func=_cmd_cro_pack)

    args = p.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
