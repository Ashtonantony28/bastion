"""Model inventory: one YAML per model in `inventory/`, checked against a fixed schema.

A model's *code hash* is the sha256 over its listed source files. A validation report records the
hash it was produced against, so any change to a model's code makes its report stale until the
validation is re-run (modelled on SR 11-7's expectation that material changes are validated).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import yaml

from bastion import paths

INVENTORY_DIR = Path(__file__).resolve().parent / "inventory"
REQUIRED = (
    "id", "name", "pillar", "tier", "owner", "purpose", "use", "champion", "challenger",
    "source_files", "inputs", "outputs", "adr", "review_cycle_days", "limitations",
    "compensating_controls",
)  # fmt: skip
PILLARS = ("credit", "market", "alm", "ews", "stress", "fincrime")
TIERS = (1, 2, 3)


@dataclass(frozen=True)
class ModelEntry:
    id: str
    doc: dict

    @property
    def tier(self) -> int:
        return int(self.doc["tier"])

    @property
    def review_cycle_days(self) -> int:
        return int(self.doc["review_cycle_days"])

    def code_hash(self, root: Path = paths.REPO_ROOT) -> str:
        h = hashlib.sha256()
        for rel in sorted(self.doc["source_files"]):
            h.update(rel.encode())
            h.update(b"\0")
            h.update((root / rel).read_bytes())
        return h.hexdigest()


def problems(doc: dict, filename: str, root: Path = paths.REPO_ROOT) -> list[str]:
    out = [f"{filename}: missing field '{k}'" for k in REQUIRED if k not in doc]
    if out:
        return out
    if f"{doc['id']}.yaml" != filename:
        out.append(f"{filename}: id '{doc['id']}' must match the file name")
    if doc["pillar"] not in PILLARS:
        out.append(f"{filename}: pillar '{doc['pillar']}' not in {PILLARS}")
    if doc["tier"] not in TIERS:
        out.append(f"{filename}: tier must be one of {TIERS}")
    for rel in doc["source_files"]:
        if not (root / rel).is_file():
            out.append(f"{filename}: source file {rel} does not exist")
    if not doc["limitations"]:
        out.append(f"{filename}: at least one limitation is required (CLAUDE.md directive 8)")
    return out


def load(directory: Path = INVENTORY_DIR) -> list[ModelEntry]:
    entries, errs = [], []
    for f in sorted(directory.glob("*.yaml")):
        doc = yaml.safe_load(f.read_text())
        errs += problems(doc, f.name)
        entries.append(ModelEntry(str(doc.get("id", f.stem)), doc))
    if errs:
        raise ValueError("invalid model inventory:\n" + "\n".join(errs))
    return entries
