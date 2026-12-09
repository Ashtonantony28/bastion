"""Model risk management (M11): inventory schema, grading, report currency."""

from __future__ import annotations

import json
from datetime import date

import pytest

from bastion.mrm import inventory, report
from bastion.mrm.validators import VALIDATORS


def test_inventory_loads_and_every_model_has_a_validator():
    entries = inventory.load()
    assert {e.id for e in entries} == set(VALIDATORS)
    assert all(e.doc["limitations"] for e in entries)


def test_schema_problems_are_reported(tmp_path):
    (tmp_path / "x.yaml").write_text("id: y\nname: n\n")
    with pytest.raises(ValueError, match="missing field 'pillar'"):
        inventory.load(tmp_path)


def test_code_hash_tracks_source(tmp_path):
    (tmp_path / "m.py").write_text("a = 1\n")
    e = inventory.ModelEntry("m", {"source_files": ["m.py"]})
    h1 = e.code_hash(tmp_path)
    (tmp_path / "m.py").write_text("a = 2\n")
    assert e.code_hash(tmp_path) != h1


def test_grade_directions():
    assert report.grade(0.9, 0.8, 0.7) == "PASS"
    assert report.grade(0.75, 0.8, 0.7) == "WARN"
    assert report.grade(0.6, 0.8, 0.7) == "FAIL"
    assert report.grade(0.05, 0.1, 0.25, higher_is_better=False) == "PASS"
    assert report.grade(0.3, 0.1, 0.25, higher_is_better=False) == "FAIL"


def test_check_rejects_unknown_category_and_status():
    with pytest.raises(ValueError):
        report.Check("vibes", "x", "1", "-", "PASS")
    with pytest.raises(ValueError):
        report.Check("calibration", "x", "1", "-", "MAYBE")


def test_rating_is_worst_status():
    e = inventory.load()[0]
    v = report.Validation(e)
    v.add("calibration", "a", "1", "-", "PASS")
    assert v.rating == "satisfactory"
    v.add("stability", "b", "1", "-", "WARN")
    assert v.rating == "satisfactory with findings"
    v.add("stability", "c", "1", "-", "FAIL")
    assert v.rating == "flagged for review"


def test_currency_problems(tmp_path):
    e = inventory.load()[0]
    assert "no validation report" in report.currency_problems([e], date(2027, 1, 1), tmp_path)[0]
    meta = {"code_hash": e.code_hash(), "next_review": "2027-06-30"}
    (tmp_path / f"{e.id}.json").write_text(json.dumps(meta))
    (tmp_path / f"{e.id}.md").write_text("# r\n")
    assert report.currency_problems([e], date(2027, 1, 1), tmp_path) == []
    assert "overdue" in report.currency_problems([e], date(2027, 7, 1), tmp_path)[0]
    (tmp_path / f"{e.id}.json").write_text(json.dumps({**meta, "code_hash": "0" * 64}))
    assert "code changed" in report.currency_problems([e], date(2027, 1, 1), tmp_path)[0]


def test_committed_reports_are_current():
    # the same gate CI runs as `bastion mrm check`
    assert report.currency_problems(inventory.load(), date.today()) == []
