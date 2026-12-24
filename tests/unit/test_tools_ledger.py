"""Test ``tools/ledger.py status``: a revocation ends the tracking of a file.

Reference: the fixture ledger below, written by hand. The expected lines
follow from the rule in ``show_status``. Exact string comparison, no
tolerance.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location("ledger", ROOT / "tools" / "ledger.py")
assert _SPEC is not None and _SPEC.loader is not None
ledger = importlib.util.module_from_spec(_SPEC)
sys.modules["ledger"] = ledger
_SPEC.loader.exec_module(ledger)


def _fixture(tmp_path: Path, entries: list[dict]) -> None:
    """Write the fixture ledger with sequence numbers."""
    lines = [json.dumps({"seq": k, **e}) for k, e in enumerate(entries, 1)]
    (tmp_path / "ledger.jsonl").write_text("\n".join(lines) + "\n")


def test_revocation_ends_tracking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Make sure that a revoked file leaves the status and others stay."""
    (tmp_path / "a.md").write_text("a")
    (tmp_path / "b.md").write_text("b")
    _fixture(tmp_path, [
        {"type": "adoption", "files": {"a.md": "0" * 64, "b.md": "0" * 64}},
        {"type": "revocation", "files": {"a.md": "0" * 64}},
    ])
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    monkeypatch.setattr(ledger, "LEDGER", tmp_path / "ledger.jsonl")
    ledger.show_status()
    out = capsys.readouterr().out.splitlines()
    assert out == ["b.md: CHANGED since adoption (entry 1)"]


def test_adoption_after_revocation_tracks_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Make sure that a new adoption of a revoked file tracks it again."""
    (tmp_path / "a.md").write_text("a")
    digest = ledger.sha256_file(tmp_path / "a.md")
    _fixture(tmp_path, [
        {"type": "adoption", "files": {"a.md": "0" * 64}},
        {"type": "revocation", "files": {"a.md": "0" * 64}},
        {"type": "adoption", "files": {"a.md": digest}},
    ])
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    monkeypatch.setattr(ledger, "LEDGER", tmp_path / "ledger.jsonl")
    ledger.show_status()
    assert capsys.readouterr().out.splitlines() == ["a.md: adopted, unchanged (entry 3)"]
