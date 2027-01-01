"""Test ``tools/fetch_pendulum.py`` with files on this computer."""

from __future__ import annotations

import pytest

import tools.fetch_pendulum as fetch


def test_only_the_right_file_is_kept(tmp_path, monkeypatch) -> None:
    """A wrong download is refused, and a correct file is not read again."""
    source, folder = tmp_path / "source", tmp_path / "data"
    source.mkdir()
    folder.mkdir()
    (source / "0.csv").write_bytes(b"right")
    monkeypatch.setattr(fetch, "HASHES", (fetch.digest(b"right"),))
    assert fetch.fetch_launch(folder, 0, source.as_uri())
    (source / "0.csv").write_bytes(b"wrong")
    assert not fetch.fetch_launch(folder, 0, source.as_uri())
    (folder / "0.csv").unlink()
    with pytest.raises(ValueError, match="another hash"):
        fetch.fetch_launch(folder, 0, source.as_uri())
    assert not (folder / "0.csv").exists()
