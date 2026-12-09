"""``scripts/context_window_report.py``：配對差、信賴區間、視窗種類的分類（不載入模型）。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import context_window_report as report  # noqa: E402


def _rows(history: list[int], scene: str = "w00", ms: float = 100.0, tokens: int = 50) -> list[dict]:
    return [
        {"scene": scene, "i": i, "ms": ms, "n_p_eval": tokens, "t_p_eval": 10.0, "t_eval": 5.0, "history": h, "calls": 1, "out": f"譯{i}"}
        for i, h in enumerate(history)
    ]


def test_windows_are_classified_as_first_grown_or_reset_within_each_scene():
    rows = _rows([0, 1, 2, 2, 3, 2]) + _rows([0, 1], scene="w01")

    assert report.classify(rows) == ["first", "grown", "grown", "reset", "grown", "reset", "first", "grown"]


def test_the_paired_bootstrap_interval_contains_the_mean_and_is_reproducible():
    differences = [-10.0, -12.0, -8.0, -11.0, -9.0, -13.0, -7.0, -10.0]

    first = report.paired_bootstrap(differences)
    again = report.paired_bootstrap(differences)

    assert first == again
    mean, low, high = first
    assert mean == pytest.approx(-10.0)
    assert low <= mean <= high < 0


def test_the_table_prints_the_paired_difference_against_the_first_window(tmp_path, capsys):
    prefix = str(tmp_path / "run")
    (tmp_path / "run__win2__lyrics-on.json").write_text(json.dumps({"meta": {}, "rows": _rows([0, 1, 2, 2], ms=200.0, tokens=80)}), encoding="utf-8")
    (tmp_path / "run__win4__lyrics-on.json").write_text(json.dumps({"meta": {}, "rows": _rows([0, 1, 2, 3], ms=150.0, tokens=40)}), encoding="utf-8")

    report.table(prefix, [2, 4], "on", markdown=True)
    output = capsys.readouterr().out

    assert "| win4 | -50 |" in output  # 每句快 50 ms
    assert "-25.0%" in output and "-40.0" in output  # 200 → 150 ms；預填 80 → 40 token
    assert "4/4" in output  # 譯文相同
