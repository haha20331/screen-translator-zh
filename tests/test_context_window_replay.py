"""``scripts/context_window_replay.py`` 的挑選字幕段落與統計（不載入模型）。"""

from __future__ import annotations

import datetime
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import context_window_replay as replay  # noqa: E402

BASE = datetime.datetime(2026, 12, 1, 10, 0, 0)


def _row(index: int, src: str | None = None, gap: float = 3.0, day: str = "2026-12-01") -> dict:
    start = BASE + datetime.timedelta(seconds=index * gap)
    return {"src": src if src is not None else f"句{index}", "day": day, "start": start.isoformat(sep=" "), "_start": start, "_end": start + datetime.timedelta(seconds=2)}


def test_the_stream_drops_consecutive_repeats_but_keeps_a_sentence_that_comes_back_later():
    rows = [_row(0, "あ"), _row(1, "あ"), _row(2, "あ"), _row(3, "い"), _row(4, "あ")]

    assert [r["src"] for r in replay.build_stream(rows)] == ["あ", "い", "あ"]


def test_a_window_is_continuous_only_when_no_gap_is_longer_than_the_context_ttl():
    stream = [_row(i) for i in range(10)]
    stream[5] = {**_row(5), "_start": stream[5]["_start"] + datetime.timedelta(seconds=500), "_end": stream[5]["_end"] + datetime.timedelta(seconds=500)}

    starts = replay.continuous_starts(stream, 3)

    assert starts == [0, 1, 2, 5, 6, 7]  # 第 4、5 句之間有 500 秒的空檔：同時包含這兩句的視窗（從第 3、4 句開始的）不連續


def test_a_window_cannot_cross_midnight_even_with_a_short_gap():
    stream = [_row(0, day="2026-12-01"), _row(1, day="2026-12-01"), _row(2, day="2026-12-02"), _row(3, day="2026-12-02")]

    assert replay.continuous_starts(stream, 2) == [0, 2]


def test_chunks_are_reproducible_do_not_overlap_and_prefer_different_days():
    stream = [_row(i, day="2026-12-01") for i in range(60)] + [_row(100 + i, day="2026-12-02") for i in range(60)]

    first = replay.pick_chunks(stream, 2, 10, seed=1)
    again = replay.pick_chunks(stream, 2, 10, seed=1)

    assert [[r["src"] for r in c] for c in first] == [[r["src"] for r in c] for c in again]
    assert {c[0]["day"] for c in first} == {"2026-12-01", "2026-12-02"}  # 兩段分在兩天
    flat = [r["src"] for c in first for r in c]
    assert len(flat) == len(set(flat)) == 20
    assert [c[0]["_start"] for c in first] == sorted(c[0]["_start"] for c in first)


def test_chunks_fall_back_to_the_same_day_and_never_overlap():
    stream = [_row(i) for i in range(45)]

    chunks = replay.pick_chunks(stream, 3, 10, seed=3)

    assert len(chunks) == 3
    assert len({r["src"] for c in chunks for r in c}) == 30


def test_asking_for_more_chunks_than_fit_is_an_error():
    with pytest.raises(SystemExit):
        replay.pick_chunks([_row(i) for i in range(25)], 3, 10, seed=1)
    with pytest.raises(SystemExit):
        replay.pick_chunks([_row(i) for i in range(5)], 1, 10, seed=1)


def test_summary_reports_tokens_times_and_the_prefill_share():
    rows = [
        {"ms": 100.0, "n_p_eval": 80, "t_p_eval": 60.0, "n_eval": 6, "t_eval": 30.0, "calls": 1, "history": 2, "prompt_tokens": 700},
        {"ms": 200.0, "n_p_eval": 40, "t_p_eval": 30.0, "n_eval": 8, "t_eval": 90.0, "calls": 2, "history": 4, "prompt_tokens": 740},
    ]

    summary = replay.summarize(rows)

    assert summary["sentences"] == 2
    assert summary["ms_mean"] == 150.0 and summary["ms_median"] == 150.0
    assert summary["prefill_tokens_mean"] == 60.0
    assert summary["prefill_ms_mean"] == 45.0 and summary["decode_ms_mean"] == 60.0
    assert summary["prefill_share"] == pytest.approx(90 / 210, abs=0.001)
    assert summary["calls_mean"] == 1.5 and summary["history_turns_mean"] == 3.0
