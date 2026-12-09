"""翻譯紀錄調整工具（scripts/history_tuning.py）：抽樣要可重現、上下文要和程式一致、盲測分批要能還原。"""

from __future__ import annotations

import datetime
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import history_tuning as ht  # noqa: E402

MODEL = "offline/qwen2.5-3b-instruct-gguf-q4_k_m"


def _log_line(start: str, end: str, source: str, translation: str, status: str = "正常", model: str = MODEL) -> str:
    return "\t".join([start, end, source, translation, status, model, "(0,0)(1,0)(1,1)(0,1)"])


@pytest.fixture
def logs(tmp_path):
    folder = tmp_path / "output"
    folder.mkdir()
    day1 = [
        _log_line("2026-12-01 10:00:00.100", "2026-12-01 10:00:05.000", "一行目", "第一行"),
        _log_line("2026-12-01 10:00:05.000", "2026-12-01 10:00:09.000", "二行目", "第二行"),
        _log_line("2026-12-01 10:00:09.000", "2026-12-01 10:00:12.000", "二行目", "第二行"),  # 重複
        _log_line("2026-12-01 10:00:12.000", "2026-12-01 10:00:15.000", "三行目", "第三行"),
        _log_line("2026-12-01 10:00:15.000", "2026-12-01 10:00:18.000", "別的模型", "x", model="offline/other"),
        _log_line("2026-12-01 10:05:00.000", "2026-12-01 10:05:03.000", "Written by 山田", "山田譜"),  # 距離前一句太久：沒有前文
    ]
    (folder / "2026-12-01.txt").write_text("\ufeff# 註解\n" + "\n".join(day1) + "\n", encoding="utf-8")
    day2 = [_log_line(f"2026-12-02 09:00:{n:02d}.000", f"2026-12-02 09:00:{n + 1:02d}.000", f"句{n}", f"譯{n}") for n in range(20)]
    (folder / "2026-12-02.txt").write_text("# 註解\n" + "\n".join(day2) + "\n", encoding="utf-8")
    return folder


def test_read_rows_keeps_one_model_in_the_date_range_in_time_order(logs):
    rows = ht.read_rows(logs, MODEL, "2026-12-01", "2026-12-02")
    assert len(rows) == 5 + 20
    assert all(r["model"] == MODEL for r in rows)
    assert [r["src"] for r in rows][:4] == ["一行目", "二行目", "二行目", "三行目"]
    assert len(ht.read_rows(logs, MODEL, "2026-12-02", "2026-12-02")) == 20


def test_context_lines_match_the_program_two_distinct_recent_lines_within_the_ttl(logs):
    rows = ht.read_rows(logs, MODEL, "2026-12-01", "2026-12-01")
    third = next(i for i, r in enumerate(rows) if r["src"] == "三行目")
    assert ht.context_lines(rows, third) == ["一行目", "二行目"]  # 重複的「二行目」只算一句，順序是時間順序
    assert ht.context_lines(rows, third, size=1) == ["二行目"]
    late = next(i for i, r in enumerate(rows) if r["src"].startswith("Written"))
    assert ht.context_lines(rows, late) == []  # 超過 120 秒的前文程式不會放進提示詞
    assert ht.context_lines(rows, 0) == []
    assert [r["recorded"] for r in ht.context_rows(rows, third)] == ["第一行", "第二行"]


def test_pick_targets_is_reproducible_unique_and_respects_exclusions(logs):
    rows = ht.read_rows(logs, MODEL, "2026-12-01", "2026-12-02")
    first = ht.pick_targets(rows, 10, seed=7, exclude=set())
    assert first == ht.pick_targets(rows, 10, seed=7, exclude=set())
    assert first != ht.pick_targets(rows, 10, seed=8, exclude=set())
    assert first == sorted(first)
    sources = [rows[i]["src"] for i in first]
    assert len(set(sources)) == 10
    skipped = ht.pick_targets(rows, 10, seed=7, exclude={"句3", "句4"})
    assert not {"句3", "句4"} & {rows[i]["src"] for i in skipped}
    with pytest.raises(SystemExit):
        ht.pick_targets(rows, 99, seed=1, exclude=set())


def test_pick_targets_can_be_limited_to_matching_lines_while_context_stays_complete(logs):
    rows = ht.read_rows(logs, MODEL, "2026-12-01", "2026-12-02")
    picked = ht.pick_targets(rows, 1, seed=1, exclude=set(), allowed=lambda r: bool(ht.MATCH_PRESETS["credit"].search(r["src"])))
    assert [rows[i]["src"] for i in picked] == ["Written by 山田"]
    assert ht.MATCH_PRESETS["english"].search("Loneliness swallows the night")
    assert not ht.MATCH_PRESETS["english"].search("Hello") and not ht.MATCH_PRESETS["english"].search("Written by 山田")


def test_build_scene_marks_context_lines_and_has_one_scored_line(logs):
    rows = ht.read_rows(logs, MODEL, "2026-12-01", "2026-12-01")
    index = next(i for i, r in enumerate(rows) if r["src"] == "三行目")
    scene = ht.build_scene("dev", 3, rows, index, "hist-dev")
    assert scene["id"] == "dev-003" and scene["split"] == "hist-dev"
    # 前文句附著程式當時的譯文（第四格），``tune_prompts.py --ctx-recorded`` 直接拿來當前文
    assert scene["lines"] == [["一行目", "", "ctx", "第一行"], ["二行目", "", "ctx", "第二行"], ["三行目", ""]]


def test_sample_command_writes_scenes_and_supports_picks(logs, tmp_path, capsys):
    out = tmp_path / "out"
    args = ["sample", "--logs", str(logs), "--model", MODEL, "--n", "5", "--seed", "3", "--since", "2026-12-01", "--until", "2026-12-02",
            "--tag", "dev", "--out", str(out)]
    sys.argv = ["history_tuning.py", *args]
    ht.main()
    sample = json.loads((out / "dev.sample.json").read_text(encoding="utf-8"))
    scenes = json.loads((out / "dev.scenes.json").read_text(encoding="utf-8"))
    assert len(sample["items"]) == len(scenes) == 5
    assert all(scene["lines"][-1][0] == item["src"] for scene, item in zip(scenes, sample["items"]))
    picks = [[item["start"], item["src"]] for item in sample["items"]]
    (tmp_path / "picks.json").write_text(json.dumps(picks), encoding="utf-8")
    sys.argv = ["history_tuning.py", "sample", "--logs", str(logs), "--model", MODEL, "--since", "2026-12-01", "--until", "2026-12-02",
                "--picks", str(tmp_path / "picks.json"), "--tag", "again", "--out", str(out)]
    ht.main()
    again = json.loads((out / "again.sample.json").read_text(encoding="utf-8"))
    assert [i["src"] for i in again["items"]] == [i["src"] for i in sample["items"]]
    capsys.readouterr()


def test_the_probe_scenes_are_original_and_have_references():
    ids = [scene["id"] for scene in ht.PROBE_SCENES]
    assert len(ids) == len(set(ids)) and all(scene["split"] == "probe" for scene in ht.PROBE_SCENES)
    for scene in ht.PROBE_SCENES:
        assert all(len(line) == 2 and line[0].strip() and line[1].strip() for line in scene["lines"])


def test_the_second_probe_set_is_separate_and_does_not_repeat_the_first_or_the_demos():
    first = {line[0] for scene in ht.PROBE_SCENES for line in scene["lines"]}
    ids = [scene["id"] for scene in ht.PROBE2_SCENES]
    assert len(ids) == len(set(ids)) and all(scene["split"] == "probe2" for scene in ht.PROBE2_SCENES)
    second = [line[0] for scene in ht.PROBE2_SCENES for line in scene["lines"]]
    assert len(second) == len(set(second)) and not first & set(second)
    root = Path(__file__).resolve().parents[1]
    demos = (root / "scripts" / "prompt_variants.py").read_text(encoding="utf-8") + (root / "services" / "translation" / "offline_translator.py").read_text(encoding="utf-8")
    assert not [text for text in second if text in demos]


def test_credit_line_detection():
    for text in ("Written by 後藤正文", "Lyrics by 山田太郎", "Music by Sarah Lee", "Written and composed by Mike", "Arranged by Mike Brown"):
        assert ht.CREDIT_SOURCE.search(text), text
    for text in ("I wish I was there", "Stand by me", "Surrounded by shadows tonight"):
        assert not ht.CREDIT_SOURCE.search(text), text
    assert ht.CREDIT_OUTPUT.search("詞曲：後藤正文") and not ht.CREDIT_OUTPUT.search("後藤正文譜")


def test_judge_batches_are_blind_and_merge_back_to_the_original_ids(tmp_path):
    pairs = [{"id": f"real-{n}", "source": f"s{n}", "candidate_1": "a", "candidate_2": "b"} for n in range(10)]
    pairs_path = tmp_path / "x.pairs.json"
    pairs_path.write_text(json.dumps(pairs), encoding="utf-8")
    prefix = str(tmp_path / "judge")
    sys.argv = ["history_tuning.py", "judge-batches", str(pairs_path), "--out", prefix, "--batches", "3", "--seed", "5"]
    ht.main()
    seen = set()
    for batch in (1, 2, 3):
        shown = json.loads(Path(f"{prefix}_b{batch}.pairs.json").read_text(encoding="utf-8"))
        mapping = json.loads(Path(f"{prefix}_b{batch}.map.json").read_text(encoding="utf-8"))
        assert all(not item["id"].startswith("real") for item in shown)  # 評審看不到原本的編號
        assert {item["id"] for item in shown} == set(mapping)
        seen |= set(mapping.values())
        verdicts = {item["id"]: {"winner": "1", "fidelity": [4, 3], "fluency": [5, 3]} for item in shown}
        Path(f"{prefix}_b{batch}.verdicts.json").write_text(json.dumps(verdicts), encoding="utf-8")
    assert seen == {p["id"] for p in pairs}
    sys.argv = ["history_tuning.py", "judge-merge", "--out", prefix]
    ht.main()
    merged = json.loads(Path(f"{prefix}.verdicts.json").read_text(encoding="utf-8"))
    assert set(merged) == {p["id"] for p in pairs}


def test_judge_merge_rejects_malformed_verdicts(tmp_path, capsys):
    prefix = str(tmp_path / "judge")
    Path(f"{prefix}_b1.map.json").write_text(json.dumps({"J1001": "real-1", "J1002": "real-2"}), encoding="utf-8")
    Path(f"{prefix}_b1.verdicts.json").write_text(
        json.dumps({"J1001": {"winner": "2", "fidelity": [1, 9], "fluency": [3, 3]}, "J1002": {"winner": "tie", "fidelity": [3, 3], "fluency": [3, 3]}}),
        encoding="utf-8",
    )
    sys.argv = ["history_tuning.py", "judge-merge", "--out", prefix]
    ht.main()
    merged = json.loads(Path(f"{prefix}.verdicts.json").read_text(encoding="utf-8"))
    assert set(merged) == {"real-2"}  # 分數超出 1～5 的那組不算
    assert "格式不對" in capsys.readouterr().out


def test_stamp_parses_the_program_timestamp_format():
    assert ht._stamp("2026-12-08 08:29:38.144") == datetime.datetime(2026, 12, 8, 8, 29, 38)
    assert ht._stamp("") is None


def test_judge_batches_mix_several_comparisons_and_merge_splits_them_back(tmp_path):
    for name in ("a_vs_b", "a_vs_c"):
        pairs = [{"id": f"item-{n}", "source": f"{name}{n}", "candidate_1": "x", "candidate_2": "y"} for n in range(4)]
        (tmp_path / f"{name}.pairs.json").write_text(json.dumps(pairs), encoding="utf-8")
    prefix = str(tmp_path / "mix")
    sys.argv = ["history_tuning.py", "judge-batches", str(tmp_path / "a_vs_b.pairs.json"), str(tmp_path / "a_vs_c.pairs.json"),
                "--out", prefix, "--batches", "2", "--seed", "3"]
    ht.main()
    for batch in (1, 2):
        shown = json.loads(Path(f"{prefix}_b{batch}.pairs.json").read_text(encoding="utf-8"))
        Path(f"{prefix}_b{batch}.verdicts.json").write_text(
            json.dumps({item["id"]: {"winner": "tie", "fidelity": [3, 3], "fluency": [3, 3]} for item in shown}), encoding="utf-8")
    sys.argv = ["history_tuning.py", "judge-merge", "--out", prefix]
    ht.main()
    for name in ("a_vs_b", "a_vs_c"):
        one = json.loads(Path(f"{prefix}.{name}.verdicts.json").read_text(encoding="utf-8"))
        assert set(one) == {f"item-{n}" for n in range(4)}  # 還原成各比較原本的編號


def test_human_sheet_embeds_the_pairs_safely_and_human_verdicts_merge_back(tmp_path):
    pairs = [{"id": "J1001", "type": "歌詞", "language": "日文", "previous_lines": [], "source": "壞掉的</script>字幕", "human_reference": None,
              "candidate_1": "甲", "candidate_2": "乙"}]
    path = tmp_path / "h_b1.pairs.json"
    path.write_text(json.dumps(pairs), encoding="utf-8")
    page = tmp_path / "sheet.html"
    sys.argv = ["history_tuning.py", "human-sheet", str(path), "--out", str(page)]
    ht.main()
    html = page.read_text(encoding="utf-8")
    assert html.count("</script>") == 2  # 資料與程式各一個；句子裡的 </script> 被跳脫了
    assert "<\\/script>字幕" in html
    # 網頁下載的結果沒有保真度／通順度，只有勝負；合併時要接受，「都不行」記為平手
    (tmp_path / "h_b1.map.json").write_text(json.dumps({"J1001": "real-1"}), encoding="utf-8")
    (tmp_path / "h_b1.verdicts.json").write_text(json.dumps({"J1001": {"winner": "tie", "both_bad": True}}), encoding="utf-8")
    sys.argv = ["history_tuning.py", "judge-merge", "--out", str(tmp_path / "h")]
    ht.main()
    assert json.loads((tmp_path / "h.verdicts.json").read_text(encoding="utf-8")) == {"real-1": {"winner": "tie", "both_bad": True}}


def test_unknown_human_verdicts_are_left_out_of_the_merge(tmp_path, capsys):
    prefix = str(tmp_path / "h")
    (tmp_path / "h_b1.map.json").write_text(json.dumps({"J1001": "real-1", "J1002": "real-2"}), encoding="utf-8")
    (tmp_path / "h_b1.verdicts.json").write_text(json.dumps({"J1001": {"winner": "unknown"}, "J1002": {"winner": "1", "both_bad": False}}), encoding="utf-8")
    sys.argv = ["history_tuning.py", "judge-merge", "--out", prefix]
    ht.main()
    out = capsys.readouterr().out
    assert set(json.loads((tmp_path / "h.verdicts.json").read_text(encoding="utf-8"))) == {"real-2"}  # 不知道 ≠ 平手
    assert "不知道" in out and "格式不對" not in out


def test_mixed_language_preset_and_english_kept_flags():
    mixed = ht.MATCH_PRESETS["mixed"]
    assert mixed.search("さあ Let's go 夜明けまで") and mixed.search("ステップアップLOVE")
    assert not mixed.search("Written by Tom") and not mixed.search("夜明けまで")
    kept = ht.extra_flags({"src": "ずっと be happy 笑って", "out": "要一直 be happy 笑著", "failed": False})
    assert kept["mixed_line"] and kept["english_all_kept"] and not kept["english_none_kept"]
    translated = ht.extra_flags({"src": "ずっと be happy 笑って", "out": "要一直開心地笑著", "failed": False})
    assert translated["english_none_kept"] and not translated["english_all_kept"]
    assert not ht.extra_flags({"src": "夜明けまで", "out": "直到天亮", "failed": False})["mixed_line"]


def test_credit_lines_are_left_out_of_compare_and_judge_by_default(tmp_path, capsys):
    import prompt_judge

    def row(scene, src, out):
        return {"scene": scene, "kind": "lyrics", "lang": "ja", "split": "hist-x", "i": 0, "src": src, "ref": "", "out": out,
                "failed": False, "calls": 1, "ms": 1.0}

    rows_a = [row("s1", "Written by 山田", "山田譜"), row("s2", "夜明けまで", "直到天亮")]
    rows_b = [row("s1", "Written by 山田", "詞曲：山田"), row("s2", "夜明けまで", "直到黎明")]
    for name, rows in (("a", rows_a), ("b", rows_b)):
        (tmp_path / f"{name}.json").write_text(json.dumps({"meta": {"variant": name, "model": "m", "lyrics_mode": True}, "rows": rows}), encoding="utf-8")
    assert [r["scene"] for r in ht.target_rows(ht.load_run(tmp_path / "a.json"), "hist-x")] == ["s2"]
    assert len(ht.target_rows(ht.load_run(tmp_path / "a.json"), "hist-x", keep_credit=True)) == 2
    assert prompt_judge.skip_pattern("credit").search("Written by 山田") and not prompt_judge.skip_pattern("credit").search("夜明けまで")
    assert not any(scene["id"] == "probe-credits" for scene in ht.PROBE_SCENES)
