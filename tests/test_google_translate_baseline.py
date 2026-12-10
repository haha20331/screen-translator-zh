"""Google 翻譯比較腳本：預設不連網、只送計分的那一句、金鑰不外洩、結果檔和 tune_prompts 的格式一致。"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import google_translate_baseline as gtb  # noqa: E402

SCENES = [
    {"id": "s1", "kind": "lyrics", "lang": "ja", "split": "hist-x", "title": "t", "lines": [
        ["前文の一行", "", "ctx", "前文的一行"], ["夜明けまで", ""]]},
    {"id": "s2", "kind": "lyrics", "lang": "en", "split": "hist-x", "title": "t", "lines": [["Hope is a fragile thing", ""]]},
    {"id": "s3", "kind": "lyrics", "lang": "ja", "split": "hist-x", "title": "t", "lines": [["夜明けまで", ""]]},  # 重複的原文
]


class FakeResponse:
    def __init__(self, texts):
        self.status_code = 200
        self._texts = texts

    def json(self):
        return {"data": {"translations": [{"translatedText": f"譯:{t}"} for t in self._texts]}}


class FakeSession:
    calls: list = []

    def post(self, url, json=None, headers=None, timeout=None, proxies=None):  # noqa: A002
        FakeSession.calls.append({"url": url, "body": json, "headers": headers, "proxies": proxies})
        return FakeResponse(json["q"])


@pytest.fixture
def scenes_file(tmp_path):
    path = tmp_path / "scenes.json"
    path.write_text(json.dumps(SCENES), encoding="utf-8")
    return path


def run(monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", ["google_translate_baseline.py", *argv])
    gtb.main()


def test_only_the_scored_lines_are_sent_once_each_and_grouped_by_language(scenes_file):
    scenes = json.loads(scenes_file.read_text(encoding="utf-8"))
    items = gtb.pending_items(scenes)
    assert items == [("ja", "夜明けまで"), ("en", "Hope is a fragile thing")]  # 前文不送、重複只送一次
    assert [(lang, texts) for lang, texts in gtb.batches(items)] == [("ja", ["夜明けまで"]), ("en", ["Hope is a fragile thing"])]


def test_batches_respect_the_size_limits():
    items = [("ja", f"句{n}" * 3) for n in range(120)]
    sizes = [len(texts) for _lang, texts in gtb.batches(items)]
    assert sum(sizes) == 120 and max(sizes) <= gtb.MAX_BATCH
    long_items = [("ja", "あ" * 1500) for _ in range(5)]
    assert all(sum(len(t) for t in texts) <= gtb.MAX_BATCH_CHARS for _lang, texts in gtb.batches(long_items))


def test_without_send_nothing_goes_over_the_network(monkeypatch, scenes_file, tmp_path, capsys):
    import requests

    def boom(*a, **k):
        raise AssertionError("試算時不能連網")

    monkeypatch.setattr(requests, "Session", boom)
    run(monkeypatch, ["--scenes-file", str(scenes_file), "--splits", "hist-x", "--out", str(tmp_path / "out")])
    out = capsys.readouterr().out
    assert "沒有送出任何東西" in out and "這次要送 2 句" in out
    assert not (tmp_path / "out").exists()


def test_send_writes_a_tune_prompts_style_result_file_and_a_cache(monkeypatch, scenes_file, tmp_path):
    import requests

    FakeSession.calls = []
    monkeypatch.setattr(requests, "Session", FakeSession)
    monkeypatch.setenv("GOOGLE_TRANSLATE_API_KEY", "SECRET-KEY-123")
    run(monkeypatch, ["--scenes-file", str(scenes_file), "--splits", "hist-x", "--out", str(tmp_path / "out"), "--proxy", "http://proxy:8080", "--send"])
    assert [c["body"]["source"] for c in FakeSession.calls] == ["ja", "en"]
    assert all(c["body"]["target"] == "zh-TW" and c["body"]["format"] == "text" for c in FakeSession.calls)
    assert all(c["headers"] == {"X-goog-api-key": "SECRET-KEY-123"} and "SECRET" not in c["url"] for c in FakeSession.calls)  # 金鑰在標頭、不在網址
    assert FakeSession.calls[0]["proxies"] == {"https": "http://proxy:8080", "http": "http://proxy:8080"}
    result = json.loads((tmp_path / "out" / "google__google-translate-v2__lyrics-on.json").read_text(encoding="utf-8"))
    assert result["meta"]["variant"] == "google" and result["meta"]["lyrics_mode"] is True
    rows = {(r["scene"], r["i"]): r for r in result["rows"]}
    assert rows[("s1", 0)]["split"] == "ctx" and rows[("s1", 0)]["out"] == "前文的一行"  # 前文沿用程式當時的譯文、沒有送出
    assert rows[("s1", 1)]["out"] == "譯:夜明けまで" and rows[("s3", 0)]["out"] == "譯:夜明けまで"
    assert rows[("s2", 0)]["out"] == "譯:Hope is a fragile thing" and not rows[("s2", 0)]["failed"]
    assert "SECRET" not in json.dumps(result, ensure_ascii=False) and "SECRET" not in (tmp_path / "out" / "google_cache.json").read_text(encoding="utf-8")
    # 再跑一次：全部在快取裡，不會再送
    FakeSession.calls = []
    run(monkeypatch, ["--scenes-file", str(scenes_file), "--splits", "hist-x", "--out", str(tmp_path / "out"), "--send"])
    assert FakeSession.calls == []


def test_key_file_must_exist_and_not_be_readable_by_others(monkeypatch, tmp_path):
    monkeypatch.delenv("GOOGLE_TRANSLATE_API_KEY", raising=False)
    with pytest.raises(SystemExit):
        gtb.read_key(str(tmp_path / "missing"))
    path = tmp_path / "key"
    path.write_text("abc\n", encoding="utf-8")
    if os.name == "posix":
        path.chmod(0o644)
        with pytest.raises(SystemExit):
            gtb.read_key(str(path))
        path.chmod(0o600)
    assert gtb.read_key(str(path)) == "abc"
