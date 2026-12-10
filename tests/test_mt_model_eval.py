"""翻譯專用模型的評測工具（scripts/mt_model_eval.py）：官方提示詞格式要套對、輸出整理要和正式程式一致。不載入任何模型。"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import mt_model_eval as mt  # noqa: E402


# ----------------------------------------------------------------------------- 提示詞格式
def test_hymt_default_prompt_is_the_official_chinese_instruction():
    prompt = mt.ADAPTERS["hymt"].build("ありがとう", "ja", [])
    assert prompt == "将以下文本翻译为繁体中文，注意只需要输出翻译后的结果，不要额外解释：\n\nありがとう"


def test_hymt_context_prompt_puts_the_context_before_the_instruction():
    prompt = mt.ADAPTERS["hymt"].build("ありがとう", "ja", ["おはよう", "元気？"])
    assert prompt.startswith("おはよう\n元気？\n参考上面的信息")
    assert prompt.endswith("\nありがとう")
    assert "不需要翻译上文" in prompt


def test_translategemma_content_carries_the_language_codes():
    content = mt.ADAPTERS["translategemma"].build("Hello", "en", [])
    assert content == [{"type": "text", "source_lang_code": "en", "target_lang_code": "zh-TW", "text": "Hello"}]


@pytest.mark.parametrize(
    ("adapter", "expected"),
    [
        ("milmmt", "Translate this from Japanese to Chinese (Traditional):\nJapanese: こんにちは\nChinese (Traditional):"),
        ("gemmax2", "Translate this from Japanese to Chinese:\nJapanese: こんにちは\nChinese:"),
        ("lmt", "Translate the following text from Japanese into Chinese:\nJapanese: こんにちは\nChinese:"),
    ],
)
def test_plain_text_prompts_follow_the_model_cards(adapter, expected):
    assert mt.ADAPTERS[adapter].build("こんにちは", "ja", []) == expected


def test_only_hymt_uses_context():
    assert [name for name, adapter in mt.ADAPTERS.items() if adapter.supports_context] == ["hymt"]


def test_chat_template_rendering_uses_the_gguf_template():
    metadata = {"tokenizer.chat_template": "{{ bos_token }}{% for m in messages %}<{{ m['role'] }}>{{ m['content'] }}{% endfor %}{% if add_generation_prompt %}<model>{% endif %}"}
    text = mt.render_chat(metadata, [{"role": "user", "content": "hi"}], "<bos>", "<eos>")
    assert text == "<bos><user>hi<model>"
    with pytest.raises(RuntimeError):
        mt.render_chat({}, [], "", "")


# ----------------------------------------------------------------------------- 輸出整理
def test_first_line_keeps_only_the_first_non_empty_line_and_drops_thinking():
    assert mt.first_line("\n\n你好\n（註：問候語）") == "你好"
    assert mt.first_line("<think>\n先想一下\n</think>\n\n早安") == "早安"


def test_finish_converts_to_traditional_and_tidies_punctuation():
    assert mt.finish("ありがとう", "谢谢你,我很开心.") == ("謝謝你，我很開心。", False)


def test_finish_marks_empty_kana_copy_and_meta_replies_as_failed():
    assert mt.finish("ありがとう", "") == ("ありがとう", True)
    assert mt.finish("ありがとう", "ありがとうございます") == ("ありがとう", True)
    assert mt.finish("ありがとう", "對不起，這句話我有點不太明白，需要更多上下文") == ("ありがとう", True)


def test_finish_treats_a_skip_marker_like_the_app_does():
    assert mt.finish("ガキン！", "[SKIP]") == ("ガキン！", False)


# ----------------------------------------------------------------------------- 前文
def test_context_sources_takes_the_latest_distinct_sources_in_order():
    history = [("a", "A"), ("b", "B"), ("b", "B"), ("c", "C")]
    assert mt.context_sources(history, 2) == ["b", "c"]
    assert mt.context_sources([], 2) == []


# ----------------------------------------------------------------------------- 抽樣並排（mt_model_judge samples）
def _fake_run(outs: dict[int, str], lang: str = "ja") -> dict:
    rows = []
    for i, out in outs.items():
        rows.append({"scene": "s", "kind": "dialogue", "lang": lang, "split": "dev", "i": i, "src": f"src{i}", "ref": "[SKIP]" if i == 9 else f"ref{i}", "out": out, "failed": False})
    return {"meta": {}, "rows": rows}


def test_pick_samples_is_seeded_and_respects_quota():
    import mt_model_judge as judge

    runs = {
        "a": _fake_run({0: "x0", 1: "x1", 2: "x2", 3: "x3", 9: "src9"}),
        "b": _fake_run({0: "y0", 1: "x1", 2: "y2", 3: "y3", 9: "boom"}),
    }
    first = judge.pick_samples(runs, {"dev"}, {"ja": 2}, 1, seed=1)
    second = judge.pick_samples(runs, {"dev"}, {"ja": 2}, 1, seed=1)
    assert [s["row"]["i"] for s in first] == [s["row"]["i"] for s in second]
    assert len(first) == 3
    assert first[-1]["row"]["i"] == 9  # the sound-effect line comes last
    assert all(s["row"]["i"] != 1 for s in first)  # identical outputs are not worth showing


def test_render_samples_marks_skip_and_scores():
    import mt_model_judge as judge

    runs = {"a": _fake_run({0: "x0", 9: "src9"}), "b": _fake_run({0: "y|0", 9: "boom"})}
    samples = judge.pick_samples(runs, {"dev"}, {"ja": 1}, 1, seed=1)
    scores = {"a": {"M1": (4, 5)}, "b": {"M1": (2, 3)}}
    text = judge.render_samples(samples, scores, {("dev", "s", 0): "M1"})
    assert "（略過：顯示原文）" in text
    assert "y\\|0" in text  # the pipe is escaped for the table
    assert "4／5" in text and "2／3" in text


# ----------------------------------------------------------------------------- 人工複選（human-sheet／human-score）
def _fake_runs() -> dict:
    def run(outs: list[str]) -> dict:
        rows = [{"scene": "s", "kind": "lyrics", "lang": "ja", "split": "hist-val", "i": i, "src": f"src{i}", "ref": "", "out": out, "failed": False}
                for i, out in enumerate(outs)]
        return {"meta": {}, "rows": rows}

    return {"base": run(["a0", "a1", "same"]), "other": run(["b0", "b1", "same"]), "third": run(["a0", "c1", "same"])}


def test_build_human_items_drops_identical_and_keeps_key_aligned():
    import mt_model_judge as judge

    items, key = judge.build_human_items(_fake_runs(), {"hist-val"}, n=100, seed=3)
    assert len(items) == 2  # the line where every system agrees is not worth asking about
    for item in items:
        letters = sorted(key[item["id"]]["options"])
        assert len(item["options"]) == len(letters)
        # option k of the sheet is letter LETTERS[k-1]; the systems behind it come from the key
        shown = {text: names for text, names in zip(item["options"], (key[item["id"]]["options"][letter] for letter in letters))}
        runs = _fake_runs()
        row_index = int(item["source"].removeprefix("src"))
        for name, run in runs.items():
            assert name in shown[run["rows"][row_index]["out"]]
    limited, _ = judge.build_human_items(_fake_runs(), {"hist-val"}, n=1, seed=3)
    assert len(limited) == 1
    marked, marked_key = judge.build_human_items(_fake_runs(), {"hist-val"}, n=100, seed=3, baseline="base")
    for item in marked:  # the badge sits on the option whose systems include the baseline, nowhere else
        letter = judge.LETTERS[item["baseline_option"] - 1]
        assert "base" in marked_key[item["id"]]["options"][letter]
    assert all(entry["baseline_option"] is None for entry in judge.build_human_items(_fake_runs(), {"hist-val"}, n=100, seed=3)[0])


def test_score_human_counts_wins_and_ignores_unknown():
    import mt_model_judge as judge

    key = {
        "M1": {"split": "hist-val", "scene": "s", "i": 0, "options": {"A": ["base"], "B": ["other"]}},
        "M2": {"split": "hist-val", "scene": "s", "i": 1, "options": {"A": ["base", "third"], "B": ["other"]}},
        "M3": {"split": "hist-val", "scene": "s", "i": 2, "options": {"A": ["base"], "B": ["other"]}},
        "M4": {"split": "hist-val", "scene": "s", "i": 3, "options": {"A": ["base"], "B": ["other"]}},
    }
    answers = {
        "M1": {"good": [2], "none": False, "unknown": False},   # other good, base not -> win for other
        "M2": {"good": [1, 2], "none": False, "unknown": False},  # everyone good
        "M3": {"good": [], "none": True, "unknown": False},     # nobody good
        "M4": {"good": [], "none": False, "unknown": True},     # unknown -> not scored
    }
    result = judge.score_human(key, answers, baseline="base")
    assert result["ids"] == ["M1", "M2", "M3"] and result["unknown"] == 1 and result["none"] == 1
    table = result["table"]
    assert table["base"]["good"] == 1 and table["other"]["good"] == 2 and table["third"]["good"] == 1
    assert (table["other"]["wins"], table["other"]["losses"], table["other"]["both"]) == (1, 0, 1)
    assert table["other"]["alone"] == 1
    with pytest.raises(SystemExit):
        judge.score_human(key, {"M9": {"good": [1]}})
    with pytest.raises(SystemExit):
        judge.score_human(key, {"M1": {"good": [3]}})
