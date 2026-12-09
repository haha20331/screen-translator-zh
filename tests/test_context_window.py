"""固定起點視窗：前文從錨點一路往後長到 ``context_window_max`` 句才重新定錨；不大於 ``context_size`` 時是每句往前滑動的滑動視窗。"""

from __future__ import annotations

import copy
import os
import re

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

from app.config import DEFAULTS
from services.translation import offline_translator as module
from tests.fake_llama import FakeLlamaEngine, offline_translator, source_of
from utils import chinese

pytestmark = pytest.mark.skipif(not chinese.available(), reason="opencc 未安裝")

SOURCES = ["あめ", "いぬ", "うみ", "えき", "おか", "かさ", "きく", "くも", "けむり", "こえ", "さかな", "しま"]
NUMERALS = "一二三四五六七八九十甲乙"
TRANSLATIONS = {source: f"譯{NUMERALS[index]}" for index, source in enumerate(SOURCES)}
ENGLISH = "Thank you"
TRANSLATIONS[ENGLISH] = "譯英"
LEAKY = SOURCES[5]  # 歌詞提示下模型把假名留在譯文裡，要用一般提示重翻
HEADER = "<|im_start|>assistant\n"


def decode(prompt: str) -> str:
    source = source_of(prompt)
    if source == LEAKY and "歌詞翻譯" in prompt:
        return TRANSLATIONS[source] + "と"
    return TRANSLATIONS.get(source, "")


def _translator(**section) -> tuple[module.OfflineTranslator, FakeLlamaEngine]:
    return offline_translator(decode, use_context=True, **section)


def _history_of(prompt: str, prefix: str) -> list[str]:
    """提示詞裡的前文（不含待翻的最後一句）：每一輪使用者的原文，依序。"""
    turns = re.findall(r"<\|im_start\|>user\n(?:Translate this \w+ text:|翻譯這句[日英]文：)\n(.*?)<\|im_end\|>", prompt[len(prefix):])
    return turns[:-1]


def _run(instance, engine, texts) -> list[list[str]]:
    windows = []
    for text in texts:
        instance.translate([text], "auto", "zh-hant")
        windows.append(_history_of(engine.prompts[-1], engine.prefixes[-1]))
    return windows


def _index(*numbers: int) -> list[str]:
    """第 n 句（從 1 算起）的原文。"""
    return [SOURCES[n - 1] for n in numbers]


def test_the_default_window_slides_exactly_as_before():
    instance, engine = _translator(context_size=2)

    windows = _run(instance, engine, SOURCES[:5])

    assert windows == [[], _index(1), _index(1, 2), _index(2, 3), _index(3, 4)]
    assert instance.context_window_max() == instance.context_size() == 2
    assert not instance.context_window_fixed()
    assert instance._context_anchor is None  # 預設不記錨點


def test_a_limit_not_above_the_size_is_the_sliding_window():
    instance, engine = _translator(context_size=2, context_window_max=2)

    assert _run(instance, engine, SOURCES[:4]) == [[], _index(1), _index(1, 2), _index(2, 3)]
    assert not instance.context_window_fixed()


def test_the_fixed_window_grows_from_its_anchor_and_re_anchors_past_the_limit():
    instance, engine = _translator(context_size=2, context_window_max=4)

    windows = _run(instance, engine, SOURCES[:9])

    assert windows == [
        [],
        _index(1),
        _index(1, 2),
        _index(1, 2, 3),
        _index(1, 2, 3, 4),  # 剛好 4 句：還在限制內
        _index(4, 5),  # 再放第 5 句就超過 4 句：重新定錨成最近 2 句
        _index(4, 5, 6),
        _index(4, 5, 6, 7),
        _index(7, 8),
    ]
    assert instance.context_window_fixed()


def test_the_prompt_never_holds_more_history_than_the_limit():
    instance, engine = _translator(context_size=2, context_window_max=5)

    windows = _run(instance, engine, SOURCES * 3)

    assert max(len(window) for window in windows) == 5
    assert all(len(window) >= min(2, index) for index, window in enumerate(windows))  # 定錨後至少有 context_size 句


def test_consecutive_prompts_share_everything_up_to_the_last_answer_header_until_the_window_moves():
    """KV 快取能重用的就是「前一句的提示詞（不含最後的 assistant 開頭）」：視窗只往後長時，下一句的提示詞要以它開頭。"""
    instance, engine = _translator(context_size=2, context_window_max=4)

    _run(instance, engine, SOURCES[:7])
    prompts = engine.prompts
    shared = [prompts[k + 1].startswith(prompts[k][: -len(HEADER)]) for k in range(1, 6)]  # 第 2 句起才有前文

    assert shared == [True, True, True, False, True]  # 第 5→6 句重新定錨；其餘都共用


def test_a_sliding_window_never_shares_past_the_fixed_prefix_once_it_moves():
    instance, engine = _translator(context_size=2)

    _run(instance, engine, SOURCES[:6])
    prompts = engine.prompts

    assert not any(prompts[k + 1].startswith(prompts[k][: -len(HEADER)]) for k in range(2, 5))  # 視窗每句都滑，開頭每句都換


def test_an_expired_anchor_starts_a_new_window(monkeypatch):
    clock = {"now": 1000.0}
    monkeypatch.setattr(module.time, "time", lambda: clock["now"])
    instance, engine = _translator(context_size=2, context_window_max=4, context_ttl_seconds=60)
    _run(instance, engine, SOURCES[:3])

    clock["now"] += 61
    windows = _run(instance, engine, SOURCES[3:6])

    assert windows == [[], _index(4), _index(4, 5)]


def test_an_anchor_that_ages_out_while_newer_sentences_stay_gives_a_fresh_window(monkeypatch):
    clock = {"now": 1000.0}
    monkeypatch.setattr(module.time, "time", lambda: clock["now"])
    instance, engine = _translator(context_size=2, context_window_max=6, context_ttl_seconds=100)
    _run(instance, engine, SOURCES[:2])  # 錨點是第 1 句（時間 1000）
    clock["now"] += 60
    _run(instance, engine, SOURCES[2:3])
    clock["now"] += 60  # 第 1、2 句過期（120 秒前），第 3 句還在

    windows = _run(instance, engine, SOURCES[3:4])

    assert windows == [_index(3)]


def test_reset_context_drops_the_anchor():
    instance, engine = _translator(context_size=2, context_window_max=4)
    _run(instance, engine, SOURCES[:3])
    assert instance._context_anchor is not None

    instance.reset_context()

    assert instance._context_anchor is None
    assert _run(instance, engine, SOURCES[3:5]) == [[], _index(4)]


def test_the_current_sentence_is_never_its_own_context_in_the_fixed_window():
    instance, engine = _translator(context_size=2, context_window_max=4)
    _run(instance, engine, SOURCES[:3])  # 錨點 = 第 1 句

    windows = _run(instance, engine, SOURCES[:1])  # 又翻第 1 句：它自己不能當前文，錨點也就找不到了

    assert windows == [_index(2, 3)]


def test_a_subtitle_seen_every_round_is_remembered_once_in_the_fixed_window():
    instance, engine = _translator(context_size=2, context_window_max=4)
    _run(instance, engine, [SOURCES[0]] * 3)  # 監控每一輪都重新辨識同一句

    assert _run(instance, engine, SOURCES[1:2]) == [_index(1)]
    assert len(instance._history) == 2


def test_a_re_recognized_last_sentence_replaces_its_entry_and_the_window_keeps_working():
    instance, engine = _translator(context_size=2, context_window_max=4)
    _run(instance, engine, SOURCES[:2])
    _run(instance, engine, SOURCES[1:2])  # 第 2 句又辨識一次：換掉最後一筆（新物件）

    assert _run(instance, engine, SOURCES[2:3]) == [_index(1, 2)]


@pytest.mark.parametrize(
    ("size", "limit", "expected"),
    [(2, 0, 2), (2, 1, 2), (2, 2, 2), (2, 6, 6), (2, 99, module._MAX_HISTORY), (3, "abc", 3), (2, None, 2)],
)
def test_context_window_max_is_clamped(size, limit, expected):
    instance, _ = _translator(context_size=size, context_window_max=limit)

    assert instance.context_window_max() == expected


def test_context_window_max_can_be_changed_while_running():
    instance, engine = _translator(context_size=2)
    _run(instance, engine, SOURCES[:4])

    instance.config["context_window_max"] = 5
    windows = _run(instance, engine, SOURCES[4:7])

    assert windows == [_index(3, 4), _index(3, 4, 5), _index(3, 4, 5, 6)]  # 開到一半：從最近兩句定錨，之後往後長

    instance.config["context_window_max"] = 0
    assert _run(instance, engine, SOURCES[7:8]) == [_index(6, 7)]  # 關掉就回到滑動視窗
    assert instance._context_anchor is None


def test_translations_with_a_fixed_window_are_cached_apart_from_the_sliding_window():
    sliding, _ = _translator(context_size=2)
    fixed, _ = _translator(context_size=2, context_window_max=8)
    larger, _ = _translator(context_size=2, context_window_max=6)

    assert "|win" not in sliding.cache_namespace("auto")
    assert "|win8|" in fixed.cache_namespace("auto")
    assert fixed.cache_namespace("auto") != larger.cache_namespace("auto") != sliding.cache_namespace("auto")


def test_the_fixed_start_window_is_the_program_default():
    assert DEFAULTS["translation"]["context_window_max"] == 8

    section = {key: value for key, value in copy.deepcopy(DEFAULTS["translation"]).items() if key != "offline"}
    instance, engine = offline_translator(decode, **section)
    windows = _run(instance, engine, SOURCES[:5])

    assert instance.context_window_fixed() and instance.context_window_max() == 8 and instance.context_size() == 2
    assert windows == [[], _index(1), _index(1, 2), _index(1, 2, 3), _index(1, 2, 3, 4)]  # 預設就是會一路長的視窗


def test_a_translator_built_without_the_key_falls_back_to_the_sliding_window():
    """直接建立的翻譯器（設定裡沒有這個鍵）和 ``use_context`` 一樣用保守的值；程式的預設設定見上一個測試。"""
    instance, _ = _translator(context_size=2)

    assert instance.context_window_max() == 2 and not instance.context_window_fixed()


def test_a_change_of_fixed_prefix_re_anchors_the_window():
    """日文句子中間夾一句英文：英文用另一組固定前綴，引擎的 KV 快取整個換掉，視窗裡的前文都得重算，所以重新定錨。"""
    instance, engine = _translator(context_size=2, context_window_max=6)
    _run(instance, engine, SOURCES[:4])  # 視窗 [1,2,3] 長出來，下一句本來會是 [1,2,3,4]

    english = _run(instance, engine, [ENGLISH])
    back = _run(instance, engine, SOURCES[4:5])

    assert english == [_index(3, 4)]  # 語言換了：最近兩句
    assert back == [[SOURCES[3], ENGLISH]]  # 換回日文又是另一組前綴：再重新定錨
    assert "翻譯這句英文" in engine.prompts[-2] or "Translate this English" in engine.prompts[-2]


def test_the_window_keeps_growing_while_the_fixed_prefix_stays_the_same():
    instance, engine = _translator(context_size=2, context_window_max=6)

    assert _run(instance, engine, SOURCES[:5])[-1] == _index(1, 2, 3, 4)


def test_switching_lyrics_mode_re_anchors_the_window():
    instance, engine = _translator(context_size=2, context_window_max=6)
    _run(instance, engine, SOURCES[:4])

    instance.config["lyrics_mode"] = True
    after = _run(instance, engine, SOURCES[6:7])

    assert after == [_index(3, 4)]


def test_a_retry_with_another_prompt_makes_the_next_sentence_re_anchor():
    """用一般提示重翻會把引擎的 KV 快取蓋成沒有前文的提示：下一句不能再指望長長的視窗還在快取裡。"""
    instance, engine = _translator(context_size=2, context_window_max=6, lyrics_mode=True)
    _run(instance, engine, SOURCES[:3])  # 視窗 [1,2]，下一句是 [1,2,3]
    instance.translate([LEAKY], "auto", "zh-hant")  # 模型夾了假名 → 用一般提示重翻
    assert not engine.prompts[-1].startswith(engine.prefixes[0])  # 最後一次是不同的前綴（非歌詞）

    after = _run(instance, engine, SOURCES[6:7])

    assert after == [[SOURCES[2], LEAKY]]  # 重新定錨：最近兩句
    assert instance._context_anchor is not None


def test_the_sliding_window_ignores_prefix_changes():
    instance, engine = _translator(context_size=2)

    windows = _run(instance, engine, [SOURCES[0], SOURCES[1], ENGLISH, SOURCES[2]])

    assert windows == [[], _index(1), _index(1, 2), [SOURCES[1], ENGLISH]]
