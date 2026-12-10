"""Hy-MT3（預設的翻譯專用模型）：名稱、提示詞、不走 Qwen 的 ChatML 流程。"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

from services.translation import hymt_prompt, llama_backend
from services.translation.model_names import HYMT, display_name, model_family, model_tag
from services.translation.offline_common import find_model_file
from services.translation.offline_translator import DEFAULT_MODEL_NAME, OFFLINE_MODELS
from tests.fake_llama import offline_translator
from utils import chinese

HY = "hy-mt3-1.8b-gguf-q8_0"


# ----------------------------------------------------------------------------- 名稱
@pytest.mark.parametrize(
    ("name", "family"),
    [
        (HY, HYMT),
        ("hy-mt3-1.8b-q4_k_m", HYMT),  # 使用者自己放的資料夾，名稱以 hy-mt 開頭就當成 Hy-MT
        ("HY-MT1.5-1.8B", HYMT),
        ("qwen2.5-3b-instruct-gguf-q4_k_m", "qwen2.5"),
        ("qwen3-4b-gguf-q4_k_m", "qwen3"),
        ("my-own-model", "qwen2.5"),
    ],
)
def test_model_family(name, family):
    assert model_family(name) == family


@pytest.mark.parametrize(
    ("name", "shown"),
    [(HY, "Hy-MT3 1.8B Q8_0"), ("hy-mt3-1.8b-q4_k_m", "Hy-MT3 1.8B Q4_K_M"), ("qwen2.5-3b-instruct-gguf-q4_k_m", "3B Q4_K_M"), ("my-own-model", "my-own-model")],
)
def test_display_name(name, shown):
    assert display_name(name) == shown


def test_the_default_model_is_hy_mt3_and_is_listed_first():
    assert DEFAULT_MODEL_NAME == HY and OFFLINE_MODELS[0].name == HY
    assert model_tag(HY) == "hy-mt3-1.8b-q8_0"


# ----------------------------------------------------------------------------- 提示詞
def test_plain_prompt_is_the_official_instruction_in_the_chat_template():
    prompt = hymt_prompt.build_prompt("今日はいい天気ですね")

    assert prompt == "<｜hy_begin▁of▁sentence｜><｜hy_User｜>将以下文本翻译为繁体中文，注意只需要输出翻译后的结果，不要额外解释：\n\n今日はいい天気ですね<｜hy_Assistant｜>"


def test_contextual_prompt_puts_the_previous_sources_before_the_instruction():
    prompt = hymt_prompt.build_prompt("三句目", ["一句目", "二句目"])

    assert prompt == (
        "<｜hy_begin▁of▁sentence｜><｜hy_User｜>一句目\n二句目\n"
        "参考上面的信息，把下面的文本翻译成繁体中文，注意不需要翻译上文，也不要额外解释：\n三句目<｜hy_Assistant｜>"
    )
    assert hymt_prompt.build_prompt("三句目", []) == hymt_prompt.build_prompt("三句目")


def test_the_special_tokens_are_single_tokens_in_the_real_vocabulary():
    """記號寫錯（例如底線字元不同）時，分詞會把它拆成一堆普通字；有模型才驗。"""
    path = find_model_file(HY)
    if path is None or not llama_backend.available():
        pytest.skip("沒有 Hy-MT3 模型檔")
    from llama_cpp import Llama

    llm = Llama(model_path=str(path), vocab_only=True, verbose=False)
    for text in (hymt_prompt.BEGIN, hymt_prompt.USER, hymt_prompt.ASSISTANT):
        assert len(llm.tokenize(text.encode("utf-8"), add_bos=False, special=True)) == 1, text
    tokens = llm.tokenize(hymt_prompt.build_prompt("テスト", ["前"]).encode("utf-8"), add_bos=False, special=True)
    assert tokens[0] == llm.token_bos() and tokens.count(llm.token_bos()) == 1  # 開頭記號只出現一次（分詞器不會再自己加）


# ----------------------------------------------------------------------------- 翻譯器
def _source_of(prompt: str) -> str:
    return prompt.removesuffix(hymt_prompt.ASSISTANT).rsplit("\n", 1)[-1]


TRANSLATIONS = {"一": "第一句", "二": "第二句", "三": "第三句", "四": "第四句", "五": "第五句", "ドン": "咚"}


def _decode(prompt: str) -> str:
    return TRANSLATIONS.get(_source_of(prompt), "")


def _translator(**section):
    section.setdefault("offline", {})["model_name"] = HY
    return offline_translator(_decode, **section)


pytestmark_chinese = pytest.mark.skipif(not chinese.available(), reason="opencc 未安裝")


@pytestmark_chinese
def test_the_translator_sends_the_hymt_prompt_with_no_fixed_prefix_and_no_skip_marker():
    instance, engine = _translator()

    assert instance.translate(["一"], "ja", "zh-hant") == ["第一句"]

    assert engine.prompts == [hymt_prompt.build_prompt("一")]
    assert engine.prefixes == [""]  # 沒有固定前綴：KV 快取的前綴機制用不上
    assert engine.allows[0] == ()  # 模型不會回報 [SKIP]，不必放行含英文字母的標記


@pytestmark_chinese
@pytest.mark.parametrize("lyrics", [False, True])
def test_lyrics_mode_and_sound_skipping_do_not_change_the_hymt_prompt(lyrics):
    instance, engine = _translator(lyrics_mode=lyrics, skip_sounds=lyrics)

    instance.translate(["二"], "ja", "zh-hant")

    assert engine.prompts == [hymt_prompt.build_prompt("二")]


@pytestmark_chinese
def test_context_is_a_sliding_window_of_the_last_sources_even_with_the_fixed_window_setting():
    instance, engine = _translator(use_context=True, context_size=2, context_window_max=8)

    for text in ("一", "二", "三", "四", "五"):
        instance.translate([text], "ja", "zh-hant")

    assert engine.prompts[0] == hymt_prompt.build_prompt("一")
    assert engine.prompts[1] == hymt_prompt.build_prompt("二", ["一"])
    assert engine.prompts[4] == hymt_prompt.build_prompt("五", ["三", "四"])  # 最近兩句原文（不是從錨點一路長到 8 句），不放譯文
    assert not instance.context_window_fixed()
    assert "win8" not in instance.cache_namespace("ja")


@pytestmark_chinese
def test_the_same_settings_still_use_the_fixed_window_for_qwen():
    instance, _engine = offline_translator(_decode, use_context=True, context_size=2, context_window_max=8)

    assert not instance.is_hymt() and instance.context_window_fixed()


@pytestmark_chinese
def test_a_sound_effect_that_the_model_writes_as_sound_words_is_still_filtered_after_translation():
    """模型不會自己回報略過；後面「譯文全是擬聲用字」的過濾對 Hy-MT 一樣有用。"""
    instance, _engine = _translator()

    assert instance.translate(["ドン"], "ja", "zh-hant") == ["ドン"]  # 顯示原文（不是「咚」）


@pytestmark_chinese
def test_hymt_output_keeps_taiwan_spelling_that_the_simplified_to_traditional_step_would_change():
    """Hy-MT3 直接寫繁體：s2twp 會把「台灣」改成「臺灣」、「打開」改成「開啟」；Qwen 的簡體輸出還是要經過 s2twp。"""
    text = "台灣的舞台，打開窗戶，循環"
    hy, _engine = offline_translator(lambda prompt: text, offline={"model_name": HY})
    qwen, _engine = offline_translator(lambda prompt: text)

    assert hy.translate(["あ"], "ja", "zh-hant") == [text]
    assert qwen.translate(["あ"], "ja", "zh-hant") == ["臺灣的舞臺，開啟窗戶，迴圈"]
