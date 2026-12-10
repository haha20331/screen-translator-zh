"""騰訊 Hy-MT（翻譯專用模型）的提示詞。

Hy-MT 不是對話模型：沒有系統提示詞、沒有示範，用官方說明文件裡「中文 ⇔ 其他語言」的那句中文指令，
來源語言不必告訴它（日文、英文都用同一句）。聊天樣板是 GGUF 內建的那一套（``<｜hy_User｜>``…``<｜hy_Assistant｜>``，
不是 ChatML），這裡直接寫死，不在執行時載入 jinja 樣板。

配前文時用官方 contextual 版：前幾句**原文**接在指令前面（不放譯文），並叫模型不要翻譯上文。
評測見 experiments/MT_MODEL_COMPARISON.md（格式與評測時完全相同）。

這是最小可用的版本（官方提示詞原樣）；歌詞模式、擬聲詞略過、示範等都還沒有，之後調提示詞時再加。
"""

from __future__ import annotations

# 聊天樣板的特殊記號：GGUF 的分詞器沒有自動加開頭記號（add_bos_token = false），開頭記號要寫在提示詞裡
BEGIN = "<｜hy_begin▁of▁sentence｜>"
USER = "<｜hy_User｜>"
ASSISTANT = "<｜hy_Assistant｜>"

_PLAIN = "将以下文本翻译为繁体中文，注意只需要输出翻译后的结果，不要额外解释：\n\n{text}"
_CONTEXTUAL = "{context}\n参考上面的信息，把下面的文本翻译成繁体中文，注意不需要翻译上文，也不要额外解释：\n{text}"


def build_prompt(text: str, context_sources: list[str] | None = None) -> str:
    """完整的提示詞（結尾輪到模型回答）。``context_sources`` 是前幾句的原文，照時間順序；沒有就用一般版。"""
    if context_sources:
        content = _CONTEXTUAL.format(context="\n".join(context_sources), text=text)
    else:
        content = _PLAIN.format(text=text)
    return f"{BEGIN}{USER}{content}{ASSISTANT}"
