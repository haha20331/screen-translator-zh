"""翻譯專用模型的評測：用 ``tune_prompts.py`` 相同的題庫與結果檔格式，跑各家翻譯專用的小模型。

測的模型（GGUF，llama.cpp）：騰訊 Hy-MT3／Hy-MT2／HY-MT1.5（1.8B）、Google TranslateGemma 4B、小米 MiLMMT-46（1B／4B）、
NiuTrans LMT-60（1.7B／4B）、小米 GemmaX2-28 2B。每個模型都有自己官方的提示詞格式（``ADAPTERS``），
所以這支**不用**本程式的提示詞管線：沒有示範、沒有歌詞模式、沒有生成時擋詞、沒有略過擬聲詞、沒有重翻，
每句照官方格式問一次、貪婪解碼。輸出整理則和正式程式一樣（第一行、略過標記、標點、OpenCC ``s2twp`` 轉台灣繁體），
譯文看起來是失敗（空白、抄回假名、重複迴圈、客套回覆）的句子也和正式程式一樣算「失敗」、顯示原文。

用法（WSL CPU；一次只載一個模型）::

    python scripts/mt_model_eval.py run --model models/translation-eval/hy-mt3-1.8b-q4_k_m --adapter hymt \\
        --splits dev,holdout --label hy-mt3-1.8b --out val_data/prompt_tuning/mt_models/runs
    python scripts/mt_model_eval.py show --adapter translategemma --model models/translation-eval/translategemma-4b-q4_k_m \\
        --source "ありがとう" --lang ja            # 只印提示詞與譯文，確認格式

    python scripts/mt_model_eval.py compare --baseline runs/production-3b.json runs/hy-mt3-1.8b.json ...   # chrF、瑕疵（有參考譯文的題庫）
    python scripts/mt_model_eval.py speed runs_speed/*.json                                               # 耗時、詞數、記憶體

結果檔格式同 ``tune_prompts.py``（``{"meta", "rows"}``），所以 ``prompt_metrics.py``、``history_tuning.py compare``、
``prompt_judge.py`` 都能直接讀。含真實歌詞的結果（``hist-val`` 等）一律放在 ``val_data/``（不進版控）。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

SKIP = "[SKIP]"
DEFAULT_MAX_TOKENS = 160  # 和正式程式的 max_new_tokens 一樣

# 語言名稱：各家模型的提示詞用的寫法不同
LANGUAGE_NAMES = {
    "ja": {"en": "Japanese", "zh": "日语", "code": "ja"},
    "en": {"en": "English", "zh": "英语", "code": "en"},
}


@dataclass(frozen=True)
class Adapter:
    """一個模型系列的官方提示詞格式。

    ``chat``：用 GGUF 內建的聊天樣板包起來（True），或直接把文字當提示詞（False，GemmaX2／MiLMMT 的官方用法）。
    ``build(source, language, context)``：回傳聊天訊息的 content（chat）或完整提示詞文字（非 chat）；
    ``context`` 是前幾句的原文，``supports_context`` 為 False 的系列不會收到。
    """

    name: str
    description: str
    chat: bool
    build: Callable[[str, str, list[str]], object]
    supports_context: bool = False


def _hymt_prompt(source: str, language: str, context: list[str]) -> str:
    # 官方：ZH<=>XX 用中文提示；前文用「參考上面的信息」那一版（HY-MT1.5 README 的 contextual translation）。
    if context:
        return "\n".join(context) + f"\n参考上面的信息，把下面的文本翻译成繁体中文，注意不需要翻译上文，也不要额外解释：\n{source}"
    return f"将以下文本翻译为繁体中文，注意只需要输出翻译后的结果，不要额外解释：\n\n{source}"


def _translategemma_content(source: str, language: str, context: list[str]) -> list[dict]:
    # 官方聊天樣板吃 content 清單：{"type": "text", "source_lang_code", "target_lang_code", "text"}
    return [{"type": "text", "source_lang_code": LANGUAGE_NAMES[language]["code"], "target_lang_code": "zh-TW", "text": source}]


def _milmmt_prompt(source: str, language: str, context: list[str]) -> str:
    name = LANGUAGE_NAMES[language]["en"]
    return f"Translate this from {name} to Chinese (Traditional):\n{name}: {source}\nChinese (Traditional):"


def _gemmax2_prompt(source: str, language: str, context: list[str]) -> str:
    name = LANGUAGE_NAMES[language]["en"]
    return f"Translate this from {name} to Chinese:\n{name}: {source}\nChinese:"


def _lmt_prompt(source: str, language: str, context: list[str]) -> str:
    name = LANGUAGE_NAMES[language]["en"]
    return f"Translate the following text from {name} into Chinese:\n{name}: {source}\nChinese:"


ADAPTERS: dict[str, Adapter] = {
    "hymt": Adapter("hymt", "騰訊 Hy-MT 系列（官方中文提示；有前文時用 contextual 版）", True, _hymt_prompt, supports_context=True),
    "translategemma": Adapter("translategemma", "Google TranslateGemma（聊天樣板，語言代碼 ja／en → zh-TW）", True, _translategemma_content),
    "milmmt": Adapter("milmmt", "小米 MiLMMT-46（純文字提示，目標 Chinese (Traditional)）", False, _milmmt_prompt),
    "gemmax2": Adapter("gemmax2", "小米 GemmaX2-28（純文字提示，目標 Chinese，再由 OpenCC 轉繁體）", False, _gemmax2_prompt),
    "lmt": Adapter("lmt", "NiuTrans LMT-60（Qwen3 聊天樣板，目標 Chinese，再由 OpenCC 轉繁體）", True, _lmt_prompt),
}


# ----------------------------------------------------------------------------- 提示詞與輸出
def render_chat(metadata: dict, messages: list[dict], bos_token: str, eos_token: str, enable_thinking: bool = False) -> str:
    """用 GGUF 內建的 jinja 聊天樣板把訊息排成提示詞文字（結尾是輪到模型回答的位置）。"""
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    template = metadata.get("tokenizer.chat_template")
    if not template:
        raise RuntimeError("這個 GGUF 沒有內建聊天樣板")
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)

    def raise_exception(message: str):
        raise ValueError(message)

    env.globals["raise_exception"] = raise_exception
    env.globals["strftime_now"] = lambda fmt: time.strftime(fmt)
    return env.from_string(template).render(
        messages=messages, add_generation_prompt=True, bos_token=bos_token, eos_token=eos_token, enable_thinking=enable_thinking
    )


def first_line(raw: str) -> str:
    """只留第一個非空行並去掉思考區塊（規則同 ``offline_translator.clean_output``）。"""
    from services.translation.model_names import strip_thinking

    for line in strip_thinking(raw).splitlines():
        if line.strip():
            return line.strip()
    return ""


def finish(source: str, raw: str) -> tuple[str, bool]:
    """模型原始輸出 → (顯示的譯文, 是否失敗)。步驟同 ``ChineseTargetTranslator._translate_batch``：
    失敗（空白、抄回假名、重複迴圈、客套回覆）顯示原文；否則整理標點並轉成台灣繁體。"""
    from services.translation.offline_common import is_skip_output, looks_untranslated
    from utils import chinese

    output = first_line(raw)
    if is_skip_output(output):
        return source, False  # 模型自己回報略過：和正式程式一樣原文保留、不算失敗
    if not output or looks_untranslated(source, output) or chinese.has_runaway_repetition(output, source) or chinese.is_meta_reply(output):
        return source, True
    return chinese.to_traditional(chinese.normalize_punctuation(chinese.strip_skip_leak(output))), False


def context_sources(history: list[tuple[str, str]], size: int) -> list[str]:
    """前文：最近 ``size`` 句不同的原文（沒有翻譯成的音效句不放）。"""
    picked: list[str] = []
    for source, _reference in reversed(history):
        if source not in picked:
            picked.append(source)
        if len(picked) >= size:
            break
    return list(reversed(picked))


# ----------------------------------------------------------------------------- 模型
def peak_memory_mb() -> int:
    """這個程序用過的記憶體高點（MB）：Linux 讀 ``ru_maxrss``，Windows 讀 ``PeakWorkingSetSize``；都拿不到回傳 0。"""
    try:
        import resource

        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    except ImportError:
        pass
    try:
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = Counters()
        counters.cb = ctypes.sizeof(Counters)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        if kernel32.K32GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            return round(counters.PeakWorkingSetSize / 1e6)
    except Exception:
        pass
    return 0


class Runner:
    """載入一個 GGUF，依 ``Adapter`` 的格式翻一句。"""

    def __init__(
        self, model: str, adapter: Adapter, threads: int, gpu_layers: int, ctx_tokens: int = 2048,
        max_tokens: int = DEFAULT_MAX_TOKENS, sampling_seed: int | None = None,
    ) -> None:
        from llama_cpp import Llama

        path = Path(model)
        if path.is_dir():
            files = sorted(path.glob("*.gguf"))
            if not files:
                raise SystemExit(f"{path} 裡沒有 .gguf")
            path = files[0]
        self.path = path
        self.adapter = adapter
        self.max_tokens = max_tokens
        self.sampling_seed = sampling_seed  # None = 貪婪；有值 = 取樣（Hy-MT 官方建議的設定），每一句都用這個種子
        started = time.perf_counter()
        self.llm = Llama(
            model_path=str(path), n_ctx=ctx_tokens, n_threads=threads, n_threads_batch=threads, n_batch=512,
            n_gpu_layers=gpu_layers, use_mmap=True, verbose=False,
        )
        self.load_seconds = time.perf_counter() - started
        self.metadata = dict(self.llm.metadata)
        self.bos = self._token_text(self.llm.token_bos())
        self.eos = self._token_text(self.llm.token_eos())

    def _token_text(self, token: int) -> str:
        if token is None or token < 0:
            return ""
        return self.llm.detokenize([token], special=True).decode("utf-8", "replace")

    def prompt_tokens(self, source: str, language: str, context: list[str]) -> tuple[list[int], str]:
        adapter = self.adapter
        content = adapter.build(source, language, context if adapter.supports_context else [])
        if adapter.chat:
            text = render_chat(self.metadata, [{"role": "user", "content": content}], self.bos, self.eos)
            return self.llm.tokenize(text.encode("utf-8"), add_bos=False, special=True), text
        return self.llm.tokenize(str(content).encode("utf-8"), add_bos=True, special=True), str(content)

    def translate(self, source: str, language: str, context: list[str]) -> dict:
        tokens, text = self.prompt_tokens(source, language, context)
        began = time.perf_counter()
        decoding = (
            {"temperature": 0.0, "repeat_penalty": 1.0} if self.sampling_seed is None
            else {"temperature": 0.7, "top_p": 0.6, "top_k": 20, "repeat_penalty": 1.05, "seed": self.sampling_seed}
        )
        result = self.llm.create_completion(
            prompt=tokens, max_tokens=self.max_tokens, stop=None if self.adapter.chat else ["\n"], **decoding,
        )
        elapsed = (time.perf_counter() - began) * 1000
        usage = result.get("usage", {})
        return {
            "raw": result["choices"][0]["text"], "ms": round(elapsed, 1), "ptoks": usage.get("prompt_tokens", len(tokens)),
            "otoks": usage.get("completion_tokens", 0), "finish": result["choices"][0].get("finish_reason"), "prompt": text,
        }


# ----------------------------------------------------------------------------- 命令
def load_scenes(args) -> list[dict]:
    import prompt_corpus

    splits = [item for item in args.splits.split(",") if item]
    scenes = [s for s in prompt_corpus.SCENES if s["split"] in splits]
    for path in args.scenes_file:
        scenes += [s for s in json.loads(Path(path).read_text(encoding="utf-8")) if s["split"] in splits]
    if args.max_scenes:
        scenes = scenes[: args.max_scenes]
    return scenes


def source_language(scene: dict, source: str) -> str:
    from utils.language_utils import detect_source_language

    if scene.get("lang") in LANGUAGE_NAMES:
        return scene["lang"]
    return detect_source_language(source, han_only_as="ja") or "ja"


def cmd_run(args) -> None:
    scratch = tempfile.mkdtemp(prefix="ocrmt_")
    os.environ["LOCALAPPDATA"] = scratch  # 不碰使用者的設定與紀錄
    os.environ["SCREEN_TRANSLATOR_CONFIG"] = str(Path(scratch) / "config.json")
    scenes = load_scenes(args)
    adapter = ADAPTERS[args.adapter]
    runner = Runner(args.model, adapter, args.threads, args.gpu_layers, max_tokens=args.max_tokens, sampling_seed=args.sampling_seed)
    runner.translate("今日はいい天気ですね", "ja", [])  # 預熱：第一次呼叫的雜項成本不算進耗時
    runner.translate("Good morning.", "en", [])
    print(f"載入 {runner.load_seconds:.1f} 秒：{runner.path.name}；{len(scenes)} 個場景、{sum(len(s['lines']) for s in scenes)} 句", flush=True)

    use_context = adapter.supports_context and not args.no_context
    rows: list[dict] = []
    started = time.perf_counter()
    for scene in scenes:
        history: list[tuple[str, str]] = []
        for index, item in enumerate(scene["lines"]):
            source, reference = item[0], item[1]
            context_only = len(item) > 2 and item[2] == "ctx"
            if context_only and len(item) > 3:  # 附了程式當時譯文的前文句：不翻，只當前文
                rows.append({
                    "scene": scene["id"], "kind": scene["kind"], "lang": scene["lang"], "split": "ctx", "i": index,
                    "src": source, "ref": reference, "out": item[3], "failed": False, "calls": 0, "ms": 0.0,
                })
                history.append((source, item[3]))
                continue
            language = source_language(scene, source)
            context = context_sources(history, args.context_size) if use_context else []
            try:
                result = runner.translate(source, language, context)
                output, failed = finish(source, result["raw"])
            except Exception as exc:  # 單句失敗不要讓整批白跑
                result = {"raw": "", "ms": 0.0, "ptoks": 0, "otoks": 0, "finish": "error", "prompt": ""}
                output, failed = f"<<錯誤：{exc}>>", True
            rows.append({
                "scene": scene["id"], "kind": scene["kind"], "lang": scene["lang"], "split": "ctx" if context_only else scene["split"],
                "i": index, "src": source, "ref": reference, "out": output, "failed": failed, "calls": 1, "ms": result["ms"],
                "raw": result["raw"], "ptoks": result["ptoks"], "otoks": result["otoks"], "finish": result["finish"],
            })
            if reference != SKIP and not failed:
                history.append((source, output))
    seconds = round(time.perf_counter() - started, 1)
    meta = {
        "model": args.label or runner.path.parent.name, "variant": args.label or adapter.name, "lyrics_mode": False, "adapter": adapter.name,
        "file": runner.path.name, "context": use_context, "context_size": args.context_size if use_context else 0, "threads": args.threads,
        "gpu_layers": args.gpu_layers, "load_seconds": round(runner.load_seconds, 1), "seconds": seconds,
        "max_rss_mb": peak_memory_mb(), "max_tokens": args.max_tokens,
        "decoding": "greedy" if args.sampling_seed is None else f"sampling(T0.7,p0.6,k20,rep1.05,seed{args.sampling_seed})", "file_mb": round(runner.path.stat().st_size / 1e6),
    }
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{args.label or adapter.name}.json"
    path.write_text(json.dumps({"meta": meta, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    times = sorted(r["ms"] for r in rows if r["ms"])
    median = times[len(times) // 2] if times else 0
    print(f"{len(rows)} 句，{seconds} 秒（中位 {median:.0f} ms，RSS {meta['max_rss_mb']} MB）→ {path}", flush=True)
    sys.stdout.flush()
    os._exit(0)  # llama.cpp 結束時偶爾卡住；結果都已經存好


def cmd_show(args) -> None:
    """只翻一句，印出提示詞（特殊記號可見）、原始輸出與整理後的譯文：確認官方格式有套對。"""
    os.environ["LOCALAPPDATA"] = tempfile.mkdtemp(prefix="ocrmt_")
    adapter = ADAPTERS[args.adapter]
    runner = Runner(args.model, adapter, args.threads, args.gpu_layers, max_tokens=args.max_tokens)
    context = [item for item in args.context if item]
    result = runner.translate(args.source, args.lang, context)
    print("--- 提示詞 ---")
    print(result["prompt"])
    print("--- 原始輸出 ---")
    print(repr(result["raw"]), f"（{result['otoks']} 個 token，結束原因 {result['finish']}，{result['ms']:.0f} ms）")
    print("--- 整理後 ---")
    print(finish(args.source, result["raw"]))
    sys.stdout.flush()
    os._exit(0)


# ----------------------------------------------------------------------------- 彙總
def _load_rows(path: str | Path) -> tuple[dict, list[dict]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data["meta"], data["rows"]


def _line_scores(rows: list[dict], splits: set[str], lang: str | None = None) -> dict[tuple[str, int], float]:
    """有參考譯文的句子的 chrF（失敗或原文照抄算 0，同 ``prompt_metrics.summarize``；擬聲詞題不算）。"""
    import prompt_metrics

    scores: dict[tuple[str, int], float] = {}
    for row in rows:
        if row["split"] not in splits or not row["ref"] or row["ref"] == SKIP or (lang and row["lang"] != lang):
            continue
        shown = not row["failed"] and row["out"].strip() != row["src"].strip()
        scores[(row["scene"], row["i"])] = prompt_metrics.chrf(row["out"], row["ref"]) if shown else 0.0
    return scores


def _bootstrap_ci(values: list[float], rounds: int = 4000, seed: int = 3) -> tuple[float, float]:
    import random

    rng = random.Random(seed)
    count = len(values)
    means = sorted(sum(values[rng.randrange(count)] for _ in range(count)) / count for _ in range(rounds))
    return means[int(0.025 * rounds)], means[int(0.975 * rounds) - 1]


def cmd_compare(args) -> None:
    """自寫題庫（有參考譯文）的 chrF 與瑕疵計數；第一個 ``--baseline`` 檔是比較基準（配對自助法 95% 信賴區間）。"""
    import statistics

    import prompt_metrics

    groups = {"dev": {"dev"}, "holdout": {"holdout"}, "probe": {"probe"}, "probe2": {"probe2"}}
    everything = {"dev", "holdout", "probe", "probe2"}
    _meta, base_rows = _load_rows(args.baseline)
    base_scores = _line_scores(base_rows, everything)
    print("| 系統 | dev | holdout | probe | probe2 | 日文（dev＋holdout） | 英文（dev＋holdout） | 四組合併，與基準的差（95% 區間） | 沒略過的擬聲詞題 | 失敗句 | 假名／外文 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for path in [args.baseline, *args.files]:
        meta, rows = _load_rows(path)
        cells = [statistics.mean(_line_scores(rows, split).values()) for split in groups.values()]
        by_language = []
        for language in ("ja", "en"):
            scores = _line_scores(rows, {"dev", "holdout"}, language)
            by_language.append(statistics.mean(scores.values()) if scores else float("nan"))
        merged = _line_scores(rows, everything)
        if path == args.baseline:
            delta = "（基準）"
        else:
            diffs = [merged[key] - base_scores[key] for key in merged if key in base_scores]
            low, high = _bootstrap_ci(diffs)
            delta = f"{statistics.mean(diffs):+.1f}（{low:+.1f}～{high:+.1f}）"
        counts = prompt_metrics.summarize([row for row in rows if row["split"] in everything])["counts"]
        name = meta.get("variant") or Path(path).stem
        print(
            f"| {name} | " + " | ".join(f"{value:.1f}" for value in cells)
            + f" | {by_language[0]:.1f} | {by_language[1]:.1f} | {delta} | {counts['missed_skip']} | {counts['failed']} | {counts['kana_foreign']} |"
        )


def cmd_speed(args) -> None:
    """耗時表：每個結果檔的每句耗時（只算有進模型的句子）、平均提示詞／輸出詞數、記憶體高點、載入時間。"""
    import statistics

    print("| 系統 | 句數 | 中位 ms | 平均 ms | p90 ms | 提示詞（詞／句） | 輸出（詞／句） | 記憶體高點 MB | 載入 s | 檔案 MB |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for path in args.files:
        meta, rows = _load_rows(path)
        timed = [row for row in rows if row.get("ms") and row["split"] != "ctx"]
        times = sorted(row["ms"] for row in timed)
        if not times:
            continue
        prompt_tokens = [row["ptoks"] for row in timed if row.get("ptoks")]
        output_tokens = [row["otoks"] for row in timed if row.get("otoks")]
        cell = lambda values: f"{statistics.mean(values):.1f}" if values else "-"  # noqa: E731
        print(
            f"| {meta.get('variant') or Path(path).stem} | {len(times)} | {statistics.median(times):.0f} | {statistics.mean(times):.0f} | "
            f"{times[int(0.9 * (len(times) - 1))]:.0f} | {cell(prompt_tokens)} | {cell(output_tokens)} | {meta.get('max_rss_mb') or '-'} | "
            f"{meta.get('load_seconds', '-')} | {meta.get('file_mb', '-')} |"
        )


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--model", required=True, help="GGUF 檔，或只放一個 GGUF 的資料夾")
        p.add_argument("--adapter", required=True, choices=sorted(ADAPTERS))
        p.add_argument("--threads", type=int, default=6)
        p.add_argument("--gpu-layers", type=int, default=0, help="0 = 只用 CPU（預設，和其他實驗的 WSL 設定一樣）")
        p.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)

    p = sub.add_parser("run", help="跑題庫、存結果檔")
    common(p)
    p.add_argument("--splits", default="dev,holdout")
    p.add_argument("--scenes-file", action="append", default=[], help="另外的場景檔（格式同 tune_prompts.py）")
    p.add_argument("--out", default=str(ROOT / "val_data" / "prompt_tuning" / "mt_models" / "runs"))
    p.add_argument("--label", default="", help="結果檔與 meta 的名稱（預設用 adapter 名稱）")
    p.add_argument("--no-context", action="store_true", help="不放前文（只有 supports_context 的系列才會放）")
    p.add_argument("--context-size", type=int, default=2)
    p.add_argument("--max-scenes", type=int, default=0)
    p.add_argument("--sampling-seed", type=int, default=None, help="給了就改用取樣（溫度 0.7、top-p 0.6、top-k 20、重複懲罰 1.05，Hy-MT 官方建議），預設貪婪")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("show", help="翻一句並印出提示詞")
    common(p)
    p.add_argument("--source", required=True)
    p.add_argument("--lang", choices=sorted(LANGUAGE_NAMES), default="ja")
    p.add_argument("--context", action="append", default=[], help="前文原文（可重複）")
    p.set_defaults(func=cmd_show)

    p = sub.add_parser("compare", help="自寫題庫的 chrF 與瑕疵計數（配對自助法信賴區間）")
    p.add_argument("--baseline", required=True, help="比較基準的結果檔（例如合併後的正式管線）")
    p.add_argument("files", nargs="+")
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("speed", help="耗時、詞數、記憶體表")
    p.add_argument("files", nargs="+")
    p.set_defaults(func=cmd_speed)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
