"""Hy-MT3 調校實驗：同一個模型、同一批題，只換「提示詞」「前文長度」「要不要擋詞與重翻」，看哪個比較好。

和 ``mt_model_eval.py``（每句照官方格式問一次、不經過正式程式的管線）不同，這支**走正式的 ``OfflineTranslator``**：
前文視窗、生成時擋詞、重翻、略過擬聲詞的後處理、OpenCC、標點整理都是正式程式的版本，
只有提示詞的組法換成各個變體（``PROMPTS``）。每句都記下模型的原始輸出（``raw``）與送進去的提示詞（``prompt``），
所以之後想換後處理規則（OpenCC 設定、擬聲詞判斷）時，不必重跑模型。

用法（WSL CPU；一次載入一次模型，變體依序跑，已經有結果檔的略過）::

    python scripts/hymt_tuning.py run --model models/translation/hy-mt3-1.8b-gguf-q8_0 \\
        --variants plain-noretry,pipeline,ctx0 --out val_data/prompt_tuning/hymt_tuning/runs
    python scripts/hymt_tuning.py report --dir val_data/prompt_tuning/hymt_tuning/runs

題庫：自編的 dev／holdout（``prompt_corpus``）與兩組探測題（``probe``／``probe2``，句尾けど、倒裝、日文夾英文）有參考譯文，算 chrF；
``hist-val``（真實歌詞，不進版控）沒有參考譯文；``sound``／``tech``（``hymt_probe_sets``）是音效判斷與 OpenCC 詞彙的專用題。
結果檔放在 ``val_data/``（含真實歌詞，不進版控），報告只寫數字與自編句子。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

MT_DIR = ROOT / "val_data" / "prompt_tuning" / "mt_models"
SKIP = "[SKIP]"

# ----------------------------------------------------------------------------- 提示詞變體
_RULE_SUBJECT = "原文省略了主语时，译文也不要擅自补上「我」「你」「他」等代词"
_RULE_ENGLISH = "原文中夹杂的英文单词保持原样，不要翻译"
_RULE_KEDO = "句尾的「けど」译成「虽然……」，保留话没说完的语气，不要以「但是」结尾"
_RULE_SKIP = "如果原文只是音效、笑声、叫声之类没有实际意义的拟声词，只输出「[SKIP]」，不要翻译"
_STYLE_LYRICS = "歌词，口语化，简洁有诗意，保留省略与留白"
_STYLE_SUBTITLE = "影视字幕，口语自然，简短"


def _plain(text: str, context: list[str], rules: list[str] | None = None) -> str:
    """官方的「默认翻译」／「上文翻译」；``rules`` 有值時接在「不要额外解释」後面當額外規則。"""
    tail = "" if not rules else "；另外" + "，".join(rules)
    if context:
        return "\n".join(context) + f"\n参考上面的信息，把下面的文本翻译成繁体中文，注意不需要翻译上文，也不要额外解释{tail}：\n{text}"
    return f"将以下文本翻译为繁体中文，注意只需要输出翻译后的结果，不要额外解释{tail}：\n\n{text}"


def _personalization(text: str, context: list[str], rules: list[str]) -> str:
    """官方的「Personalization」樣板：【待翻译文本】＋【翻译任务】條列。前文放在待翻譯文本之前。"""
    head = ("\n".join(context) + "\n（以上是上文，仅供参考，不需要翻译）\n") if context else ""
    numbered = "\n".join(f"{index}、{rule}" for index, rule in enumerate(rules, 1))
    last = len(rules) + 1
    return f"{head}【待翻译文本】\n{text}\n\n【翻译任务】\n{numbered}\n{last}、将【待翻译文本】翻译为繁体中文。"


def _styled(text: str, context: list[str], style: str) -> str:
    """官方的「Style」樣板；有前文時在前面加上文與「不需要翻譯上文」。"""
    head = ("\n".join(context) + "\n参考上面的信息（不需要翻译上文），") if context else ""
    return f"{head}请将以下文本翻译为繁体中文。\n注意翻译的风格要严格符合【{style}】\n\n{text}"


def _wrap(content: str) -> str:
    from services.translation import hymt_prompt

    return f"{hymt_prompt.BEGIN}{hymt_prompt.USER}{content}{hymt_prompt.ASSISTANT}"


def _with_demos(text: str, context: list[str]) -> str:
    """示範放在前面當作前幾輪對話（聊天樣板的格式：助理那一輪結尾是 ``<｜hy_place▁holder▁no▁2｜>``）。"""
    from hymt_probe_sets import DEMOS

    from services.translation import hymt_prompt

    turns = "".join(
        f"{hymt_prompt.USER}{_plain(source, [])}{hymt_prompt.ASSISTANT}{target}{EOS_TEXT}" for source, target in DEMOS
    )
    return f"{hymt_prompt.BEGIN}{turns}{hymt_prompt.USER}{_plain(text, context)}{hymt_prompt.ASSISTANT}"


EOS_TEXT = "<｜hy_place▁holder▁no▁2｜>"

# 「原文加譯文」的前文：前幾句當作前幾輪對話（使用者給原文、助理給譯文）；譯文從翻譯器的紀錄查（run_variant 裝進來）
HISTORY_LOOKUP: dict[str, str] = {}


def _with_turns(text: str, context: list[str]) -> str:
    from services.translation import hymt_prompt

    turns = "".join(
        f"{hymt_prompt.USER}{_plain(source, [])}{hymt_prompt.ASSISTANT}{HISTORY_LOOKUP.get(source, '')}{EOS_TEXT}"
        for source in context
        if HISTORY_LOOKUP.get(source)
    )
    return f"{hymt_prompt.BEGIN}{turns}{hymt_prompt.USER}{_plain(text, [])}{hymt_prompt.ASSISTANT}"

PROMPTS: dict[str, Callable[[str, list[str]], str]] = {
    "plain": lambda text, ctx: _wrap(_plain(text, ctx)),
    "subject": lambda text, ctx: _wrap(_plain(text, ctx, [_RULE_SUBJECT])),
    "english": lambda text, ctx: _wrap(_plain(text, ctx, [_RULE_ENGLISH])),
    "kedo": lambda text, ctx: _wrap(_plain(text, ctx, [_RULE_KEDO])),
    "rules": lambda text, ctx: _wrap(_plain(text, ctx, [_RULE_SUBJECT, _RULE_ENGLISH, _RULE_KEDO])),
    "rules-pers": lambda text, ctx: _wrap(_personalization(text, ctx, [_RULE_SUBJECT, _RULE_ENGLISH, _RULE_KEDO])),
    "style-lyrics": lambda text, ctx: _wrap(_styled(text, ctx, _STYLE_LYRICS)),
    "style-subtitle": lambda text, ctx: _wrap(_styled(text, ctx, _STYLE_SUBTITLE)),
    "demos": _with_demos,
    "turns": _with_turns,
    "skip": lambda text, ctx: _wrap(_plain(text, ctx, [_RULE_SKIP])),
}

# 變體：prompt = PROMPTS 的鍵；retry = 正式程式的「譯文不是中文時處理」（生成時擋詞＋重翻）；ctx = 前文句數（0 = 不用前文）；
# sets = 要跑哪幾組題（corpus = dev／holdout／probe／probe2，histval = 真實歌詞，sound、tech = 專用題）
_ALL = ("corpus", "histval", "sound", "tech")
VARIANTS: dict[str, dict] = {
    "plain-noretry": {"prompt": "plain", "retry": False, "ctx": 2, "sets": _ALL},
    "pipeline": {"prompt": "plain", "retry": True, "ctx": 2, "sets": _ALL},
    "ctx0": {"prompt": "plain", "retry": False, "ctx": 0, "sets": ("corpus",)},
    "ctx4": {"prompt": "plain", "retry": False, "ctx": 4, "sets": ("corpus",)},
    "ctx8": {"prompt": "plain", "retry": False, "ctx": 8, "sets": ("corpus",)},
    "p-subject": {"prompt": "subject", "retry": False, "ctx": 2, "sets": ("corpus",)},
    "p-english": {"prompt": "english", "retry": False, "ctx": 2, "sets": ("corpus",)},
    "p-kedo": {"prompt": "kedo", "retry": False, "ctx": 2, "sets": ("corpus",)},
    "p-rules": {"prompt": "rules", "retry": False, "ctx": 2, "sets": ("corpus",)},
    "p-rules-pers": {"prompt": "rules-pers", "retry": False, "ctx": 2, "sets": ("corpus",)},
    "p-style-lyrics": {"prompt": "style-lyrics", "retry": False, "ctx": 2, "sets": ("corpus",)},
    "p-style-subtitle": {"prompt": "style-subtitle", "retry": False, "ctx": 2, "sets": ("corpus",)},
    "p-demos": {"prompt": "demos", "retry": False, "ctx": 2, "sets": ("corpus",)},
    "p-skip": {"prompt": "skip", "retry": False, "ctx": 2, "sets": ("corpus", "sound")},
    "p-demos-hv": {"prompt": "demos", "retry": False, "ctx": 2, "sets": ("histval",)},
    "p-skip-hv": {"prompt": "skip", "retry": False, "ctx": 2, "sets": ("histval",)},
    "ctx8-fixed": {"prompt": "plain", "retry": False, "ctx": 2, "window": 8, "sets": ("corpus",)},
    "ctx8-fixed-hv": {"prompt": "plain", "retry": False, "ctx": 2, "window": 8, "sets": ("histval",)},
    "ctx-turns": {"prompt": "turns", "retry": False, "ctx": 2, "sets": ("corpus",)},
    "ctx-turns4": {"prompt": "turns", "retry": False, "ctx": 4, "sets": ("corpus",)},
    "ctx-turns8f": {"prompt": "turns", "retry": False, "ctx": 4, "window": 8, "sets": ("corpus",)},
    "ctx-turns8f-hv": {"prompt": "turns", "retry": False, "ctx": 4, "window": 8, "sets": ("histval",)},
    "ctx-turns-hv": {"prompt": "turns", "retry": False, "ctx": 2, "sets": ("histval",)},
    "ctx-turns4-hv": {"prompt": "turns", "retry": False, "ctx": 4, "sets": ("histval",)},
}


# 速度重測：在機器沒有其他工作時，同一批句子（corpus）各跑一次，只看耗時
for _name, _source in (("t-ctx0", "ctx0"), ("t-ctx2", "plain-noretry"), ("t-ctx8", "ctx8"), ("t-ctx8-fixed", "ctx8-fixed"), ("t-demos", "p-demos"), ("t-turns4", "ctx-turns4"), ("t-pipeline", "pipeline")):
    VARIANTS[_name] = {**VARIANTS[_source], "sets": ("corpus",)}


# ----------------------------------------------------------------------------- 題庫
def _scene_files(names: list[str]) -> list[dict]:
    scenes: list[dict] = []
    for name in names:
        scenes += json.loads((MT_DIR / name).read_text(encoding="utf-8"))
    return scenes


def load_set(name: str) -> list[dict]:
    import prompt_corpus
    from hymt_probe_sets import SOUND_LINES, TECH_LINES

    if name == "corpus":
        scenes = [s for s in prompt_corpus.SCENES if s["split"] in ("dev", "holdout")]
        return scenes + _scene_files(["probe.scenes.json", "probe2.scenes.json"])
    if name == "histval":
        return _scene_files(["histval.scenes.json"])
    if name == "sound":
        return [
            {"id": f"sound-{i}", "kind": "sound", "lang": lang, "split": "sound", "title": "", "lines": [[text, label]]}
            for i, (text, lang, label) in enumerate(SOUND_LINES)
        ]
    if name == "tech":
        return [
            {"id": f"tech-{i}", "kind": "tech", "lang": lang, "split": "tech", "title": category, "lines": [[text, category]]}
            for i, (text, lang, category) in enumerate(TECH_LINES)
        ]
    raise SystemExit(f"沒有這組題：{name}")


# ----------------------------------------------------------------------------- 執行
class Recorder:
    """包住引擎的 ``complete``：記下每次呼叫的提示詞與原始輸出。"""

    def __init__(self, engine) -> None:
        self.engine = engine
        self.calls: list[dict] = []
        self._complete = engine.complete
        engine.complete = self.complete

    def complete(self, prompt, max_tokens, prefix="", **kwargs):
        began = time.perf_counter()
        raw = self._complete(prompt, max_tokens, prefix, **kwargs)
        self.calls.append({"prompt": prompt, "raw": raw, "seed": kwargs.get("seed"), "ms": (time.perf_counter() - began) * 1000})
        return raw

    def reset(self) -> None:
        self.calls = []


def make_translator(model_dir: str, spec: dict, threads: int, gpu: str = "cpu"):
    from services.translation import hymt_prompt
    from services.translation.offline_translator import OfflineTranslator

    section = {
        "use_context": spec["ctx"] > 0,
        "context_size": max(1, spec["ctx"]),
        "retry_non_chinese": spec["retry"],
        "offline": {"model_name": Path(model_dir).name, "threads": threads, "gpu_device": gpu},
    }
    translator = OfflineTranslator(section)
    hymt_prompt.build_prompt = lambda text, context_sources=None, _build=PROMPTS[spec["prompt"]]: _build(text, list(context_sources or []))
    return translator


def _fixed_window(translator):
    """固定起點視窗（正式程式只給 Qwen）：``_context_for`` 裡暫時當成不是 Hy-MT，走固定起點視窗的分支。"""
    original = type(translator)._context_for.__get__(translator)

    def context_for(text, key=None):
        translator.is_hymt = lambda: False
        try:
            return original(text, key)
        finally:
            del translator.is_hymt

    return context_for


def run_variant(name: str, spec: dict, translator, recorder: Recorder, out_dir: Path, model_dir: str, threads: int, max_scenes: int = 0) -> None:
    from services.translation import hymt_prompt

    hymt_prompt.build_prompt = lambda text, context_sources=None, _build=PROMPTS[spec["prompt"]]: _build(text, list(context_sources or []))
    translator.config.update(
        {"use_context": spec["ctx"] > 0, "context_size": max(1, spec["ctx"]), "retry_non_chinese": spec["retry"],
         "context_window_max": spec.get("window", 0)}
    )
    translator._context_for = _fixed_window(translator) if spec.get("window") else type(translator)._context_for.__get__(translator)
    scenes = [scene for group in spec["sets"] for scene in (load_set(group)[:max_scenes] if max_scenes else load_set(group))]
    total = sum(len(scene["lines"]) for scene in scenes)
    print(f"[{name}] {len(scenes)} 場景、{total} 句（提示詞 {spec['prompt']}、重翻 {spec['retry']}、前文 {spec['ctx']}）", flush=True)
    rows: list[dict] = []
    started = time.perf_counter()
    for scene in scenes:
        translator.reset_context()
        for index, item in enumerate(scene["lines"]):
            source, reference = item[0], item[1]
            if len(item) > 3 and item[2] == "ctx":  # 附了程式當時譯文的前文句：不翻，只當前文
                translator._remember([source], [item[3]])
                rows.append({"scene": scene["id"], "kind": scene["kind"], "lang": scene["lang"], "split": "ctx", "i": index, "src": source, "ref": reference, "out": item[3]})
                continue
            language = scene["lang"] if scene["lang"] in ("ja", "en") else None
            HISTORY_LOOKUP.update({entry.source: entry.translation for entry in translator._history})
            recorder.reset()
            began = time.perf_counter()
            try:
                out = translator.translate([source], language, "zh-TW")[0]
                failed = 0 in getattr(translator, "last_failed_indices", set())
            except Exception as exc:  # 單句失敗不要讓整批白跑
                out, failed = f"<<錯誤：{exc}>>", True
            elapsed = (time.perf_counter() - began) * 1000
            calls = list(recorder.calls)
            first = calls[0] if calls else {"prompt": "", "raw": ""}
            ptoks = len(translator._llama._llama.tokenize(first["prompt"].encode("utf-8"), add_bos=False, special=True)) if calls else 0
            rows.append({
                "scene": scene["id"], "kind": scene["kind"], "lang": scene["lang"], "split": scene["split"], "i": index,
                "src": source, "ref": reference, "out": out, "failed": failed, "skipped": out == source and not failed,
                "calls": len(calls), "ms": round(elapsed, 1), "raw": first["raw"], "raws": [c["raw"] for c in calls[1:]],
                "prompt": first["prompt"], "ptoks": ptoks,
            })
    seconds = round(time.perf_counter() - started, 1)
    meta = {"variant": name, **spec, "model": translator.resolved_model_name(), "threads": threads, "seconds": seconds, "lines": total,
            "device": translator.device, "device_name": translator.device_name}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{name}.json").write_text(json.dumps({"meta": meta, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    timed = sorted(r["ms"] for r in rows if r.get("ms"))
    print(f"[{name}] 完成：{len(timed)} 句進模型，{seconds} 秒，中位 {timed[len(timed) // 2]:.0f} ms", flush=True)


def cmd_run(args) -> None:
    scratch = tempfile.mkdtemp(prefix="hymt_")
    os.environ["LOCALAPPDATA"] = scratch
    os.environ["SCREEN_TRANSLATOR_CONFIG"] = str(Path(scratch) / "config.json")
    out_dir = Path(args.out)
    names = [n for n in args.variants.split(",") if n]
    pending = [n for n in names if args.force or not (out_dir / f"{n}.json").exists()]
    if not pending:
        print("都已經有結果檔了")
        return
    translator = make_translator(args.model, VARIANTS[pending[0]], args.threads, args.gpu)
    translator.warmup()
    recorder = Recorder(translator._llama)
    for name in pending:
        run_variant(name, VARIANTS[name], translator, recorder, out_dir, args.model, args.threads, args.max_scenes)
    sys.stdout.flush()
    os._exit(0)  # llama.cpp 結束時偶爾卡住；結果都已經存好


# ----------------------------------------------------------------------------- 報表
_PRONOUN_SRC = re.compile(r"[私僕俺君彼貴]|あなた|わたし|あたし|ぼく|おれ|きみ|お前|うち|\b(?:I|me|my|mine|you|your|he|him|his|she|her|we|us|our|they|them|their)\b", re.I)
_PRONOUN_OUT = re.compile(r"[我你妳他她]")
_LATIN_WORD = re.compile(r"[A-Za-z][A-Za-z']+")
_DANGLING = re.compile(r"(但是|但|可是|不過|不过)[。！？…]*$")


def inserted_subject(row: dict) -> bool:
    """譯文用了「我你他她」，原文卻沒有任何人稱代名詞（粗略的啟發式，只拿來比較各變體）。"""
    return bool(_PRONOUN_OUT.search(row["out"])) and not _PRONOUN_SRC.search(row["src"])


def kept_english(row: dict) -> bool:
    words = [w.lower() for w in _LATIN_WORD.findall(row["src"])]
    return bool(words) and all(w in row["out"].lower() for w in words)


def load_run(path: Path) -> tuple[dict, list[dict]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["meta"], data["rows"]


def cmd_report(args) -> None:
    from mt_model_eval import _bootstrap_ci, _line_scores

    from services.translation.offline_common import looks_not_chinese

    directory = Path(args.dir)
    names = [n for n in args.variants.split(",") if n] or [p.stem for p in sorted(directory.glob("*.json"))]
    base_name = args.baseline
    runs = {n: load_run(directory / f"{n}.json") for n in names if (directory / f"{n}.json").exists()}
    everything = {"dev", "holdout", "probe", "probe2"}
    base_scores = _line_scores(runs[base_name][1], everything) if base_name in runs else {}
    print("| 變體 | dev | holdout | probe | probe2 | 四組平均 | 與基準的差（95% 區間） | 句尾「但是」 | 英文保留（probe-mixed） | 自補主詞 | 假名／外文殘留 | 失敗 | 中位 ms | 提示詞 token |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for name, (meta, rows) in runs.items():
        scored = [r for r in rows if r["split"] in everything and r["ref"] and r["ref"] != SKIP]
        if not scored:
            continue
        cells = [statistics.mean(_line_scores(rows, {s}).values()) for s in ("dev", "holdout", "probe", "probe2")]
        merged = _line_scores(rows, everything)
        if name == base_name or not base_scores:
            delta = "（基準）"
        else:
            diffs = [merged[k] - base_scores[k] for k in merged if k in base_scores]
            low, high = _bootstrap_ci(diffs)
            delta = f"{statistics.mean(diffs):+.1f}（{low:+.1f}～{high:+.1f}）"
        kedo = [r for r in scored if re.search(r"けど$|けれど$", r["src"])]
        dangling = sum(bool(_DANGLING.search(r["out"])) for r in kedo)
        mixed = [r for r in scored if r["scene"].endswith("mixed")]
        kept = sum(kept_english(r) for r in mixed)
        subjects = sum(inserted_subject(r) for r in scored if r["lang"] == "ja")
        leak = sum(looks_not_chinese(r["src"], r["out"]) for r in scored)
        failed = sum(bool(r.get("failed")) for r in scored)
        timed = sorted(r["ms"] for r in rows if r.get("ms") and r["split"] in everything)
        ptoks = [r["ptoks"] for r in rows if r.get("ptoks") and r["split"] in everything]
        print(
            f"| {name} | " + " | ".join(f"{c:.1f}" for c in cells) + f" | {statistics.mean(merged.values()):.1f} | {delta} | "
            f"{dangling}/{len(kedo)} | {kept}/{len(mixed)} | {subjects} | {leak} | {failed} | {timed[len(timed) // 2]:.0f} | {statistics.mean(ptoks):.0f} |"
        )


# ----------------------------------------------------------------------------- 逐句對照與 OpenCC
def cmd_diff(args) -> None:
    """兩個變體譯文不同的句子（含 chrF），挑報告範例、看改動方向用。"""
    import prompt_metrics as pm

    directory = Path(args.dir)
    _m1, rows_a = load_run(directory / f"{args.a}.json")
    _m2, rows_b = load_run(directory / f"{args.b}.json")
    by_key = {(r["scene"], r["i"]): r for r in rows_b}
    shown = 0
    for row in rows_a:
        other = by_key.get((row["scene"], row["i"]))
        if other is None or row["split"] not in args.splits.split(",") or row["out"] == other["out"]:
            continue
        ref = row["ref"] if row["ref"] and row["ref"] != SKIP else ""
        score = f"{pm.chrf(row['out'], ref):.0f}→{pm.chrf(other['out'], ref):.0f}" if ref else "-"
        print(f"[{row['split']}/{row['scene']}] {row['src']}\n   A {row['out']}\n   B {other['out']}\n   參考 {ref}  chrF {score}")
        shown += 1
        if args.limit and shown >= args.limit:
            break
    print(f"（共 {shown} 句不同）")


def cmd_opencc(args) -> None:
    """用各個結果檔裡模型的原始輸出，比較 OpenCC 的幾種轉法：現行 s2twp（簡→繁＋台灣詞彙）、t2tw（繁體只套台灣字形）、完全不轉。
    只列出不同的句子；原始輸出已經是第一行、標點整理過的版本。"""
    from services.translation.offline_translator import clean_output
    from utils import chinese

    seen: dict[str, str] = {}
    for path in args.files:
        _meta, rows = load_run(Path(path))
        for row in rows:
            raw = row.get("raw")
            if raw and row["src"] not in seen:
                seen[row["src"]] = chinese.normalize_punctuation(chinese.strip_skip_leak(clean_output(raw)))
    modes = {
        "s2twp": lambda t: chinese.to_traditional(t),
        "t2tw": lambda t: chinese.to_traditional(t, already_traditional=True),
        "none": lambda t: t,
    }
    diffs = {name: [] for name in modes if name != "s2twp"}
    for source, text in seen.items():
        current = modes["s2twp"](text)
        for name in diffs:
            alt = modes[name](text)
            if alt != current:
                diffs[name].append((source, text, current, alt))
    print(f"{len(seen)} 句（各結果檔去重）")
    for name, items in diffs.items():
        print(f"\n## s2twp 與 {name} 不同：{len(items)} 句")
        for source, text, current, alt in items:
            print(f"- {source}\n    模型原文 {text}\n    s2twp   {current}\n    {name:7s} {alt}")


def cmd_resample(args) -> None:
    """貪婪解碼翻壞的句子（假名、外文殘留；生成時不擋詞的結果檔裡抓）改用取樣重翻：同一批句子、同樣的種子，
    比較 top-p 0.8（Qwen 官方建議，現行）與 0.6（Hy-MT 官方建議）：重翻幾次裡有幾次翻成像中文的譯文。"""
    from services.translation.llama_backend import END_TOKEN
    from services.translation.offline_common import looks_not_chinese
    from services.translation.offline_translator import clean_output
    from services.translation.token_filter import bans_for

    pool: dict[str, dict] = {}
    for path in args.files:
        _meta, rows = load_run(Path(path))
        for row in rows:
            if row.get("skipped") or not row.get("prompt") or row["split"] in ("sound", "ctx"):
                continue
            if looks_not_chinese(row["src"], clean_output(row["raw"])):
                pool.setdefault(row["prompt"], row)
    print(f"{len(pool)} 句貪婪解碼翻壞（不重複的提示詞）")
    if not pool:
        return
    scratch = tempfile.mkdtemp(prefix="hymt_")
    os.environ["LOCALAPPDATA"] = scratch
    os.environ["SCREEN_TRANSLATOR_CONFIG"] = str(Path(scratch) / "config.json")
    translator = make_translator(args.model, VARIANTS["plain-noretry"], args.threads)
    translator.warmup()
    engine = translator._llama
    seeds = range(1, args.seeds + 1)
    totals = {top_p: [0, 0] for top_p in args.top_p}
    fixed_by_bans = 0
    for prompt, row in pool.items():
        cells = []
        processor = engine._ban_processor(bans_for(row["src"]), ()) if args.bans else None
        extra = {}
        if processor is not None:
            from llama_cpp import LogitsProcessorList

            extra["logits_processor"] = LogitsProcessorList([processor])
        greedy = clean_output(
            engine._llama.create_completion(prompt, max_tokens=160, stop=[END_TOKEN], temperature=0.0, top_k=1, **extra)["choices"][0]["text"]
        )
        ok = bool(greedy) and not looks_not_chinese(row["src"], greedy)
        fixed_by_bans += ok
        cells.append(f"貪婪＋擋詞：{greedy}（{'好' if ok else '仍壞'}）")
        for top_p in args.top_p:
            good = 0
            for seed in seeds:
                processor = engine._ban_processor(bans_for(row["src"]), ()) if args.bans else None
                extra = {}
                if processor is not None:
                    from llama_cpp import LogitsProcessorList

                    extra["logits_processor"] = LogitsProcessorList([processor])
                result = engine._llama.create_completion(
                    prompt, max_tokens=160, stop=[END_TOKEN], temperature=0.7, top_p=top_p, top_k=20, repeat_penalty=1.05, seed=seed, **extra
                )
                text = clean_output(result["choices"][0]["text"])
                good += bool(text) and not looks_not_chinese(row["src"], text)
            cells.append(f"top_p {top_p}: {good}/{len(seeds)}")
            totals[top_p][0] += good
            totals[top_p][1] += len(seeds)
        print(f"- {row['src']}\n    貪婪：{clean_output(row['raw'])}    " + "　".join(cells), flush=True)
    print(f"貪婪解碼加上生成時擋詞：{fixed_by_bans}/{len(pool)} 句不再夾雜外文")
    for top_p, (good, count) in totals.items():
        print(f"top_p {top_p}：{good}/{count} 次重翻翻成像中文的譯文")
    sys.stdout.flush()
    os._exit(0)


def cmd_merge(args) -> None:
    """把分開跑的結果檔（自編題庫一個、真實歌詞一個）併成一個結果檔，給 ``mt_model_judge.py build`` 用。"""
    keep = set(args.keep.split(","))
    rows: list[dict] = []
    meta: dict = {}
    for path in args.files:
        run_meta, run_rows = load_run(Path(path))
        meta = meta or dict(run_meta)
        rows += [row for row in run_rows if row["split"] in keep]
    meta["variant"] = args.label
    Path(args.out).write_text(json.dumps({"meta": meta, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(rows)} 句 → {args.out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="依序跑變體（已有結果檔的略過）")
    run.add_argument("--model", default=str(ROOT / "models" / "translation" / "hy-mt3-1.8b-gguf-q8_0"))
    run.add_argument("--variants", required=True, help="逗號分隔；可用：" + "、".join(VARIANTS))
    run.add_argument("--out", default=str(ROOT / "val_data" / "prompt_tuning" / "hymt_tuning" / "runs"))
    run.add_argument("--threads", type=int, default=6)
    run.add_argument("--gpu", default="cpu", help="運算裝置：cpu（預設）、auto 或 GPU 名稱")
    run.add_argument("--force", action="store_true")
    run.add_argument("--max-scenes", type=int, default=0, help="每組題只跑前幾個場景（冒煙測試用）")
    report = sub.add_parser("report", help="各變體的 chrF 與瑕疵計數")
    report.add_argument("--dir", default=str(ROOT / "val_data" / "prompt_tuning" / "hymt_tuning" / "runs"))
    report.add_argument("--variants", default="")
    report.add_argument("--baseline", default="plain-noretry")
    diff = sub.add_parser("diff", help="兩個變體譯文不同的句子")
    diff.add_argument("a")
    diff.add_argument("b")
    diff.add_argument("--dir", default=str(ROOT / "val_data" / "prompt_tuning" / "hymt_tuning" / "runs"))
    diff.add_argument("--splits", default="dev,holdout,probe,probe2")
    diff.add_argument("--limit", type=int, default=0)
    opencc = sub.add_parser("opencc", help="OpenCC 轉法比較（用結果檔裡的原始輸出）")
    opencc.add_argument("files", nargs="+")
    resample = sub.add_parser("resample", help="貪婪翻壞的句子改用取樣重翻：top-p 0.8 對 0.6")
    resample.add_argument("files", nargs="+")
    resample.add_argument("--model", default=str(ROOT / "models" / "translation" / "hy-mt3-1.8b-gguf-q8_0"))
    resample.add_argument("--threads", type=int, default=6)
    resample.add_argument("--seeds", type=int, default=10)
    resample.add_argument("--top-p", type=float, nargs="+", default=[0.8, 0.6])
    resample.add_argument("--bans", action="store_true", help="像正式程式一樣在生成時擋詞")
    merge = sub.add_parser("merge", help="併結果檔")
    merge.add_argument("files", nargs="+")
    merge.add_argument("--out", required=True)
    merge.add_argument("--label", required=True)
    merge.add_argument("--keep", default="dev,holdout,probe,probe2,hist-val,ctx")
    args = parser.parse_args()
    {"merge": cmd_merge, "run": cmd_run, "report": cmd_report, "diff": cmd_diff, "opencc": cmd_opencc, "resample": cmd_resample}[args.command](args)


if __name__ == "__main__":
    main()
