"""前文視窗實驗：用真實的字幕紀錄，依原本的順序與時間一句一句翻，量每一句進模型要重算多少 token、花多少時間。

為什麼要重播連續的字幕：前文視窗（``translation.context_window_max``）的效果只有在連續的句子上才看得出來；
``history_tuning.py sample`` 抽的是每個場景三句、彼此不連續的句子，量不出來。

做法：從輸出紀錄取目前模型的字幕，去掉連續重複（監控每一輪都重新辨識同一句），挑幾段「相鄰兩句間隔不超過前文有效期限」的連續句子
（``--chunks`` 段、每段 ``--chunk-len`` 句，固定種子，存成 ``stream.json`` 讓各個設定與各個模型重播同一批），
翻譯器的時鐘換成紀錄的時間（前文的有效期限照真實的間隔算），每段先清掉前文，一句一句交給正式的 ``OfflineTranslator``。
每個視窗設定（``--windows 2,4,8``：2 = 舊的滑動視窗，其他 = ``context_window_max``）輪流跑每一段，
這樣機器忽快忽慢（降頻、背景程式）對每個設定的影響一樣。

每次呼叫 ``LlamaCppEngine.complete`` 都用 ``llama_perf_context`` 記實際預填的 token 數與時間、生成的 token 數與時間。
結果檔和 ``tune_prompts.py`` 同格式（``prompt_judge.py build`` 可以直接拿來盲測），另外多記預填與生成的數字。

    python scripts/context_window_replay.py --model qwen3-4b-gguf-q4_k_m --windows 2,4,8 --out val_data/prompt_tuning/context_window

字幕有版權：``stream.json`` 與結果檔一律放在 ``val_data/``（不進版控），報告裡只寫數字。
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys
import tempfile
import time as real_time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import history_tuning  # noqa: E402


# ----------------------------------------------------------------------------- 取樣：連續的字幕
def build_stream(rows: list[dict]) -> list[dict]:
    """依時間順序、去掉連續重複的字幕（監控每一輪都重新辨識同一句，程式只翻一次）。"""
    stream, last = [], None
    for row in rows:
        if row["src"] == last:
            continue
        stream.append(row)
        last = row["src"]
    return stream


def continuous_starts(stream: list[dict], length: int, ttl: float = history_tuning.CONTEXT_TTL_SECONDS) -> list[int]:
    """哪些位置開始的 ``length`` 句是連續的：相鄰兩句的間隔都不超過前文的有效期限，而且在同一天。"""
    starts = []
    for start in range(0, len(stream) - length + 1):
        window = stream[start : start + length]
        if all(
            b["day"] == a["day"] and (b["_start"] - a["_end"]).total_seconds() <= ttl
            for a, b in zip(window, window[1:])
        ):
            starts.append(start)
    return starts


def pick_chunks(stream: list[dict], count: int, length: int, seed: int) -> list[list[dict]]:
    """固定種子隨機挑 ``count`` 段互不重疊的連續字幕，盡量分散在不同的日子；回傳依時間排序。"""
    candidates = continuous_starts(stream, length)
    if not candidates:
        raise SystemExit(f"找不到連續 {length} 句的字幕段落；調小 --chunk-len 或放寬日期範圍")
    rng = random.Random(seed)
    rng.shuffle(candidates)
    chosen: list[int] = []
    used_days: set[str] = set()
    for allow_same_day in (False, True):  # 先挑不同日子的，不夠再補同一天的
        for start in candidates:
            if len(chosen) == count:
                break
            if any(abs(start - other) < length for other in chosen):
                continue
            if not allow_same_day and stream[start]["day"] in used_days:
                continue
            chosen.append(start)
            used_days.add(stream[start]["day"])
    if len(chosen) < count:
        raise SystemExit(f"只找得到 {len(chosen)} 段互不重疊的連續字幕，少於要的 {count} 段")
    return [stream[start : start + length] for start in sorted(chosen)]


def load_or_build_stream(args) -> list[dict]:
    path = Path(args.out) / "stream.json"
    if path.exists() and not args.rebuild_stream:
        return json.loads(path.read_text(encoding="utf-8"))["chunks"]
    logs = Path(args.logs) if args.logs else history_tuning.default_logs_dir()
    model = args.log_model or history_tuning.current_model_label(logs)
    rows = history_tuning.read_rows(logs, model, args.since, args.until)
    chunks = pick_chunks(build_stream(rows), args.chunks, args.chunk_len, args.seed)
    payload = {
        "meta": {"log_model": model, "seed": args.seed, "chunk_len": args.chunk_len, "since": args.since, "until": args.until},
        "chunks": [
            [
                {"src": r["src"], "day": r["day"], "start": r["start"], "t": r["_start"].timestamp(), "lang": history_tuning.language_of(r["src"])}
                for r in chunk
            ]
            for chunk in chunks
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    return payload["chunks"]


# ----------------------------------------------------------------------------- 統計
def summarize(rows: list[dict]) -> dict:
    """一個設定的總結：每句進模型的 token 數與時間。``rows`` 是這個設定所有句子的結果。"""
    def col(key):
        return [r[key] for r in rows]

    wall = col("ms")
    prefill, decode = sum(col("t_p_eval")), sum(col("t_eval"))
    return {
        "sentences": len(rows),
        "ms_mean": round(statistics.mean(wall), 1),
        "ms_median": round(statistics.median(wall), 1),
        "ms_p90": round(sorted(wall)[int(len(wall) * 0.9) - 1], 1),
        "prefill_tokens_mean": round(statistics.mean(col("n_p_eval")), 1),
        "prefill_tokens_median": statistics.median(col("n_p_eval")),
        "prefill_ms_mean": round(statistics.mean(col("t_p_eval")), 1),
        "decode_tokens_mean": round(statistics.mean(col("n_eval")), 1),
        "decode_ms_mean": round(statistics.mean(col("t_eval")), 1),
        "prefill_share": round(prefill / max(prefill + decode, 1e-9), 3),
        "calls_mean": round(statistics.mean(col("calls")), 2),
        "history_turns_mean": round(statistics.mean(col("history")), 2),
        "prompt_tokens_mean": round(statistics.mean(col("prompt_tokens")), 1),
    }


# ----------------------------------------------------------------------------- 主程式
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="模型資料夾名稱，例如 qwen3-4b-gguf-q4_k_m")
    parser.add_argument("--windows", default="2,4,8", help="視窗設定，逗號分隔：2 = 舊的滑動視窗（context_size），其他 = context_window_max")
    parser.add_argument("--out", default=str(ROOT / "val_data" / "prompt_tuning" / "context_window"))
    parser.add_argument("--logs", default="", help="輸出紀錄資料夾（預設自動找）")
    parser.add_argument("--log-model", default="", help="取哪個模型的字幕當題目（預設目前使用的模型）")
    parser.add_argument("--since", default="2000-01-01")
    parser.add_argument("--until", default="2999-12-31")
    parser.add_argument("--chunks", type=int, default=5)
    parser.add_argument("--chunk-len", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--rebuild-stream", action="store_true", help="重新挑字幕段落（預設沿用 --out 裡的 stream.json）")
    parser.add_argument("--context-size", type=int, default=2)
    parser.add_argument("--lyrics", choices=["on", "off"], default="on", help="歌詞模式（預設跟目前的設定一樣：開）")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--gpu-layers", type=int, default=0, help="0 = 只用 CPU（預設），-1 = 有 GPU 版就全上")
    parser.add_argument("--max-sentences", type=int, default=0, help="每段最多翻幾句（冒煙測試用）")
    parser.add_argument("--tag", default="", help="結果檔名稱的前綴（預設用模型簡稱）")
    args = parser.parse_args()

    windows = [int(w) for w in args.windows.split(",") if w]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    chunks = load_or_build_stream(args)
    if args.max_sentences:
        chunks = [chunk[: args.max_sentences] for chunk in chunks]
    total = sum(len(c) for c in chunks)
    print(f"{len(chunks)} 段連續字幕、共 {total} 句；視窗設定 {windows}；模型 {args.model}", flush=True)

    # 在匯入 app 之前先把使用者資料夾指到暫存資料夾，不碰真正的設定、快取、輸出紀錄
    scratch = tempfile.mkdtemp(prefix="ocrwin_")
    os.environ["LOCALAPPDATA"] = scratch
    os.environ["SCREEN_TRANSLATOR_CONFIG"] = str(Path(scratch) / "config.json")

    import llama_cpp

    from app.config import AppConfig
    from services.translation import offline_translator as module
    from services.translation.factory import create_translator

    config = AppConfig(Path(scratch) / "config.json")
    section = config.section("translation")
    section.update(use_context=True, context_size=args.context_size, skip_sounds=True, retry_non_chinese=True, lyrics_mode=args.lyrics == "on")
    section["offline"].update(model_name=args.model, threads=args.threads, gpu_layers=args.gpu_layers)
    translator = create_translator("offline", section, cache=None)
    started = real_time.perf_counter()
    translator.warmup()
    print(f"載入＋預熱 {real_time.perf_counter() - started:.1f} 秒，裝置＝{translator.device}", flush=True)

    # 時鐘換成紀錄的時間：前文的有效期限（context_ttl_seconds）照真實的間隔算
    clock = {"now": 0.0}

    class SimulatedTime:
        def time(self) -> float:
            return clock["now"]

        def __getattr__(self, name):
            return getattr(real_time, name)

    module.time = SimulatedTime()

    engine = translator._llama
    llama = engine._llama
    context_ptr = llama._ctx.ctx
    calls: list[dict] = []
    original_complete = engine.complete

    def measured_complete(prompt, max_tokens, prefix="", **kwargs):
        llama_cpp.llama_perf_context_reset(context_ptr)
        began = real_time.perf_counter()
        result = original_complete(prompt, max_tokens, prefix=prefix, **kwargs)
        wall = (real_time.perf_counter() - began) * 1000
        perf = llama_cpp.llama_perf_context(context_ptr)
        calls.append({
            "wall": wall, "n_p_eval": perf.n_p_eval, "t_p_eval": perf.t_p_eval_ms, "n_eval": perf.n_eval, "t_eval": perf.t_eval_ms,
            "prompt_tokens": len(llama.tokenize(prompt.encode("utf-8"), add_bos=False, special=True)),
        })
        return result

    engine.complete = measured_complete
    history_sizes: list[int] = []
    original_context_for = translator._context_for

    def recording_context_for(text, *args, **kwargs):
        window = original_context_for(text, *args, **kwargs)
        history_sizes.append(len(window))
        return window

    translator._context_for = recording_context_for

    errors = 0
    results: dict[int, list[dict]] = {w: [] for w in windows}
    run_seconds: dict[int, float] = {w: 0.0 for w in windows}
    for chunk_index, chunk in enumerate(chunks):
        order = windows[chunk_index % len(windows):] + windows[: chunk_index % len(windows)]  # 輪流當第一個跑
        for window in order:
            translator.config["context_window_max"] = 0 if window <= args.context_size else window
            translator.reset_context()
            chunk_started = real_time.perf_counter()
            for index, item in enumerate(chunk):
                clock["now"] = item["t"]
                calls.clear()
                history_sizes.clear()
                began = real_time.perf_counter()
                try:
                    output = translator.translate([item["src"]], "auto", "zh-hant")[0]
                    failed = 0 in translator.last_failed_indices
                except Exception as exc:  # 單句失敗不要讓整批白跑
                    output, failed = f"<<錯誤：{exc}>>", True
                ms = (real_time.perf_counter() - began) * 1000
                errors = errors + 1 if output.startswith("<<錯誤") else 0
                if errors >= 3:  # 連續出錯多半是程式壞了：不要空等整批
                    raise SystemExit(f"連續 {errors} 句翻譯出錯，停止：{output}")
                results[window].append({
                    "scene": f"w{chunk_index:02d}", "kind": "lyrics" if args.lyrics == "on" else "dialogue", "lang": item["lang"],
                    "split": "win", "i": index, "src": item["src"], "ref": "", "out": output, "failed": failed,
                    "calls": len(calls), "ms": round(ms, 1),
                    "n_p_eval": sum(c["n_p_eval"] for c in calls), "t_p_eval": round(sum(c["t_p_eval"] for c in calls), 1),
                    "n_eval": sum(c["n_eval"] for c in calls), "t_eval": round(sum(c["t_eval"] for c in calls), 1),
                    "prompt_tokens": sum(c["prompt_tokens"] for c in calls) // max(len(calls), 1),
                    "history": history_sizes[0] if history_sizes else 0,
                })
            run_seconds[window] += real_time.perf_counter() - chunk_started
        done = sum(len(r) for r in results.values()) // len(windows)
        print(f"  第 {chunk_index + 1}/{len(chunks)} 段完成（{done}/{total} 句 × {len(windows)} 種視窗）", flush=True)

    short = args.model.replace("-instruct", "").replace("-gguf", "")
    tag = args.tag or short
    summary = {}
    for window in windows:
        label = f"win{window}"
        rows = results[window]
        meta = {
            "model": args.model, "variant": label, "lyrics_mode": args.lyrics == "on", "device": translator.device,
            "context": True, "context_size": args.context_size, "context_window_max": 0 if window <= args.context_size else window,
            "threads": args.threads, "gpu_layers": args.gpu_layers, "prompt_version": module.PROMPT_VERSION,
            "seconds": round(run_seconds[window], 1), "backend": getattr(llama_cpp, "__version__", ""),
        }
        path = out_dir / f"{tag}__{label}__lyrics-{args.lyrics}.json"
        path.write_text(json.dumps({"meta": meta, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
        summary[label] = summarize(rows)
        print(f"{label}: {json.dumps(summary[label], ensure_ascii=False)} → {path.name}", flush=True)

    base = f"win{windows[0]}"
    if len(windows) > 1:
        a = {(r["scene"], r["i"]): r["out"] for r in results[windows[0]]}
        for window in windows[1:]:
            same = sum(1 for r in results[window] if a.get((r["scene"], r["i"])) == r["out"])
            print(f"win{window} 與 {base} 譯文完全相同：{same}/{len(results[window])}", flush=True)
    (out_dir / f"{tag}__summary__lyrics-{args.lyrics}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    translator.close()
    sys.stdout.flush()
    os._exit(0)  # llama.cpp 結束時偶爾卡住；結果都已經存好


if __name__ == "__main__":
    main()
