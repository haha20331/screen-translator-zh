"""貪婪解碼與取樣解碼的比較：用題庫（``prompt_corpus``）把每個場景翻過，存譯文、耗時、進模型次數與產生的詞數。

兩種解碼（``services/translation/llama_backend.py`` 的 ``complete``）：

- ``greedy``：溫度 0、top-k 1（程式預設，每次結果相同）。
- ``sample-s<N>``：每一次進模型都帶種子 N，改用 Qwen 官方建議的取樣（溫度 0.7、top-p 0.8、top-k 20、重複懲罰 1.05）。
  同一個種子結果可重現；用多個種子看取樣本身的變異。
  注意：每一句都用同一個種子，所以每一句都從同一串亂數開始，結果明顯受種子影響（實測不同種子的 chrF 可差到 7 點），
  量到的是「這個種子」，不一定是一般取樣的平均表現。

其餘設定和程式實際執行時一樣（和 ``tune_prompts.py`` 相同）：正式的 ``OfflineTranslator``、上下文兩句、略過擬聲詞、
避免夾雜外文（生成時擋詞＋重翻）、翻譯快取關閉、每個場景開始前清掉前文。

量時間要公平：電腦平常很忙，同一組設定前後會差 15～30%，所以**每個場景輪流換解碼方式**（場景 1 先跑 greedy、場景 2 先跑
第一個取樣……），不是整批跑完一種再跑下一種。

用法（Windows 原生 Python，才有 llama-cpp-python）::

    python scripts/compare_decoding.py run --model qwen2.5-3b-instruct-gguf-q4_k_m --seeds 1,2,3
    python scripts/compare_decoding.py summary val_data/prompt_tuning/runs_decoding

結果檔格式和 ``tune_prompts.py`` 相同（多了 ``llm_ms``、``tokens`` 兩欄），可以直接交給
``prompt_metrics.py``（chrF、瑕疵計數）與 ``prompt_judge.py``（盲測）。結果檔含紀錄檔來的真實歌詞，放在 ``val_data/``（不進版控）。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

DEFAULT_OUT = ROOT / "val_data" / "prompt_tuning" / "runs_decoding"
DEFAULT_LOGS = os.path.join(os.environ.get("LOCALAPPDATA", ""), "ScreenTranslator", "output")


# ----------------------------------------------------------------------------- 信心統計
class StepRecorder:
    """llama-cpp-python 的 ``logits_processor``：只讀不改，記下每個生成步驟的信心統計（``--confidence`` 才會用到）。

    每個步驟看到的是還沒套用擋詞遮罩、也還沒除以溫度的原始分數 ``z``（要放在擋詞處理器前面）。選中的詞要到
    下一個步驟才知道（``input_ids`` 的最後一個），所以每個步驟延到下一次呼叫才結算；最後一步是結束符號，
    它的結算另外記成 ``lp_end``（模型有多確定「句子到這裡結束」）。

    每步記錄：``lp`` 選中詞的對數機率、``top_lp`` 第一名的對數機率、``gap`` 第一名與第二名的對數機率差、
    ``ent`` 這一步的熵、``top1`` 選中的是不是第一名（貪婪時等於沒被擋詞改掉）。
    """

    def __init__(self, end_id: int) -> None:
        import numpy as np

        self._np = np
        self.end_id = end_id
        self.steps: list[dict] = []
        self._prev: tuple | None = None

    def __call__(self, input_ids, scores):
        np = self._np
        z = np.asarray(scores, dtype=np.float32)
        if self._prev is not None:
            self.steps.append(self._close(int(input_ids[-1])))
        peak = float(z.max())
        e = np.exp(z - peak)
        total = float(e.sum())
        lse = peak + math.log(total)
        pair = np.argpartition(z, -2)[-2:]
        first, second = (int(pair[1]), int(pair[0])) if z[pair[1]] >= z[pair[0]] else (int(pair[0]), int(pair[1]))
        entropy = lse - float(np.dot(e, z)) / total
        self._prev = (z.copy(), lse, first, float(z[first]) - lse, float(z[first] - z[second]), entropy)
        return scores

    def _close(self, chosen: int) -> dict:
        z, lse, first, top_lp, gap, entropy = self._prev
        return {"lp": float(z[chosen]) - lse, "top_lp": top_lp, "gap": gap, "ent": entropy, "top1": chosen == first}

    def summary(self, finish_reason: str) -> dict | None:
        steps = self.steps
        if not steps:
            return None
        mean = statistics.fmean

        def pick(name: str) -> list[float]:
            return [step[name] for step in steps]

        out = {
            "n": len(steps), "finish": finish_reason,
            "mean_lp": mean(pick("lp")), "sum_lp": sum(pick("lp")), "min_lp": min(pick("lp")), "first_lp": steps[0]["lp"],
            "mean_top_lp": mean(pick("top_lp")), "mean_gap": mean(pick("gap")), "min_gap": min(pick("gap")),
            "mean_ent": mean(pick("ent")), "max_ent": max(pick("ent")), "frac_top1": mean(1.0 if s["top1"] else 0.0 for s in steps),
        }
        if finish_reason == "stop" and self._prev is not None:
            z, lse, _first, _top_lp, _gap, entropy = self._prev
            out["lp_end"] = float(z[self.end_id]) - lse
            out["ent_end"] = entropy
        return {key: (round(value, 4) if isinstance(value, float) else value) for key, value in out.items()}


# ----------------------------------------------------------------------------- 跑實驗
def run(args) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    import prompt_corpus

    splits = [item for item in args.splits.split(",") if item]
    scenes = [s for s in prompt_corpus.SCENES if s["split"] in splits]
    if any(item.startswith("log-") for item in splits):
        scenes += [s for s in prompt_corpus.log_scenes(args.logs) if s["split"] in splits]
    if args.max_scenes:
        scenes = scenes[: args.max_scenes]
    seeds = [int(item) for item in args.seeds.split(",") if item]
    arms: list[tuple[str, int | None]] = [("greedy", None)] + [(f"sample-s{seed}", seed) for seed in seeds]

    # 在匯入 app 之前先把使用者資料夾指到暫存資料夾，不碰真正的設定、快取、輸出紀錄
    scratch = tempfile.mkdtemp(prefix="ocrdecode_")
    os.environ["LOCALAPPDATA"] = scratch
    os.environ["SCREEN_TRANSLATOR_CONFIG"] = str(Path(scratch) / "config.json")

    from app.config import AppConfig
    from services.translation import offline_translator as module
    from services.translation.factory import create_translator

    config = AppConfig(Path(scratch) / "config.json")
    section = config.section("translation")
    section.update(use_context=True, context_size=2, skip_sounds=True, retry_non_chinese=True)
    section["offline"].update(model_name=args.model, threads=args.threads, gpu_layers=args.gpu_layers)
    translator = create_translator("offline", section, cache=None)
    started = time.perf_counter()
    translator.warmup()
    print(f"載入＋預熱 {time.perf_counter() - started:.1f} 秒，裝置＝{translator.device}，{len(scenes)} 個場景、"
          f"{sum(len(s['lines']) for s in scenes)} 句，解碼方式 {[name for name, _ in arms]}", flush=True)

    engine = translator._llama
    state: dict = {"seed": None, "calls": 0, "llm_ms": 0.0, "texts": [], "conf": []}
    original_complete = engine.complete

    def wrapped_complete(*a, **k):
        if state["seed"] is not None:
            k.setdefault("seed", state["seed"])  # 程式自己重翻時帶的種子照舊；其餘每次進模型都用這個種子取樣
        began = time.perf_counter()
        text = original_complete(*a, **k)
        state["llm_ms"] += (time.perf_counter() - began) * 1000
        state["calls"] += 1
        state["texts"].append(text)
        return text

    engine.complete = wrapped_complete

    if args.confidence:
        from llama_cpp import LogitsProcessorList

        llama = engine._llama
        end_id = int(llama.tokenize(b"<|im_end|>", add_bos=False, special=True)[0])
        original_create = llama.create_completion

        def create_completion(prompt, **kw):
            recorder = StepRecorder(end_id)  # 放在擋詞處理器前面，看到的是原始分數
            kw["logits_processor"] = LogitsProcessorList([recorder, *(kw.get("logits_processor") or [])])
            result = original_create(prompt, **kw)
            state["conf"].append(recorder.summary(result["choices"][0]["finish_reason"]))
            return result

        llama.create_completion = create_completion

    def translate_scene(scene: dict, seed: int | None, keep: list[dict] | None) -> None:
        state["seed"] = seed
        translator.reset_context()
        for index, (source, reference) in enumerate(scene["lines"]):
            state.update(calls=0, llm_ms=0.0, texts=[], conf=[])
            began = time.perf_counter()
            try:
                output = translator.translate([source], "auto", "zh-hant")[0]
                failed = 0 in translator.last_failed_indices
            except Exception as exc:  # 單句失敗不要讓整批白跑
                output, failed = f"<<錯誤：{exc}>>", True
            ms = round((time.perf_counter() - began) * 1000, 1)
            if keep is None:
                continue
            tokens = sum(len(engine._llama.tokenize(t.encode("utf-8"), add_bos=False)) for t in state["texts"])  # 計時之外才算
            keep.append({
                "scene": scene["id"], "kind": scene["kind"], "lang": scene["lang"], "split": scene["split"],
                "i": index, "src": source, "ref": reference, "out": output, "failed": failed,
                "calls": state["calls"], "ms": ms, "llm_ms": round(state["llm_ms"], 1), "tokens": tokens,
                **({"raw": list(state["texts"]), "conf": state["conf"]} if args.confidence else {}),
            })

    # 暖機：每一種解碼方式先翻一個場景（不記錄），避免第一次用到的初始化計入耗時
    for _name, seed in arms:
        translator.config["lyrics_mode"] = False
        translate_scene(scenes[0], seed, None)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    short = args.model.replace("-instruct", "").replace("-gguf", "")
    for mode in [m for m in args.modes.split(",") if m]:
        translator.config["lyrics_mode"] = mode == "on"
        rows: dict[str, list[dict]] = {name: [] for name, _ in arms}
        seconds = {name: 0.0 for name, _ in arms}
        run_started = time.perf_counter()
        for number, scene in enumerate(scenes):
            shift = number % len(arms)
            for name, seed in arms[shift:] + arms[:shift]:  # 每個場景輪流換誰先跑
                scene_started = time.perf_counter()
                translate_scene(scene, seed, rows[name])
                seconds[name] += time.perf_counter() - scene_started
            if (number + 1) % 5 == 0 or number + 1 == len(scenes):
                print(f"  歌詞模式 {mode}：{number + 1}/{len(scenes)} 個場景，{time.perf_counter() - run_started:.0f} 秒", flush=True)
        for name, seed in arms:
            meta = {
                "model": args.model, "variant": name, "decoding": "greedy" if seed is None else "sampling", "seed": seed,
                "lyrics_mode": mode == "on", "device": translator.device, "context": True, "context_size": 2,
                "skip_sounds": True, "retry_non_chinese": True, "threads": args.threads, "gpu_layers": args.gpu_layers,
                "prompt_version": module.PROMPT_VERSION, "seconds": round(seconds[name], 1),
            }
            path = out_dir / f"{name}__{short}__lyrics-{mode}.json"
            path.write_text(json.dumps({"meta": meta, "rows": rows[name]}, ensure_ascii=False, indent=1), encoding="utf-8")
            median = statistics.median(r["ms"] for r in rows[name]) if rows[name] else 0
            print(f"  {name} / 歌詞模式 {mode}: {len(rows[name])} 句，{seconds[name]:.0f} 秒（中位 {median:.0f} ms）→ {path.name}", flush=True)
    translator.close()
    sys.stdout.flush()
    os._exit(0)  # llama.cpp 的 Vulkan 版結束時偶爾卡住；結果都已經存好


# ----------------------------------------------------------------------------- 彙總
def _load(folder: Path) -> dict[str, dict[str, dict]]:
    """{歌詞模式: {解碼方式: 結果檔}}"""
    found: dict[str, dict[str, dict]] = {}
    for path in sorted(folder.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        meta = data["meta"]
        found.setdefault("on" if meta["lyrics_mode"] else "off", {})[meta["variant"]] = data
    return found


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[int(fraction * (len(ordered) - 1))]


def _bootstrap(diffs: list[float], rounds: int = 2000) -> tuple[float, float]:
    rng = random.Random(0)
    means = sorted(statistics.mean(rng.choices(diffs, k=len(diffs))) for _ in range(rounds))
    return means[int(0.025 * rounds)], means[int(0.975 * rounds)]


def _norm(text: str) -> str:
    return "".join(text.split())


def summary(args) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    splits = set(args.splits.split(",")) if args.splits else None
    for mode, arms in sorted(_load(Path(args.folder)).items(), reverse=True):
        names = ["greedy"] + sorted(n for n in arms if n != "greedy")
        rows = {n: [r for r in arms[n]["rows"] if not splits or r["split"] in splits] for n in names if n in arms}
        meta = arms[names[0]]["meta"] if names[0] in arms else next(iter(arms.values()))["meta"]
        print(f"\n### 歌詞模式{'開' if mode == 'on' else '關'}（{meta['model']}，{meta['device']}，{meta['threads']} 執行緒）\n")
        print("| 解碼 | 句 | 中位 ms | 平均 ms | p90 ms | 進模型次數／句 | 重翻句數 | 詞數／句 | 模型 ms／詞（含預填） | 全部秒數 |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        for name, data in rows.items():
            ms = [r["ms"] for r in data]
            tokens, llm = sum(r.get("tokens", 0) for r in data), sum(r.get("llm_ms", 0) for r in data)
            retried = sum(1 for r in data if r["calls"] > 1)
            print(f"| {name} | {len(data)} | {statistics.median(ms):.0f} | {statistics.mean(ms):.0f} | {_percentile(ms, 0.9):.0f} | "
                  f"{statistics.mean(r['calls'] for r in data):.2f} | {retried} | {tokens / len(data):.1f} | "
                  f"{(llm / tokens if tokens else 0):.1f} | {sum(ms) / 1000:.0f} |")
        if "greedy" in rows:
            print("\n每句耗時的配對差（取樣 − 貪婪，同一句；95% 信賴區間是句子重抽樣）：\n")
            print("| 取樣種子 | 平均差 ms | 95% 信賴區間 | 中位數差 ms | 取樣較慢的句子 |")
            print("|---|---|---|---|---|")
            base = {(r["scene"], r["i"]): r for r in rows["greedy"]}
            for name in names[1:]:
                if name not in rows:
                    continue
                diffs = [r["ms"] - base[(r["scene"], r["i"])]["ms"] for r in rows[name] if (r["scene"], r["i"]) in base]
                low, high = _bootstrap(diffs)
                slower = sum(1 for d in diffs if d > 0)
                print(f"| {name} | {statistics.mean(diffs):+.0f} | {low:+.0f} ～ {high:+.0f} | {statistics.median(diffs):+.0f} | {slower}/{len(diffs)} |")
        print("\n譯文一致率（兩個結果完全相同的句子比例，空白不計）：\n")
        print("| | " + " | ".join(names) + " |")
        print("|---|" + "---|" * len(names))
        for first in names:
            cells = []
            for second in names:
                if first not in rows or second not in rows:
                    cells.append("-")
                    continue
                other = {(r["scene"], r["i"]): r for r in rows[second]}
                same = [_norm(r["out"]) == _norm(other[(r["scene"], r["i"])]["out"]) for r in rows[first] if (r["scene"], r["i"]) in other]
                cells.append(f"{100 * sum(same) / len(same):.0f}%")
            print(f"| **{first}** | " + " | ".join(cells) + " |")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p_run = sub.add_parser("run", help="跑實驗，存結果檔")
    p_run.add_argument("--model", default="qwen2.5-3b-instruct-gguf-q4_k_m", help="模型資料夾名稱")
    p_run.add_argument("--seeds", default="1,2,3", help="取樣用的種子，逗號分隔（每個種子一組取樣結果）")
    p_run.add_argument("--confidence", action="store_true",
                       help="記錄每一句、每次進模型的信心統計（詞機率、與第二名的差、熵）和模型的原始輸出；耗時會多一點，不能和沒開的比")
    p_run.add_argument("--modes", default="off,on", help="歌詞模式：off、on，逗號分隔")
    p_run.add_argument("--splits", default="dev,holdout,log-dev,log-holdout")
    p_run.add_argument("--out", default=str(DEFAULT_OUT))
    p_run.add_argument("--logs", default=DEFAULT_LOGS, help="程式的輸出紀錄資料夾（取真實歌詞用）")
    p_run.add_argument("--threads", type=int, default=6)
    p_run.add_argument("--gpu-layers", type=int, default=-1, help="-1 = 有 GPU 版就全上（和程式預設一樣），0 = 只用 CPU")
    p_run.add_argument("--max-scenes", type=int, default=0, help="最多跑幾個場景（冒煙測試用）")
    p_run.set_defaults(func=run)
    p_sum = sub.add_parser("summary", help="彙總耗時與譯文一致率")
    p_sum.add_argument("folder")
    p_sum.add_argument("--splits", default="")
    p_sum.set_defaults(func=summary)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
