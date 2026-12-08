"""信心探針：把已經存下來的譯文（``compare_decoding.py`` 的結果檔，貪婪與取樣）逐句用模型「強制照寫」一遍，
記下模型對自己這句譯文的信心統計（每個詞的機率、與第二名的差、熵、結束符號的機率）。

為什麼不直接重新生成：取樣的譯文換一台機器（CPU 與內顯的數值有細微差異）就會完全不同，已經請評審打過分的
譯文就對不上了。強制照寫是把原本的譯文當成答案，逐步把「選中這個詞」強制成唯一選項，模型當下對每個詞的
原始機率照樣記得下來，所以標籤（評審的勝負、chrF）可以一對一沿用。

做法：走正式的 ``OfflineTranslator.translate``（提示詞、上下文、後處理都和當初一樣；上下文由前一句的譯文自然帶入），
只在 ``create_completion`` 外面加兩個 ``logits_processor``：先記錄（``StepRecorder``，看到原始分數），再強制選詞。

會跳過的句子：原本進模型超過一次（重翻過，最後的譯文不是第一次生成的）、翻譯失敗；這些句子只更新上下文。
原本被略過的擬聲詞（譯文等於原文）強制寫 ``[SKIP]``。

用法（Windows 或 WSL 都可以，CPU 也行；耗時不是這個實驗要量的）::

    python scripts/confidence_probe.py --runs val_data/prompt_tuning/runs_decoding --modes off \\
        --out val_data/prompt_tuning/runs_confidence --threads 10 --gpu-layers 0
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from compare_decoding import StepRecorder  # noqa: E402

SKIP_TEXT = "[SKIP]"


class Forcer:
    """每一步把分數改成「只有指定的詞可選」；寫完指定的詞之後強制輸出結束符號。"""

    def __init__(self, target: list[int], end_id: int) -> None:
        import numpy as np

        self._np = np
        self.target = target
        self.end_id = end_id
        self.step = 0

    def __call__(self, _input_ids, scores):
        want = self.target[self.step] if self.step < len(self.target) else self.end_id
        self.step += 1
        forced = self._np.full(len(scores), -self._np.inf, dtype=self._np.float32)
        forced[want] = 0.0
        return forced


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", required=True, help="compare_decoding.py 的結果資料夾")
    parser.add_argument("--out", required=True)
    parser.add_argument("--model", default="qwen2.5-3b-instruct-gguf-q4_k_m")
    parser.add_argument("--modes", default="off,on")
    parser.add_argument("--arms", default="greedy,sample-s1,sample-s2,sample-s3")
    parser.add_argument("--threads", type=int, default=10)
    parser.add_argument("--gpu-layers", type=int, default=0)
    parser.add_argument("--max-scenes", type=int, default=0, help="每個結果檔最多跑幾個場景（冒煙測試用）")
    args = parser.parse_args()

    scratch = tempfile.mkdtemp(prefix="ocrprobe_")
    os.environ["LOCALAPPDATA"] = scratch
    os.environ["SCREEN_TRANSLATOR_CONFIG"] = str(Path(scratch) / "config.json")

    from llama_cpp import LogitsProcessorList

    from app.config import AppConfig
    from services.translation import offline_translator  # noqa: F401  匯入時才會登錄「offline」翻譯器
    from services.translation.factory import create_translator

    config = AppConfig(Path(scratch) / "config.json")
    section = config.section("translation")
    section.update(use_context=True, context_size=2, skip_sounds=True, retry_non_chinese=True)
    section["offline"].update(model_name=args.model, threads=args.threads, gpu_layers=args.gpu_layers)
    translator = create_translator("offline", section, cache=None)
    started = time.perf_counter()
    translator.warmup()
    print(f"載入＋預熱 {time.perf_counter() - started:.1f} 秒，裝置＝{translator.device}", flush=True)

    llama = translator._llama._llama
    end_id = int(llama.tokenize(b"<|im_end|>", add_bos=False, special=True)[0])
    original_create = llama.create_completion
    state: dict = {"target": None, "conf": []}

    def create_completion(prompt, **kw):
        recorder = StepRecorder(end_id)
        chain = [recorder, *(kw.get("logits_processor") or [])]
        if state["target"] is not None:  # 只強制每句的第一次進模型；之後（若又重翻）照常生成
            chain.append(Forcer(state["target"], end_id))
            state["target"] = None
        kw["logits_processor"] = LogitsProcessorList(chain)
        result = original_create(prompt, **kw)
        state["conf"].append(recorder.summary(result["choices"][0]["finish_reason"]))
        return result

    llama.create_completion = create_completion

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    short = args.model.replace("-instruct", "").replace("-gguf", "")
    for mode in [m for m in args.modes.split(",") if m]:
        translator.config["lyrics_mode"] = mode == "on"
        for arm in [a for a in args.arms.split(",") if a]:
            source_path = Path(args.runs) / f"{arm}__{short}__lyrics-{mode}.json"
            data = json.loads(source_path.read_text(encoding="utf-8"))
            scenes: dict[str, list[dict]] = {}
            for row in data["rows"]:
                scenes.setdefault(row["scene"], []).append(row)
            names = list(scenes)[: args.max_scenes or None]
            out_rows, began = [], time.perf_counter()
            for number, name in enumerate(names, 1):
                translator.reset_context()
                for row in scenes[name]:
                    skipped = row["out"].strip() == row["src"].strip() and not row["failed"]
                    eligible = row["calls"] == 1 and not row["failed"]
                    entry = {k: row[k] for k in ("scene", "i", "split", "kind", "lang", "src", "ref", "out", "failed", "calls")}
                    entry.update(eligible=eligible, skipped=skipped, conf=None, reproduced=None)
                    if eligible:
                        text = SKIP_TEXT if skipped else row["out"]
                        state["target"] = [int(t) for t in llama.tokenize(text.encode("utf-8"), add_bos=False)]
                        state["conf"] = []
                        produced = translator.translate([row["src"]], "auto", "zh-hant")[0]
                        state["target"] = None
                        entry["reproduced"] = produced.strip() == row["out"].strip()
                        entry["conf"] = state["conf"][0] if state["conf"] else None
                        entry["extra_calls"] = max(0, len(state["conf"]) - 1)
                    else:
                        translator._remember([row["src"]], [row["out"]])  # 不評分的句子，只讓上下文照原樣往下走
                    out_rows.append(entry)
                if number % 5 == 0 or number == len(names):
                    print(f"  {arm} / 歌詞{mode}：{number}/{len(names)} 個場景，{time.perf_counter() - began:.0f} 秒", flush=True)
            meta = {**data["meta"], "probe_device": translator.device, "probe_threads": args.threads}
            path = out_dir / f"{arm}__{short}__lyrics-{mode}.json"
            path.write_text(json.dumps({"meta": meta, "rows": out_rows}, ensure_ascii=False, indent=1), encoding="utf-8")
            done = [r for r in out_rows if r["conf"]]
            same = sum(1 for r in done if r["reproduced"])
            print(f"→ {path.name}：{len(out_rows)} 句，有信心統計 {len(done)}，譯文照原樣重現 {same}", flush=True)
    translator.close()
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
