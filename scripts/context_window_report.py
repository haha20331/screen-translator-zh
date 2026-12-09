"""把 ``context_window_replay.py`` 跑出來的結果整理成表（報告用）：每種視窗的速度、預填 token、和基準比的差異。

    python scripts/context_window_report.py val_data/prompt_tuning/context_window/v2-qwen3-4b --windows 2,4,8

``<前綴>__win<N>__lyrics-<on|off>.json`` 是 ``context_window_replay.py`` 的結果檔。第一個視窗是基準（通常是 2 = 舊的滑動視窗）。
差異是「同一句」的配對差（每種視窗翻同一批句子，而且輪流先後跑），信賴區間是配對自助法（固定種子）。
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from pathlib import Path


def load_rows(prefix: str, window: int, lyrics: str) -> list[dict]:
    path = Path(f"{prefix}__win{window}__lyrics-{lyrics}.json")
    return json.loads(path.read_text(encoding="utf-8"))["rows"]


def paired_bootstrap(differences: list[float], seed: int = 1, rounds: int = 2000) -> tuple[float, float, float]:
    """平均差與 95% 信賴區間（配對自助法）。"""
    rng = random.Random(seed)
    n = len(differences)
    means = sorted(statistics.fmean(rng.choices(differences, k=n)) for _ in range(rounds))
    return statistics.fmean(differences), means[int(rounds * 0.025)], means[int(rounds * 0.975) - 1]


def classify(rows: list[dict]) -> list[str]:
    """每一句的前文視窗是怎麼來的：``first`` = 一段的第一句，``grown`` = 視窗比上一句長（只往後長，便宜），
    ``reset`` = 視窗沒有變長（滑動視窗每句都是；固定起點視窗是重新定錨）。"""
    kinds, previous, scene = [], None, None
    for row in rows:
        if row["scene"] != scene:
            previous, scene = None, row["scene"]
        if previous is None:
            kinds.append("first")
        else:
            kinds.append("grown" if row["history"] > previous else "reset")
        previous = row["history"]
    return kinds


def table(prefix: str, windows: list[int], lyrics: str, markdown: bool) -> None:
    data = {w: load_rows(prefix, w, lyrics) for w in windows}
    base = windows[0]
    index = {w: {(r["scene"], r["i"]): r for r in rows} for w, rows in data.items()}
    keys = [(r["scene"], r["i"]) for r in data[base]]
    header = ["視窗", "句數", "平均 ms", "中位 ms", "p90 ms", "預填 token 平均", "預填 token 中位", "預填 ms 平均", "生成 ms 平均", "前文句數平均", "進模型次數平均"]
    lines = [header]
    for w, rows in data.items():
        ms = [r["ms"] for r in rows]
        lines.append([
            f"win{w}", str(len(rows)), f"{statistics.fmean(ms):.0f}", f"{statistics.median(ms):.0f}", f"{sorted(ms)[int(len(ms) * 0.9) - 1]:.0f}",
            f"{statistics.fmean(r['n_p_eval'] for r in rows):.1f}", f"{statistics.median(r['n_p_eval'] for r in rows):.0f}",
            f"{statistics.fmean(r['t_p_eval'] for r in rows):.0f}", f"{statistics.fmean(r['t_eval'] for r in rows):.0f}",
            f"{statistics.fmean(r['history'] for r in rows):.2f}", f"{statistics.fmean(r['calls'] for r in rows):.2f}",
        ])
    print(_render(lines, markdown))
    print()
    diff_lines = [["視窗", f"對 win{base} 的平均 ms 差", "95% 信賴區間", "變化", "預填 token 差", "譯文完全相同"]]
    base_mean = statistics.fmean(r["ms"] for r in data[base])
    for w in windows[1:]:
        deltas = [index[w][k]["ms"] - index[base][k]["ms"] for k in keys if k in index[w]]
        tokens = [index[w][k]["n_p_eval"] - index[base][k]["n_p_eval"] for k in keys if k in index[w]]
        mean, low, high = paired_bootstrap(deltas)
        same = sum(1 for k in keys if k in index[w] and index[w][k]["out"] == index[base][k]["out"])
        diff_lines.append([f"win{w}", f"{mean:+.0f}", f"{low:+.0f} ～ {high:+.0f}", f"{mean / base_mean * 100:+.1f}%", f"{statistics.fmean(tokens):+.1f}", f"{same}/{len(keys)}"])
    print(_render(diff_lines, markdown))
    print()
    kind_lines = [["視窗", "種類", "句數", "預填 token 平均", "平均 ms"]]
    for w, rows in data.items():
        kinds = classify(rows)
        for kind in ("first", "grown", "reset"):
            chosen = [r for r, k in zip(rows, kinds) if k == kind]
            if chosen:
                kind_lines.append([f"win{w}", kind, str(len(chosen)), f"{statistics.fmean(r['n_p_eval'] for r in chosen):.1f}", f"{statistics.fmean(r['ms'] for r in chosen):.0f}"])
    print(_render(kind_lines, markdown))


def _render(lines: list[list[str]], markdown: bool) -> str:
    if markdown:
        out = ["| " + " | ".join(lines[0]) + " |", "|" + "---|" * len(lines[0])]
        out += ["| " + " | ".join(line) + " |" for line in lines[1:]]
        return "\n".join(out)
    widths = [max(len(line[i]) for line in lines) for i in range(len(lines[0]))]
    return "\n".join("  ".join(cell.ljust(width) for cell, width in zip(line, widths)) for line in lines)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("prefix", help="結果檔的前綴（不含 __win<N>__lyrics-on.json），例如 val_data/.../v2-qwen3-4b")
    parser.add_argument("--windows", default="2,4,8")
    parser.add_argument("--lyrics", choices=["on", "off"], default="on")
    parser.add_argument("--md", action="store_true", help="輸出 Markdown 表格")
    args = parser.parse_args()
    table(args.prefix, [int(w) for w in args.windows.split(",") if w], args.lyrics, args.md)


if __name__ == "__main__":
    main()
