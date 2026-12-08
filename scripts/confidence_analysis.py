"""信心分數分析：把 ``confidence_probe.py`` 記下的信心統計，對上評審的勝負與 chrF，回答四個問題。

1. 同一句的貪婪譯文與取樣譯文，哪個信心分數能挑出評審覺得較好的那個？（每個分數：選信心高的那個的正確率、AUC）
2. 貪婪譯文自己的信心，和它的品質（chrF、評審分數）有沒有關係？
3. 貪婪的信心低時改用取樣，有沒有賺到？（依貪婪的信心分四組，看取樣勝率與 chrF 差）
4. 結果穩不穩？信賴區間用「句子」當單位重抽樣（同一句配上三個取樣種子的組不是獨立的）。

用法::

    python scripts/confidence_analysis.py --conf val_data/prompt_tuning/runs_confidence

評審檔在 ``val_data/prompt_tuning/judge``（``dec_batch*.verdicts.json``）與 ``judge_keys``（答案）。
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import prompt_metrics as pm  # noqa: E402

ARMS = ("greedy", "sample-s1", "sample-s2", "sample-s3")

# 越大越有信心。None 表示這筆沒有這個值（例如生成被長度截斷、沒有結束符號）。
MEASURES = {
    "平均 logprob": lambda c: c["mean_lp"],
    "總 logprob": lambda c: c["sum_lp"],
    "最低 logprob": lambda c: c["min_lp"],
    "第一個詞 logprob": lambda c: c["first_lp"],
    "含結束符號的平均 logprob": lambda c: (c["sum_lp"] + c["lp_end"]) / (c["n"] + 1) if "lp_end" in c else None,
    "結束符號 logprob": lambda c: c.get("lp_end"),
    "平均第一名機率(log)": lambda c: c["mean_top_lp"],
    "平均與第二名的差": lambda c: c["mean_gap"],
    "最小與第二名的差": lambda c: c["min_gap"],
    "平均熵（取負）": lambda c: -c["mean_ent"],
    "最大熵（取負）": lambda c: -c["max_ent"],
    "選到第一名的比例": lambda c: c["frac_top1"],
    "長度（詞數，取負；對照組）": lambda c: -c["n"],
}


# ----------------------------------------------------------------------------- 統計小工具
def _ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def auc(xs: list[float], labels: list[int]) -> float:
    """label 1 的分數比 label 0 高的機率（平手算一半）。"""
    pos = sum(labels)
    neg = len(labels) - pos
    if pos == 0 or neg == 0:
        return float("nan")
    ranks = _ranks(xs)
    return (sum(r for r, y in zip(ranks, labels) if y) - pos * (pos + 1) / 2) / (pos * neg)


def spearman(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 3:
        return float("nan")
    rx, ry = _ranks(xs), _ranks(ys)
    mx, my = statistics.fmean(rx), statistics.fmean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else float("nan")


def cluster_ci(items: list[dict], stat, rounds: int = 1000, seed: int = 0) -> tuple[float, float]:
    """依 item['cluster']（同一句）重抽樣算 95% 信賴區間。"""
    clusters: dict = defaultdict(list)
    for item in items:
        clusters[item["cluster"]].append(item)
    keys = list(clusters)
    rng = random.Random(seed)
    values = []
    for _ in range(rounds):
        sample = [item for key in rng.choices(keys, k=len(keys)) for item in clusters[key]]
        value = stat(sample)
        if value == value:  # 不是 nan
            values.append(value)
    values.sort()
    if not values:
        return float("nan"), float("nan")
    return values[int(0.025 * len(values))], values[min(len(values) - 1, int(0.975 * len(values)))]


def sign_p(wins: int, losses: int) -> float:
    import math

    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)


# ----------------------------------------------------------------------------- 讀資料
def chrf_of(row: dict) -> float | None:
    if not row["ref"] or row["ref"] == "[SKIP]":
        return None
    skipped = row["out"].strip() == row["src"].strip() and not row["failed"]
    return 0.0 if (skipped or row["failed"]) else pm.chrf(row["out"], row["ref"])


def load_rows(folder: Path) -> dict:
    rows = {}
    for path in sorted(folder.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        mode = "on" if data["meta"]["lyrics_mode"] else "off"
        for row in data["rows"]:
            rows[(mode, data["meta"]["variant"], row["scene"], row["i"])] = row
    return rows


def load_pairs(rows: dict, judge: Path, keys: Path) -> list[dict]:
    idmap = json.loads((keys / "dec_idmap.json").read_text(encoding="utf-8"))
    verdicts: dict = {}
    for path in sorted(judge.glob("dec_batch*.verdicts.json")):
        verdicts.update(json.loads(path.read_text(encoding="utf-8")))
    key_cache: dict = {}
    pairs = []
    for jid, (tag, old_id) in idmap.items():
        mode = tag.split("_")[-1]
        seed = tag.split("_")[1]
        scene, index = old_id.split(f"-{mode}-", 1)[1].rsplit("-", 1)
        names = key_cache.setdefault(tag, json.loads((keys / f"{tag}.key.json").read_text(encoding="utf-8")))[old_id]
        verdict = verdicts[jid]
        greedy_side = 0 if names["1"] == "greedy" else 1
        sample_side = 1 - greedy_side
        winner = str(verdict["winner"])
        outcome = "tie" if winner not in ("1", "2") else ("greedy" if int(winner) - 1 == greedy_side else "sampling")
        g = rows.get((mode, "greedy", scene, int(index)))
        s = rows.get((mode, f"sample-{seed}", scene, int(index)))
        pairs.append({
            "mode": mode, "seed": seed, "scene": scene, "i": int(index), "outcome": outcome, "g": g, "s": s,
            "cluster": (mode, scene, int(index)),
            "q_g": verdict["fidelity"][greedy_side] + verdict["fluency"][greedy_side],
            "q_s": verdict["fidelity"][sample_side] + verdict["fluency"][sample_side],
        })
    return pairs


def value(measure, row) -> float | None:
    if row is None or not row.get("conf"):
        return None
    try:
        return MEASURES[measure](row["conf"])
    except KeyError:
        return None


# ----------------------------------------------------------------------------- 報告
def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--conf", required=True)
    parser.add_argument("--judge", default=str(ROOT / "val_data" / "prompt_tuning" / "judge"))
    parser.add_argument("--keys", default=str(ROOT / "val_data" / "prompt_tuning" / "judge_keys"))
    parser.add_argument("--rounds", type=int, default=1000)
    args = parser.parse_args()

    rows = load_rows(Path(args.conf))
    pairs = load_pairs(rows, Path(args.judge), Path(args.keys))
    scored = [r for r in rows.values() if r.get("conf")]
    print(f"## 資料\n\n- 探針結果 {len(rows)} 句，有信心統計 {len(scored)}（原本進模型超過一次或翻譯失敗的不評分）；"
          f"強制照寫後譯文與原譯文完全相同 {sum(1 for r in scored if r['reproduced'])}（{100 * sum(1 for r in scored if r['reproduced']) / max(1, len(scored)):.1f}%）")
    usable = [p for p in pairs if value("平均 logprob", p["g"]) is not None and value("平均 logprob", p["s"]) is not None]
    decisive = [p for p in usable if p["outcome"] != "tie"]
    print(f"- 盲測 {len(pairs)} 組，兩邊都有信心統計的 {len(usable)} 組，其中分出勝負的 {len(decisive)} 組"
          f"（貪婪勝 {sum(p['outcome'] == 'greedy' for p in decisive)}、取樣勝 {sum(p['outcome'] == 'sampling' for p in decisive)}）")

    # ---------------------------------------------------------------- 問題 1
    print("\n## 1. 同一句的貪婪與取樣譯文，信心分數能不能挑出評審覺得較好的？\n")
    print("「信心偏取樣」＝取樣的信心分數比貪婪高的組數；「選信心高者的正確率」＝挑信心高的那個、和評審的選擇一致的比例"
          "（只算分出勝負的組）；AUC＝用（取樣−貪婪）的信心差預測「取樣勝」，0.5 是沒有資訊。信賴區間用句子重抽樣。\n")
    print("| 信心分數 | 組數 | 信心偏取樣 | 選信心高者的正確率 | AUC（取樣勝） | AUC 95% 區間 | 與評審分差的 Spearman |")
    print("|---|---|---|---|---|---|---|")
    for name in MEASURES:
        items = []
        for p in usable:
            a, b = value(name, p["g"]), value(name, p["s"])
            if a is None or b is None:
                continue
            items.append({**p, "x": b - a})
        dec = [it for it in items if it["outcome"] != "tie"]
        if len(dec) < 10:
            continue
        prefer_s = sum(1 for it in items if it["x"] > 0)
        correct = sum(1 for it in dec if (it["x"] > 0) == (it["outcome"] == "sampling") and it["x"] != 0)
        decided = sum(1 for it in dec if it["x"] != 0)

        def stat_auc(sample):
            d = [it for it in sample if it["outcome"] != "tie"]
            return auc([it["x"] for it in d], [1 if it["outcome"] == "sampling" else 0 for it in d])

        low, high = cluster_ci(items, stat_auc, args.rounds)
        rho = spearman([it["x"] for it in items], [it["q_s"] - it["q_g"] for it in items])
        print(f"| {name} | {len(items)} | {prefer_s} | {correct}/{decided} = {100 * correct / max(1, decided):.0f}% | "
              f"{stat_auc(items):.3f} | {low:.3f}～{high:.3f} | {rho:+.2f} |")
    base = sum(1 for p in decisive if p["outcome"] == "greedy")
    print(f"\n對照：永遠選貪婪的正確率是 {base}/{len(decisive)} = {100 * base / max(1, len(decisive)):.0f}%。")

    # ---------------------------------------------------------------- 問題 2
    print("\n## 2. 貪婪譯文自己的信心，和它的品質有沒有關係？\n")
    print("Spearman 相關（分數越高越有信心；正值＝信心高的品質也較高）。chrF 只有 `dev`、`holdout` 有參考譯文；"
          "評審分數＝保真度＋通順度（兩項加總，2～10），同一句出現在多組時取平均。信賴區間用句子重抽樣。\n")
    print("| 信心分數 | chrF：句數 | chrF：Spearman | 95% 區間 | 評審分數：句數 | 評審分數：Spearman | 95% 區間 |")
    print("|---|---|---|---|---|---|---|")
    greedy_items = []
    for (mode, arm, scene, i), row in rows.items():
        if arm == "greedy" and row.get("conf"):
            greedy_items.append({"mode": mode, "scene": scene, "i": i, "row": row, "cluster": (mode, scene, i), "chrf": chrf_of(row)})
    judged_q: dict = defaultdict(list)
    for p in pairs:
        judged_q[(p["mode"], p["scene"], p["i"])].append(p["q_g"])
    for item in greedy_items:
        qs = judged_q.get((item["mode"], item["scene"], item["i"]))
        item["q"] = statistics.fmean(qs) if qs else None
    for name in MEASURES:
        cells = []
        for field in ("chrf", "q"):
            pool = [it for it in greedy_items if it[field] is not None and value(name, it["row"]) is not None]
            for it in pool:
                it["x"] = value(name, it["row"])

            def stat_rho(sample, field=field):
                return spearman([it["x"] for it in sample], [it[field] for it in sample])

            low, high = cluster_ci(pool, stat_rho, args.rounds) if len(pool) > 10 else (float("nan"), float("nan"))
            cells += [str(len(pool)), f"{stat_rho(pool):+.2f}", f"{low:+.2f}～{high:+.2f}"]
        print(f"| {name} | " + " | ".join(cells) + " |")

    # ---------------------------------------------------------------- 問題 3
    print("\n## 3. 貪婪的信心低時改用取樣，有沒有賺到？\n")
    print("依貪婪譯文的信心分四組（Q1 最沒信心，分位數用所有有信心統計的貪婪譯文算）。每組看：盲測裡貪婪／取樣各勝幾組、"
          "取樣勝率（不含平手）、符號檢定 p；以及有參考譯文的句子上，取樣的 chrF 減貪婪的 chrF（句數是「句 × 種子」）。\n")
    for name in ("平均 logprob", "最低 logprob", "平均熵（取負）", "結束符號 logprob"):
        all_vals = sorted(v for v in (value(name, it["row"]) for it in greedy_items) if v is not None)
        if len(all_vals) < 40:
            continue
        cuts = [all_vals[int(len(all_vals) * q)] for q in (0.25, 0.5, 0.75)]

        def bin_of(v, cuts=cuts):
            return sum(v >= c for c in cuts)  # 0 = Q1（最低信心）… 3 = Q4

        print(f"**{name}**\n")
        print("| 貪婪的信心 | 盲測組數 | 貪婪勝 | 取樣勝 | 平手 | 取樣勝率 | p | chrF 句數 | 取樣 − 貪婪的 chrF |")
        print("|---|---|---|---|---|---|---|---|---|")
        for b in range(4):
            sel = [p for p in pairs if value(name, p["g"]) is not None and bin_of(value(name, p["g"])) == b]
            gw = sum(p["outcome"] == "greedy" for p in sel)
            sw = sum(p["outcome"] == "sampling" for p in sel)
            ties = len(sel) - gw - sw
            diffs = []
            for (mode, arm, scene, i), row in rows.items():
                if arm == "greedy" or not row.get("conf"):
                    continue
                g = rows.get((mode, "greedy", scene, i))
                v = value(name, g)
                if v is None or bin_of(v) != b:
                    continue
                cg, cs = chrf_of(g), chrf_of(row)
                if cg is not None and cs is not None:
                    diffs.append(cs - cg)
            chrf_cell = f"{statistics.fmean(diffs):+.1f}" if diffs else "-"
            print(f"| Q{b + 1}{'（最低）' if b == 0 else '（最高）' if b == 3 else ''} | {len(sel)} | {gw} | {sw} | {ties} | "
                  f"{100 * sw / max(1, gw + sw):.0f}% | {sign_p(gw, sw):.3f} | {len(diffs)} | {chrf_cell} |")
        print()


if __name__ == "__main__":
    main()
