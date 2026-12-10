"""多個系統的盲測評分：同一句原文放出所有系統的（不同）譯文，打亂順序後交給評審子代理逐一打分，最後還原成各系統的成績。

和 ``prompt_judge.py``（兩個版本兩兩比）的差別：這裡一次比很多個系統（翻譯專用模型 vs 正式管線），
評審對每句看到的是一組匿名選項（A、B、C…；內容相同的譯文只列一次），給每個選項 fidelity（保真度）與 fluency（通順度）各 1～5 分。

流程::

    python scripts/mt_model_judge.py combine --on A__lyrics-on.json --off A__lyrics-off.json --out production.json   # 正式管線：歌詞類用歌詞模式
    python scripts/mt_model_judge.py build --run production=production.json --run hymt3=hymt3.json ... \\
        --splits hist-val,dev,holdout --batches 4 --out DIR/judge/round1
    python scripts/mt_model_judge.py brief --batch DIR/judge/round1_b1.items.json --verdicts DIR/judge/round1_b1.verdicts.json
        # 印出給評審子代理的提示詞；每批一個子代理、各寫各的 verdicts 檔
    python scripts/mt_model_judge.py score --key DIR/judge/round1.key.json --verdicts 'DIR/judge/round1_b*.verdicts.json' --baseline production
    python scripts/mt_model_judge.py samples --run production=production.json --run hymt3=hymt3.json ... --splits dev,holdout \
        --quota ja=6,en=2 --sound 2 --key DIR/judge/round1.key.json --verdicts 'DIR/judge/round1_b*.verdicts.json'
        # 隨機抽幾句，把每個系統的實際譯文並排印成 Markdown（附評審分數）
    python scripts/mt_model_judge.py human-sheet --run production-3b=... --run hymt3=... --splits hist-val --out DIR/human/sheet.html
        # 人工複選網頁：每題勾出「覺得好的譯文」（可複選）；同時寫答案檔 DIR/human/sheet.key.json（不要放進網頁）
    python scripts/mt_model_judge.py human-score --key DIR/human/sheet.key.json --answers sheet.answers.json --baseline production-3b \
        --claude-key DIR/judge_keys/round1.key.json --claude-verdicts 'DIR/judge/round1_b*.verdicts.json'
        # 還原成各系統被選為好的比例（對基準的勝負與檢定），並和 Claude 評審的分數對照

含真實歌詞的檔案（``hist-val``）一律放在 ``val_data/``（不進版控）。
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

SKIP = "[SKIP]"
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
REFERENCE_SPLITS = {"dev", "holdout", "probe", "probe2"}  # 自己寫的題庫有人工參考譯文；真實紀錄沒有

JUDGE_BRIEF = """你是日文／英文翻成台灣繁體中文字幕的審稿人。請評 `{items}`（JSON 陣列）裡的每一題：同一句原文有幾個候選譯文（選項 A、B、C…），\
你不知道每個選項是誰產生的，也不要去找（不要讀這個資料夾裡 `{items}` 以外的檔案）。

每題有：`id`、`language`（原文語言）、`source`（原文；來自螢幕文字辨識或自己寫的台詞，可能有斷字、缺頭尾）、`previous_lines`（前兩句原文，供判斷語氣與省略的主語）、\
`options`（選項字母 → 譯文）；有些題有 `human_reference`（人工寫的參考譯文，只是一種合理譯法，不是標準答案）。

對每個選項打兩個分數（1～5 整數）：
- **fidelity（保真度）**：意思有沒有完整、正確。漏掉重要的詞、句尾語氣／否定／命令形被改掉、加入原文沒有的人物、物品、動作、把詞譯成不相干的意思、\
人名或專有名詞譯錯，都扣分。原文本身是亂碼時，不編造、貼近原文可見字面的選項比較好。5＝完全正確；3＝大意對但有明顯錯漏；1＝意思錯、沒有翻或幻覺。
- **fluency（通順度）**：是不是自然的台灣繁體中文字幕。不通順、像直譯、有日文標點或殘留的假名／英文單字、用了不自然的詞或簡體用語，扣分。\
5＝像母語人士寫的字幕；3＝看得懂但生硬；1＝不通順。
日文句子裡夾的英文單字（歌名、專有名詞）原樣保留是可以接受的；純英文的句子要翻成中文。

**只看譯文品質，不要因為長短、排版、選項順序而偏向任何一邊。** 分數要拉開差距：同一題的選項品質不同就給不同的分。

輸出：用一次寫檔把結果存成 `{verdicts}`（JSON 物件，鍵是每題的 `id`）：

{{"M0001": {{"A": [4, 5], "B": [2, 3], "C": [4, 4]}}, "M0002": {{"A": [5, 5], "B": [3, 4]}}}}

每個選項的值是 `[fidelity, fluency]`。每題的每個選項都要有，不能漏、不能多，`id` 與選項字母要和 `{items}` 完全一致。\
**只能寫 `{verdicts}` 這一個檔案，不要使用共用的暫存檔。** 寫完用程式檢查：id 集合相同、每題選項字母相同、分數都在 1～5，再回報「完成，N 題」，不需要其他說明。
"""


# ----------------------------------------------------------------------------- 讀檔
def load_run(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def cmd_combine(args) -> None:
    """正式管線有歌詞模式開／關兩個結果檔：歌詞類場景取開、對白類場景取關，合成一個結果檔。"""
    on, off = load_run(args.on), load_run(args.off)
    off_index = {(r["scene"], r["i"]): r for r in off["rows"]}
    rows = []
    for row in on["rows"]:
        if row["kind"] == "lyrics" or row["split"] in ("hist-val", "ctx"):
            rows.append(row)
        else:
            rows.append(off_index.get((row["scene"], row["i"]), row))
    meta = dict(on["meta"], lyrics_mode="by-kind")
    if args.label:
        meta["variant"] = args.label
    Path(args.out).write_text(json.dumps({"meta": meta, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(rows)} 句 → {args.out}")


# ----------------------------------------------------------------------------- 出題
def build_items(runs: dict[str, dict], splits: set[str], seed: int, keep_credit: bool = False) -> tuple[list[dict], dict]:
    """出題。製作名單（Written by …）預設不出題：使用者認為翻不好沒關係（同 ``history_tuning.py compare``）。"""
    from history_tuning import CREDIT_SOURCE

    names = list(runs)
    indexed = {name: {(r["scene"], r["i"]): r for r in run["rows"]} for name, run in runs.items()}
    first = runs[names[0]]["rows"]
    previous_by_scene: dict[str, list[str]] = defaultdict(list)
    rng = random.Random(seed)
    items: list[dict] = []
    key: dict[str, dict] = {}
    skipped_identical = skipped_sound = skipped_credit = 0
    for row in first:
        scene = row["scene"]
        context = previous_by_scene[scene][-2:]
        previous_by_scene[scene].append(row["src"])
        if row["split"] not in splits:
            continue
        if row["ref"] == SKIP:
            skipped_sound += 1
            continue
        if not keep_credit and CREDIT_SOURCE.search(row["src"]):
            skipped_credit += 1
            continue
        cells = [indexed[name].get((scene, row["i"])) for name in names]
        if any(cell is None for cell in cells):
            raise SystemExit(f"{scene}#{row['i']} 不是每個系統都有")
        outputs: dict[str, list[str]] = defaultdict(list)
        for name, cell in zip(names, cells):
            outputs[cell["out"]].append(name)
        if len(outputs) < 2:
            skipped_identical += 1
            continue
        texts = list(outputs)
        rng.shuffle(texts)
        number = len(items) + 1
        item_id = f"M{number:04d}"
        options = {LETTERS[k]: text for k, text in enumerate(texts)}
        item = {"id": item_id, "language": row["lang"], "source": row["src"], "previous_lines": context, "options": options}
        if row["split"] in REFERENCE_SPLITS and row["ref"]:
            item["human_reference"] = row["ref"]
        items.append(item)
        key[item_id] = {
            "split": row["split"], "kind": row["kind"], "scene": scene, "i": row["i"],
            "options": {LETTERS[k]: outputs[text] for k, text in enumerate(texts)},
        }
    print(f"題數 {len(items)}（略過：各系統譯文相同 {skipped_identical}、擬聲詞題 {skipped_sound}、製作名單 {skipped_credit}）")
    return items, key


def cmd_build(args) -> None:
    runs: dict[str, dict] = {}
    for spec in args.run:
        name, _, path = spec.partition("=")
        runs[name] = load_run(path)
    splits = {item for item in args.splits.split(",") if item}
    items, key = build_items(runs, splits, args.seed, args.keep_credit)
    rng = random.Random(args.seed + 1)
    order = list(range(len(items)))
    rng.shuffle(order)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    Path(f"{out}.key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
    for b in range(args.batches):
        batch = [items[i] for i in order[b :: args.batches]]
        path = Path(f"{out}_b{b + 1}.items.json")
        path.write_text(json.dumps(batch, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"  批 {b + 1}：{len(batch)} 題 → {path}")
    print(f"答案檔：{out}.key.json（不要給評審）")


def cmd_brief(args) -> None:
    print(JUDGE_BRIEF.format(items=args.batch, verdicts=args.verdicts))


# ----------------------------------------------------------------------------- 計分
def load_verdicts(pattern: str, key: dict) -> dict[str, dict]:
    verdicts: dict[str, dict] = {}
    files = sorted(glob.glob(pattern))
    if not files:
        raise SystemExit(f"找不到評分檔：{pattern}")
    for path in files:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        for item_id, scores in data.items():
            if item_id not in key:
                raise SystemExit(f"{path}: 不認識的題號 {item_id}")
            expected = set(key[item_id]["options"])
            if set(scores) != expected:
                raise SystemExit(f"{path}: {item_id} 的選項 {sorted(scores)} ≠ {sorted(expected)}")
            for letter, pair in scores.items():
                if len(pair) != 2 or not all(isinstance(v, int) and 1 <= v <= 5 for v in pair):
                    raise SystemExit(f"{path}: {item_id}/{letter} 的分數無效：{pair}")
            verdicts[item_id] = scores
    missing = sorted(set(key) - set(verdicts))
    if missing:
        print(f"注意：{len(missing)} 題沒有評分（例如 {missing[:5]}）", file=sys.stderr)
    return verdicts


def per_system_scores(key: dict, verdicts: dict) -> dict[str, dict[str, tuple[int, int]]]:
    """系統 → 題號 → (fidelity, fluency)。"""
    table: dict[str, dict[str, tuple[int, int]]] = defaultdict(dict)
    for item_id, scores in verdicts.items():
        for letter, pair in scores.items():
            for name in key[item_id]["options"][letter]:
                table[name][item_id] = (pair[0], pair[1])
    return table


def sign_test_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / 2**n
    return min(1.0, 2 * tail)


def bootstrap_ci(diffs: list[float], rounds: int = 4000, seed: int = 7) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(rounds))
    return means[int(0.025 * rounds)], means[int(0.975 * rounds) - 1]


def cmd_score(args) -> None:
    key = json.loads(Path(args.key).read_text(encoding="utf-8"))
    verdicts = load_verdicts(args.verdicts, key)
    table = per_system_scores(key, verdicts)
    groups = {"全部": None}
    for item_id in verdicts:
        groups.setdefault(key[item_id]["split"], None)
    names = sorted(table, key=lambda n: -statistics.mean(sum(v) / 2 for v in table[n].values()))
    baseline = args.baseline
    for group in groups:
        ids = [i for i in verdicts if group == "全部" or key[i]["split"] == group]
        print(f"\n### {group}（{len(ids)} 題）\n")
        print("| 系統 | 保真度 | 通順度 | 綜合 | 對基準 勝/平/負 | 綜合差（95% 區間） | 符號檢定 p |")
        print("|---|---|---|---|---|---|---|")
        for name in names:
            mine = {i: table[name][i] for i in ids if i in table[name]}
            if not mine:
                continue
            fid = statistics.mean(v[0] for v in mine.values())
            flu = statistics.mean(v[1] for v in mine.values())
            both = (fid + flu) / 2
            extra = "| - | - | - |"
            if baseline and name != baseline and baseline in table:
                shared = [i for i in mine if i in table[baseline]]
                diffs = [(sum(mine[i]) - sum(table[baseline][i])) / 2 for i in shared]
                wins, losses = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
                ties = len(diffs) - wins - losses
                low, high = bootstrap_ci(diffs) if diffs else (0.0, 0.0)
                extra = f"| {wins}/{ties}/{losses} | {statistics.mean(diffs):+.2f}（{low:+.2f}～{high:+.2f}） | {sign_test_p(wins, losses):.3f} |"
            print(f"| {name} | {fid:.2f} | {flu:.2f} | {both:.2f} {extra}")
    print("\n（綜合＝保真度與通順度的平均；勝負以綜合分數嚴格較高為準；選項內容相同的系統共用同一個分數。）")


# ----------------------------------------------------------------------------- 抽樣並排
def parse_quota(text: str) -> dict[str, int]:
    quota: dict[str, int] = {}
    for part in filter(None, (piece.strip() for piece in text.split(","))):
        lang, _, count = part.partition("=")
        quota[lang.strip()] = int(count)
    return quota


def pick_samples(
    runs: dict[str, dict], splits: set[str], quota: dict[str, int], sound: int, seed: int, keep_credit: bool = False
) -> list[dict]:
    """依語言配額隨機抽句（固定種子，不手挑）。一般句要求各系統譯文不全相同；擬聲詞句（參考譯文為 [SKIP]）另外抽 ``sound`` 句。"""
    from history_tuning import CREDIT_SOURCE

    names = list(runs)
    indexed = {name: {(r["scene"], r["i"]): r for r in run["rows"]} for name, run in runs.items()}
    previous_by_scene: dict[str, list[str]] = defaultdict(list)
    normal: dict[str, list[dict]] = defaultdict(list)
    sounds: list[dict] = []
    for row in runs[names[0]]["rows"]:
        context = previous_by_scene[row["scene"]][-2:]
        previous_by_scene[row["scene"]].append(row["src"])
        if row["split"] not in splits:
            continue
        cells = {name: indexed[name].get((row["scene"], row["i"])) for name in names}
        if any(cell is None for cell in cells.values()):
            continue
        sample = {"row": row, "previous": context, "cells": cells}
        if row["ref"] == SKIP:
            sounds.append(sample)
        elif keep_credit or not CREDIT_SOURCE.search(row["src"]):
            if len({cell["out"] for cell in cells.values()}) > 1:
                normal[row["lang"]].append(sample)
    rng = random.Random(seed)
    picked: list[dict] = []
    for lang, count in quota.items():
        pool = normal.get(lang, [])
        picked.extend(rng.sample(pool, min(count, len(pool))))
    picked.extend(rng.sample(sounds, min(sound, len(sounds))))
    return picked


def md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def render_samples(samples: list[dict], scores: dict[str, dict[str, tuple[int, int]]], item_of: dict[tuple, str], title_level: str = "####") -> str:
    lines: list[str] = []
    for number, sample in enumerate(samples, 1):
        row = sample["row"]
        kind = {"dialogue": "對白", "lyrics": "歌詞"}.get(row["kind"], row["kind"])
        lang = {"ja": "日文", "en": "英文"}.get(row["lang"], row["lang"])
        lines.append(f"{title_level} 例 {number}（{row['split']}｜{lang}{kind}）")
        lines.append("")
        lines.append(f"- 原文：{row['src']}")
        if sample["previous"]:
            lines.append("- 前兩句原文：" + "／".join(sample["previous"]))
        lines.append("- 參考譯文：" + ("（擬聲詞，應略過不翻）" if row["ref"] == SKIP else row["ref"] or "（無）"))
        lines.append("")
        item_id = item_of.get((row["split"], row["scene"], row["i"]))
        with_scores = bool(item_id and any(item_id in table for table in scores.values()))
        lines.append("| 系統 | 譯文 | 評審（保真／通順） |" if with_scores else "| 系統 | 譯文 |")
        lines.append("|---|---|---|" if with_scores else "|---|---|")
        for name, cell in sample["cells"].items():
            text = md_cell(cell["out"])
            if row["ref"] == SKIP and cell["out"] == row["src"]:
                text += "（略過：顯示原文）"
            elif cell.get("failed"):
                text += "（⚠失敗：顯示原文）"
            if with_scores:
                pair = scores.get(name, {}).get(item_id)
                lines.append(f"| {name} | {text} | {f'{pair[0]}／{pair[1]}' if pair else '-'} |")
            else:
                lines.append(f"| {name} | {text} |")
        lines.append("")
    return "\n".join(lines)


def cmd_samples(args) -> None:
    runs: dict[str, dict] = {}
    for spec in args.run:
        name, _, path = spec.partition("=")
        runs[name] = load_run(path)
    splits = {item for item in args.splits.split(",") if item}
    samples = pick_samples(runs, splits, parse_quota(args.quota), args.sound, args.seed, args.keep_credit)
    scores: dict[str, dict[str, tuple[int, int]]] = {}
    item_of: dict[tuple, str] = {}
    if args.key and args.verdicts:
        key = json.loads(Path(args.key).read_text(encoding="utf-8"))
        scores = per_system_scores(key, load_verdicts(args.verdicts, key))
        item_of = {(entry["split"], entry["scene"], entry["i"]): item_id for item_id, entry in key.items()}
    text = render_samples(samples, scores, item_of)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
        print(f"{len(samples)} 句 → {args.out}")
    else:
        print(text)


# ----------------------------------------------------------------------------- 人工複選網頁
_HUMAN_TEMPLATE = """<!doctype html>
<html lang="zh-Hant"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root{color-scheme:light dark;--bg:#f6f7f9;--card:#fff;--ink:#1c2128;--sub:#69727d;--line:#d8dde3;--accent:#2878e8}
@media (prefers-color-scheme:dark){:root{--bg:#14171b;--card:#1d2127;--ink:#e6e9ee;--sub:#97a0ab;--line:#2f353d;--accent:#5b9bf5}}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.6 "Microsoft JhengHei",system-ui,sans-serif}
header{position:sticky;top:0;background:var(--card);border-bottom:1px solid var(--line);padding:10px 20px;display:flex;gap:16px;align-items:center;flex-wrap:wrap}
header b{font-size:17px}.grow{flex:1}.bar{height:6px;background:var(--line);border-radius:3px;min-width:160px;flex:1;max-width:320px}.bar i{display:block;height:100%;background:var(--accent);border-radius:3px}
button{font:inherit;color:var(--ink);background:var(--card);border:1px solid var(--line);border-radius:8px;padding:8px 14px;cursor:pointer}
button:hover{border-color:var(--accent)}button.on{background:var(--accent);border-color:var(--accent);color:#fff}
main{max-width:980px;margin:20px auto;padding:0 16px}.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:20px}
.meta{color:var(--sub);font-size:13px}.ctx{color:var(--sub);margin:8px 0 0}.src{font-size:24px;margin:6px 0 18px;word-break:break-word}
.opts{display:grid;gap:10px}
.cand{display:flex;gap:12px;align-items:flex-start;border:2px solid var(--line);border-radius:10px;padding:10px 14px;cursor:pointer;min-height:44px}.cand:hover{border-color:var(--accent)}
.cand.on{border-color:var(--accent);background:color-mix(in srgb,var(--accent) 12%,transparent)}
.cand small{color:var(--sub);min-width:1.6em;text-align:center;border:1px solid var(--line);border-radius:6px;font-size:13px;line-height:1.7}.cand.on small{background:var(--accent);border-color:var(--accent);color:#fff}
.cand div{font-size:20px;white-space:pre-wrap;word-break:break-word}
.tag{display:inline-block;margin-left:8px;padding:0 8px;border-radius:6px;background:#e8912d;color:#fff;font-size:13px;line-height:1.7;vertical-align:middle}
.row{display:flex;gap:10px;margin-top:16px;flex-wrap:wrap;align-items:center}.hint{color:var(--sub);font-size:13px;margin-top:14px}
</style></head><body>
<header><b>__TITLE__</b><span id="prog"></span><span class="bar"><i id="fill" style="width:0"></i></span><span class="grow"></span>
<button id="dl">下載結果（.json）</button></header>
<main><div class="card" id="card"></div>
<p class="hint">這一題有好幾個譯文，<b>把你覺得「可以用」的都勾起來</b>（可複選，勾幾個都可以）：按選項或鍵盤 <b>1～9</b> 切換勾選；<b>0</b> 全都不行；<b>U</b> 不知道（看不懂原文或沒把握，這題不計分）；
<b>Enter</b> 或 <b>→</b> 下一題（Enter 會跳到下一個還沒評的題目）；<b>←</b> 上一題。答案自動存在這個瀏覽器裡，關掉再開還在；想換電腦或備份就按「下載結果」。
題目順序與選項順序都是隨機的；只有橘色標籤「baseline」的選項是目前正式用的 3B 管線（若別的模型剛好譯得一模一樣，也會標在同一個選項上），其餘看不出是哪個模型。評判標準：意思有沒有翻對（漏掉、加料、譯錯都扣分），以及是不是自然的台灣繁體中文字幕。原文是螢幕文字辨識的結果，可能有斷字或亂碼；
若譯文直接是日文原文，代表程式沒翻出東西，一樣照譯文好不好來勾。</p></main>
<script id="data" type="application/json">__DATA__</script>
<script>
const items = JSON.parse(document.getElementById('data').textContent);
const KEY = 'mt-human-sheet:' + document.title + ':' + items.length + ':' + items[0].id;
let answers = JSON.parse(localStorage.getItem(KEY) || '{}');
const done = a => !!a && (a.unknown || a.none || (a.good && a.good.length > 0));
let i = Math.max(0, items.findIndex(p => !done(answers[p.id])));
const $ = id => document.getElementById(id);
const esc = s => String(s ?? '').replace(/[&<>]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
function save(){ localStorage.setItem(KEY, JSON.stringify(answers)); }
function current(){ return answers[items[i].id] || {good: [], none: false, unknown: false}; }
function render(){
  const p = items[i], a = current(), count = items.filter(q => done(answers[q.id])).length;
  $('prog').textContent = `第 ${i+1} / ${items.length} 題　已評 ${count}` + (count === items.length ? '（全部評完了，請按「下載結果」）' : '');
  $('fill').style.width = (100*count/items.length) + '%';
  $('card').innerHTML =
    `<div class="meta">${esc(p.language)}　#${esc(p.id)}</div>` +
    (p.previous_lines && p.previous_lines.length ? `<div class="ctx">前文：${p.previous_lines.map(esc).join('　／　')}</div>` : '') +
    `<div class="src">${esc(p.source)}</div>` +
    (p.human_reference ? `<div class="ctx">參考譯文：${esc(p.human_reference)}</div>` : '') +
    `<div class="opts">` + p.options.map((t, k) => `<div class="cand ${a.good.includes(k+1)?'on':''}" data-opt="${k+1}"><small>${k+1}</small><div>${esc(t)}${p.baseline_option === k+1 ? '<span class="tag">baseline（目前正式用的 3B 管線）</span>' : ''}</div></div>`).join('') + `</div>` +
    `<div class="row"><button class="${a.none?'on':''}" data-act="none">全都不行（0）</button>` +
    `<button class="${a.unknown?'on':''}" data-act="unknown">不知道（U）</button><span class="grow"></span>` +
    `<button data-go="-1">← 上一題</button><button data-go="1">下一題 →</button></div>`;
}
function toggle(k){
  const p = items[i], a = current();
  if (k < 1 || k > p.options.length) return;
  a.unknown = false; a.none = false;
  a.good = a.good.includes(k) ? a.good.filter(x => x !== k) : [...a.good, k].sort((x, y) => x - y);
  answers[p.id] = a; save(); render();
}
function mark(kind){
  const p = items[i];
  answers[p.id] = {good: [], none: kind === 'none', unknown: kind === 'unknown'};
  save(); render();
}
function go(delta){ i = Math.min(items.length - 1, Math.max(0, i + delta)); render(); }
function nextUndone(){
  const next = items.findIndex((q, k) => k > i && !done(answers[q.id]));
  if (next >= 0) { i = next; render(); } else go(1);
}
$('card').addEventListener('click', e => {
  const o = e.target.closest('[data-opt]'), a = e.target.closest('[data-act]'), g = e.target.closest('[data-go]');
  if (o) toggle(Number(o.dataset.opt));
  else if (a) mark(a.dataset.act);
  else if (g) go(Number(g.dataset.go));
});
document.addEventListener('keydown', e => {
  if (e.key >= '1' && e.key <= '9') toggle(Number(e.key));
  else if (e.key === '0') mark('none');
  else if (e.key === 'u' || e.key === 'U') mark('unknown');
  else if (e.key === 'Enter') nextUndone();
  else if (e.key === 'ArrowLeft') go(-1);
  else if (e.key === 'ArrowRight') go(1);
});
$('dl').addEventListener('click', () => {
  const blob = new Blob([JSON.stringify(answers, null, 1)], {type:'application/json'});
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob);
  a.download = __FILENAME__; a.click(); URL.revokeObjectURL(a.href);
});
render();
</script></body></html>
"""


def build_human_items(
    runs: dict[str, dict], splits: set[str], n: int, seed: int, keep_credit: bool = False, baseline: str = ""
) -> tuple[list[dict], dict]:
    """人工複選網頁的題目：和盲測同一套出題（製作名單、擬聲詞、各系統譯文相同的題不出），題目順序打散；超過 ``n`` 題就隨機取 ``n`` 題。"""
    items, key = build_items(runs, splits, seed, keep_credit)
    order = list(range(len(items)))
    random.Random(seed + 2).shuffle(order)
    chosen = sorted(order[:n]) if n > 0 else sorted(order)  # 取哪些題由隨機決定，之後再整體打散顯示順序
    random.Random(seed + 3).shuffle(chosen)
    shown, shown_key = [], {}
    for index in chosen:
        item = items[index]
        shown.append({
            "id": item["id"], "language": {"ja": "日文", "en": "英文"}.get(item["language"], item["language"]),
            "previous_lines": item["previous_lines"], "source": item["source"], "human_reference": item.get("human_reference"),
            "options": [item["options"][letter] for letter in sorted(item["options"])],  # 第 k 個選項＝字母 LETTERS[k-1]
            # 基準（正式管線）是第幾個選項；網頁只標這一個，其他系統維持匿名。
            "baseline_option": next((k + 1 for k, letter in enumerate(sorted(item["options"]))
                                     if baseline and baseline in key[item["id"]]["options"][letter]), None),
        })
        shown_key[item["id"]] = key[item["id"]]
    return shown, shown_key


def cmd_human_sheet(args) -> None:
    runs: dict[str, dict] = {}
    for spec in args.run:
        name, _, path = spec.partition("=")
        runs[name] = load_run(path)
    splits = {item for item in args.splits.split(",") if item}
    shown, key = build_human_items(runs, splits, args.n, args.seed, args.keep_credit, args.baseline)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(shown, ensure_ascii=False).replace("</", "<\\/")  # 句子裡有 </script> 也不會跳出 <script>
    filename = out.with_suffix("").name + ".answers.json"
    html = _HUMAN_TEMPLATE.replace("__TITLE__", args.title).replace("__DATA__", data).replace("__FILENAME__", json.dumps(filename))
    out.write_text(html, encoding="utf-8")
    key_path = out.with_suffix(".key.json")
    key_path.write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(shown)} 題 → {out}（評完按「下載結果」，檔名 {filename}）")
    print(f"答案檔：{key_path}（不要給受測者看；含各選項是哪個系統）")


def score_human(key: dict, answers: dict, baseline: str = "") -> dict:
    """還原人工複選的答案：每個系統被選為好的題數、對基準的勝負（它好而基準不好＝勝）與符號檢定。

    答案格式：``{題號: {"good": [選項編號…], "none": bool, "unknown": bool}}``，選項編號從 1 開始，對應 ``LETTERS``。
    「不知道」的題不計分；「全都不行」的題算每個系統都不好。
    """
    good_by_item: dict[str, set[str]] = {}
    picked_options: dict[str, set[str]] = {}
    unknown = 0
    for item_id, answer in answers.items():
        if item_id not in key:
            raise SystemExit(f"不認識的題號 {item_id}（答案檔和網頁不是同一批？）")
        if answer.get("unknown"):
            unknown += 1
            continue
        letters = {LETTERS[k - 1] for k in answer.get("good", [])}
        unknown_letters = letters - set(key[item_id]["options"])
        if unknown_letters:
            raise SystemExit(f"{item_id}: 選項 {sorted(unknown_letters)} 不存在")
        if not letters and not answer.get("none"):
            continue  # 還沒評
        picked_options[item_id] = letters
        good_by_item[item_id] = {name for letter in letters for name in key[item_id]["options"][letter]}
    systems = sorted({name for entry in key.values() for names in entry["options"].values() for name in names})
    ids = sorted(good_by_item)
    table = {}
    for name in systems:
        good = sum(name in good_by_item[i] for i in ids)
        row = {"n": len(ids), "good": good, "rate": good / len(ids) if ids else 0.0,
               "alone": sum(good_by_item[i] == {name} for i in ids)}
        if baseline and name != baseline and baseline in systems:
            wins = sum(name in good_by_item[i] and baseline not in good_by_item[i] for i in ids)
            losses = sum(baseline in good_by_item[i] and name not in good_by_item[i] for i in ids)
            row.update(wins=wins, losses=losses, both=sum(name in good_by_item[i] and baseline in good_by_item[i] for i in ids),
                       p=sign_test_p(wins, losses))
        table[name] = row
    return {"table": table, "ids": ids, "none": sum(not good_by_item[i] for i in ids), "unknown": unknown, "picked": picked_options}


def cmd_human_score(args) -> None:
    key = json.loads(Path(args.key).read_text(encoding="utf-8"))
    answers = json.loads(Path(args.answers).read_text(encoding="utf-8"))
    result = score_human(key, answers, args.baseline)
    table, ids = result["table"], result["ids"]
    print(f"已評 {len(ids)} 題（其中「全都不行」{result['none']} 題；另有「不知道」{result['unknown']} 題不計分，未評 {len(key) - len(ids) - result['unknown']} 題）\n")
    claude: dict[str, dict[str, tuple[int, int]]] = {}
    item_of: dict[tuple, str] = {}
    if args.claude_key and args.claude_verdicts:
        claude_key = json.loads(Path(args.claude_key).read_text(encoding="utf-8"))
        claude = per_system_scores(claude_key, load_verdicts(args.claude_verdicts, claude_key))
        item_of = {(entry["split"], entry["scene"], entry["i"]): item_id for item_id, entry in claude_key.items()}

    def claude_mean(name: str) -> str:
        values = [sum(claude[name][item_of[(key[i]["split"], key[i]["scene"], key[i]["i"])]]) / 2 for i in ids
                  if name in claude and (key[i]["split"], key[i]["scene"], key[i]["i"]) in item_of
                  and item_of[(key[i]["split"], key[i]["scene"], key[i]["i"])] in claude[name]]
        return f"{statistics.mean(values):.2f}" if values else "-"

    header = "| 系統 | 被你選為好 | 比例 | 只有它被選 | 對基準 勝／兩者都好／負 | 符號檢定 p |"
    divider = "|---|---|---|---|---|---|"
    if claude:
        header += " Claude 評審綜合分 |"
        divider += "---|"
    print(header)
    print(divider)
    for name in sorted(table, key=lambda n: -table[n]["good"]):
        row = table[name]
        versus = f"{row['wins']}／{row['both']}／{row['losses']} | {row['p']:.3f}" if "wins" in row else "- | -"
        line = f"| {name} | {row['good']}／{row['n']} | {row['rate']:.0%} | {row['alone']} | {versus} |"
        if claude:
            line += f" {claude_mean(name)} |"
        print(line)
    print("\n（勝＝它的譯文被你選為好、基準的沒有；負相反；兩個選項內容相同的系統一起算。）")
    if claude:
        picked_scores, other_scores = [], []
        for item_id in ids:
            entry = key[item_id]
            claude_id = item_of.get((entry["split"], entry["scene"], entry["i"]))
            if claude_id is None:
                continue
            for letter, names in entry["options"].items():
                scores = [sum(claude[name][claude_id]) / 2 for name in names if name in claude and claude_id in claude[name]]
                if scores:
                    (picked_scores if letter in result["picked"][item_id] else other_scores).append(scores[0])
        if picked_scores and other_scores:
            print(f"\nClaude 評審對你勾選的選項平均 {statistics.mean(picked_scores):.2f}（{len(picked_scores)} 個），"
                  f"沒勾的選項平均 {statistics.mean(other_scores):.2f}（{len(other_scores)} 個）。")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("combine", help="把正式管線的歌詞開／關兩個結果檔合成一個")
    p.add_argument("--on", required=True)
    p.add_argument("--off", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--label", default="", help="結果檔 meta 裡的系統名稱（預設沿用 production）")
    p.set_defaults(func=cmd_combine)

    p = sub.add_parser("build", help="出題：打亂選項、分批、寫答案檔")
    p.add_argument("--run", action="append", required=True, help="系統名稱=結果檔（可重複；第一個決定題目的順序）")
    p.add_argument("--splits", required=True)
    p.add_argument("--batches", type=int, default=4)
    p.add_argument("--seed", type=int, default=20261209)
    p.add_argument("--keep-credit", action="store_true", help="製作名單（Written by …）也出題（預設不出）")
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_build)

    p = sub.add_parser("brief", help="印出給評審子代理的提示詞")
    p.add_argument("--batch", required=True)
    p.add_argument("--verdicts", required=True)
    p.set_defaults(func=cmd_brief)

    p = sub.add_parser("score", help="還原成各系統的分數、對基準勝負與檢定")
    p.add_argument("--key", required=True)
    p.add_argument("--verdicts", required=True, help="評分檔（可用萬用字元，要加引號）")
    p.add_argument("--baseline", default="")
    p.set_defaults(func=cmd_score)

    p = sub.add_parser("samples", help="抽幾句，把每個系統的實際譯文並排印成 Markdown")
    p.add_argument("--run", action="append", required=True, help="系統名稱=結果檔（可重複；表格依這個順序）")
    p.add_argument("--splits", required=True)
    p.add_argument("--quota", default="ja=6,en=2", help="各語言抽幾句，例如 ja=6,en=2")
    p.add_argument("--sound", type=int, default=2, help="另外抽幾句擬聲詞（參考譯文為 [SKIP]）")
    p.add_argument("--seed", type=int, default=20261209)
    p.add_argument("--keep-credit", action="store_true")
    p.add_argument("--key", default="", help="盲測答案檔（連同 --verdicts 一起給才會附評審分數）")
    p.add_argument("--verdicts", default="")
    p.add_argument("--out", default="")
    p.set_defaults(func=cmd_samples)

    p = sub.add_parser("human-sheet", help="做人工複選網頁（每題勾出覺得好的譯文），並寫答案檔")
    p.add_argument("--run", action="append", required=True, help="系統名稱=結果檔（可重複）")
    p.add_argument("--splits", required=True)
    p.add_argument("--n", type=int, default=100, help="最多幾題（符合條件的題目不夠就全部；0＝全部）")
    p.add_argument("--seed", type=int, default=20261209)
    p.add_argument("--keep-credit", action="store_true")
    p.add_argument("--baseline", default="", help="在網頁上標出這個系統的選項（例如 production-3b）；其他系統仍匿名")
    p.add_argument("--title", default="翻譯品質人工複選")
    p.add_argument("--out", required=True, help="輸出的 .html（旁邊會寫 .key.json）")
    p.set_defaults(func=cmd_human_sheet)

    p = sub.add_parser("human-score", help="還原人工複選的答案，統計各系統被選為好的比例")
    p.add_argument("--key", required=True, help="human-sheet 寫的 .key.json")
    p.add_argument("--answers", required=True, help="網頁「下載結果」的 .json")
    p.add_argument("--baseline", default="")
    p.add_argument("--claude-key", default="", help="盲測答案檔（連同 --claude-verdicts 一起給，會附 Claude 評審分數對照）")
    p.add_argument("--claude-verdicts", default="")
    p.set_defaults(func=cmd_human_score)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
