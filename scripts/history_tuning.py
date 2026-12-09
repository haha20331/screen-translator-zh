"""用「翻譯紀錄」（程式的輸出 txt）檢查目前模型的譯文、調整提示詞再比較前後的工具。

流程（完整說明見 ``.claude/skills/translation-history-tuning/SKILL.md``）：

    sample          從輸出紀錄取 N 句（目前模型、去重、固定種子），連同前兩句上下文存成 ``<tag>.sample.json``
                    與 ``tune_prompts.py --scenes-file`` 吃的 ``<tag>.scenes.json``，並印出可讀的清單供檢查
    probe-scenes    自己寫的「問題探針」場景（原創句子，可以進版控；每類常見問題幾句，附參考譯文）
    compare         把 ``tune_prompts.py`` 跑出來的幾個結果檔（第一個是基準）並排：自動判定的瑕疵計數、
                    與紀錄檔原譯文一致的比例、速度；``--md`` 另存逐句前後對照
    judge-batches   把 ``prompt_judge.py build`` 的成對檔重新編號、打散、分成幾批給盲測評審
    judge-merge     把各批評審的結果還原成原本的編號，再交給 ``prompt_judge.py score``

紀錄檔裡是使用者看的影片或歌曲的字幕，多半有版權：``sample``、``compare --md`` 的輸出一律放在 ``val_data/``（不進版控），
不要把裡面的句子寫進提交的文件。
"""

from __future__ import annotations

import argparse
import datetime
import glob
import json
import os
import random
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

CONTEXT_TTL_SECONDS = 120  # 和 translation.context_ttl_seconds 的預設值一樣：太舊的前文不會進提示詞
_DAY = re.compile(r"\d{4}-\d{2}-\d{2}")
_LATIN_WORD = re.compile(r"[A-Za-z][A-Za-z'\u2019]+")  # 兩個字母以上的英文單字（含 don't 這種縮寫）
_KANA = re.compile(r"[\u3040-\u30ff]")
# 歌曲／影片的製作名單：「Written by 某某」「Lyrics by …」；譯文應該有「作詞」「作曲」這類字
CREDIT_SOURCE = re.compile(r"^\s*(written|composed|lyrics?|music|words|arranged|arrangement|produced|vocals?|song)\b.*\bby\b|^\s*(written|composed|lyrics?|music|words|arranged|produced)\s*(&|and)\s*\w+\s+by\b", re.I)
# ``sample --match`` 的預設樣式：專門抽某一類句子（罕見的問題在隨機抽樣裡幾乎抽不到）
MATCH_PRESETS = {
    "credit": CREDIT_SOURCE,
    "mixed": re.compile(r"(?=.*[\u3040-\u30ff])(?=.*[A-Za-z][A-Za-z'\u2019]+)"),  # 日文（有假名）夾著英文單字
    "english": re.compile(r"^(?=(?:\W*[A-Za-z]+\b){3})[A-Za-z0-9 ,.'\u2019!?\u2026\-]+$"),  # 只有英文字母、數字與標點，至少三個字
}
CREDIT_OUTPUT = re.compile(r"作詞|作曲|詞曲|編曲|填詞|製作|演唱|主唱|創作|撰寫|詞：|曲：")


# ----------------------------------------------------------------------------- 讀紀錄
def default_logs_dir() -> Path:
    candidates = []
    if os.environ.get("LOCALAPPDATA"):
        candidates.append(Path(os.environ["LOCALAPPDATA"]) / "ScreenTranslator" / "output")
    candidates += [Path(p) for p in sorted(glob.glob("/mnt/c/Users/*/AppData/Local/ScreenTranslator/output"))]
    for path in candidates:
        if path.is_dir():
            return path
    raise SystemExit("找不到輸出紀錄資料夾，請用 --logs 指定（%LOCALAPPDATA%\\ScreenTranslator\\output）")


def current_model_label(logs_dir: Path) -> str:
    """設定檔（紀錄資料夾的上一層 config.json）裡目前使用的離線模型，換成紀錄檔「模型」欄的寫法。"""
    config = logs_dir.parent / "config.json"
    try:
        name = json.loads(config.read_text(encoding="utf-8"))["translation"]["offline"]["model_name"]
    except (OSError, KeyError, ValueError):
        raise SystemExit(f"讀不到目前的模型（{config}），請用 --model 指定，例如 offline/qwen2.5-3b-instruct-gguf-q4_k_m")
    return f"offline/{name}"


def _stamp(text: str) -> datetime.datetime | None:
    try:
        return datetime.datetime.strptime(text.strip()[:19], "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None


def read_rows(logs_dir: Path, model: str, since: str, until: str) -> list[dict]:
    """依時間順序讀出某個模型在日期範圍內的所有字幕（含重複、各種狀態）。"""
    rows: list[dict] = []
    for path in sorted(Path(logs_dir).glob("*.txt")):
        day = path.stem
        if not _DAY.fullmatch(day) or day < since or day > until:
            continue
        for line in path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) < 6 or parts[5] != model:
                continue
            start = _stamp(parts[0])
            if start is None or not parts[2].strip():
                continue
            rows.append({
                "day": day, "start": parts[0][:23], "end": parts[1][:23], "src": parts[2].strip(),
                "recorded": parts[3].strip(), "status": parts[4], "model": parts[5],
                "_start": start, "_end": _stamp(parts[1]) or start,
            })
    return rows


def context_rows(rows: list[dict], index: int, size: int = 2) -> list[dict]:
    """第 ``index`` 句翻譯時程式會放進提示詞的前文（那幾句字幕的紀錄）：前面最近的幾句不同的字幕（太舊的不算）。"""
    target = rows[index]
    found: list[dict] = []
    for j in range(index - 1, -1, -1):
        previous = rows[j]
        if (target["_start"] - previous["_end"]).total_seconds() > CONTEXT_TTL_SECONDS:
            break
        if previous["src"] == target["src"] or (found and previous["src"] == found[-1]["src"]):
            continue
        found.append(previous)
        if len(found) == size:
            break
    return found[::-1]


def context_lines(rows: list[dict], index: int, size: int = 2) -> list[str]:
    return [row["src"] for row in context_rows(rows, index, size)]


def language_of(text: str) -> str:
    if _KANA.search(text):
        return "ja"
    letters = sum(ch.isascii() and ch.isalpha() for ch in text)
    return "en" if letters and not re.search(r"[\u4e00-\u9fff]", text) else "ja"


def pick_targets(rows: list[dict], count: int, seed: int, exclude: set[str], allowed=None) -> list[int]:
    """依原文去重（留第一次出現的），排除已經用過的原文與 ``allowed(row)`` 為假的句子，固定種子隨機抽出 ``count`` 句；
    回傳在 ``rows`` 裡的位置，依時間排序。``rows`` 要是完整的紀錄（前文從裡面取），篩選只影響誰能被抽中。"""
    seen: set[str] = set(exclude)
    unique: list[int] = []
    for index, row in enumerate(rows):
        if row["src"] in seen or (allowed is not None and not allowed(row)):
            continue
        seen.add(row["src"])
        unique.append(index)
    if count <= 0:  # 0 = 符合條件的全部
        count = len(unique)
    if count > len(unique):
        raise SystemExit(f"可抽的句子只有 {len(unique)} 句，少於要的 {count} 句；放寬日期範圍（--days／--since）或減少 --n")
    return sorted(random.Random(seed).sample(unique, count))


def build_scene(tag: str, number: int, rows: list[dict], index: int, split: str) -> dict:
    row = rows[index]
    # 第四格是程式當時實際用的前文譯文（紀錄檔的譯文）；``tune_prompts.py --ctx-recorded`` 用它，不重翻前文
    lines: list[list[str]] = [[c["src"], "", "ctx", c["recorded"]] for c in context_rows(rows, index)]
    lines.append([row["src"], ""])
    return {"id": f"{tag}-{number:03d}", "kind": "lyrics", "lang": language_of(row["src"]), "split": split,
            "title": f"{row['day']} {row['start'][11:19]}", "lines": lines}


def cmd_sample(args) -> None:
    logs = Path(args.logs) if args.logs else default_logs_dir()
    model = args.model or current_model_label(logs)
    days = sorted(p.stem for p in logs.glob("*.txt") if _DAY.fullmatch(p.stem))
    if not days:
        raise SystemExit(f"{logs} 裡沒有紀錄檔")
    until = args.until or days[-1]
    since = args.since or (datetime.date.fromisoformat(until) - datetime.timedelta(days=args.days)).isoformat()
    rows = read_rows(logs, model, since, until)
    statuses = set(args.status.split(",")) if args.status else None
    pattern = None
    if args.match:
        pattern = MATCH_PRESETS.get(args.match) or re.compile(args.match)

    def allowed(row: dict) -> bool:
        return (statuses is None or row["status"].split(",")[0] in statuses) and (pattern is None or bool(pattern.search(row["src"])))

    exclude: set[str] = set()
    for path in args.exclude or []:
        exclude |= {item["src"] for item in json.loads(Path(path).read_text(encoding="utf-8"))["items"]}
    if args.picks:
        wanted = json.loads(Path(args.picks).read_text(encoding="utf-8"))  # ["2026-12-04 08:54:08", ...]
        targets = []
        for entry in wanted:  # 開始時間字串，或 [開始時間, 原文]（同一個時間有兩句字幕時要附原文）
            stamp, text = (entry, None) if isinstance(entry, str) else entry
            hits = [i for i, r in enumerate(rows) if r["start"].startswith(stamp) and (text is None or r["src"] == text)]
            if len(hits) != 1:
                raise SystemExit(f"{entry} 對到 {len(hits)} 句：開始時間寫到毫秒，必要時用 [開始時間, 原文]")
            targets.append(hits[0])
    else:
        targets = pick_targets(rows, args.n, args.seed, exclude, allowed)
    split = f"hist-{args.tag}"
    items, scenes = [], []
    for number, index in enumerate(targets, 1):
        scene = build_scene(args.tag, number, rows, index, split)
        scenes.append(scene)
        row = rows[index]
        items.append({"id": scene["id"], "day": row["day"], "start": row["start"], "end": row["end"], "src": row["src"],
                      "recorded": row["recorded"], "status": row["status"], "context": [line[0] for line in scene["lines"][:-1]],
                      "context_recorded": [line[3] for line in scene["lines"][:-1]]})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"model": model, "since": since, "until": until, "seed": None if args.picks else args.seed, "picks_file": bool(args.picks), "n": len(items), "rows_in_range": len(rows),
            "excluded_sources": len(exclude), "status_filter": args.status or "all", "match": args.match or None}
    (out / f"{args.tag}.sample.json").write_text(json.dumps({"meta": meta, "items": items}, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / f"{args.tag}.scenes.json").write_text(json.dumps(scenes, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{model}，{since}～{until}，範圍內 {len(rows)} 筆，抽 {len(items)} 句（種子 {args.seed}）→ {out / (args.tag + '.sample.json')}")
    for number, item in enumerate(items, 1):
        print(f"{number:3d} [{item['day'][5:]} {item['start'][11:19]} {item['status']}]\n    原: {item['src']}\n    譯: {item['recorded']}")


# ----------------------------------------------------------------------------- 問題探針（原創句子）
def _scene(id_: str, title: str, lines: list[tuple[str, str]], kind: str = "lyrics", lang: str = "ja") -> dict:
    return {"id": id_, "kind": kind, "lang": lang, "split": "probe", "title": title, "lines": [list(item) for item in lines]}


# 每一類都是從紀錄檔裡看到的問題型態，但句子全部是我自己寫的，不是紀錄檔的內容。
PROBE_SCENES: list[dict] = [
    _scene("probe-particles", "句尾語氣與連接詞（のに、ほら、から、命令形）", [
        ("声は聞こえるのに 誰もいない", "明明聽得見聲音，卻一個人也沒有"),
        ("泣いてもいいんだよ ほら", "想哭也沒關係喔，你看"),
        ("君がいるから 強くなれる", "因為有你，我才能變強"),
        ("迷わずに進め", "不要迷惘，往前走吧"),
        ("今は何も見えなくても", "即使現在什麼都看不見"),
        ("眠れない夜は 星を数えよう", "睡不著的夜晚，來數星星吧"),
    ]),
    _scene("probe-english", "英文歌詞（不要留著英文單字）", [
        ("Loneliness swallows the night", "孤獨吞沒了夜晚"),
        ("Your silence echoes in my mind", "你的沉默在我腦海中迴盪"),
        ("Hope is a fragile thing", "希望是很脆弱的東西"),
        ("I'm the restless type", "我是個坐不住的人"),
        ("Just courage in my hands", "我手中只有勇氣"),
    ], lang="en"),
    _scene("probe-mimetic", "句中的擬聲擬態詞（要翻出來，不是略過）", [
        ("きらきら光る海を見ていた", "看著閃閃發光的海面"),
        ("ふわふわ揺れる雲の上で", "在輕飄飄搖晃的雲朵上"),
        ("ざわざわ胸が騒ぐんだ", "心裡一陣騷動不安"),
        ("どきどきが止まらない", "心跳停不下來"),
    ]),
    _scene("probe-rare", "少見的詞與名詞（神明、膝、齒輪、錆）", [
        ("雨のカミサマ 聞こえますか", "雨之神，您聽得見嗎"),
        ("屋根の上で膝を抱えてた", "抱著膝蓋坐在屋頂上"),
        ("歯車みたいに回り続ける", "像齒輪一樣不停轉動"),
        ("錆びついた時計の針が", "生鏽的時鐘指針"),
        ("月明かりに祈ってる", "向著月光祈禱"),
    ]),
    _scene("probe-inversion", "倒裝：主語或受詞放在句尾（要照中文語序還原）", [
        ("何もかも失くして 私は", "我失去了一切"),
        ("泣き疲れて眠った 君は", "你哭累了就睡著了"),
        ("遠い空を見上げてた 僕は", "我仰望著遙遠的天空"),
        ("ずっと探してた 答えを", "我一直在尋找答案"),
        ("きっと見つけるよ 君を", "我一定會找到你"),
    ]),
    _scene("probe-kedo", "句尾的「けど」（話沒說完，要保留「雖然…」的轉折）", [
        ("さよならは言えないけど", "雖然說不出再見…"),
        ("ずっと待ってたけど", "雖然一直在等…"),
        ("怖くて震えるけど", "雖然害怕得發抖…"),
        ("届かないかもしれないけど", "雖然也許傳達不到…"),
        ("いつか終わってしまうけど", "雖然總有一天會結束…"),
    ]),
    _scene("probe-mixed", "日文裡夾的英文（要保持英文原樣，只翻日文的部分）", [
        ("夜空に Shining Star", "夜空中的 Shining Star"),
        ("もう一度 try again", "再一次 try again"),
        ("君のそばで be strong", "在你身旁 be strong"),
        ("Everybody 手をあげて", "Everybody 把手舉起來"),
        ("あの日の Memory 消えない", "那一天的 Memory 不會消失"),
        ("ねえ Honey 笑ってよ", "欸 Honey 笑一個嘛"),
    ]),
    _scene("probe-terms", "用詞（重置、循環）", [
        ("設定をリセットして", "重置設定"),
        ("春夏秋冬 巡る季節", "春夏秋冬，循環的季節"),
        ("全部やり直せたらいいのに", "要是能全部重來就好了"),
    ]),
]


# 第二組探針：提示詞版本 h5～h8 的示範寫好之後才另外寫的句子（和示範、第一組探針都不重複），用來量「沒被示範貼近過的」同類句子。
def _scene2(id_: str, title: str, lines: list[tuple[str, str]], lang: str = "ja") -> dict:
    return {**_scene(id_, title, lines, lang=lang), "split": "probe2"}


PROBE2_SCENES: list[dict] = [
    _scene2("probe2-inversion", "倒裝：主語、受詞或時間放在句尾（要照中文語序還原）", [
        ("夢を見ていた 昨日の夜", "昨天晚上我做了夢"),
        ("誰にも言えなかった 本当の気持ちを", "一直沒能對任何人說出口的真心話"),
        ("笑っていてほしい これからも君には", "希望你往後也一直笑著"),
        ("静かに降り続ける 雪は", "雪靜靜地下個不停"),
        ("何も言わずに去っていった あの人は", "那個人什麼也沒說就離開了"),
        ("忘れないよ ずっと この景色を", "我永遠不會忘記這片景色"),
        ("強く握りしめた 小さな手を", "緊緊握住了那隻小小的手"),
        ("届けたいんだ この想いを", "我想把這份心意傳達出去"),
        ("守りたかった 君だけは", "我只想守護你"),
        ("泣いていたね あの日の僕は", "那天的我哭了呢"),
    ]),
    _scene2("probe2-kedo", "句尾的「けど／けれど」（話沒說完，要保留「雖然…」的轉折）", [
        ("痛いほど分かるけど", "雖然痛切地明白…"),
        ("眠れないまま朝が来たけど", "雖然一夜沒睡，天還是亮了…"),
        ("今日は晴れてるけど", "雖然今天放晴了…"),
        ("何度も諦めかけたけど", "雖然好幾次差點放棄…"),
        ("もう戻れないけど", "雖然已經回不去了…"),
        ("声は出ないけど", "雖然發不出聲音…"),
        ("寒い夜だけど", "雖然是寒冷的夜晚…"),
        ("君は笑ってたけど", "雖然你笑著…"),
        ("遅すぎたけれど", "雖然太遲了…"),
        ("好きだと言えたらいいけど", "如果說得出喜歡就好了…"),
    ]),
    _scene2("probe2-mixed", "日文裡夾的英文（要保持英文原樣，只翻日文的部分）", [
        ("夜明け前の Dreamer", "黎明前的 Dreamer"),
        ("空に Fly high 羽ばたけ", "在天空 Fly high 展翅吧"),
        ("君の Voice が好きだよ", "我喜歡你的 Voice"),
        ("もう一度 Stand up 立ち上がれ", "再一次 Stand up 站起來"),
        ("Hey 振り向いてよ", "Hey 回頭看看我嘛"),
        ("星空の Melody 聴こえる？", "星空的 Melody 聽得見嗎？"),
        ("走り出せ No limit", "跑出去吧 No limit"),
        ("ねえ Tonight 会えるかな", "欸 Tonight 能見到你嗎"),
        ("涙は Never 見せないよ", "眼淚 Never 讓你看見"),
        ("夢の中の Paradise", "夢中的 Paradise"),
    ]),
]


def cmd_probe_scenes(args) -> None:
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    scenes = PROBE2_SCENES if getattr(args, "set", "probe") == "probe2" else PROBE_SCENES
    Path(args.out).write_text(json.dumps(scenes, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{sum(len(s['lines']) for s in scenes)} 句（{len(scenes)} 個場景）→ {args.out}")


# ----------------------------------------------------------------------------- 比較
def normalized(text: str) -> str:
    return "".join((text or "").split())


def extra_flags(row: dict) -> dict[str, bool]:
    """``prompt_metrics.classify`` 沒有的判定：原文有英文時，譯文還留著的英文單字；製作名單有沒有翻成「作詞／作曲」。"""
    from utils.language_utils import unexpected_latin_words, untranslated_english_words

    source, output = row["src"], row["out"]
    shown = output.strip() != source.strip() and not row["failed"]
    credit = bool(CREDIT_SOURCE.search(source))
    flags = {
        "latin_residue": shown and bool(untranslated_english_words(source, output) or unexpected_latin_words(source, output)),
        "credit_line": credit,
        "credit_ok": credit and shown and bool(CREDIT_OUTPUT.search(output)),
    }
    # 日文句子裡夾的英文：照使用者的要求應該保持英文原樣（不分大小寫）
    mixed = bool(_KANA.search(source)) and bool(_LATIN_WORD.search(source))
    kept = [word for word in _LATIN_WORD.findall(source) if word.lower() in output.lower()] if mixed else []
    flags["mixed_line"] = mixed
    flags["english_all_kept"] = mixed and len(kept) == len(_LATIN_WORD.findall(source))
    flags["english_none_kept"] = mixed and not kept
    return flags


def load_run(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def target_rows(run: dict, split: str, keep_credit: bool = False) -> list[dict]:
    """某個批次的成績列。製作名單（Written by …）預設不計分，``keep_credit`` 才算。"""
    return [row for row in run["rows"] if row["split"] == split and (keep_credit or not CREDIT_SOURCE.search(row["src"]))]


def summarize_run(run: dict, split: str, recorded: dict[str, str], baseline: dict[str, str] | None, keep_credit: bool = False) -> dict:
    import prompt_metrics as metrics

    by_scene: dict[str, list[dict]] = {}
    for row in run["rows"]:
        by_scene.setdefault(row["scene"], []).append(row)
    counts: Counter = Counter()
    rows = target_rows(run, split, keep_credit)
    same_recorded = same_baseline = 0
    scores: list[float] = []
    for row in rows:
        scene_rows = by_scene[row["scene"]]
        previous = scene_rows[row["i"] - 1] if row["i"] > 0 else None
        for name, value in {**metrics.classify(row, previous), **extra_flags(row)}.items():
            counts[name] += int(value)
        if recorded and normalized(row["out"]) == normalized(recorded.get(row["scene"], "\0")):
            same_recorded += 1
        if baseline is not None and normalized(row["out"]) == normalized(baseline.get(row["scene"], "\0")):
            same_baseline += 1
        if row["ref"] and row["ref"] != metrics.SKIP:
            scores.append(0.0 if row["failed"] or row["out"].strip() == row["src"].strip() else metrics.chrf(row["out"], row["ref"]))
    return {"n": len(rows), "counts": counts, "same_recorded": same_recorded, "same_baseline": same_baseline,
            "median_ms": statistics.median(r["ms"] for r in rows) if rows else 0,
            "chrf": statistics.mean(scores) if scores else None}


FLAG_NAMES = [
    ("retried", "重翻（進模型 >1 次）"), ("skipped", "原樣／略過"), ("failed", "翻譯失敗"), ("kana_foreign", "殘留假名／外文"),
    ("latin_residue", "殘留英文單字"), ("ideographic_comma", "日文頓號"), ("japanese_forms", "日文新字體"), ("skip_leak", "SKIP 混入"),
    ("meta_reply", "客套回覆"), ("touch", "觸控"), ("classical", "文言字"), ("leak", "前文洩漏"), ("credit_line", "製作名單句數"),
    ("credit_ok", "　其中譯成作詞／作曲"),
    ("mixed_line", "日文夾英文的句數"), ("english_all_kept", "　其中英文全部保留"), ("english_none_kept", "　其中英文一個都沒留"),
]


def cmd_compare(args) -> None:
    runs = [load_run(p) for p in args.runs]
    recorded: dict[str, str] = {}
    if args.sample:
        recorded = {item["id"]: item["recorded"] for item in json.loads(Path(args.sample).read_text(encoding="utf-8"))["items"]}
    baseline_out = {row["scene"]: row["out"] for row in target_rows(runs[0], args.split, args.keep_credit)}
    summaries = [summarize_run(run, args.split, recorded, baseline_out if index else None, args.keep_credit) for index, run in enumerate(runs)]
    labels = [run["meta"]["variant"] for run in runs]
    width = max(len(label) for label in labels) + 2
    print(f"批次 {args.split}：{summaries[0]['n']} 句（第一個結果檔 {labels[0]} 是基準）")
    print("".ljust(24) + "".join(label.rjust(width) for label in labels))

    def line(title: str, values: list) -> None:
        print(title.ljust(24 - (len(title.encode('utf-8')) - len(title)) // 2) + "".join(str(v).rjust(width) for v in values))

    line("中位耗時 ms", [f"{s['median_ms']:.0f}" for s in summaries])
    if any(s["chrf"] is not None for s in summaries):
        line("chrF（有參考譯文的句子）", [f"{s['chrf']:.1f}" if s["chrf"] is not None else "-" for s in summaries])
    if recorded:
        line("與紀錄檔原譯文相同", [s["same_recorded"] for s in summaries])
    line("與基準譯文相同", ["-"] + [s["same_baseline"] for s in summaries[1:]])
    for key, title in FLAG_NAMES:
        if key.startswith("credit") and not args.keep_credit:
            continue
        if any(s["counts"][key] for s in summaries):
            line(title, [s["counts"][key] for s in summaries])
    if args.md:
        write_side_by_side(Path(args.md), runs, labels, args.split, args.sample, args.keep_credit)


def write_side_by_side(path: Path, runs: list[dict], labels: list[str], split: str, sample_path: str | None, keep_credit: bool = False) -> None:
    items = {}
    if sample_path:
        items = {item["id"]: item for item in json.loads(Path(sample_path).read_text(encoding="utf-8"))["items"]}
    tables = [{row["scene"]: row for row in target_rows(run, split, keep_credit)} for run in runs]
    lines = [f"# 逐句對照（{split}）", "", "有 ★ 的是至少一個版本和基準不同的句子。含真實字幕內容（有版權），只放本機，不進版控。", ""]
    header = ["編號", "原文"] + (["紀錄檔原譯文"] if items else []) + labels
    lines += ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for scene_id, base in tables[0].items():
        others = [t.get(scene_id) for t in tables[1:]]
        changed = any(o is not None and normalized(o["out"]) != normalized(base["out"]) for o in others)
        cells = [scene_id + (" ★" if changed else ""), base["src"]]
        if items:
            cells.append(items.get(scene_id, {}).get("recorded", ""))
        cells += [(t.get(scene_id) or {}).get("out", "") for t in tables]
        lines.append("| " + " | ".join(c.replace("|", "\\|") for c in cells) + " |")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"逐句對照 → {path}")


# ----------------------------------------------------------------------------- 盲測分批
def cmd_judge_batches(args) -> None:
    """一個或多個成對檔（``prompt_judge.py build`` 的 ``*.pairs.json``）混在一起重新編號、打散、分批：
    評審分不出哪一組屬於哪個比較。多個檔時原本的編號會加上檔名當前綴（``<檔名>::<原編號>``），之後 ``judge-merge`` 會拆回去。"""
    pairs: list[dict] = []
    for path in args.pairs:
        stem = Path(path).name.removesuffix(".pairs.json")
        for pair in json.loads(Path(path).read_text(encoding="utf-8")):
            pairs.append({**pair, "id": f"{stem}::{pair['id']}"} if len(args.pairs) > 1 else pair)
    order = list(pairs)
    random.Random(args.seed).shuffle(order)
    if args.unique_source:  # 同一句原文只留一組（隨機挑一個比較）：人工評分時，看到同一個候選出現兩次就猜得出哪個是舊版
        kept: dict[str, dict] = {}
        for pair in order:
            kept.setdefault(pair["source"], pair)
        order = list(kept.values())
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for batch in range(args.batches):
        chunk = order[batch :: args.batches]
        opaque, shown = {}, []
        for number, pair in enumerate(chunk, 1):
            new_id = f"J{batch + 1}{number:03d}"
            opaque[new_id] = pair["id"]
            shown.append({**{k: v for k, v in pair.items() if k != "id"}, "id": new_id})
        shown.sort(key=lambda p: p["id"])
        Path(f"{out}_b{batch + 1}.pairs.json").write_text(json.dumps(shown, ensure_ascii=False, indent=1), encoding="utf-8")
        Path(f"{out}_b{batch + 1}.map.json").write_text(json.dumps(opaque, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"第 {batch + 1} 批：{len(shown)} 組 → {out}_b{batch + 1}.pairs.json")


def cmd_judge_merge(args) -> None:
    merged, problems, unknown = {}, [], 0
    for map_path in sorted(glob.glob(f"{args.out}_b*.map.json")):
        verdict_path = map_path.replace(".map.json", ".verdicts.json")
        mapping = json.loads(Path(map_path).read_text(encoding="utf-8"))
        if not Path(verdict_path).exists():
            problems.append(f"{Path(verdict_path).name}：評審還沒交")
            continue
        verdicts = json.loads(Path(verdict_path).read_text(encoding="utf-8"))
        if set(verdicts) != set(mapping):
            problems.append(f"{Path(verdict_path).name}：編號與這批不符（缺 {len(set(mapping) - set(verdicts))}、多 {len(set(verdicts) - set(mapping))}）")
        for opaque_id, real_id in mapping.items():
            verdict = verdicts.get(opaque_id)
            if not verdict:
                continue
            if str(verdict.get("winner")) == "unknown":  # 人工評分選了「不知道」：不計分（不當成平手），只記一筆
                unknown += 1
                continue
            scores = list(verdict.get("fidelity", [])) + list(verdict.get("fluency", []))
            if str(verdict.get("winner")) not in ("1", "2", "tie") or any(not 1 <= float(s) <= 5 for s in scores):
                problems.append(f"{opaque_id}：格式不對 {verdict}")
                continue
            merged[real_id] = verdict
    target = Path(f"{args.out}.verdicts.json")
    target.write_text(json.dumps(merged, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"合併 {len(merged)} 組 → {target}" + (f"（另有 {unknown} 組選了「不知道」，不計分）" if unknown else ""))
    by_stem: dict[str, dict] = {}
    for real_id, verdict in merged.items():
        if "::" in real_id:
            stem, original = real_id.split("::", 1)
            by_stem.setdefault(stem, {})[original] = verdict
    for stem, verdicts in sorted(by_stem.items()):
        path = Path(f"{args.out}.{stem}.verdicts.json")
        path.write_text(json.dumps(verdicts, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"  {stem}：{len(verdicts)} 組 → {path.name}（用 prompt_judge.py score {stem}.key.json 這個檔）")
    for problem in problems:
        print("  注意：" + problem)


# ----------------------------------------------------------------------------- 人工評分網頁
_SHEET_TEMPLATE = """<!doctype html>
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
.pair{display:grid;grid-template-columns:1fr 1fr;gap:14px}@media (max-width:700px){.pair{grid-template-columns:1fr}}
.cand{border:2px solid var(--line);border-radius:10px;padding:12px 14px;cursor:pointer;min-height:64px}.cand:hover{border-color:var(--accent)}
.cand.on{border-color:var(--accent);background:color-mix(in srgb,var(--accent) 12%,transparent)}.cand small{color:var(--sub);display:block}.cand div{font-size:20px;white-space:pre-wrap;word-break:break-word}
.row{display:flex;gap:10px;margin-top:16px;flex-wrap:wrap;align-items:center}.hint{color:var(--sub);font-size:13px;margin-top:14px}
</style></head><body>
<header><b>__TITLE__</b><span id="prog"></span><span class="bar"><i id="fill" style="width:0"></i></span><span class="grow"></span>
<button id="dl">下載結果（.json）</button></header>
<main><div class="card" id="card"></div>
<p class="hint">快捷鍵：<b>1</b> 左邊比較好　<b>2</b> 右邊比較好　<b>3</b> 差不多　<b>4</b> 兩個都不行　<b>5</b> 不知道（看不懂原文或沒把握，這題不計分）　<b>←</b> 上一題　<b>→</b> 下一題。
答案自動存在這個瀏覽器裡，關掉再開還在；想換電腦或備份就按「下載結果」。題目順序與左右都是隨機的，看不出哪個是新版。評判標準：意思有沒有翻對（漏掉、加料、譯錯都扣分），以及是不是自然的台灣繁體中文字幕。原文是螢幕文字辨識的結果，可能有斷字或亂碼。</p></main>
<script id="data" type="application/json">__DATA__</script>
<script>
const pairs = JSON.parse(document.getElementById('data').textContent);
const KEY = 'st-human-sheet:' + document.title + ':' + pairs.length + ':' + pairs[0].id;
let answers = JSON.parse(localStorage.getItem(KEY) || '{}');
let i = Math.max(0, pairs.findIndex(p => !(p.id in answers)));
const $ = id => document.getElementById(id);
const esc = s => String(s ?? '').replace(/[&<>]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
function save(){ localStorage.setItem(KEY, JSON.stringify(answers)); }
function render(){
  const p = pairs[i], a = answers[p.id], done = Object.keys(answers).length;
  $('prog').textContent = `第 ${i+1} / ${pairs.length} 題　已評 ${done}`;
  $('fill').style.width = (100*done/pairs.length) + '%';
  const sel = a ? (a.both_bad ? 'bad' : a.winner) : '';
  $('card').innerHTML =
    `<div class="meta">${esc(p.type)}・${esc(p.language)}　#${esc(p.id)}</div>` +
    (p.previous_lines && p.previous_lines.length ? `<div class="ctx">前文：${p.previous_lines.map(esc).join('　／　')}</div>` : '') +
    `<div class="src">${esc(p.source)}</div>` +
    (p.human_reference ? `<div class="ctx">參考譯文：${esc(p.human_reference)}</div>` : '') +
    `<div class="pair"><div class="cand ${sel==='1'?'on':''}" data-c="1"><small>左（1）</small><div>${esc(p.candidate_1)}</div></div>` +
    `<div class="cand ${sel==='2'?'on':''}" data-c="2"><small>右（2）</small><div>${esc(p.candidate_2)}</div></div></div>` +
    `<div class="row"><button class="${sel==='tie'?'on':''}" data-c="tie">差不多（3）</button>` +
    `<button class="${sel==='bad'?'on':''}" data-c="bad">兩個都不行（4）</button>` +
    `<button class="${sel==='unknown'?'on':''}" data-c="unknown">不知道（5）</button><span class="grow"></span>` +
    `<button data-go="-1">← 上一題</button><button data-go="1">下一題 →</button></div>`;
}
function choose(c){
  const p = pairs[i];
  answers[p.id] = c === 'bad' ? {winner:'tie', both_bad:true} : c === 'unknown' ? {winner:'unknown'} : {winner:c, both_bad:false};
  save();
  const next = pairs.findIndex((q, k) => k > i && !(q.id in answers));
  i = next >= 0 ? next : Math.min(i + 1, pairs.length - 1);
  render();
}
$('card').addEventListener('click', e => {
  const c = e.target.closest('[data-c]'), g = e.target.closest('[data-go]');
  if (c) choose(c.dataset.c);
  if (g) { i = Math.min(pairs.length - 1, Math.max(0, i + Number(g.dataset.go))); render(); }
});
document.addEventListener('keydown', e => {
  const m = {'1':'1','2':'2','3':'tie','4':'bad','5':'unknown'};
  if (m[e.key]) choose(m[e.key]);
  else if (e.key === 'ArrowLeft') { i = Math.max(0, i - 1); render(); }
  else if (e.key === 'ArrowRight') { i = Math.min(pairs.length - 1, i + 1); render(); }
});
$('dl').addEventListener('click', () => {
  const blob = new Blob([JSON.stringify(answers, null, 1)], {type:'application/json'});
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob);
  a.download = __FILENAME__; a.click(); URL.revokeObjectURL(a.href);
});
render();
</script></body></html>
"""


def cmd_human_sheet(args) -> None:
    pairs = json.loads(Path(args.pairs).read_text(encoding="utf-8"))
    shown = [{k: v for k, v in pair.items() if k in ("id", "type", "language", "previous_lines", "source", "human_reference", "candidate_1", "candidate_2")}
             for pair in pairs]
    data = json.dumps(shown, ensure_ascii=False).replace("</", "<\\/")  # 句子裡有 </script> 也不會跳出 <script>
    filename = Path(args.pairs).name.replace(".pairs.json", ".verdicts.json")
    html = (_SHEET_TEMPLATE.replace("__TITLE__", args.title).replace("__DATA__", data).replace("__FILENAME__", json.dumps(filename)))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    print(f"{len(shown)} 題 → {out}（評完按「下載結果」，檔名 {filename}）")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("sample", help="從輸出紀錄取 N 句")
    p.add_argument("--logs", default="", help="輸出紀錄資料夾（預設 %%LOCALAPPDATA%%\\ScreenTranslator\\output，WSL 會找 /mnt/c/Users/*/…）")
    p.add_argument("--model", default="", help="紀錄檔「模型」欄的值（預設：設定檔裡目前使用的離線模型）")
    p.add_argument("--n", type=int, default=50, help="抽幾句；0＝符合條件的全部")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--days", type=int, default=10, help="從最新的紀錄往前幾天")
    p.add_argument("--since", default="", help="起始日 YYYY-MM-DD（蓋過 --days）")
    p.add_argument("--until", default="", help="結束日 YYYY-MM-DD（預設：最新的紀錄檔）")
    p.add_argument("--status", default="", help="只取這些狀態（逗號分隔，例如 正常），預設全部")
    p.add_argument("--match", default="", help="只從原文符合的句子裡抽：預設樣式 credit（製作名單）、english（純英文）或任意正規表示式")
    p.add_argument("--exclude", action="append", help="另一個 *.sample.json：裡面用過的原文不再抽（驗證集用）")
    p.add_argument("--picks", default="", help="JSON 清單（開始時間字串如 2026-12-04 08:54:08.123，或 [開始時間, 原文]）：不抽籤，照這份名單重建")
    p.add_argument("--tag", required=True, help="這批的名字，例如 dev、val")
    p.add_argument("--out", required=True, help="輸出資料夾（放 val_data/ 底下）")
    p.set_defaults(func=cmd_sample)
    p = sub.add_parser("probe-scenes", help="寫出自己寫的問題探針場景")
    p.add_argument("--set", choices=["probe", "probe2"], default="probe", help="probe＝第一組；probe2＝示範寫好之後才寫的第二組（沒被示範貼近過）")
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_probe_scenes)
    p = sub.add_parser("compare", help="並排比較幾個結果檔（第一個是基準）")
    p.add_argument("runs", nargs="+")
    p.add_argument("--split", required=True, help="要看的批次：hist-dev、hist-val、probe、dev、holdout …")
    p.add_argument("--sample", default="", help="*.sample.json：算與紀錄檔原譯文的一致比例、逐句對照加上原譯文")
    p.add_argument("--keep-credit", action="store_true", help="把製作名單（Written by …）也算進去（預設排除：使用者決定這類句子翻不好沒關係，不計分）")
    p.add_argument("--md", default="", help="逐句前後對照另存成 markdown（含真實字幕，只放 val_data/）")
    p.set_defaults(func=cmd_compare)
    p = sub.add_parser("judge-batches", help="把成對檔分批、打散、重新編號")
    p.add_argument("pairs", nargs="+", help="一個或多個 *.pairs.json（多個時混在一起分批）")
    p.add_argument("--out", required=True, help="輸出前綴；批次檔 <前綴>_bN.pairs.json／.map.json")
    p.add_argument("--batches", type=int, default=3)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--unique-source", action="store_true", help="同一句原文只留一組（人工評分用，避免從重複出現的候選猜出舊版）")
    p.set_defaults(func=cmd_judge_batches)
    p = sub.add_parser("human-sheet", help="把一批成對檔做成本機的人工評分網頁（單一 HTML，不連網）")
    p.add_argument("pairs", help="judge-batches 產生的 *_bN.pairs.json（編號已打散、看不出版本）")
    p.add_argument("--out", required=True, help="輸出的 .html")
    p.add_argument("--title", default="翻譯品質人工評分")
    p.set_defaults(func=cmd_human_sheet)
    p = sub.add_parser("judge-merge", help="把各批評審結果還原成原本的編號")
    p.add_argument("--out", required=True, help="同 judge-batches 的前綴；輸出 <前綴>.verdicts.json")
    p.set_defaults(func=cmd_judge_merge)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
