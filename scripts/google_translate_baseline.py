"""把題庫／歷史抽樣的句子送給 Google Cloud Translation（v2），當成「提示詞調整」實驗的比較對象。

結果存成和 ``tune_prompts.py`` 一樣的結果檔（變體名 ``google``），所以 ``history_tuning.py compare``、
``prompt_judge.py build`` 與人工評分頁都能直接拿來比。

**這支只給實驗用，不屬於程式本體**：程式在 2026-10-16 起不含任何線上翻譯（見 git commit cf7f83d），要不要恢復由使用者決定。

注意事項：

- 句子會被送到 Google。歷史抽樣的句子是使用者看的影片／歌曲字幕（有版權）；只送「要計分的那一句」，前文（ctx）不送。
  預設只**試算**（印出每批幾句、幾個字、預估費用），要加 ``--send`` 才真的送出。
- 金鑰：環境變數 ``GOOGLE_TRANSLATE_API_KEY``，或檔案 ``--key-file``（預設 ``~/.google_translate_key``，權限要 600）。
  金鑰不會被印出、不會寫進任何結果檔，用 ``X-goog-api-key`` 標頭送（不放在網址裡）。
- 沒有直連時走代理：``--proxy``（預設取環境變數 ``HTTPS_PROXY``）。
- Google 沒有「略過擬聲詞」、歌詞模式、前文這些功能，每句獨立翻；結果沒有經過本程式的任何後處理。
- 已經翻過的句子存在 ``--cache``（預設放在輸出資料夾），重跑不會重送。

用法::

    python scripts/google_translate_baseline.py --scenes-file val_data/.../val.scenes.json --splits hist-val --out DIR          # 試算
    python scripts/google_translate_baseline.py --scenes-file ... --splits hist-val --out DIR --proxy http://主機:埠 --send      # 真的送
"""

from __future__ import annotations

import argparse
import json
import os
import stat
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

ENDPOINT = "https://translation.googleapis.com/language/translate/v2"
PRICE_PER_MILLION_CHARS_USD = 20.0  # 官方定價（每月前 50 萬字免費）；只用來試算，以 Google 帳單為準
MAX_BATCH = 50  # v2 一次最多 128 句、約 5000 字；保守一點
MAX_BATCH_CHARS = 4000
SOURCE_LANGUAGE = {"ja": "ja", "en": "en"}  # 場景標的語言；沒標的讓 Google 自動判斷


def read_key(key_file: str) -> str:
    key = os.environ.get("GOOGLE_TRANSLATE_API_KEY", "").strip()
    if key:
        return key
    path = Path(key_file).expanduser()
    if not path.is_file():
        raise SystemExit(f"沒有金鑰：請設環境變數 GOOGLE_TRANSLATE_API_KEY，或把金鑰放進 {path}（chmod 600）")
    if os.name == "posix" and path.stat().st_mode & (stat.S_IRWXG | stat.S_IRWXO):
        raise SystemExit(f"{path} 的權限太寬（其他人讀得到）：請先 chmod 600")
    return path.read_text(encoding="utf-8").strip()


def collect_scenes(args) -> list[dict]:
    import prompt_corpus

    splits = {item for item in args.splits.split(",") if item}
    scenes = [s for s in prompt_corpus.SCENES if s["split"] in splits]
    for path in args.scenes_file:
        scenes += [s for s in json.loads(Path(path).read_text(encoding="utf-8")) if s["split"] in splits]
    return scenes


def pending_items(scenes: list[dict]) -> list[tuple[str, str]]:
    """要送出去的 (來源語言, 原文)：只有計分的那一句（不含 ctx），同語言同原文只送一次。"""
    seen: dict[tuple[str, str], None] = {}
    for scene in scenes:
        for item in scene["lines"]:
            if len(item) > 2 and item[2] == "ctx":
                continue
            seen.setdefault((SOURCE_LANGUAGE.get(scene.get("lang", ""), ""), item[0]), None)
    return list(seen)


def batches(items: list[tuple[str, str]]):
    """同一種來源語言放同一批（API 的 source 是整批共用的），每批不超過句數與字數的上限。"""
    by_language: dict[str, list[str]] = {}
    for language, text in items:
        by_language.setdefault(language, []).append(text)
    for language, texts in by_language.items():
        current: list[str] = []
        size = 0
        for text in texts:
            if current and (len(current) >= MAX_BATCH or size + len(text) > MAX_BATCH_CHARS):
                yield language, current
                current, size = [], 0
            current.append(text)
            size += len(text)
        if current:
            yield language, current


def translate_batch(session, key: str, language: str, texts: list[str], target: str, proxy: str, timeout: float) -> list[str]:
    body: dict = {"q": texts, "target": target, "format": "text"}
    if language:
        body["source"] = language
    for attempt in range(3):
        response = session.post(
            ENDPOINT, json=body, headers={"X-goog-api-key": key}, timeout=timeout,
            proxies={"https": proxy, "http": proxy} if proxy else None,
        )
        if response.status_code in (429, 500, 503) and attempt < 2:
            time.sleep(2 ** attempt)
            continue
        if response.status_code != 200:
            try:
                message = response.json().get("error", {}).get("message", "")
            except ValueError:
                message = response.text[:200]
            raise SystemExit(f"Google 回應 {response.status_code}：{message}")
        translations = response.json()["data"]["translations"]
        if len(translations) != len(texts):
            raise SystemExit(f"Google 回了 {len(translations)} 句，送了 {len(texts)} 句")
        return [item["translatedText"] for item in translations]
    raise SystemExit("Google 連續失敗")


def build_rows(scenes: list[dict], cache: dict[str, str]) -> list[dict]:
    rows = []
    for scene in scenes:
        language = SOURCE_LANGUAGE.get(scene.get("lang", ""), "")
        for index, item in enumerate(scene["lines"]):
            source, reference = item[0], item[1]
            context_only = len(item) > 2 and item[2] == "ctx"
            if context_only:
                out, failed = (item[3] if len(item) > 3 else ""), False  # 前文照程式當時的譯文，和 tune_prompts --ctx-recorded 一樣
            else:
                out = cache.get(f"{language}\t{source}", "")
                failed = not out
            rows.append({"scene": scene["id"], "kind": scene["kind"], "lang": scene["lang"],
                         "split": "ctx" if context_only else scene["split"], "i": index, "src": source, "ref": reference,
                         "out": out, "failed": failed, "calls": 0 if context_only else 1, "ms": 0.0})
    return rows


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenes-file", action="append", default=[], help="場景檔（history_tuning.py 產生）")
    parser.add_argument("--splits", required=True, help="要翻的批次，逗號分隔（含題庫的 dev、holdout）")
    parser.add_argument("--out", required=True, help="輸出資料夾")
    parser.add_argument("--target", default="zh-TW", help="目標語言（zh-TW＝繁體中文）")
    parser.add_argument("--key-file", default="~/.google_translate_key")
    parser.add_argument("--proxy", default=os.environ.get("HTTPS_PROXY", ""), help="代理，例如 http://主機:埠")
    parser.add_argument("--cache", default="", help="快取檔（預設 <out>/google_cache.json）")
    parser.add_argument("--label", default="google")
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--send", action="store_true", help="真的送給 Google（沒加就只試算）")
    args = parser.parse_args()

    scenes = collect_scenes(args)
    out_dir = Path(args.out)
    cache_path = Path(args.cache) if args.cache else out_dir / "google_cache.json"
    cache: dict[str, str] = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    items = pending_items(scenes)
    todo = [(lang, text) for lang, text in items if f"{lang}\t{text}" not in cache]
    chars = sum(len(text) for _lang, text in todo)
    per_split: dict[str, int] = {}
    for scene in scenes:
        per_split[scene["split"]] = per_split.get(scene["split"], 0) + sum(1 for item in scene["lines"] if not (len(item) > 2 and item[2] == "ctx"))
    print(f"場景 {len(scenes)} 個；計分句數：" + "，".join(f"{k} {v}" for k, v in per_split.items()))
    print(f"不重複的句子 {len(items)} 句，快取已有 {len(items) - len(todo)} 句，這次要送 {len(todo)} 句、{chars} 字")
    print(f"預估費用約 US${chars / 1_000_000 * PRICE_PER_MILLION_CHARS_USD:.4f}（每月前 50 萬字免費；以 Google 帳單為準）")
    if not args.send:
        print("（試算，沒有送出任何東西；確定要送請加 --send）")
        return

    if todo:
        import requests

        key = read_key(args.key_file)
        session = requests.Session()
        started = time.perf_counter()
        for language, texts in batches(todo):
            for text, translated in zip(texts, translate_batch(session, key, language, texts, args.target, args.proxy, args.timeout)):
                cache[f"{language}\t{text}"] = translated
            out_dir.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"送出 {len(todo)} 句，{time.perf_counter() - started:.1f} 秒")
    rows = build_rows(scenes, cache)
    meta = {"model": "google-translate-v2", "variant": args.label, "lyrics_mode": True, "device": "cloud", "context": False,
            "context_size": 0, "skip_sounds": False, "retry_non_chinese": False, "target": args.target, "prompt_version": 0,
            "note": "Google Cloud Translation v2，逐句獨立翻譯，沒有本程式的後處理"}
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{args.label}__google-translate-v2__lyrics-on.json"
    path.write_text(json.dumps({"meta": meta, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"結果 → {path}")


if __name__ == "__main__":
    main()
