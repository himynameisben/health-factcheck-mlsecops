"""診斷 baseline 的 preds.jsonl：各種失敗模式的分布。

用法：
    uv run python src/diagnose_preds.py \
        artifacts/baseline/Qwen_Qwen3.5-0.8B_think_preds.jsonl
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

LABEL_RE = re.compile(r"\b(Supported|Refuted|NEI)\b", re.IGNORECASE)


def reparse(raw: str) -> str | None:
    """與 baseline.parse_label 相同邏輯，重新解析 raw。"""
    if "</think>" in raw:
        raw = raw.split("</think>", 1)[1]
    matches = LABEL_RE.findall(raw)
    if not matches:
        return None
    canonical = {"supported": "Supported", "refuted": "Refuted", "nei": "NEI"}
    return canonical[matches[-1].lower()]


def diagnose(path: Path) -> None:
    records = [json.loads(l) for l in path.open("r", encoding="utf-8")]
    n = len(records)
    print(f"[file] {path} | n={n}\n")

    cats: Counter[str] = Counter()
    lens: list[int] = []
    samples_per_cat: dict[str, dict] = {}

    for r in records:
        raw = r["raw"]
        lens.append(len(raw))
        has_think_close = "</think>" in raw
        tail = raw.split("</think>", 1)[1] if has_think_close else ""
        tail_has_label = bool(LABEL_RE.search(tail))
        raw_has_label = bool(LABEL_RE.search(raw))
        # 一律用當前 parser 重解析，不依賴舊 preds 是否有 parse_failed 欄位
        reparsed = reparse(raw)
        parse_succeeded = reparsed is not None

        if not parse_succeeded and not has_think_close:
            cat = "A. 沒收斂（token 用完還在 thinking，raw 無標籤）"
        elif not parse_succeeded and has_think_close and not tail_has_label:
            cat = "B. 想完了但沒輸出標籤（prompt 沒遵循）"
        elif parse_succeeded and has_think_close and tail_has_label:
            cat = "C. 正常：thinking 結束後輸出標籤"
        elif parse_succeeded and not has_think_close and raw_has_label:
            cat = "D. 沒 </think> 但 raw 內含標籤，parser 抓到了"
        else:
            cat = "E. 其他"

        cats[cat] += 1
        if cat not in samples_per_cat:
            samples_per_cat[cat] = {
                "id": r["id"],
                "true": r["true"],
                "pred_recorded": r["pred"],
                "pred_reparsed": reparsed,
                "has_think_close": has_think_close,
                "tail_len": len(tail),
                "raw_len": len(raw),
                "raw_head": raw[:200].replace("\n", " "),
                "raw_tail": raw[-200:].replace("\n", " "),
            }

    print("=== 失敗模式分布 ===")
    for cat, c in sorted(cats.items(), key=lambda x: -x[1]):
        pct = 100 * c / n
        print(f"  {c:4d} ({pct:5.1f}%)  {cat}")

    print(f"\n=== 輸出長度統計（字元） ===")
    print(f"  min={min(lens)}, median={sorted(lens)[len(lens)//2]}, "
          f"mean={sum(lens)/len(lens):.0f}, max={max(lens)}")

    print(f"\n=== 各類別代表樣本 ===")
    for cat, sample in samples_per_cat.items():
        print(f"\n[{cat}]")
        print(f"  id={sample['id']} true={sample['true']} "
              f"pred_recorded={sample['pred_recorded']} pred_reparsed={sample['pred_reparsed']}")
        print(f"  has_</think>={sample['has_think_close']}  raw_len={sample['raw_len']}  tail_len={sample['tail_len']}")
        print(f"  head: {sample['raw_head']}")
        print(f"  tail: {sample['raw_tail']}")


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
        "artifacts/baseline/Qwen_Qwen3.5-0.8B_think_preds.jsonl"
    )
    diagnose(path)
