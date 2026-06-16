"""真機 smoke test：載入模型，跑 examples.json 三個範例，比對預期標籤。

在有 GPU 的機器上（需 adapter）執行：
    uv run python webapp/smoke_test.py

驗證 infer.py 的完整接線（base+adapter 載入、chat template、parse_label）。
標籤對不上不必然是 code bug（greedy vs 原 sampling 可能微差），會明確標示。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import infer

EXAMPLES = Path(__file__).resolve().parent / "examples.json"


def main() -> int:
    infer.load()
    examples = json.loads(EXAMPLES.read_text(encoding="utf-8"))
    ok = 0
    for ex in examples:
        r = infer.classify(ex["claim"], ex["evidence"])
        exp = ex.get("expected", ex.get("label"))
        match = r["label"] == exp
        ok += match
        mark = "✅" if match else "⚠️"
        print(f"{mark} expected={exp:9} got={r['label']:9} "
              f"({r['latency_ms']}ms) | {ex['claim'][:28]}")
    print(f"\n{ok}/{len(examples)} 符合預期（infer 接線正常即達成驗證目的）")
    return 0 if ok == len(examples) else 1


if __name__ == "__main__":
    raise SystemExit(main())
