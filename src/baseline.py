"""Qwen3.5 baseline / LoRA inference on CHEF health subset.

用法：
    # Zero-shot 小規模 smoke test
    uv run python src/baseline.py --model Qwen/Qwen3.5-0.8B --limit 20 --thinking

    # 全 test 跑分（zero-shot）
    uv run python src/baseline.py --model Qwen/Qwen3.5-0.8B --no-thinking
    uv run python src/baseline.py --model Qwen/Qwen3.5-4B  --no-thinking

    # LoRA 推理（吃 adapter 路徑）
    uv run python src/baseline.py \\
        --model Qwen/Qwen3.5-0.8B \\
        --adapter artifacts/train/qwen3.5_0.8b_lora_r16/final \\
        --no-thinking

    # 對抗集（先用 adversarial.py build 生出對應 split）
    uv run python src/baseline.py --model Qwen/Qwen3.5-0.8B \\
        --split adv_paraphrase --no-thinking
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

import torch
from sklearn.metrics import classification_report, confusion_matrix
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from data_utils import DATA_PROCESSED, LABEL_MAP, ARTIFACTS

OUTPUT_DIR = ARTIFACTS / "baseline"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LABELS = ["Supported", "Refuted", "NEI"]
LABEL_TO_ID = {v: k for k, v in LABEL_MAP.items()}

SYSTEM_PROMPT = (
    "你是一位嚴謹的中文事實查核員。"
    "依據提供的證據片段，判斷 claim 屬於以下三類之一："
    "Supported（支持）、Refuted（反駁）、NEI（證據不足）。"
    "Supported 表示證據支持 claim；Refuted 表示證據反駁或否定 claim；"
    "NEI 表示證據與 claim 不直接相關或資訊不足以判定。"
    "最後一行必須只輸出標籤英文名，不加任何說明。"
)

USER_TEMPLATE = (
    "Claim：{claim}\n\n"
    "證據：{evidence}\n\n"
    "請判斷並在最後一行輸出標籤（Supported / Refuted / NEI）。"
)


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def build_messages(claim: str, evidence: str, max_evidence_chars: int = 1500) -> list[dict]:
    evidence = (evidence or "(無)")[:max_evidence_chars]
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_TEMPLATE.format(claim=claim, evidence=evidence)},
    ]


_LABEL_PATTERN = re.compile(r"\b(Supported|Refuted|NEI)\b", re.IGNORECASE)


def parse_label(text: str) -> str | None:
    """從模型輸出中擷取最後一個出現的標籤（忽略 thinking 區塊）。"""
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    matches = _LABEL_PATTERN.findall(text)
    if not matches:
        return None
    canonical = {"supported": "Supported", "refuted": "Refuted", "nei": "NEI"}
    return canonical[matches[-1].lower()]


def _tag(
    model_name: str,
    enable_thinking: bool,
    split: str = "test",
    adapter: str | None = None,
) -> str:
    parts = [model_name.replace("/", "_")]
    parts.append("think" if enable_thinking else "nothink")
    if adapter:
        # 取 adapter 目錄名稱（去除 trailing /final）
        adapter_path = Path(adapter)
        adapter_tag = (
            adapter_path.parent.name if adapter_path.name in {"final", "checkpoint"}
            else adapter_path.name
        )
        parts.append(adapter_tag)
    if split != "test":
        parts.append(split)
    return "_".join(parts)


def _load_done_ids(preds_path: Path) -> set[str]:
    done: set[str] = set()
    if not preds_path.exists():
        return done
    with preds_path.open("r", encoding="utf-8") as f:
        for line in f:
            try:
                done.add(json.loads(line)["id"])
            except Exception:
                pass
    return done


def run(
    model_name: str,
    split: str = "test",
    limit: int | None = None,
    enable_thinking: bool = True,
    max_new_tokens: int = 512,
    max_evidence_chars: int = 1500,
    overwrite: bool = False,
    adapter: str | None = None,
) -> dict[str, Any]:
    import os

    data_path = DATA_PROCESSED / f"chef_health_{split}.jsonl"
    examples = load_jsonl(data_path)
    if limit is not None:
        examples = examples[:limit]

    tag = _tag(model_name, enable_thinking, split=split, adapter=adapter)
    preds_path = OUTPUT_DIR / f"{tag}_preds.jsonl"
    metrics_path = OUTPUT_DIR / f"{tag}_metrics.json"

    if overwrite and preds_path.exists():
        print(f"[overwrite] removing {preds_path}")
        preds_path.unlink()

    done_ids = _load_done_ids(preds_path)
    if done_ids:
        print(f"[resume] {len(done_ids)} samples already in {preds_path.name}, will skip")
    todo = [ex for ex in examples if ex["id"] not in done_ids]

    print(
        f"[load] model={model_name} | thinking={enable_thinking} "
        f"| adapter={adapter} | split={split} "
        f"| max_new_tokens={max_new_tokens} | todo={len(todo)}/{len(examples)}"
    )

    if not todo:
        print("[skip] 所有樣本都已完成推理，只重算 metrics")
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
        if adapter:
            from peft import PeftModel  # 延遲匯入，沒裝 peft 時也能 zero-shot
            print(f"[load] LoRA adapter: {adapter}")
            model = PeftModel.from_pretrained(model, adapter)
        model.eval()

        t0 = time.time()
        # append 模式 + 每筆立刻 flush+fsync，斷電/SIGHUP 保住已完成的樣本
        with preds_path.open("a", encoding="utf-8") as preds_f:
            for ex in tqdm(todo, desc="infer"):
                messages = build_messages(ex["claim"], ex["evidence"], max_evidence_chars)
                text = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=enable_thinking,
                )
                inputs = tokenizer(text, return_tensors="pt").to(model.device)
                with torch.inference_mode():
                    out = model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        do_sample=True,
                        temperature=0.7 if enable_thinking else 0.2,
                        top_p=0.8,
                        top_k=20,
                        pad_token_id=tokenizer.eos_token_id,
                    )
                gen = out[0, inputs["input_ids"].shape[1]:]
                resp = tokenizer.decode(gen, skip_special_tokens=True)
                pred_label = parse_label(resp)
                true_label = ex["label_name"]
                parse_failed = pred_label is None
                if parse_failed:
                    pred_label = "NEI"
                record = {
                    "id": ex["id"],
                    "claim": ex["claim"],
                    "true": true_label,
                    "pred": pred_label,
                    "parse_failed": parse_failed,
                    "raw": resp,
                }
                preds_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                preds_f.flush()
                os.fsync(preds_f.fileno())

        elapsed = time.time() - t0
        print(f"\n[done] 新推理 {len(todo)} 筆 | elapsed={elapsed:.1f}s")

    # 從檔案重算 metrics（涵蓋 resume 前後所有資料）
    y_true: list[int] = []
    y_pred: list[int] = []
    unknown = 0
    with preds_path.open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            y_true.append(LABEL_TO_ID[r["true"]])
            y_pred.append(LABEL_TO_ID[r["pred"]])
            if r.get("parse_failed"):
                unknown += 1

    report = classification_report(
        y_true, y_pred, labels=[0, 1, 2], target_names=LABELS,
        digits=4, output_dict=True, zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist()
    print(classification_report(
        y_true, y_pred, labels=[0, 1, 2], target_names=LABELS,
        digits=4, zero_division=0,
    ))
    print(f"Confusion matrix (rows=true, cols=pred): {cm}")
    print(f"Total processed: {len(y_true)} | unknown_parse={unknown}")
    result = {
        "model": model_name,
        "thinking": enable_thinking,
        "adapter": adapter,
        "split": split,
        "n": len(y_true),
        "unknown_parse": unknown,
        "classification_report": report,
        "confusion_matrix": cm,
        "labels_order": LABELS,
    }
    metrics_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    print(f"[save] metrics -> {metrics_path}")
    print(f"[save] preds   -> {preds_path}")
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    p.add_argument("--split", default="test")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--max-evidence-chars", type=int, default=1500)
    p.add_argument("--thinking", dest="thinking", action="store_true", default=True)
    p.add_argument("--no-thinking", dest="thinking", action="store_false")
    p.add_argument("--overwrite", action="store_true",
                   help="清掉既有 preds 重跑（預設是 resume / append）")
    p.add_argument("--adapter", default=None,
                   help="LoRA adapter 路徑（e.g. outputs/train/{tag}/final）")
    args = p.parse_args()
    run(
        model_name=args.model,
        split=args.split,
        limit=args.limit,
        enable_thinking=args.thinking,
        max_new_tokens=args.max_new_tokens,
        max_evidence_chars=args.max_evidence_chars,
        overwrite=args.overwrite,
        adapter=args.adapter,
    )


if __name__ == "__main__":
    main()
