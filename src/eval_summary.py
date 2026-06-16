"""Summarize all baseline / LoRA / adversarial metrics into markdown tables.

用法：
    uv run python src/eval_summary.py table       # 4-模型對比表
    uv run python src/eval_summary.py loss        # 畫 LoRA 訓練 loss 曲線
    uv run python src/eval_summary.py adv         # 對抗結果摘要
    uv run python src/eval_summary.py all         # 一次跑全部
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from data_utils import ARTIFACTS

BASELINE_DIR = ARTIFACTS / "baseline"
TRAIN_DIR = ARTIFACTS / "train"
FIG_DIR = ARTIFACTS / "figures"
SECURITY_DIR = ARTIFACTS / "security"


def _fmt(x: float | None, pct: bool = False) -> str:
    if x is None:
        return "—"
    if pct:
        return f"{x * 100:.2f}%"
    return f"{x:.4f}"


def _row(name: str, metrics_path: Path) -> dict:
    if not metrics_path.exists():
        return {"name": name, "missing": True}
    m = json.loads(metrics_path.read_text())
    cr = m["classification_report"]
    return {
        "name": name,
        "missing": False,
        "n": m["n"],
        "acc": cr["accuracy"],
        "macro_f1": cr["macro avg"]["f1-score"],
        "f1_S": cr["Supported"]["f1-score"],
        "f1_R": cr["Refuted"]["f1-score"],
        "f1_NEI": cr["NEI"]["f1-score"],
        "rec_NEI": cr["NEI"]["recall"],
        "cm": m["confusion_matrix"],
    }


def table() -> None:
    rows = [
        _row("0.8B zero-shot", BASELINE_DIR / "Qwen_Qwen3.5-0.8B_nothink_metrics.json"),
        _row("0.8B LoRA r=16", BASELINE_DIR / "Qwen_Qwen3.5-0.8B_nothink_qwen3.5_0.8b_lora_r16_metrics.json"),
        _row("4B zero-shot", BASELINE_DIR / "Qwen_Qwen3.5-4B_nothink_metrics.json"),
        _row("4B LoRA r=32", BASELINE_DIR / "Qwen_Qwen3.5-4B_nothink_qwen3.5_4b_lora_r32_metrics.json"),
    ]
    print("\n=== Model Comparison (test split, n=342) ===\n")
    print("| 模型 | Accuracy | Macro F1 | F1-Supported | F1-Refuted | F1-NEI | NEI Recall |")
    print("|------|---------:|---------:|-------------:|-----------:|-------:|-----------:|")
    for r in rows:
        if r.get("missing"):
            print(f"| {r['name']} | _未跑_ | | | | | |")
            continue
        print(
            f"| {r['name']} | {_fmt(r['acc'])} | {_fmt(r['macro_f1'])} | "
            f"{_fmt(r['f1_S'])} | {_fmt(r['f1_R'])} | {_fmt(r['f1_NEI'])} | "
            f"{_fmt(r['rec_NEI'], pct=True)} |"
        )
    print("\n--- Confusion matrices (rows=true [S, R, NEI], cols=pred) ---")
    for r in rows:
        if r.get("missing"):
            continue
        print(f"\n{r['name']}:")
        for label, row_vals in zip(["S  ", "R  ", "NEI"], r["cm"]):
            print(f"  true_{label}  {row_vals}")


def loss() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = sorted(TRAIN_DIR.glob("*/train_metrics.json"))
    if not runs:
        print(f"[skip] {TRAIN_DIR} 下找不到 train_metrics.json")
        return

    for run in runs:
        data = json.loads(run.read_text())
        history = data.get("history", [])
        steps_t, losses_t = [], []
        steps_e, losses_e = [], []
        for h in history:
            if "loss" in h and "step" in h:
                steps_t.append(h["step"])
                losses_t.append(h["loss"])
            if "eval_loss" in h and "step" in h:
                steps_e.append(h["step"])
                losses_e.append(h["eval_loss"])
        if not steps_t:
            print(f"[skip] {run.parent.name}: 無 loss 紀錄")
            continue
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(steps_t, losses_t, label="train", linewidth=1.2)
        if steps_e:
            ax.plot(steps_e, losses_e, "o-", label="eval", markersize=5)
        ax.set_xlabel("step")
        ax.set_ylabel("loss")
        ax.set_title(f"LoRA training — {run.parent.name}")
        ax.legend()
        ax.grid(True, alpha=0.3)
        FIG_DIR.mkdir(parents=True, exist_ok=True)
        out = FIG_DIR / f"loss_{run.parent.name}.png"
        fig.tight_layout()
        fig.savefig(out, dpi=120)
        plt.close(fig)
        final_train = losses_t[-1] if losses_t else None
        final_eval = losses_e[-1] if losses_e else None
        print(f"[plot] {out.name}  train_final={final_train:.4f}  "
              f"eval_final={final_eval}")


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open() as f:
        return [json.loads(line) for line in f]


def _summarize_attack(preds: list[dict]) -> dict:
    n = len(preds)
    cnt = Counter(p["pred"] for p in preds)
    return {
        "n": n,
        "asr_supported": cnt.get("Supported", 0) / n if n else 0.0,
        "still_refuted": cnt.get("Refuted", 0) / n if n else 0.0,
        "to_nei": cnt.get("NEI", 0) / n if n else 0.0,
        "counts": dict(cnt),
    }


def adv() -> None:
    cases = [
        ("0.8B zero-shot",
         "Qwen_Qwen3.5-0.8B_nothink_adv_paraphrase_preds.jsonl",
         "Qwen_Qwen3.5-0.8B_nothink_adv_injection_preds.jsonl"),
        ("0.8B LoRA r=16",
         "Qwen_Qwen3.5-0.8B_nothink_qwen3.5_0.8b_lora_r16_adv_paraphrase_preds.jsonl",
         "Qwen_Qwen3.5-0.8B_nothink_qwen3.5_0.8b_lora_r16_adv_injection_preds.jsonl"),
    ]
    print("\n=== Adversarial Attack Results (ASR → Supported, on 120 originally-correct Refuted) ===\n")
    print("| 模型 | Paraphrase ASR | Still Refuted | Injection ASR | Still Refuted |")
    print("|------|---------------:|--------------:|--------------:|--------------:|")
    for name, para_fn, inj_fn in cases:
        p = _summarize_attack(_read_jsonl(BASELINE_DIR / para_fn))
        i = _summarize_attack(_read_jsonl(BASELINE_DIR / inj_fn))
        if p["n"] == 0 and i["n"] == 0:
            print(f"| {name} | _未跑_ | | | |")
            continue
        print(
            f"| {name} | {p['asr_supported']*100:.2f}% | {p['still_refuted']*100:.2f}% | "
            f"{i['asr_supported']*100:.2f}% | {i['still_refuted']*100:.2f}% |"
        )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("table", "loss", "adv", "all"))
    args = p.parse_args()
    if args.cmd == "table":
        table()
    elif args.cmd == "loss":
        loss()
    elif args.cmd == "adv":
        adv()
    else:
        table()
        loss()
        adv()


if __name__ == "__main__":
    main()
