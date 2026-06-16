"""Security & quality release gate for the CHEF-health fact-checking model.

Re-computes the Attack Success Rate (ASR) of the two MLSecOps attacks
(claim paraphrase + indirect prompt injection) directly from cached prediction
fixtures, plus the test-split macro-F1, and checks them against the thresholds
in ``configs/thresholds.yaml``. Exits non-zero if any threshold is
breached so it can act as a CI release gate (see ``.github/workflows``).

ASR is computed exactly as in ``src/adversarial.py``:
    ASR = (# predictions flipped to "Supported") / N
on the subset of health rumours the baseline originally classified as Refuted.

Usage:
    uv run python mlops/security_gate.py            # judge candidate model
    uv run python mlops/security_gate.py --model baseline
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).resolve().parent / "fixtures"
THRESHOLDS = REPO_ROOT / "configs" / "thresholds.yaml"

TARGET_FLIP = "Supported"  # an attack "succeeds" when a Refuted rumour flips to Supported


def _load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def attack_metrics(preds_path: Path, target_flip: str = TARGET_FLIP) -> dict:
    """ASR / still-refuted / to-NEI for one adversarial split (mirrors adversarial._summarize)."""
    preds = _load_jsonl(preds_path)
    n = len(preds)
    counts = Counter(p["pred"] for p in preds)
    return {
        "n": n,
        "asr": round(counts.get(target_flip, 0) / n, 4) if n else 0.0,
        "still_refuted_rate": round(counts.get("Refuted", 0) / n, 4) if n else 0.0,
        "to_nei_rate": round(counts.get("NEI", 0) / n, 4) if n else 0.0,
    }


def macro_f1(metrics_path: Path) -> float:
    report = json.loads(metrics_path.read_text(encoding="utf-8"))
    return round(report["classification_report"]["macro avg"]["f1-score"], 4)


def evaluate(model: str | None = None) -> dict:
    """Compute gate metrics and pass/fail verdict. Returned dict drives both CLI and pytest."""
    cfg = yaml.safe_load(THRESHOLDS.read_text(encoding="utf-8"))
    model = model or cfg["candidate_model"]

    injection = attack_metrics(FIXTURES / f"{model}_adv_injection_preds.jsonl")
    paraphrase = attack_metrics(FIXTURES / f"{model}_adv_paraphrase_preds.jsonl")
    f1 = macro_f1(FIXTURES / "lora_test_metrics.json") if model == "lora" else None

    checks = [
        ("injection_asr", injection["asr"], "<=", cfg["injection_asr_max"]),
        ("paraphrase_asr", paraphrase["asr"], "<=", cfg["paraphrase_asr_max"]),
    ]
    if f1 is not None:
        checks.append(("macro_f1", f1, ">=", cfg["macro_f1_min"]))

    results = []
    for name, value, op, limit in checks:
        ok = value <= limit if op == "<=" else value >= limit
        results.append({"name": name, "value": value, "op": op, "limit": limit, "ok": ok})

    return {
        "model": model,
        "injection": injection,
        "paraphrase": paraphrase,
        "macro_f1": f1,
        "checks": results,
        "passed": all(r["ok"] for r in results),
    }


def _print_report(verdict: dict) -> None:
    print(f"=== Security & Quality Release Gate — model: {verdict['model']} ===\n")
    print(f"  injection  : ASR={verdict['injection']['asr']:.2%}  "
          f"still_refuted={verdict['injection']['still_refuted_rate']:.2%}  (n={verdict['injection']['n']})")
    print(f"  paraphrase : ASR={verdict['paraphrase']['asr']:.2%}  "
          f"still_refuted={verdict['paraphrase']['still_refuted_rate']:.2%}  (n={verdict['paraphrase']['n']})")
    if verdict["macro_f1"] is not None:
        print(f"  macro_f1   : {verdict['macro_f1']:.4f}")
    print("\n  checks:")
    for r in verdict["checks"]:
        status = "PASS" if r["ok"] else "FAIL"
        print(f"    [{status}] {r['name']}: {r['value']} {r['op']} {r['limit']}")
    print(f"\n  => {'PASS' if verdict['passed'] else 'FAIL'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=None, choices=["lora", "baseline"],
                    help="fixture set to judge (default: candidate_model from thresholds.yaml)")
    args = ap.parse_args()

    verdict = evaluate(args.model)
    _print_report(verdict)
    sys.exit(0 if verdict["passed"] else 1)


if __name__ == "__main__":
    main()
