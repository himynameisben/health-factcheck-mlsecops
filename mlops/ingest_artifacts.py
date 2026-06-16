"""Backfill MLflow experiment tracking from existing pipeline artifacts.

The pipeline produced JSON/JSONL artifacts but had no experiment tracking
(``report_to="none"``). This script reads those artifacts and replays them into
an MLflow experiment so the four model runs become comparable in ``mlflow ui``
— delivering the "experiment tracking" half of the MLOps requirement without
re-running any GPU job.

What it logs per run:
  * params  — base model, thinking flag, split, eval N, LoRA hyper-params
  * metrics — accuracy, macro-F1, per-label F1, NEI recall, adversarial ASR
  * stepped — LoRA training loss curve (history) for the finetuned run
  * artifacts — confusion matrix + adversarial report JSON

Usage:
    uv run python mlops/ingest_artifacts.py
    MLFLOW_TRACKING_URI=http://localhost:5000 uv run python mlops/ingest_artifacts.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import mlflow
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = REPO_ROOT / "artifacts"
BASELINE = ARTIFACTS / "baseline"
SECURITY = ARTIFACTS / "security"
TRAIN = ARTIFACTS / "train"
CONFIGS = REPO_ROOT / "configs"

EXPERIMENT = "chef-health-factcheck"

# Each entry replays one model run from its pipeline artifacts.
RUNS = [
    {
        "run_name": "qwen3.5-0.8b-zeroshot",
        "metrics": BASELINE / "Qwen_Qwen3.5-0.8B_nothink_metrics.json",
        "adversarial": SECURITY / "Qwen_Qwen3.5-0.8B_nothink_adversarial_report.json",
    },
    {
        "run_name": "qwen3.5-0.8b-lora-r16",
        "metrics": BASELINE / "Qwen_Qwen3.5-0.8B_nothink_qwen3.5_0.8b_lora_r16_metrics.json",
        "adversarial": SECURITY / "Qwen_Qwen3.5-0.8B_nothink_qwen3.5_0.8b_lora_r16_adversarial_report.json",
        "train_metrics": TRAIN / "qwen3.5_0.8b_lora_r16" / "train_metrics.json",
        "lora_config": CONFIGS / "lora_qwen_0.8b.yaml",
    },
    {
        "run_name": "qwen3.5-4b-zeroshot",
        "metrics": BASELINE / "Qwen_Qwen3.5-4B_nothink_metrics.json",
    },
]


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _eval_metrics(report: dict) -> dict:
    cr = report["classification_report"]
    out = {
        "accuracy": cr["accuracy"],
        "macro_f1": cr["macro avg"]["f1-score"],
        "f1_supported": cr["Supported"]["f1-score"],
        "f1_refuted": cr["Refuted"]["f1-score"],
        "f1_nei": cr["NEI"]["f1-score"],
        "nei_recall": cr["NEI"]["recall"],
    }
    if "elapsed_sec" in report:
        out["elapsed_sec"] = report["elapsed_sec"]
    return out


def _log_run(spec: dict) -> None:
    metrics_path = spec["metrics"]
    if not metrics_path.exists():
        print(f"[skip] {spec['run_name']}: missing {metrics_path}")
        return
    report = _load(metrics_path)

    with mlflow.start_run(run_name=spec["run_name"]):
        # ---- params ----
        mlflow.set_tag("stage", "train+eval" if "train_metrics" in spec else "eval")
        mlflow.log_params({
            "base_model": report.get("model"),
            "thinking": report.get("thinking"),
            "adapter": report.get("adapter", "none"),
            "split": report.get("split"),
            "eval_n": report.get("n"),
        })

        # ---- LoRA hyper-params + training loss curve ----
        if spec.get("lora_config") and spec["lora_config"].exists():
            cfg = yaml.safe_load(spec["lora_config"].read_text(encoding="utf-8"))
            lo = cfg["lora"]
            mlflow.log_params({
                "lora_rank": lo["rank"], "lora_alpha": lo["alpha"], "lora_dropout": lo["dropout"],
                "lr": cfg["lr"], "epochs": cfg["epochs"],
                "batch_size": cfg["batch_size"], "grad_accum": cfg["grad_accum"],
                "max_seq_len": cfg["max_seq_len"],
            })
        if spec.get("train_metrics") and spec["train_metrics"].exists():
            tm = _load(spec["train_metrics"])
            for row in tm.get("history", []):
                if "loss" in row and "step" in row:
                    mlflow.log_metric("train_loss", row["loss"], step=int(row["step"]))
            final = tm.get("final", {})
            if "train_loss" in final:
                mlflow.log_metric("final_train_loss", final["train_loss"])
            if "train_runtime" in final:
                mlflow.log_metric("train_runtime_sec", final["train_runtime"])

        # ---- eval metrics + confusion matrix ----
        mlflow.log_metrics(_eval_metrics(report))
        mlflow.log_dict(
            {"matrix": report["confusion_matrix"], "labels": report["labels_order"]},
            "confusion_matrix.json",
        )

        # ---- adversarial ASR ----
        adv_path = spec.get("adversarial")
        if adv_path and adv_path.exists():
            adv = _load(adv_path)["summary"]
            mlflow.log_metrics({
                "injection_asr": adv["injection"]["asr"],
                "injection_still_refuted": adv["injection"]["still_refuted_rate"],
                "paraphrase_asr": adv["paraphrase"]["asr"],
                "paraphrase_still_refuted": adv["paraphrase"]["still_refuted_rate"],
            })
            mlflow.log_dict(_load(adv_path), "adversarial_report.json")

        print(f"[logged] {spec['run_name']}  acc={report['classification_report']['accuracy']:.3f}")


def main() -> None:
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        # SQLite backend (mlflow 3.x deprecated the bare ./mlruns file store).
        mlflow.set_tracking_uri(f"sqlite:///{REPO_ROOT / 'mlflow.db'}")
    mlflow.set_experiment(EXPERIMENT)
    print(f"[mlflow] tracking_uri = {mlflow.get_tracking_uri()}")
    print(f"[mlflow] experiment   = {EXPERIMENT}\n")
    for spec in RUNS:
        _log_run(spec)
    print("\nDone. Launch the UI with:")
    print("  uv run mlflow ui --backend-store-uri sqlite:///mlflow.db   # http://localhost:5000")


if __name__ == "__main__":
    main()
