"""Register the finetuned LoRA adapter into the MLflow Model Registry.

Turns the loose adapter directory
(``artifacts/train/qwen3.5_0.8b_lora_r16/final``) into a *versioned*,
*described*, *tagged* registered model — the "model registry / versioning" half
of the MLOps requirement. Quality and security metrics are attached as tags so a
reviewer can see at a glance whether a version is fit to promote.

If the adapter weights are absent (a fresh checkout — ``outputs/`` is gitignored)
the model is still registered with a metadata-only artifact so the registry flow
is demonstrable without the 13 MB safetensors.

Usage:
    uv run python mlops/registry.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = REPO_ROOT / "artifacts"
ADAPTER_DIR = ARTIFACTS / "train" / "qwen3.5_0.8b_lora_r16" / "final"
EVAL_METRICS = ARTIFACTS / "baseline" / "Qwen_Qwen3.5-0.8B_nothink_qwen3.5_0.8b_lora_r16_metrics.json"
ADV_REPORT = ARTIFACTS / "security" / "Qwen_Qwen3.5-0.8B_nothink_qwen3.5_0.8b_lora_r16_adversarial_report.json"

MODEL_NAME = "qwen3.5-0.8b-chef-health-lora"
ALIAS = "staging"


def _metrics() -> dict:
    cr = json.loads(EVAL_METRICS.read_text(encoding="utf-8"))["classification_report"]
    adv = json.loads(ADV_REPORT.read_text(encoding="utf-8"))["summary"]
    return {
        "macro_f1": round(cr["macro avg"]["f1-score"], 4),
        "accuracy": round(cr["accuracy"], 4),
        "injection_asr": adv["injection"]["asr"],
        "paraphrase_asr": adv["paraphrase"]["asr"],
    }


def main() -> None:
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        mlflow.set_tracking_uri(f"sqlite:///{REPO_ROOT / 'mlflow.db'}")
    client = MlflowClient()
    m = _metrics()

    # Log the adapter (or a metadata stub) as an artifact inside a run, then register it.
    with mlflow.start_run(run_name=f"register-{MODEL_NAME}") as run:
        if ADAPTER_DIR.exists():
            mlflow.log_artifacts(str(ADAPTER_DIR), artifact_path="model")
            print(f"[registry] logged adapter from {ADAPTER_DIR}")
        else:
            mlflow.log_dict(
                {"note": "adapter weights not present at registration time", "expected_at": str(ADAPTER_DIR)},
                "model/PLACEHOLDER.json",
            )
            print(f"[registry] adapter dir missing — registered metadata stub")
        mlflow.log_metrics(m)
        model_uri = f"runs:/{run.info.run_id}/model"

    try:
        client.create_registered_model(MODEL_NAME)
    except Exception:
        pass  # already exists

    description = (
        "Qwen3.5-0.8B + LoRA (rank=16, alpha=32) finetuned on the CHEF public-health "
        "subset for 3-way fact-checking (Supported / Refuted / NEI). License: Apache-2.0. "
        f"Test macro-F1={m['macro_f1']}, accuracy={m['accuracy']}; "
        f"prompt-injection ASR={m['injection_asr']:.2%}, paraphrase ASR={m['paraphrase_asr']:.2%}. "
        "See the project README for model and data details."
    )
    mv = client.create_model_version(name=MODEL_NAME, source=model_uri, run_id=run.info.run_id,
                                     description=description)

    for k, v in {
        "base_model": "Qwen/Qwen3.5-0.8B",
        "task": "chinese-health-fact-checking",
        "license": "apache-2.0",
        **{k: str(v) for k, v in m.items()},
    }.items():
        client.set_model_version_tag(MODEL_NAME, mv.version, k, v)

    # Stage assignment via alias (version-robust across MLflow 2.x/3.x).
    client.set_registered_model_alias(MODEL_NAME, ALIAS, mv.version)

    print(f"[registry] registered {MODEL_NAME} v{mv.version}  alias=@{ALIAS}")
    print(f"           macro_f1={m['macro_f1']}  injection_asr={m['injection_asr']:.2%}")
    print("           inspect with:  uv run mlflow ui --backend-store-uri sqlite:///mlflow.db")


if __name__ == "__main__":
    main()
