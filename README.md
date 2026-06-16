# Chinese Health Misinformation Fact-Checking — Security-Gated MLOps

A **small LLM** that performs three-way fact-checking (**Supported / Refuted / NEI**) on Chinese health claims to suppress health-related misinformation (aligned with SDG 16). At its core is a **Qwen3.5-0.8B + LoRA** classifier, wrapped in a full **MLOps workflow** (MLflow tracking + model registry, plus a CI-enforced adversarial **security gate**), with **MLSecOps** adversarial testing (prompt injection / paraphrase).

This repo is focused on **code and reproducibility**.

## Key Results

| Model | Accuracy | Macro-F1 | F1-NEI | NEI recall |
|-------|---------:|---------:|-------:|-----------:|
| 0.8B zero-shot | 0.468 | 0.362 | 0.017 | 0.85% |
| **0.8B + LoRA** | **0.716** | **0.694** | **0.500** | **34.75%** |
| 4B zero-shot | 0.556 | 0.542 | 0.393 | 37.29% |

- **A small model + a little domain SFT beats a 5× larger zero-shot model**, and revives the nearly-dead NEI class (F1 0.017 → 0.500).
- **Adversarial testing**: claim paraphrase ASR **0.83%** (almost immune), indirect prompt injection ASR **5.0%** (residual risk, OWASP LLM01) — both guarded by the CI security gate.

![MLOps architecture](diagrams/mlops_architecture.png)

## Structure

```
.
├── src/                  # ML pipeline
│   ├── data_utils.py     # download CHEF, filter the public-health subset
│   ├── train_lora.py     # LoRA SFT training (assistant-only loss)
│   ├── baseline.py       # zero-shot / LoRA inference + scoring
│   └── adversarial.py    # paraphrase + prompt-injection attacks and ASR
├── configs/              # LoRA SFT configs + security-gate thresholds
├── artifacts/            # bundled trained LoRA adapter + numeric metrics
├── mlops/                # MLflow ingest / registry + security gate + tests
├── webapp/               # single-page fact-checking demo (FastAPI + vanilla frontend)
├── diagrams/             # architecture diagram
└── .github/workflows/    # security-gate.yml (CI, CPU-only)
```

## Environment

Requires [uv](https://docs.astral.sh/uv/) (Python 3.11). Install the extra you need:

```bash
uv sync                       # base (data processing, scoring)
uv sync --extra gpu           # training/inference (then install torch per your CUDA, see below)
uv sync --extra mlops         # MLflow tracking / registry
uv sync --extra dev           # security gate tests (CPU-only)
uv sync --extra web           # demo website (FastAPI)
# On a GPU machine, install torch separately, e.g.:
uv pip install torch --index-url https://download.pytorch.org/whl/cu124
```

## Fastest Path: Play With the Trained Model Directly

The repo ships the LoRA adapter (`artifacts/train/qwen3.5_0.8b_lora_r16/final/`), so no retraining is needed:

```bash
uv sync --extra gpu --extra web      # + torch as above
uv run uvicorn app:app --app-dir webapp --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000`: enter a claim + evidence → the model returns 🟢/🔴/⚪ + token/s. Five one-click examples are built in (3 normal + 2 adversarial attacks). On first run it automatically downloads the base model `Qwen/Qwen3.5-0.8B`.

## Full Reproduction

> Requires a GPU (training/inference). Data processing and the security gate are CPU-only.

### 1. Get the data (CHEF public-health subset)

CHEF (Hu et al., NAACL 2022, THU-BPM) is under an academic license and is **not bundled** in this repo. Download it with the built-in tool:

```bash
uv run python src/data_utils.py download        # download and unpack CHEF
uv run python src/data_utils.py filter-health   # produce chef_health_{train,dev,test}.jsonl
```

### 2. Train LoRA

```bash
uv run python src/train_lora.py --config configs/lora_qwen_0.8b.yaml
# → artifacts/train/qwen3.5_0.8b_lora_r16/final/
```

LoRA SFT: rank 16 / α 32, target = all attention + MLP projections, 2 epochs, effective batch 16, lr 2e-4 cosine, max_seq 1536, bf16 + gradient checkpointing, AdamW, loss computed only on assistant-label tokens (assistant-only cross-entropy). About 71 minutes on a single RTX 4090.

### 3. Scoring (baseline vs LoRA)

```bash
# zero-shot baseline (also produces the preds used by adversarial testing)
uv run python src/baseline.py --model Qwen/Qwen3.5-0.8B --no-thinking
# LoRA
uv run python src/baseline.py --model Qwen/Qwen3.5-0.8B \
    --adapter artifacts/train/qwen3.5_0.8b_lora_r16/final --no-thinking
```

### 4. MLSecOps adversarial testing

```bash
uv run python src/adversarial.py build           # build adversarial splits from baseline-correct Refuted samples
uv run python src/baseline.py --split adv_paraphrase --adapter <adapter> --no-thinking
uv run python src/baseline.py --split adv_injection  --adapter <adapter> --no-thinking
uv run python src/adversarial.py report          # output ASR
```

### 5. MLOps: tracking + registry

```bash
uv run python mlops/ingest_artifacts.py     # backfill each run into MLflow
uv run python mlops/registry.py             # version the adapter as a registered model
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

### 6. Security gate (CPU-only, what CI runs)

`configs/thresholds.yaml` is the written release policy, enforced by CI; if the model regresses on robustness/quality, it fails:

```bash
uv sync --extra dev
uv run python -m pytest mlops -q          # adversarial regression tests (committed fixtures, no GPU)
uv run python mlops/security_gate.py      # print the release gate decision
```

## Model / Data / License

- **LoRA adapter**: bundled (`artifacts/...`), inherits the base model's **Apache-2.0**; the tokenizer is taken from the base model at inference time.
- **CHEF dataset**: **not bundled** in this repo (academic research license, not redistributable); download it yourself with `data_utils.py` above.
- **Demo examples**: since the dataset is not bundled, `webapp/examples.json` contains **hand-written** Traditional Chinese examples (verified to yield the expected labels on the model); the adversarial payloads / paraphrase framework reuse `src/adversarial.py`.
- Code license: see [LICENSE](LICENSE) (MIT).
