# 中文健康謠言事實查核 — Security-Gated MLOps

用**小型 LLM** 對中文健康 claim 做三方事實查核（**Supported / Refuted / NEI**），抑制健康類錯誤資訊（對應 SDG 16）。核心是 **Qwen3.5-0.8B + LoRA** 分類器，外面包上完整 **MLOps workflow**（MLflow tracking + model registry、由 CI 強制的對抗性 **security gate**），並做 **MLSecOps** 對抗測試（prompt injection / paraphrase）。

本 repo 以**程式碼與可重現性**為主。

## 重點結果

| 模型 | Accuracy | Macro-F1 | F1-NEI | NEI recall |
|------|---------:|---------:|-------:|-----------:|
| 0.8B zero-shot | 0.468 | 0.362 | 0.017 | 0.85% |
| **0.8B + LoRA** | **0.716** | **0.694** | **0.500** | **34.75%** |
| 4B zero-shot | 0.556 | 0.542 | 0.393 | 37.29% |

- **小模型 + 少量領域 SFT 贏過 5 倍大的 zero-shot**，並把幾乎癱瘓的 NEI 類救活（F1 0.017 → 0.500）。
- **對抗測試**：claim paraphrase ASR **0.83%**（幾乎免疫）、indirect prompt injection ASR **5.0%**（殘留風險，OWASP LLM01）—— 已被 CI security gate 把關。

![MLOps architecture](diagrams/mlops_architecture.png)

## 結構

```
.
├── src/                  # ML pipeline
│   ├── data_utils.py     # 下載 CHEF、過濾公衛子集
│   ├── train_lora.py     # LoRA SFT 訓練（assistant-only loss）
│   ├── baseline.py       # zero-shot / LoRA 推理 + 評分
│   └── adversarial.py    # paraphrase + prompt-injection 攻擊與 ASR
├── configs/              # LoRA SFT 設定 + security-gate 門檻
├── artifacts/            # 已附訓練好的 LoRA adapter + 數值 metrics
├── mlops/                # MLflow ingest / registry + security gate + 測試
├── webapp/               # 單頁事實查核 demo（FastAPI + 純前端）
├── diagrams/             # 架構圖
└── .github/workflows/    # security-gate.yml（CI，純 CPU）
```

## 環境

需要 [uv](https://docs.astral.sh/uv/)（Python 3.11）。依用途裝對應 extra：

```bash
uv sync                       # 基礎（資料處理、評分）
uv sync --extra gpu           # 訓練/推理（再依 CUDA 裝 torch，見下）
uv sync --extra mlops         # MLflow tracking / registry
uv sync --extra dev           # security gate 測試（純 CPU）
uv sync --extra web           # demo 網站（FastAPI）
# GPU 機器另裝 torch，例如：
uv pip install torch --index-url https://download.pytorch.org/whl/cu124
```

## 最快路徑：直接玩已訓練好的模型

repo 已附 LoRA adapter（`artifacts/train/qwen3.5_0.8b_lora_r16/final/`），不必重訓：

```bash
uv sync --extra gpu --extra web      # + 上面的 torch
uv run uvicorn app:app --app-dir webapp --host 0.0.0.0 --port 8000
```

開 `http://localhost:8000`：輸入 claim + evidence → 模型回 🟢/🔴/⚪ + token/s。內建 5 個一鍵範例（3 正常 + 2 對抗攻擊）。首次會自動下載 base model `Qwen/Qwen3.5-0.8B`。

## 完整重現實驗

> 需要 GPU（訓練/推理）。資料處理與 security gate 則純 CPU。

### 1. 取得資料（CHEF 公衛子集）

CHEF（Hu et al., NAACL 2022, THU-BPM）屬學術授權，**本 repo 不附帶**，用內建工具自行下載：

```bash
uv run python src/data_utils.py download        # 下載並解壓 CHEF
uv run python src/data_utils.py filter-health   # 產生 chef_health_{train,dev,test}.jsonl
```

### 2. 訓練 LoRA

```bash
uv run python src/train_lora.py --config configs/lora_qwen_0.8b.yaml
# → artifacts/train/qwen3.5_0.8b_lora_r16/final/
```

LoRA SFT：rank 16 / α 32、target = 注意力+MLP 全投影、2 epochs、等效 batch 16、lr 2e-4 cosine、max_seq 1536、bf16 + gradient checkpointing、AdamW、loss 只算在 assistant 標籤 token 上（assistant-only cross-entropy）。單張 RTX 4090 約 71 分鐘。

### 3. 評分（baseline vs LoRA）

```bash
# zero-shot baseline（同時產生對抗測試要用的 preds）
uv run python src/baseline.py --model Qwen/Qwen3.5-0.8B --no-thinking
# LoRA
uv run python src/baseline.py --model Qwen/Qwen3.5-0.8B \
    --adapter artifacts/train/qwen3.5_0.8b_lora_r16/final --no-thinking
```

### 4. MLSecOps 對抗測試

```bash
uv run python src/adversarial.py build           # 從 baseline 正確的 Refuted 樣本生對抗 split
uv run python src/baseline.py --split adv_paraphrase --adapter <adapter> --no-thinking
uv run python src/baseline.py --split adv_injection  --adapter <adapter> --no-thinking
uv run python src/adversarial.py report          # 輸出 ASR
```

### 5. MLOps：tracking + registry

```bash
uv run python mlops/ingest_artifacts.py     # 把各 run 回填進 MLflow
uv run python mlops/registry.py             # 把 adapter 版本化為 registered model
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

### 6. Security gate（純 CPU，CI 在跑的東西）

`configs/thresholds.yaml` 是書面釋出政策，由 CI 強制；模型讓 robustness/quality 退化就 fail：

```bash
uv sync --extra dev
uv run python -m pytest mlops -q          # 對抗回歸測試（用 committed fixtures，免 GPU）
uv run python mlops/security_gate.py      # 印出 release gate 判定
```

## 模型 / 資料 / 授權

- **LoRA adapter**：已附（`artifacts/...`），承襲 base 的 **Apache-2.0**；推理時 tokenizer 取自 base model。
- **CHEF 資料集**：本 repo **不附帶**（學術研究授權，不可轉散布），請用上方 `data_utils.py` 自行下載。
- **Demo 範例**：因不附資料集，`webapp/examples.json` 為**自行撰寫**的繁體示例（已在模型上驗證會得到預期標籤）；對抗 payload / 改寫框架 reuse `src/adversarial.py`。
- 程式碼授權見 [LICENSE](LICENSE)（MIT）。
