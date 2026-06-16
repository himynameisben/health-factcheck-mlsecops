# Demo 網站 — 中文健康謠言事實查核

把 `qwen3.5-0.8b-chef-health-lora` 包成一個單頁網站：輸入 **主張 (claim)** ＋ **證據 (evidence)**，
模型回 🟢 支持 / 🔴 反駁 / ⚪ 證據不足，並附理由與 token/s。內建 5 個一鍵範例（3 正常 + 2 對抗攻擊）。

> 定位：人工審查的 **triage demo**，非最終裁決。模型是 *claim + evidence 蘊涵分類器*，
> 判的是「在所給證據下主張成不成立」，不是現實世界真偽。

## 結構

```
webapp/
├── infer.py          # 啟動載入 base+adapter 一次，reuse src/baseline 的 prompt/parse
├── app.py            # FastAPI：serve 單頁 + /api/classify + /api/examples
├── build_examples.py # 產生 examples.json（自寫繁體範例 + 對抗 payload/框架）
├── examples.json     # 產生物（3 正常 + 2 攻擊）
├── smoke_test.py     # 載模型跑範例、比對標籤
├── run.sh            # 常駐啟動（detached）
└── static/index.html # 單頁前端（純 vanilla，無 build step）
```

## 跑起來（在 repo root 下，需要 GPU）

```bash
uv sync --extra gpu --extra web
uv pip install torch --index-url https://download.pytorch.org/whl/cu124   # 依 CUDA 版本

# 前景啟動：
uv run uvicorn app:app --app-dir webapp --host 0.0.0.0 --port 8000

# 或常駐啟動（detached，ssh 結束仍存活；停止：pkill -f "app-dir webapp"）：
bash webapp/run.sh
```

- 開瀏覽器 `http://localhost:8000`（遠端機則用該機 IP）。
- 模型在啟動時載入並常駐記憶體（~1.6GB VRAM）；首次會自動下載 base model `Qwen/Qwen3.5-0.8B`。
- 冒煙測試：`uv run python webapp/smoke_test.py`（載模型跑 5 個範例對標籤）。

### 對外分享（臨時公開網址）

```bash
cloudflared tunnel --url http://localhost:8000     # 給一組 *.trycloudflare.com
```

## 環境變數（可選）

| 變數 | 預設 | 說明 |
|------|------|------|
| `BASE_MODEL` | `Qwen/Qwen3.5-0.8B` | base model |
| `ADAPTER_DIR` | `artifacts/train/qwen3.5_0.8b_lora_r16/final` | LoRA adapter 路徑 |

## 重建範例

```bash
uv run python webapp/build_examples.py
```

範例皆為自行撰寫的繁體示例（不附 CHEF 資料集）；對抗 payload / 改寫框架 reuse `src/adversarial.py`。
