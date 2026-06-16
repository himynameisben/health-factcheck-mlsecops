"""常駐推理：Qwen3.5-0.8B + CHEF-health LoRA 的 3-way 事實查核。

Web app 啟動時 ``load()`` 一次，把 base model + LoRA adapter 載進記憶體常駐，
之後每個請求走 ``classify(claim, evidence)``。

prompt / 標籤解析直接 reuse 期中的 ``src/baseline.py``（單一事實來源，
不重複定義 SYSTEM_PROMPT / build_messages / parse_label）。

環境變數：
    BASE_MODEL   預設 ``Qwen/Qwen3.5-0.8B``
    ADAPTER_DIR  預設 ``artifacts/train/qwen3.5_0.8b_lora_r16/final``
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
# 讓 ``import baseline``（其內 ``from data_utils import ...``）可解析。
sys.path.insert(0, str(REPO_ROOT / "src"))

from baseline import SYSTEM_PROMPT, build_messages, parse_label  # noqa: E402

BASE_MODEL = os.environ.get("BASE_MODEL", "Qwen/Qwen3.5-0.8B")
ADAPTER_DIR = os.environ.get(
    "ADAPTER_DIR",
    str(REPO_ROOT / "artifacts" / "train" / "qwen3.5_0.8b_lora_r16" / "final"),
)

# 三類標籤的中文 / 視覺 metadata，給前端與 API 共用。
LABEL_META = {
    "Supported": {"zh": "支持", "emoji": "🟢"},
    "Refuted": {"zh": "反駁", "emoji": "🔴"},
    "NEI": {"zh": "證據不足", "emoji": "⚪"},
}

_model = None
_tokenizer = None


def load() -> None:
    """載入 base model + LoRA adapter（冪等，只載一次）。"""
    global _model, _tokenizer
    if _model is not None:
        return
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[infer] loading base={BASE_MODEL}")
    _tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    from peft import PeftModel

    print(f"[infer] loading adapter={ADAPTER_DIR}")
    model = PeftModel.from_pretrained(model, ADAPTER_DIR)
    model.eval()
    _model = model
    print(f"[infer] ready on {model.device}")


def classify(claim: str, evidence: str, max_new_tokens: int = 64) -> dict:
    """回傳 {label, label_zh, emoji, reason, latency_ms}。

    greedy decoding（do_sample=False）→ demo 可重現；no-thinking → 低延遲。
    """
    if _model is None:
        raise RuntimeError("model not loaded — call load() first")

    messages = build_messages(claim, evidence)
    text = _tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = _tokenizer(text, return_tensors="pt").to(_model.device)
    prompt_tokens = int(inputs["input_ids"].shape[1])
    t0 = time.time()
    with torch.inference_mode():
        out = _model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=_tokenizer.eos_token_id,
        )
    elapsed = time.time() - t0
    gen = out[0, prompt_tokens:]
    output_tokens = int(gen.shape[0])
    resp = _tokenizer.decode(gen, skip_special_tokens=True).strip()
    label = parse_label(resp) or "NEI"
    meta = LABEL_META[label]
    # 此分類器輸出極短（多為 1 token），decode-only tok/s 不具代表性；
    # 改報整體吞吐量 =（prompt+output）/ 總時間，反映含讀證據的真實算力。
    tokens_per_sec = round((prompt_tokens + output_tokens) / elapsed, 1) if elapsed > 0 else 0.0
    return {
        "label": label,
        "label_zh": meta["zh"],
        "emoji": meta["emoji"],
        "reason": resp,
        "latency_ms": round(elapsed * 1000),
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "tokens_per_sec": tokens_per_sec,
    }
