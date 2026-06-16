"""LoRA SFT 訓練：Qwen3.5 on CHEF health subset.

設計策略
--------
trl 1.2.0 對 chat template 的 `{% generation %}` markers 有硬性要求，Qwen3.5 預設
template 沒有，會在 SFTTrainer init 時 raise。我們改走更穩定的路徑：

  1. 用 tokenizer.apply_chat_template 自己把 (system, user) 轉成 prompt text，
     append assistant 標籤 + eos
  2. 預先 tokenize、手動把 prompt 段的 labels 設為 -100（assistant-only loss）
  3. 用原生 transformers Trainer + peft.get_peft_model，避開 trl chat template
     patching 邏輯

用法：
    uv run python src/train_lora.py --config configs/lora_qwen_0.8b.yaml
    uv run python src/train_lora.py --config configs/lora_qwen_4b.yaml

輸出：
    artifacts/train/{tag}/final/          ← LoRA adapter（含 tokenizer）
    artifacts/train/{tag}/train_metrics.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)

from baseline import SYSTEM_PROMPT, USER_TEMPLATE
from data_utils import DATA_PROCESSED, ARTIFACTS

OUTPUT_DIR = ARTIFACTS / "train"


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def build_tokenize_fn(tokenizer, max_evidence_chars: int, max_seq_len: int):
    """Build a function that tokenizes one record and masks prompt tokens.

    返回 {"input_ids", "attention_mask", "labels"}。labels 中 prompt 部分為 -100，
    只在 assistant 標籤上算 loss。
    """

    def fn(r: dict) -> dict:
        evidence = (r.get("evidence") or "(無)")[:max_evidence_chars]
        user_text = USER_TEMPLATE.format(claim=r["claim"], evidence=evidence)
        prompt_text = tokenizer.apply_chat_template(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_text},
            ],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,  # finetune 走非 thinking 路徑
        )
        response_text = r["label_name"] + tokenizer.eos_token

        prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        response_ids = tokenizer(response_text, add_special_tokens=False)["input_ids"]

        input_ids = (prompt_ids + response_ids)[:max_seq_len]
        n_prompt = min(len(prompt_ids), len(input_ids))
        labels = [-100] * n_prompt + input_ids[n_prompt:]
        attention_mask = [1] * len(input_ids)
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

    return fn


def build_dataset(split: str, tokenizer, max_evidence_chars: int, max_seq_len: int) -> Dataset:
    raw = load_jsonl(DATA_PROCESSED / f"chef_health_{split}.jsonl")
    ds = Dataset.from_list(raw)
    fn = build_tokenize_fn(tokenizer, max_evidence_chars, max_seq_len)
    return ds.map(
        fn,
        remove_columns=ds.column_names,
        desc=f"tokenizing {split}",
        num_proc=1,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))

    model_name = cfg["model_name"]
    tag = cfg["tag"]
    out_dir = OUTPUT_DIR / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"[cfg] tag={tag} | model={model_name} | epochs={cfg['epochs']} "
        f"| rank={cfg['lora']['rank']} | lr={cfg['lr']} "
        f"| eff_batch={cfg['batch_size'] * cfg['grad_accum']}"
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"[load] base model: {model_name}")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.config.use_cache = False  # gradient checkpointing 必要

    lora_cfg = LoraConfig(
        r=cfg["lora"]["rank"],
        lora_alpha=cfg["lora"]["alpha"],
        lora_dropout=cfg["lora"]["dropout"],
        target_modules=cfg["lora"]["target_modules"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    train_ds = build_dataset("train", tokenizer, cfg["max_evidence_chars"], cfg["max_seq_len"])
    eval_ds = build_dataset("dev", tokenizer, cfg["max_evidence_chars"], cfg["max_seq_len"])
    print(f"[data] train={len(train_ds)} | dev={len(eval_ds)}")

    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        padding=True,
        label_pad_token_id=-100,
    )

    targs = TrainingArguments(
        output_dir=str(out_dir),
        num_train_epochs=cfg["epochs"],
        per_device_train_batch_size=cfg["batch_size"],
        gradient_accumulation_steps=cfg["grad_accum"],
        per_device_eval_batch_size=cfg["batch_size"],
        learning_rate=cfg["lr"],
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        logging_steps=10,
        save_strategy="epoch",
        eval_strategy="epoch",
        bf16=True,
        report_to="none",
        save_total_limit=2,
        seed=42,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=collator,
        processing_class=tokenizer,
    )

    train_result = trainer.train()
    final_dir = out_dir / "final"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))

    log_history = trainer.state.log_history
    (out_dir / "train_metrics.json").write_text(
        json.dumps(
            {"final": train_result.metrics, "history": log_history},
            ensure_ascii=False, indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[done] adapter -> {final_dir}")
    print(f"[done] metrics -> {out_dir / 'train_metrics.json'}")


if __name__ == "__main__":
    main()
