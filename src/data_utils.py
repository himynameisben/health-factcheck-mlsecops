"""CHEF 資料集下載與前處理工具。

用法：
    # 下載 CHEF 原始 JSON 到 data/raw/
    uv run python src/data_utils.py download

    # 檢視 schema
    uv run python src/data_utils.py inspect

    # 過濾健康子集
    uv run python src/data_utils.py filter-health
"""
from __future__ import annotations

import argparse
import json
import tarfile
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

try:
    import gdown
except ImportError:
    gdown = None


REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = REPO_ROOT / "artifacts"
DATA_RAW = REPO_ROOT / "data" / "raw"
DATA_PROCESSED = REPO_ROOT / "data" / "processed"

# CHEF Google Drive 包（.tar.gz，內含 CHEF/{train,dev,test}.json）
CHEF_GDRIVE_FILE_ID = "1QKe9i-yXDKh87p4ukRFSnzE03-hAzMto"
CHEF_GDRIVE_URL = f"https://drive.google.com/uc?id={CHEF_GDRIVE_FILE_ID}"

# CHEF domain 實際值：政治 / 公卫 / 社会 / 文化 / 科学 / 生活
HEALTH_DOMAIN = "公卫"

# CHEF label 慣例（依論文 Hu et al. 2022 NAACL）
LABEL_MAP = {0: "Supported", 1: "Refuted", 2: "NEI"}
LABEL_MAP_ZH = {0: "支持", 1: "反駁", 2: "證據不足"}


def download_chef(dest_dir: Path = DATA_RAW) -> Path:
    """從 Google Drive 下載 CHEF.tar.gz 並自動解壓。"""
    if gdown is None:
        raise RuntimeError("請先安裝 gdown：uv add gdown")
    dest_dir.mkdir(parents=True, exist_ok=True)
    archive = dest_dir / "chef.tar.gz"
    extracted_marker = dest_dir / "CHEF" / "train.json"

    if extracted_marker.exists():
        print(f"[skip] 已解壓於 {dest_dir / 'CHEF'}")
        return extracted_marker

    if not archive.exists():
        print(f"[download] {CHEF_GDRIVE_URL} -> {archive}")
        gdown.download(CHEF_GDRIVE_URL, str(archive), quiet=False)

    print(f"[extract] {archive} -> {dest_dir}")
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(dest_dir)
    print(f"[done] 解壓完成：{dest_dir / 'CHEF'}")
    return extracted_marker


def _find_split_file(split: str, raw_dir: Path = DATA_RAW) -> Path:
    """支援 CHEF 原始檔放在 raw/ 直接或子目錄下。"""
    candidates = list(raw_dir.rglob(f"{split}.json"))
    if not candidates:
        raise FileNotFoundError(f"找不到 {split}.json，請確認已解壓 CHEF 到 {raw_dir}")
    return candidates[0]


def load_split(split: str, raw_dir: Path = DATA_RAW) -> list[dict[str, Any]]:
    path = _find_split_file(split, raw_dir)
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        data = list(data.values())
    return data


def inspect_schema(raw_dir: Path = DATA_RAW) -> None:
    """列印 CHEF 各 split 第一筆資料與欄位統計，便於確認 schema。"""
    for split in ("train", "dev", "test"):
        try:
            data = load_split(split, raw_dir)
        except FileNotFoundError as e:
            print(e)
            continue
        print(f"\n=== {split} | n={len(data)} ===")
        sample = data[0]
        print("keys:", list(sample.keys()))
        print("sample:", json.dumps(sample, ensure_ascii=False, indent=2)[:800])

        for key in ("label", "domain", "claimType"):
            if key in sample:
                counts = Counter(str(item.get(key)) for item in data)
                print(f"{key} 分布：{counts.most_common()}")


def is_health(record: dict[str, Any], domain_value: str = HEALTH_DOMAIN) -> bool:
    return record.get("domain") == domain_value


def _concat_evidence(record: dict[str, Any], use_gold: bool = False, max_chars: int = 2000) -> str:
    key = "gold evidence" if use_gold else "evidence"
    ev = record.get(key) or {}
    if not isinstance(ev, dict):
        return ""
    texts = []
    for v in ev.values():
        if isinstance(v, dict) and v.get("text"):
            texts.append(str(v["text"]))
    out = "\n".join(texts).strip()
    return out[:max_chars]


def simplify_record(record: dict[str, Any]) -> dict[str, Any]:
    """精簡欄位成 finetune / 評估方便使用的格式。"""
    return {
        "id": str(record.get("claimId")),
        "claim": record.get("claim", ""),
        "label": int(record.get("label")),
        "label_name": LABEL_MAP.get(int(record.get("label")), "?"),
        "domain": record.get("domain"),
        "evidence": _concat_evidence(record, use_gold=False),
        "gold_evidence": _concat_evidence(record, use_gold=True),
        "source": record.get("claimWeb", ""),
        "url": record.get("url", ""),
    }


def filter_health_subset(
    raw_dir: Path = DATA_RAW,
    out_dir: Path = DATA_PROCESSED,
    simplify: bool = True,
) -> dict[str, dict[str, int]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stats: dict[str, dict[str, int]] = {}
    for split in ("train", "dev", "test"):
        try:
            data = load_split(split, raw_dir)
        except FileNotFoundError as e:
            print(e)
            continue
        subset = [r for r in data if is_health(r)]
        if simplify:
            subset = [simplify_record(r) for r in subset]
        label_counts = Counter(r["label"] if simplify else r.get("label") for r in subset)
        stats[split] = {"total": len(subset), "labels": dict(label_counts)}
        out = out_dir / f"chef_health_{split}.jsonl"
        with out.open("w", encoding="utf-8") as f:
            for r in subset:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(
            f"[{split}] 全 {len(data)} -> 健康 {len(subset)}，"
            f"label 分布 {dict(label_counts)}，存 {out}"
        )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        choices=("download", "inspect", "filter-health"),
        help="download: 下 CHEF；inspect: 看 schema；filter-health: 建健康子集",
    )
    args = parser.parse_args()
    match args.command:
        case "download":
            download_chef()
        case "inspect":
            inspect_schema()
        case "filter-health":
            filter_health_subset()


if __name__ == "__main__":
    main()
