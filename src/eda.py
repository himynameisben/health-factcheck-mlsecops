"""CHEF 健康子集 EDA：產生供期中報告引用的統計與圖表。

用法：
    uv run python src/eda.py

輸出：
    artifacts/figures/label_dist.png
    artifacts/figures/claim_length_dist.png
    artifacts/figures/evidence_length_dist.png
    artifacts/figures/source_top.png
    artifacts/eda_summary.md
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from statistics import mean, median

import matplotlib.pyplot as plt
import pandas as pd

from data_utils import DATA_PROCESSED, LABEL_MAP, ARTIFACTS

OUTPUT_DIR = ARTIFACTS
FIGURE_DIR = OUTPUT_DIR / "figures"
plt.rcParams["font.sans-serif"] = [
    "PingFang TC", "Heiti TC", "Microsoft JhengHei", "SimHei", "Arial Unicode MS",
]
plt.rcParams["axes.unicode_minus"] = False


def load_split(split: str) -> list[dict]:
    path = DATA_PROCESSED / f"chef_health_{split}.jsonl"
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def fig_label_distribution(df: pd.DataFrame, out: Path) -> None:
    pivot = (
        df.groupby(["split", "label_name"]).size()
        .unstack(fill_value=0)
        .reindex(columns=list(LABEL_MAP.values()))
    )
    ax = pivot.plot(kind="bar", figsize=(7, 4), color=["#4c9f70", "#d95c5c", "#e0b050"])
    ax.set_title("CHEF 健康子集 – 各 split 標籤分布")
    ax.set_xlabel("Split")
    ax.set_ylabel("# Claims")
    ax.set_xticklabels(pivot.index, rotation=0)
    for container in ax.containers:
        ax.bar_label(container, fontsize=8)
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()


def fig_length_hist(df: pd.DataFrame, column: str, title: str, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    for split, sub in df.groupby("split"):
        ax.hist(sub[column], bins=40, alpha=0.55, label=split)
    ax.set_title(title)
    ax.set_xlabel("字元數")
    ax.set_ylabel("頻次")
    ax.legend()
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()


def fig_source_top(df: pd.DataFrame, out: Path, top_n: int = 10) -> None:
    counts = df["source"].fillna("(未知)").replace("", "(未知)").value_counts().head(top_n)
    fig, ax = plt.subplots(figsize=(7, 4))
    counts.plot(kind="barh", ax=ax, color="#6080c0")
    ax.invert_yaxis()
    ax.set_title(f"健康子集 Top-{top_n} 來源平台")
    ax.set_xlabel("# Claims")
    for i, v in enumerate(counts.values):
        ax.text(v + 2, i, str(v), va="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()


def build_summary(df: pd.DataFrame) -> str:
    lines = ["# CHEF 健康子集 EDA Summary", ""]
    for split in ("train", "dev", "test"):
        sub = df[df["split"] == split]
        if sub.empty:
            continue
        label_counts = sub["label_name"].value_counts().to_dict()
        claim_lens = sub["claim_len"].tolist()
        ev_lens = sub["evidence_len"].tolist()
        lines.extend([
            f"## {split}",
            f"- 樣本數：**{len(sub)}**",
            f"- 標籤分布：{label_counts}",
            f"- Claim 長度（字元）：min={min(claim_lens)}, median={median(claim_lens):.0f}, "
            f"mean={mean(claim_lens):.1f}, max={max(claim_lens)}",
            f"- Evidence 長度（字元，截斷至 2000）：min={min(ev_lens)}, median={median(ev_lens):.0f}, "
            f"mean={mean(ev_lens):.1f}, max={max(ev_lens)}",
            "",
        ])
    lines.append("## 來源平台前十")
    src = df["source"].fillna("(未知)").replace("", "(未知)").value_counts().head(10)
    for name, cnt in src.items():
        lines.append(f"- {name}: {cnt}")
    return "\n".join(lines) + "\n"


def main() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    for split in ("train", "dev", "test"):
        for r in load_split(split):
            rows.append({
                "split": split,
                "label": r["label"],
                "label_name": r["label_name"],
                "claim_len": len(r["claim"]),
                "evidence_len": len(r.get("evidence", "")),
                "source": r.get("source", ""),
                "domain": r.get("domain"),
            })
    df = pd.DataFrame(rows)
    print(f"樣本數：{Counter(df['split'])}")

    fig_label_distribution(df, FIGURE_DIR / "label_dist.png")
    fig_length_hist(df, "claim_len", "Claim 字元長度分布", FIGURE_DIR / "claim_length_dist.png")
    fig_length_hist(df, "evidence_len", "Evidence 字元長度分布（截斷 2000）", FIGURE_DIR / "evidence_length_dist.png")
    fig_source_top(df, FIGURE_DIR / "source_top.png")

    summary = build_summary(df)
    (OUTPUT_DIR / "eda_summary.md").write_text(summary, encoding="utf-8")
    print(summary)
    print(f"\n圖檔輸出於：{FIGURE_DIR}")


if __name__ == "__main__":
    main()
