"""Thin tracking wrapper around the pipeline CLIs.

Lets a *future* GPU run be captured in MLflow without modifying any pipeline
source file: it shells out to the requested ``src`` command, and once it
finishes, refreshes the MLflow experiment by re-ingesting the artifacts the
command just wrote. This is the "instrument new runs" path; the backfill in
``ingest_artifacts.py`` is the "replay old runs" path — together they keep the
tracking store current whether or not the GPU is touched.

This round it is wired but not executed (scope: no GPU re-run).

Usage:
    # train, then auto-ingest the produced artifacts
    uv run python mlops/run_tracked.py -- \
        python src/train_lora.py --config configs/lora_qwen_0.8b.yaml

    # eval, then refresh tracking
    uv run python mlops/run_tracked.py -- \
        python src/baseline.py --model Qwen/Qwen3.5-0.8B --adapter <path>
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    if "--" not in sys.argv:
        print(__doc__)
        sys.exit(2)
    cmd = sys.argv[sys.argv.index("--") + 1:]
    if not cmd:
        print("error: no command after '--'", file=sys.stderr)
        sys.exit(2)

    print(f"[run_tracked] $ {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=REPO_ROOT)
    if proc.returncode != 0:
        print(f"[run_tracked] command failed (exit {proc.returncode}); skipping ingest")
        sys.exit(proc.returncode)

    print("[run_tracked] command finished — refreshing MLflow from artifacts")
    import ingest_artifacts  # local import so the wrapper is usable even if mlflow is absent
    ingest_artifacts.main()


if __name__ == "__main__":
    main()
