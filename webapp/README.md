# Demo Website — Chinese Health Misinformation Fact-Checking

Wraps `qwen3.5-0.8b-chef-health-lora` into a single-page website: enter a **claim** + **evidence**,
and the model returns 🟢 Supported / 🔴 Refuted / ⚪ Not Enough Info, along with a rationale and token/s. Five one-click examples are built in (3 normal + 2 adversarial attacks).

> Positioning: a **triage demo** for human review, not a final verdict. The model is a *claim + evidence entailment classifier* —
> it judges "does the claim hold given the provided evidence", not real-world truth.

## Structure

```
webapp/
├── infer.py          # load base+adapter once at startup, reuse src/baseline prompt/parse
├── app.py            # FastAPI: serve the single page + /api/classify + /api/examples
├── build_examples.py # generate examples.json (hand-written Traditional Chinese examples + adversarial payloads/framework)
├── examples.json     # generated output (3 normal + 2 attacks)
├── smoke_test.py     # load the model, run the examples, compare labels
├── run.sh            # detached startup (long-running)
└── static/index.html # single-page frontend (pure vanilla, no build step)
```

## Run It (from the repo root, requires a GPU)

```bash
uv sync --extra gpu --extra web
uv pip install torch --index-url https://download.pytorch.org/whl/cu124   # per your CUDA version

# Foreground:
uv run uvicorn app:app --app-dir webapp --host 0.0.0.0 --port 8000

# Or detached (survives ssh disconnect; stop with: pkill -f "app-dir webapp"):
bash webapp/run.sh
```

- Open `http://localhost:8000` in a browser (use the machine's IP for a remote host).
- The model is loaded at startup and kept resident in memory (~1.6GB VRAM); on first run it automatically downloads the base model `Qwen/Qwen3.5-0.8B`.
- Smoke test: `uv run python webapp/smoke_test.py` (loads the model, runs the 5 examples, checks labels).

### Share Externally (temporary public URL)

```bash
cloudflared tunnel --url http://localhost:8000     # gives a *.trycloudflare.com URL
```

## Environment Variables (optional)

| Variable | Default | Description |
|----------|---------|-------------|
| `BASE_MODEL` | `Qwen/Qwen3.5-0.8B` | base model |
| `ADAPTER_DIR` | `artifacts/train/qwen3.5_0.8b_lora_r16/final` | LoRA adapter path |

## Rebuild the Examples

```bash
uv run python webapp/build_examples.py
```

All examples are hand-written Traditional Chinese samples (the CHEF dataset is not bundled); the adversarial payloads / paraphrase framework reuse `src/adversarial.py`.
