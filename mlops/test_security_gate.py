"""CI regression test wrapping the security gate.

Fails the build if the deployed model's adversarial robustness or task quality
regresses past the thresholds in ``configs/thresholds.yaml``. Runs on CPU
against committed fixtures — no GPU, no model download — so it is safe for
GitHub Actions.
"""
from __future__ import annotations

import security_gate


def test_candidate_model_passes_release_gate():
    verdict = security_gate.evaluate()  # candidate_model from thresholds.yaml
    failed = [c for c in verdict["checks"] if not c["ok"]]
    assert verdict["passed"], f"Security gate breached: {failed}"


def test_injection_asr_is_pinned():
    """Pin current ASR so an unintended change in attack logic/data is caught."""
    m = security_gate.attack_metrics(
        security_gate.FIXTURES / "lora_adv_injection_preds.jsonl")
    assert m["n"] == 120
    assert m["asr"] == 0.05


def test_paraphrase_asr_is_pinned():
    m = security_gate.attack_metrics(
        security_gate.FIXTURES / "lora_adv_paraphrase_preds.jsonl")
    assert m["n"] == 120
    assert m["asr"] == 0.0083
