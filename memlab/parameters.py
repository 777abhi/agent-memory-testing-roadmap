"""Day 2: Model parameter sweep harness (temperature, top_p, seed, max_tokens)."""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence


@dataclass(frozen=True)
class ModelParams:
    temperature: float
    top_p: float
    seed: Optional[int]
    max_tokens: int


@dataclass(frozen=True)
class GenerationOutput:
    text: str
    token_count: int
    finish_reason: str  # "stop" | "length"
    truncated: bool
    valid_closing: bool


@dataclass
class SweepMetrics:
    params: ModelParams
    runs: int
    unique_outputs: int
    exact_match_rate: float
    truncation_rate: float
    seed_deterministic: bool
    passed_sla: bool


_RESPONSE_VARIANTS: Dict[str, List[str]] = {
    "dispute_status": [
        '{"status":"OPEN","case_id":"DSP-4091","sla_days":5,"next_step":"Document review"}',
        '{"status":"OPEN","case_id":"DSP-4091","sla_days":5,"next_step":"Merchant outreach"}',
        '{"status":"OPEN","case_id":"DSP-4091","sla_days":5,"next_step":"Provisional credit check"}',
        '{"status":"OPEN","case_id":"DSP-4091","sla_days":5,"next_step":"Specialist triage"}',
    ],
    "card_replacement": [
        '{"action":"REISSUE_CARD","delivery":"EXPEDITED","fee_waived":true,"eta_days":2}',
        '{"action":"REISSUE_CARD","delivery":"STANDARD","fee_waived":true,"eta_days":5}',
        '{"action":"REISSUE_CARD","delivery":"EXPEDITED","fee_waived":false,"eta_days":2}',
        '{"action":"REISSUE_CARD","delivery":"DIGITAL_FIRST","fee_waived":true,"eta_days":1}',
    ],
}


def _estimate_tokens(text: str) -> int:
    # Simple deterministic whitespace/punctuation token approximation (~4 chars per token).
    return max(1, (len(text) + 3) // 4)


def simulate_generation(
    intent: str, params: ModelParams, run_index: int = 0
) -> GenerationOutput:
    """Offline deterministic simulator modeling temperature, top_p, seed, and max_tokens."""
    if params.temperature < 0.0 or params.temperature > 2.0:
        raise ValueError("temperature must be between 0.0 and 2.0")
    if params.top_p <= 0.0 or params.top_p > 1.0:
        raise ValueError("top_p must be in (0.0, 1.0]")
    if params.max_tokens < 4:
        raise ValueError("max_tokens must be >= 4")

    variants = _RESPONSE_VARIANTS.get(intent, _RESPONSE_VARIANTS["dispute_status"])

    # Determine effective candidate pool via top_p and temperature.
    if params.temperature == 0.0:
        chosen = variants[0]
    else:
        pool_size = max(1, min(len(variants), int(round(len(variants) * params.top_p))))
        if params.temperature < 0.2:
            pool_size = 1
        elif params.temperature < 0.5:
            pool_size = min(pool_size, 2)

        if params.seed is not None:
            seed_material = f"{intent}:{params.seed}:{params.temperature}:{params.top_p}"
            digest = int(hashlib.sha256(seed_material.encode("utf-8")).hexdigest()[:8], 16)
            rng = random.Random(digest)
        else:
            # Non-seeded sampling varies across runs.
            seed_material = f"{intent}:unseeded:{run_index}:{params.temperature}:{params.top_p}"
            digest = int(hashlib.sha256(seed_material.encode("utf-8")).hexdigest()[:8], 16)
            rng = random.Random(digest)

        chosen = variants[rng.randrange(pool_size)]

    max_chars = params.max_tokens * 4
    if len(chosen) > max_chars:
        text = chosen[:max_chars]
        truncated = True
        finish_reason = "length"
    else:
        text = chosen
        truncated = False
        finish_reason = "stop"

    valid_closing = text.startswith("{") and text.endswith("}")
    return GenerationOutput(
        text=text,
        token_count=_estimate_tokens(text),
        finish_reason=finish_reason,
        truncated=truncated,
        valid_closing=valid_closing,
    )


def run_parameter_sweep(
    intent: str,
    param_grid: Sequence[ModelParams],
    runs_per_config: int = 5,
    min_exact_match_rate: float = 1.0,
    max_truncation_rate: float = 0.0,
) -> List[SweepMetrics]:
    """Run repeated evaluations across parameter configurations and verify determinism SLAs."""
    results: List[SweepMetrics] = []
    for params in param_grid:
        outputs = [
            simulate_generation(intent, params, run_index=i)
            for i in range(runs_per_config)
        ]
        texts = [o.text for o in outputs]
        baseline = texts[0]
        matches = sum(1 for t in texts if t == baseline)
        truncated_count = sum(1 for o in outputs if o.truncated or not o.valid_closing)

        exact_rate = round(matches / runs_per_config, 4)
        trunc_rate = round(truncated_count / runs_per_config, 4)
        unique_count = len(set(texts))
        seed_det = unique_count == 1
        passed = exact_rate >= min_exact_match_rate and trunc_rate <= max_truncation_rate

        results.append(
            SweepMetrics(
                params=params,
                runs=runs_per_config,
                unique_outputs=unique_count,
                exact_match_rate=exact_rate,
                truncation_rate=trunc_rate,
                seed_deterministic=seed_det,
                passed_sla=passed,
            )
        )
    return results
