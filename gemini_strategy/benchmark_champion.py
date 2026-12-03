"""Final Champion Verification Tournament inside E:\\gomoku\\gemini_strategy\\.

Tests the ablation-selected Champion Mixture (PVS + 16-ply VCF + Sound VCT-lite
+ Main-Project Counterfactual Death-Depth Defense + Lazy SMP 4T/6T + 2-tier LMR)
head-to-head against:
  1. GeminiGomoku v2 (50ms) - 64 diverse swapped games each
  2. Original Baseline Rule Search d3 [8,3,1] (GPU) - 32 diverse swapped games
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

STRATEGY_DIR = Path(__file__).resolve().parent
SNAPSHOT_DIR = STRATEGY_DIR / "baseline_snapshot"
sys.path = [str(STRATEGY_DIR), str(SNAPSHOT_DIR)] + [
    p for p in sys.path if Path(p).resolve() != STRATEGY_DIR.parent.resolve()
]

from gomoku.config import load_config  # noqa: E402
from gomoku.factory import build_agent, build_evaluator  # noqa: E402

from benchmark_mixtures import run_match  # noqa: E402
from benchmark_vs_baseline import generate_balanced_openings, verify_isolation  # noqa: E402
from gemini_agent import GeminiGomokuAgent  # noqa: E402
from mixture_agents import GeminiMixtureAgent  # noqa: E402


def main() -> None:
    verify_isolation()

    cfg = load_config(SNAPSHOT_DIR / "configs" / "default.yaml")
    cfg["evaluator"]["checkpoint"] = str(SNAPSHOT_DIR / "fake_cnn" / "pattern_net.pt")
    cfg["evaluator"]["inference_batch_size"] = 2048
    ev = build_evaluator(cfg)

    openings_32 = generate_balanced_openings(32, seed=202612)
    openings_16 = generate_balanced_openings(16, seed=2026)

    v2 = GeminiGomokuAgent(time_limit_ms=50, max_depth=12)
    champ_4t = GeminiMixtureAgent(
        time_limit_ms=50,
        max_depth=14,
        dedup_weight_pct=0,
        enable_vct=True,
        enable_cf_defense=True,
        regime_gating=False,
        num_threads=4,
    )
    champ_6t = GeminiMixtureAgent(
        time_limit_ms=50,
        max_depth=14,
        dedup_weight_pct=0,
        enable_vct=True,
        enable_cf_defense=True,
        regime_gating=False,
        num_threads=6,
    )

    results = []
    results.append(
        run_match("Champion(4T + VCT + CFDef, 50ms) vs Gemini v2 (1T 50ms) [64g]", champ_4t, v2, openings_32)
    )
    results.append(
        run_match("Champion(6T + VCT + CFDef, 50ms) vs Gemini v2 (1T 50ms) [64g]", champ_6t, v2, openings_32)
    )

    orig_d3 = build_agent("rule", cfg, ev, seed=2026)
    results.append(
        run_match("Champion(6T + VCT + CFDef, 50ms) vs OrigRule (d3 [8,3,1] GPU) [32g]", champ_6t, orig_d3, openings_16)
    )

    out_path = STRATEGY_DIR / "results" / "benchmark_champion.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved champion results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
