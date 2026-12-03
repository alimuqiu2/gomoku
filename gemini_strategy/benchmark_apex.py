"""224-Game Verification Tournament for GeminiApex (Probabilistic Portfolio Engine).

Strictly isolated inside E:\\gomoku\\gemini_strategy\\:
  1. GeminiApex (1T, 50ms) vs Gemini v2 (1T, 50ms)      [64g diverse] - Pure heuristic/bitboard gain
  2. GeminiApex (8T, 50ms) vs Gemini v2 (1T, 50ms)      [64g diverse] - Full portfolio gain vs v2
  3. GeminiApex (8T, 50ms) vs Champion (6T+VCT+CF, 50ms)[64g diverse] - Portfolio gain vs prev Champion
  4. GeminiApex (8T, 50ms) vs OrigRule (d3 [8,3,1] GPU) [32g diverse] - Dominance vs project baseline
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
from gemini_apex_agent import GeminiApexAgent  # noqa: E402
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
    prev_champ = GeminiMixtureAgent(
        time_limit_ms=50,
        max_depth=14,
        dedup_weight_pct=0,
        enable_vct=True,
        enable_cf_defense=True,
        regime_gating=False,
        num_threads=6,
    )
    apex_1t = GeminiApexAgent(time_limit_ms=50, max_depth=14, num_threads=1)
    apex_8t = GeminiApexAgent(time_limit_ms=50, max_depth=14, num_threads=8)
    orig_d3 = build_agent("rule", cfg, ev, seed=2026)

    results = []

    # 1. Pure 1-thread heuristic & bitboard gain
    results.append(
        run_match("GeminiApex (1T 50ms) vs Gemini v2 (1T 50ms) [64g]", apex_1t, v2, openings_32)
    )

    # 2. Full 8-thread Probabilistic Portfolio vs Gemini v2
    r2 = run_match("GeminiApex (8T Portfolio 50ms) vs Gemini v2 (1T 50ms) [64g]", apex_8t, v2, openings_32)
    r2["worker_wins"] = dict(sorted(apex_8t.worker_wins.items()))
    results.append(r2)

    # 3. Full 8-thread Probabilistic Portfolio vs Previous Best Champion (6T + VCT + CFDef)
    apex_8t.worker_wins.clear()
    r3 = run_match(
        "GeminiApex (8T Portfolio 50ms) vs PrevChampion (6T+VCT+CFDef 50ms) [64g]",
        apex_8t,
        prev_champ,
        openings_32,
    )
    r3["worker_wins"] = dict(sorted(apex_8t.worker_wins.items()))
    results.append(r3)

    # 4. Full 8-thread Probabilistic Portfolio vs Original Baseline GPU d3 [8,3,1]
    apex_8t.worker_wins.clear()
    r4 = run_match(
        "GeminiApex (8T Portfolio 50ms) vs OrigRule (d3 [8,3,1] GPU) [32g]",
        apex_8t,
        orig_d3,
        openings_16,
    )
    r4["worker_wins"] = dict(sorted(apex_8t.worker_wins.items()))
    results.append(r4)

    out_path = STRATEGY_DIR / "results" / "benchmark_apex.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved full Apex tournament results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
