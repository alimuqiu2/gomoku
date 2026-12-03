"""Grand Final Pure-CPU Multi-Budget Tournament for GomokuMixNNUE-V3-Q16.

Runs 384 pure-CPU swapped-color games across 6 suites (NO GPU used at runtime):
  1. MixNNUE-V3-Gen3-Q16 vs MixNNUE-V3-Gen2-Q16   [ 64g, 8T  50ms]  (Gen 3 vs Gen 2 title match)
  2. Champion (8T  50ms) vs GeminiApexV2 (8T 50ms)[128g, fresh seed]
  3. Champion (1T  50ms) vs GeminiApexV2 (1T 50ms)[ 64g, pure single-core]
  4. Champion (8T  50ms) vs Gemini v2   (1T  50ms)[ 64g, vs Gen-1 baseline]
  5. Champion (8T 200ms) vs GeminiApexV2 (8T 200ms)[ 32g, long-budget]
  6. Champion (8T 200ms) vs Champion    (8T  50ms)[ 32g, 4x time scaling]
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

from benchmark_nnue import run_match  # noqa: E402
from benchmark_vs_baseline import generate_balanced_openings  # noqa: E402
from gemini_agent import GeminiGomokuAgent  # noqa: E402
from gemini_apex_v2_agent import GeminiApexV2Agent  # noqa: E402
from gemini_nnue_agent import GeminiNNUEAgent  # noqa: E402


def main() -> None:
    w_gen3 = STRATEGY_DIR / "models" / "nnue_v3_gen3_q16.bin"
    w_gen2 = STRATEGY_DIR / "models" / "nnue_v3_q16.bin"
    pw = 12000.0

    results = []

    # 1. Title Match: Gen3 vs Gen2 (64g, 8T 50ms)
    op32 = generate_balanced_openings(32, seed=202688)
    g3 = GeminiNNUEAgent(w_gen3, time_limit_ms=50, max_depth=16, num_threads=8, policy_weight=pw)
    g2 = GeminiNNUEAgent(w_gen2, time_limit_ms=50, max_depth=16, num_threads=8, policy_weight=pw)
    r_title = run_match("MixNNUE-V3-Gen3-Q16 vs MixNNUE-V3-Gen2-Q16 (8T 50ms) [64g]", g3, g2, op32)
    results.append(r_title)

    if r_title["a_score_rate"] >= 0.50:
        champ_w, champ_name = w_gen3, "MixNNUE-V3-Gen3-Q16"
        champ_8t = g3
        del g2
    else:
        champ_w, champ_name = w_gen2, "MixNNUE-V3-Gen2-Q16"
        champ_8t = g2
        del g3
    print(f"\n>>> Selected Grand Tournament Champion: {champ_name} ({champ_w.name})", flush=True)

    # 2. Champion (8T 50ms) vs GeminiApexV2 (8T 50ms) [128g fresh openings]
    op64 = generate_balanced_openings(64, seed=202655)
    apex2_8t = GeminiApexV2Agent(time_limit_ms=50, max_depth=16, num_threads=8)
    results.append(run_match(f"{champ_name} (8T 50ms) vs GeminiApexV2 (8T 50ms) [128g]", champ_8t, apex2_8t, op64))

    # 3. Champion (1T 50ms) vs GeminiApexV2 (1T 50ms) [64g pure single-core]
    champ_1t = GeminiNNUEAgent(champ_w, time_limit_ms=50, max_depth=16, num_threads=1, policy_weight=pw)
    apex2_1t = GeminiApexV2Agent(time_limit_ms=50, max_depth=16, num_threads=1)
    results.append(run_match(f"{champ_name} (1T 50ms) vs GeminiApexV2 (1T 50ms) [64g]", champ_1t, apex2_1t, op32))
    del champ_1t, apex2_1t

    # 4. Champion (8T 50ms) vs Gemini v2 (1T 50ms) [64g]
    v2 = GeminiGomokuAgent(time_limit_ms=50, max_depth=12)
    results.append(run_match(f"{champ_name} (8T 50ms) vs Gemini v2 (1T 50ms) [64g]", champ_8t, v2, op32))
    del v2

    # 5. Champion (8T 200ms) vs GeminiApexV2 (8T 200ms) [32g]
    op16 = generate_balanced_openings(16, seed=202655)
    champ_8t.time_limit_ms = 200
    apex2_8t.time_limit_ms = 200
    results.append(run_match(f"{champ_name} (8T 200ms) vs GeminiApexV2 (8T 200ms) [32g]", champ_8t, apex2_8t, op16))
    del apex2_8t

    # 6. Champion (8T 200ms) vs Champion (8T 50ms) [32g]
    champ_50 = GeminiNNUEAgent(champ_w, time_limit_ms=50, max_depth=16, num_threads=8, policy_weight=pw)
    results.append(run_match(f"{champ_name} (8T 200ms) vs {champ_name} (8T 50ms) [32g]", champ_8t, champ_50, op16))
    del champ_8t, champ_50

    out_path = STRATEGY_DIR / "results" / "benchmark_nnue_final.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved Grand Final Tournament results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
