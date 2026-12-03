"""Pure-CPU 224-Game Verification Tournament for GeminiApexV2 (50ms and 200ms).

Strictly isolated inside E:\\gomoku\\gemini_strategy\\ (NO GPU used!).
Suites:
  1. GeminiApexV2 (1T,  50ms) vs GeminiApex v1 (1T, 50ms)   [64g] - Lazy TT-first + ProbCut + Finals
  2. GeminiApexV2 (12T, 50ms) vs GeminiApex v1 (8T, 50ms)   [64g] - Full upgrade vs prev best at 50ms
  3. GeminiApexV2 (12T, 50ms) vs Gemini v2     (1T, 50ms)   [64g] - Overall dominance vs v2
  4. GeminiApexV2 (12T,200ms) vs GeminiApex v1 (8T,200ms)   [32g] - Longer-budget scaling (200ms)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

STRATEGY_DIR = Path(__file__).resolve().parent
SNAPSHOT_DIR = STRATEGY_DIR / "baseline_snapshot"
sys.path = [str(STRATEGY_DIR), str(SNAPSHOT_DIR)] + [
    p for p in sys.path if Path(p).resolve() != STRATEGY_DIR.parent.resolve()
]

from benchmark_vs_baseline import generate_balanced_openings, play_single_game  # noqa: E402
from gemini_agent import GeminiGomokuAgent  # noqa: E402
from gemini_apex_agent import GeminiApexAgent  # noqa: E402
from gemini_apex_v2_agent import GeminiApexV2Agent  # noqa: E402


def run_cpu_match(name: str, agent_a, agent_b, openings) -> dict:
    t0 = time.perf_counter()
    a_b_w = a_b_l = a_b_d = 0
    a_w_w = a_w_l = a_w_d = 0
    a_time = b_time = 0.0
    a_moves = b_moves = 0
    total_stones = 0

    a_vcf0 = getattr(agent_a, "total_vcf_hits", 0)
    a_vct0 = getattr(agent_a, "total_vct_hits", 0)
    a_cf0 = getattr(agent_a, "total_cf_hits", 0)
    a_d0 = getattr(agent_a, "total_depth", 0)
    a_n0 = getattr(agent_a, "total_nodes", 0)
    a_m0 = getattr(agent_a, "total_moves", 0)
    a_ttf0 = getattr(agent_a, "total_tt_fast_cutoffs", 0)
    if hasattr(agent_a, "worker_wins"):
        agent_a.worker_wins.clear()

    for opening in openings:
        r1 = play_single_game(agent_a, agent_b, opening)
        if r1["winner"] == 1:
            a_b_w += 1
        elif r1["winner"] == 2:
            a_b_l += 1
        else:
            a_b_d += 1
        a_time += r1["black_seconds"]; a_moves += r1["black_moves"]
        b_time += r1["white_seconds"]; b_moves += r1["white_moves"]
        total_stones += r1["total_stones"]

        r2 = play_single_game(agent_b, agent_a, opening)
        if r2["winner"] == 2:
            a_w_w += 1
        elif r2["winner"] == 1:
            a_w_l += 1
        else:
            a_w_d += 1
        b_time += r2["black_seconds"]; b_moves += r2["black_moves"]
        a_time += r2["white_seconds"]; a_moves += r2["white_moves"]
        total_stones += r2["total_stones"]

    games = 2 * len(openings)
    a_wins = a_b_w + a_w_w
    b_wins = a_b_l + a_w_l
    draws = a_b_d + a_w_d
    dm = max(1, getattr(agent_a, "total_moves", 0) - a_m0)

    summary = {
        "suite": name,
        "games": games,
        "a_wins": a_wins,
        "b_wins": b_wins,
        "draws": draws,
        "a_score_rate": round((a_wins + 0.5 * draws) / games, 4),
        "a_as_black": f"{a_b_w}W-{a_b_l}L-{a_b_d}D",
        "a_as_white": f"{a_w_w}W-{a_w_l}L-{a_w_d}D",
        "mean_stones": round(total_stones / games, 2),
        "a_ms_per_move": round(a_time / max(1, a_moves) * 1000.0, 2),
        "b_ms_per_move": round(b_time / max(1, b_moves) * 1000.0, 2),
        "a_mean_depth": round((getattr(agent_a, "total_depth", 0) - a_d0) / dm, 2),
        "a_mean_nodes": round((getattr(agent_a, "total_nodes", 0) - a_n0) / dm, 1),
        "a_tt_fast_cutoffs_per_move": round((getattr(agent_a, "total_tt_fast_cutoffs", 0) - a_ttf0) / dm, 1),
        "a_vcf_hits": getattr(agent_a, "total_vcf_hits", 0) - a_vcf0,
        "a_dfpn_vct_hits": getattr(agent_a, "total_vct_hits", 0) - a_vct0,
        "a_cf_hits": getattr(agent_a, "total_cf_hits", 0) - a_cf0,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    if hasattr(agent_a, "worker_wins"):
        summary["worker_wins"] = dict(sorted(agent_a.worker_wins.items()))
    print(f"\n=== {name} ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return summary


def main() -> None:
    openings_32 = generate_balanced_openings(32, seed=202612)
    openings_16 = generate_balanced_openings(16, seed=202612)

    results = []

    # 1. Pure 1T vs 1T at 50ms (isolating 2-Way TT + Lazy TT-first + Quiet LMR + Ply1-3 VCF + Root Node Reorder!)
    apex2_1t = GeminiApexV2Agent(time_limit_ms=50, max_depth=16, num_threads=1)
    apex1_1t = GeminiApexAgent(time_limit_ms=50, max_depth=14, num_threads=1)
    results.append(
        run_cpu_match("ApexV2 (1T 50ms) vs ApexV1 (1T 50ms) [64g]", apex2_1t, apex1_1t, openings_32)
    )
    del apex2_1t, apex1_1t

    # 2. Full 8T ApexV2 vs 8T ApexV1 at 50ms (1:1 physical cores on 8C Ryzen 7 5800H!)
    apex2_8t = GeminiApexV2Agent(time_limit_ms=50, max_depth=16, num_threads=8)
    apex1_8t = GeminiApexAgent(time_limit_ms=50, max_depth=14, num_threads=8)
    results.append(
        run_cpu_match("ApexV2 (8T 50ms) vs ApexV1 (8T 50ms) [64g]", apex2_8t, apex1_8t, openings_32)
    )

    # 3. Full 8T ApexV2 vs Gemini v2 (1T) at 50ms
    v2 = GeminiGomokuAgent(time_limit_ms=50, max_depth=12)
    results.append(
        run_cpu_match("ApexV2 (8T 50ms) vs Gemini v2 (1T 50ms) [64g]", apex2_8t, v2, openings_32)
    )
    del v2

    # 4. Longer-budget 200ms scaling showdown: ApexV2 (8T 200ms) vs ApexV1 (8T 200ms) [32g]
    apex2_8t.time_limit_ms = 200
    apex1_8t.time_limit_ms = 200
    results.append(
        run_cpu_match("ApexV2 (8T 200ms) vs ApexV1 (8T 200ms) [32g]", apex2_8t, apex1_8t, openings_16)
    )
    del apex1_8t

    # 5. Time-budget scaling check: ApexV2 (8T 200ms) vs ApexV2 (8T 50ms) [32g]
    apex2_50 = GeminiApexV2Agent(time_limit_ms=50, max_depth=16, num_threads=8)
    results.append(
        run_cpu_match("ApexV2 (8T 200ms) vs ApexV2 (8T 50ms) [32g]", apex2_8t, apex2_50, openings_16)
    )
    del apex2_8t, apex2_50

    out_path = STRATEGY_DIR / "results" / "benchmark_apex_v2.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved all ApexV2 CPU benchmark results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
