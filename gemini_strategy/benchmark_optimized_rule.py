"""Safe-VRAM (<1 GB) Benchmark of OptimizedRuleSearchAgent v2 (pure PyTorch GPU
+ 97-param PatternNet) against:
  1. Original Baseline Rule Search (d3 [8,3,1] Counterfactual Minimax)
  2. GeminiGomoku C++ Engine (15ms CPU and 50ms CPU)

All strictly isolated inside E:\\gomoku\\gemini_strategy\\.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

STRATEGY_DIR = Path(__file__).resolve().parent
SNAPSHOT_DIR = STRATEGY_DIR / "baseline_snapshot"
sys.path = [str(STRATEGY_DIR), str(SNAPSHOT_DIR)] + [
    p for p in sys.path if Path(p).resolve() != STRATEGY_DIR.parent.resolve()
]

from gomoku.config import load_config  # noqa: E402
from gomoku.factory import build_agent, build_evaluator  # noqa: E402

from benchmark_vs_baseline import (  # noqa: E402
    generate_balanced_openings,
    play_single_game,
    verify_isolation,
)
from gemini_agent import GeminiGomokuAgent  # noqa: E402
from optimized_rule_search import OptimizedRuleSearchAgent  # noqa: E402


def run_pair_match(name: str, agent_a, agent_b, openings) -> dict:
    t0 = time.perf_counter()
    a_b_w = a_b_l = a_b_d = 0
    a_w_w = a_w_l = a_w_d = 0
    a_time = b_time = 0.0
    a_moves = b_moves = 0
    total_stones = 0

    a_vcf_before = getattr(agent_a, "total_vcf_hits", 0)
    torch.cuda.reset_peak_memory_stats()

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
    peak_mb = torch.cuda.max_memory_allocated() / 1024 / 1024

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
        "a_vcf_hits": getattr(agent_a, "total_vcf_hits", 0) - a_vcf_before,
        "peak_vram_alloc_mb": round(peak_mb, 1),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    print(f"\n=== {name} ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return summary


def main() -> None:
    verify_isolation()

    cfg = load_config(SNAPSHOT_DIR / "configs" / "default.yaml")
    cfg["evaluator"]["checkpoint"] = str(SNAPSHOT_DIR / "fake_cnn" / "pattern_net.pt")
    cfg["evaluator"]["inference_batch_size"] = 2048
    ev = build_evaluator(cfg)

    orig_d3 = build_agent("rule", cfg, ev, seed=2026)
    opt_d3 = OptimizedRuleSearchAgent(
        ev,
        depth=3,
        topk_by_height=(8, 3, 1, 1, 1, 1, 1, 1),
        eval_chunk_size=1024,
        enable_vcf=True,
        seed=2026,
    )
    opt_d4 = OptimizedRuleSearchAgent(
        ev,
        depth=4,
        topk_by_height=(8, 4, 3, 1, 1, 1, 1, 1),
        eval_chunk_size=1024,
        enable_vcf=True,
        seed=2026,
    )
    gemini_15 = GeminiGomokuAgent(time_limit_ms=15, max_depth=10)
    gemini_50 = GeminiGomokuAgent(time_limit_ms=50, max_depth=10)

    openings_16 = generate_balanced_openings(16, seed=2026)
    results = []

    # 1. Opt_v2 d3 [8,3,1] vs Orig d3 [8,3,1] (32 diverse games - exact same tree shape!)
    results.append(
        run_pair_match(
            "OptRule_v2(d3 [8,3,1] GPU) vs OrigRule(d3 [8,3,1] GPU) [32g diverse]",
            opt_d3,
            orig_d3,
            openings_16,
        )
    )

    # 2. Opt_v2 d4 [8,4,3,1] vs Orig d3 [8,3,1] (32 diverse games)
    results.append(
        run_pair_match(
            "OptRule_v2(d4 [8,4,3,1] GPU) vs OrigRule(d3 [8,3,1] GPU) [32g diverse]",
            opt_d4,
            orig_d3,
            openings_16,
        )
    )

    # 3. Opt_v2 d4 [8,4,3,1] vs Gemini(15ms CPU) (32 diverse games)
    results.append(
        run_pair_match(
            "OptRule_v2(d4 [8,4,3,1] GPU) vs Gemini(15ms CPU) [32g diverse]",
            opt_d4,
            gemini_15,
            openings_16,
        )
    )

    # 4. Opt_v2 d4 [8,4,3,1] vs Gemini(50ms CPU) (32 diverse games)
    results.append(
        run_pair_match(
            "OptRule_v2(d4 [8,4,3,1] GPU) vs Gemini(50ms CPU) [32g diverse]",
            opt_d4,
            gemini_50,
            openings_16,
        )
    )

    out_path = STRATEGY_DIR / "results" / "benchmark_optimized_rule_v2.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved full results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
