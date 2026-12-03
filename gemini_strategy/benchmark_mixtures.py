"""Comprehensive Head-to-Head Tournament for Mixture Strategies (Plans A, B, C)
against GeminiGomoku v2 (50ms CPU) and Original Baseline (d3 [8,3,1] GPU).

All strictly isolated inside E:\\gomoku\\gemini_strategy\\, with safe GPU VRAM (<500 MB).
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
from mixture_agents import GeminiMixtureAgent, HybridCPUGPUArbiterAgent  # noqa: E402


def run_match(name: str, agent_a, agent_b, openings) -> dict:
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
    a_gpu0 = getattr(agent_a, "gpu_arbiter_calls", 0)
    a_ov0 = getattr(agent_a, "gpu_overrides", 0)

    if torch.cuda.is_available():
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
        "a_vcf_hits": getattr(agent_a, "total_vcf_hits", 0) - a_vcf0,
        "a_vct_hits": getattr(agent_a, "total_vct_hits", 0) - a_vct0,
        "a_cf_hits": getattr(agent_a, "total_cf_hits", 0) - a_cf0,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    if hasattr(agent_a, "gpu_arbiter_calls"):
        summary["a_gpu_arbiter_calls"] = agent_a.gpu_arbiter_calls - a_gpu0
        summary["a_gpu_overrides"] = agent_a.gpu_overrides - a_ov0
        summary["peak_vram_mb"] = round(torch.cuda.max_memory_allocated() / 1024 / 1024, 1)

    print(f"\n=== {name} ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return summary


def main() -> None:
    verify_isolation()

    cfg = load_config(SNAPSHOT_DIR / "configs" / "default.yaml")
    cfg["evaluator"]["checkpoint"] = str(SNAPSHOT_DIR / "fake_cnn" / "pattern_net.pt")
    cfg["evaluator"]["inference_batch_size"] = 2048
    ev = build_evaluator(cfg)

    # 32 diverse 3-stone openings -> 64 swapped-color games per match!
    openings_32 = generate_balanced_openings(32, seed=202612)
    openings_16 = generate_balanced_openings(16, seed=2026)

    gemini_v2 = GeminiGomokuAgent(time_limit_ms=50, max_depth=12)

    plan_a = GeminiMixtureAgent(
        time_limit_ms=50,
        max_depth=12,
        dedup_weight_pct=80,
        enable_vct=True,
        enable_cf_defense=True,
        regime_gating=True,
        num_threads=1,
    )

    plan_b = HybridCPUGPUArbiterAgent(
        ev,
        cpu_time_ms=34,
        max_depth=12,
        num_threads=1,
        max_pv=4,
        gate_margin=600,
        gpu_weight=0.35,
        eval_chunk_size=1024,
    )

    plan_c = GeminiMixtureAgent(
        time_limit_ms=50,
        max_depth=12,
        dedup_weight_pct=80,
        enable_vct=True,
        enable_cf_defense=True,
        regime_gating=True,
        num_threads=4,
    )

    results = []

    # 1. Plan A (1-thread 50ms) vs Gemini v2 (1-thread 50ms) - 64 games
    results.append(
        run_match("Plan A (1T 50ms) vs Gemini v2 (1T 50ms) [64g]", plan_a, gemini_v2, openings_32)
    )

    # 2. Plan B (1T 34ms CPU + GPU Arbiter) vs Gemini v2 (1T 50ms) - 64 games
    results.append(
        run_match("Plan B (CPU+GPU Arbiter ~50ms) vs Gemini v2 (1T 50ms) [64g]", plan_b, gemini_v2, openings_32)
    )

    # 3. Plan C (4T Lazy SMP 50ms) vs Gemini v2 (1T 50ms) - 64 games
    results.append(
        run_match("Plan C (4T Lazy SMP 50ms) vs Gemini v2 (1T 50ms) [64g]", plan_c, gemini_v2, openings_32)
    )

    # 4. Plan C (4T 50ms) vs Plan A (1T 50ms) - 64 games (verify multi-thread gain)
    results.append(
        run_match("Plan C (4T 50ms) vs Plan A (1T 50ms) [64g]", plan_c, plan_a, openings_32)
    )

    # 5. Plan C (4T 50ms) vs Original Baseline d3 [8,3,1] (32 diverse games)
    orig_d3 = build_agent("rule", cfg, ev, seed=2026)
    results.append(
        run_match("Plan C (4T 50ms) vs OrigRule (d3 [8,3,1] GPU) [32g]", plan_c, orig_d3, openings_16)
    )

    out_path = STRATEGY_DIR / "results" / "benchmark_mixtures.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved all mixture tournament results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
