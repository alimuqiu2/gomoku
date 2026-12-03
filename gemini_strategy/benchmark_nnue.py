"""Pure-CPU Head-to-Head Benchmark Runner for GeminiNNUE vs GeminiApexV2 / ApexV1 / Gemini v2."""

from __future__ import annotations

import argparse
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
from gemini_nnue_agent import GeminiNNUEAgent  # noqa: E402


def run_match(name: str, a, b, openings) -> dict:
    t0 = time.perf_counter()
    abw = abl = abd = aww = awl = awd = 0
    at = bt = 0.0
    am = bm = total_stones = 0

    a_m0 = getattr(a, "total_moves", 0)
    a_n0 = getattr(a, "total_nodes", 0)
    a_d0 = getattr(a, "total_depth", 0)
    a_v0 = getattr(a, "total_vcf_hits", 0)
    a_t0 = getattr(a, "total_vct_hits", 0)
    b_m0 = getattr(b, "total_moves", 0)
    b_n0 = getattr(b, "total_nodes", 0)
    b_d0 = getattr(b, "total_depth", 0)

    for op in openings:
        r1 = play_single_game(a, b, op)
        if r1["winner"] == 1: abw += 1
        elif r1["winner"] == 2: abl += 1
        else: abd += 1
        at += r1["black_seconds"]; am += r1["black_moves"]
        bt += r1["white_seconds"]; bm += r1["white_moves"]
        total_stones += r1["total_stones"]

        r2 = play_single_game(b, a, op)
        if r2["winner"] == 2: aww += 1
        elif r2["winner"] == 1: awl += 1
        else: awd += 1
        bt += r2["black_seconds"]; bm += r2["black_moves"]
        at += r2["white_seconds"]; am += r2["white_moves"]
        total_stones += r2["total_stones"]

    games = 2 * len(openings)
    aw = abw + aww
    bw = abl + awl
    dr = abd + awd
    dam = max(1, getattr(a, "total_moves", 0) - a_m0)
    dbm = max(1, getattr(b, "total_moves", 0) - b_m0)
    res = {
        "suite": name,
        "games": games,
        "a_wins": aw,
        "b_wins": bw,
        "draws": dr,
        "a_score_rate": round((aw + 0.5 * dr) / games, 4),
        "a_as_black": f"{abw}W-{abl}L-{abd}D",
        "a_as_white": f"{aww}W-{awl}L-{awd}D",
        "mean_stones": round(total_stones / games, 2),
        "a_ms": round(at / max(1, am) * 1000.0, 2),
        "b_ms": round(bt / max(1, bm) * 1000.0, 2),
        "a_depth": round((getattr(a, "total_depth", 0) - a_d0) / dam, 2),
        "b_depth": round((getattr(b, "total_depth", 0) - b_d0) / dbm, 2),
        "a_nodes": round((getattr(a, "total_nodes", 0) - a_n0) / dam, 1),
        "b_nodes": round((getattr(b, "total_nodes", 0) - b_n0) / dbm, 1),
        "a_vcf": getattr(a, "total_vcf_hits", 0) - a_v0,
        "a_dfpn": getattr(a, "total_vct_hits", 0) - a_t0,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    print(f"\n=== {name} ===", flush=True)
    print(json.dumps(res, indent=2, ensure_ascii=False), flush=True)
    return res


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--label", default="NNUE")
    p.add_argument("--opponent", default="apex2", choices=["apex2", "apex1", "v2", "nnue"])
    p.add_argument("--opp-weights", default="")
    p.add_argument("--games", type=int, default=64)
    p.add_argument("--ms", type=int, default=50)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--policy-weight", type=float, default=0.0)
    p.add_argument("--opp-policy-weight", type=float, default=12000.0)
    p.add_argument("--blend", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=202699)
    p.add_argument("--out", default="")
    args = p.parse_args()

    openings = generate_balanced_openings(args.games // 2, seed=args.seed)
    agent_a = GeminiNNUEAgent(
        args.weights,
        time_limit_ms=args.ms,
        max_depth=16,
        num_threads=args.threads,
        policy_weight=args.policy_weight,
        nnue_blend=args.blend,
    )
    if args.opponent == "apex2":
        agent_b = GeminiApexV2Agent(time_limit_ms=args.ms, max_depth=16, num_threads=args.threads)
        opp_name = f"ApexV2 ({args.threads}T {args.ms}ms)"
    elif args.opponent == "apex1":
        agent_b = GeminiApexAgent(time_limit_ms=args.ms, max_depth=14, num_threads=args.threads)
        opp_name = f"ApexV1 ({args.threads}T {args.ms}ms)"
    elif args.opponent == "v2":
        agent_b = GeminiGomokuAgent(time_limit_ms=args.ms, max_depth=12)
        opp_name = f"GeminiV2 (1T {args.ms}ms)"
    else:
        agent_b = GeminiNNUEAgent(
            args.opp_weights,
            time_limit_ms=args.ms,
            max_depth=16,
            num_threads=args.threads,
            policy_weight=args.opp_policy_weight,
        )
        opp_name = f"NNUE-Opp ({args.threads}T {args.ms}ms, pw={args.opp_policy_weight})"

    title = f"{args.label} ({args.threads}T {args.ms}ms, pw={args.policy_weight}, b={args.blend}) vs {opp_name} [{args.games}g]"
    res = run_match(title, agent_a, agent_b, openings)
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        existing = json.loads(out_p.read_text(encoding="utf-8")) if out_p.is_file() else []
        existing.append(res)
        out_p.write_text(json.dumps(existing, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
