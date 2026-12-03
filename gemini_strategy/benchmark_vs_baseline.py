"""Self-contained head-to-head benchmark inside E:\\gomoku\\gemini_strategy.

Strictly loads the copied baseline snapshot from ./baseline_snapshot without
importing from or writing to the parent repository.
"""

from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

import numpy as np

STRATEGY_DIR = Path(__file__).resolve().parent
SNAPSHOT_DIR = STRATEGY_DIR / "baseline_snapshot"

# Strictly isolate imports to baseline_snapshot and gemini_strategy
sys.path = [str(STRATEGY_DIR), str(SNAPSHOT_DIR)] + [
    p for p in sys.path if Path(p).resolve() != STRATEGY_DIR.parent.resolve()
]

from gomoku.config import load_config  # noqa: E402
from gomoku.factory import build_agent, build_evaluator  # noqa: E402
from gomoku.game import check_move_win  # noqa: E402

from gemini_agent import GeminiGomokuAgent  # noqa: E402


def verify_isolation() -> None:
    import gomoku
    gomoku_path = Path(gomoku.__file__).resolve()
    if SNAPSHOT_DIR not in gomoku_path.parents:
        raise RuntimeError(f"Isolation violation! Imported gomoku from {gomoku_path}")
    print(f"[Isolation OK] Baseline imported strictly from: {gomoku_path}")


def generate_balanced_openings(count: int = 16, seed: int = 2026) -> list[np.ndarray]:
    """Generate distinct 3-stone openings around the center (7,7)."""
    rng = np.random.default_rng(seed)
    openings: list[np.ndarray] = []
    seen: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    # Classic 1st stone at center (7,7); 2nd stone within 1 cell; 3rd stone within 2 cells
    w_cands = [(r, c) for r in range(6, 9) for c in range(6, 9) if (r, c) != (7, 7)]
    b_cands = [(r, c) for r in range(5, 10) for c in range(5, 10) if (r, c) != (7, 7)]
    while len(openings) < count:
        w = w_cands[int(rng.integers(len(w_cands)))]
        b2 = b_cands[int(rng.integers(len(b_cands)))]
        if b2 == w or (w, b2) in seen:
            continue
        seen.add((w, b2))
        board = np.zeros((15, 15), dtype=np.int8)
        board[7, 7] = 1
        board[w[0], w[1]] = 2
        board[b2[0], b2[1]] = 1
        openings.append(board)
    return openings


def play_single_game(
    agent_black,
    agent_white,
    initial_board: np.ndarray | None = None,
) -> dict:
    board = np.zeros((15, 15), dtype=np.int8) if initial_board is None else initial_board.copy()
    stones = int(np.count_nonzero(board))
    player = 1 if stones % 2 == 0 else 2

    if hasattr(agent_black, "clear_tables"):
        agent_black.clear_tables()
    if hasattr(agent_white, "clear_tables"):
        agent_white.clear_tables()

    t_black = 0.0
    t_white = 0.0
    m_black = 0
    m_white = 0
    winner = 0

    for _ in range(225 - stones):
        agent = agent_black if player == 1 else agent_white
        t0 = time.perf_counter()
        move = agent.select_moves(board, player)
        dt = time.perf_counter() - t0
        r, c = int(move[0]), int(move[1])
        if r < 0 or r >= 15 or c < 0 or c >= 15 or board[r, c] != 0:
            raise RuntimeError(f"Illegal move {(r, c)} by player {player}")
        board[r, c] = player
        if player == 1:
            t_black += dt
            m_black += 1
        else:
            t_white += dt
            m_white += 1
        if check_move_win(board, r, c, player, 5):
            winner = player
            break
        player = 3 - player

    return {
        "winner": winner,
        "total_stones": int(np.count_nonzero(board)),
        "black_moves": m_black,
        "white_moves": m_white,
        "black_seconds": t_black,
        "white_seconds": t_white,
    }


def run_match_suite(
    name: str,
    gemini: GeminiGomokuAgent,
    baseline,
    openings: list[np.ndarray | None],
) -> dict:
    """Play swapped-color pairs on each opening (2 * len(openings) games)."""
    t0 = time.perf_counter()
    g_as_black_w = g_as_black_l = g_as_black_d = 0
    g_as_white_w = g_as_white_l = g_as_white_d = 0
    g_time = b_time = 0.0
    g_moves = b_moves = 0
    total_stones = 0

    g_vcf_before = gemini.total_vcf_hits
    g_nodes_before = gemini.total_nodes
    g_depth_before = gemini.total_depth
    g_m_before = gemini.total_moves

    for idx, opening in enumerate(openings):
        # Game A: Gemini Black vs Baseline White
        r1 = play_single_game(gemini, baseline, opening)
        if r1["winner"] == 1:
            g_as_black_w += 1
        elif r1["winner"] == 2:
            g_as_black_l += 1
        else:
            g_as_black_d += 1
        g_time += r1["black_seconds"]; g_moves += r1["black_moves"]
        b_time += r1["white_seconds"]; b_moves += r1["white_moves"]
        total_stones += r1["total_stones"]

        # Game B: Baseline Black vs Gemini White
        r2 = play_single_game(baseline, gemini, opening)
        if r2["winner"] == 2:
            g_as_white_w += 1
        elif r2["winner"] == 1:
            g_as_white_l += 1
        else:
            g_as_white_d += 1
        b_time += r2["black_seconds"]; b_moves += r2["black_moves"]
        g_time += r2["white_seconds"]; g_moves += r2["white_moves"]
        total_stones += r2["total_stones"]

    games = 2 * len(openings)
    g_wins = g_as_black_w + g_as_white_w
    b_wins = g_as_black_l + g_as_white_l
    draws = g_as_black_d + g_as_white_d
    dm = max(1, gemini.total_moves - g_m_before)

    summary = {
        "suite": name,
        "games": games,
        "gemini_wins": g_wins,
        "baseline_wins": b_wins,
        "draws": draws,
        "gemini_score_rate": (g_wins + 0.5 * draws) / games,
        "gemini_as_black": f"{g_as_black_w}W-{g_as_black_l}L-{g_as_black_d}D",
        "gemini_as_white": f"{g_as_white_w}W-{g_as_white_l}L-{g_as_white_d}D",
        "mean_stones": round(total_stones / games, 2),
        "gemini_ms_per_move": round(g_time / max(1, g_moves) * 1000.0, 2),
        "baseline_ms_per_move": round(b_time / max(1, b_moves) * 1000.0, 2),
        "gemini_mean_depth": round((gemini.total_depth - g_depth_before) / dm, 2),
        "gemini_mean_nodes": round((gemini.total_nodes - g_nodes_before) / dm, 1),
        "gemini_vcf_hits": gemini.total_vcf_hits - g_vcf_before,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    print(f"\n=== {name} ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def main() -> None:
    verify_isolation()

    cfg = load_config(SNAPSHOT_DIR / "configs" / "default.yaml")
    cfg["evaluator"]["checkpoint"] = str(SNAPSHOT_DIR / "fake_cnn" / "pattern_net.pt")
    evaluator = build_evaluator(cfg)

    # Default tournament-selected baseline: depth-3 [8,3,1,...] Counterfactual Minimax
    baseline_d3 = build_agent("rule", cfg, evaluator, seed=2026)

    # Wider baseline: depth-3 [10,4,1,...] Counterfactual Minimax
    cfg_wide = copy.deepcopy(cfg)
    cfg_wide["search"]["topk_by_height"] = [10, 4, 1, 1, 1, 1, 1, 1]
    baseline_d3_wide = build_agent("rule", cfg_wide, evaluator, seed=2027)

    results = []

    # Suite 1: Empty-board standard match (16 pairs = 32 games), Gemini 50ms vs Default d3 [8,3,1]
    gemini_50 = GeminiGomokuAgent(time_limit_ms=50, max_depth=10)
    results.append(
        run_match_suite(
            "Empty-Board 32g: Gemini(50ms CPU) vs Baseline(d3 [8,3,1] GPU)",
            gemini_50,
            baseline_d3,
            [None] * 16,
        )
    )

    # Suite 2: 16 diverse 3-stone openings swapped (32 games), Gemini 50ms vs Default d3 [8,3,1]
    openings_16 = generate_balanced_openings(16, seed=2026)
    results.append(
        run_match_suite(
            "Diverse-Openings 32g: Gemini(50ms CPU) vs Baseline(d3 [8,3,1] GPU)",
            gemini_50,
            baseline_d3,
            openings_16,
        )
    )

    # Suite 3: Ultra-fast Gemini (15ms CPU) vs Default d3 [8,3,1] GPU on 16 diverse openings (32 games)
    gemini_15 = GeminiGomokuAgent(time_limit_ms=15, max_depth=10)
    results.append(
        run_match_suite(
            "Diverse-Openings 32g: Gemini(15ms CPU) vs Baseline(d3 [8,3,1] GPU)",
            gemini_15,
            baseline_d3,
            openings_16,
        )
    )

    # Suite 4: Gemini (50ms CPU) vs Wider Baseline d3 [10,4,1] GPU on 8 diverse openings (16 games)
    results.append(
        run_match_suite(
            "Diverse-Openings 16g: Gemini(50ms CPU) vs Baseline(d3 [10,4,1] GPU)",
            gemini_50,
            baseline_d3_wide,
            openings_16[:8],
        )
    )

    out_dir = STRATEGY_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "benchmark_v2.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved full results to {out_path}")


if __name__ == "__main__":
    main()
