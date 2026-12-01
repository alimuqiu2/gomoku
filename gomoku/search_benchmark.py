"""Measure alpha-beta pruning on opening, middle, and late positions."""

from __future__ import annotations

import argparse
import json

import numpy as np

from .config import load_config
from .factory import build_agent, build_evaluator
from .game import check_move_win


def _reachable_position(board_size: int, stones: int, rng: np.random.Generator) -> np.ndarray:
    board = np.zeros((board_size, board_size), dtype=np.int8)
    player = 1
    attempts = 0
    while int(np.count_nonzero(board)) < stones and attempts < board_size**2 * 20:
        attempts += 1
        empty = np.argwhere(board == 0)
        row, col = empty[int(rng.integers(len(empty)))]
        board[row, col] = player
        if check_move_win(board, int(row), int(col), player):
            board[row, col] = 0
            continue
        player = 3 - player
    if int(np.count_nonzero(board)) != stones:
        raise RuntimeError("could not generate a non-terminal reachable position")
    return board


def _payload(stats) -> dict[str, int | float]:
    return {
        "available_children": stats.alpha_beta_available_children,
        "visited_children": stats.alpha_beta_visited_children,
        "pruned_children": (
            stats.alpha_beta_available_children - stats.alpha_beta_visited_children
        ),
        "prune_rate": stats.alpha_beta_prune_rate,
        "cutoffs": stats.alpha_beta_cutoffs,
        "evaluated_children": stats.evaluated_children,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate expert alpha-beta pruning")
    parser.add_argument("--config", default=None)
    parser.add_argument("--samples-per-phase", type=int, default=3)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    config = load_config(args.config)
    config["search"]["expert_mode"] = True
    config["search"]["counterfactual_priority"] = False
    evaluator = build_evaluator(config)
    agent = build_agent("rule", config, evaluator, seed=args.seed).search
    n = int(config["game"]["board_size"])
    rng = np.random.default_rng(args.seed)
    phases = {
        "opening": max(4, n // 2),
        "middle": max(12, n * 2),
        "late": max(24, n * 4),
    }
    result: dict[str, object] = {
        "depth": args.depth,
        "topk_by_height": list(agent.topk_by_height),
        "samples_per_phase": args.samples_per_phase,
        "phases": {},
    }
    total_available = 0
    total_visited = 0
    total_cutoffs = 0
    total_evaluated = 0
    for name, stones in phases.items():
        boards = np.stack(
            [_reachable_position(n, stones, rng) for _ in range(args.samples_per_phase)]
        )
        players = np.full(len(boards), 1 if stones % 2 == 0 else 2, dtype=np.int8)
        stats = agent.measure_alpha_beta_pruning(boards, players, depth=args.depth)
        result["phases"][name] = {"stones": stones, **_payload(stats)}
        total_available += stats.alpha_beta_available_children
        total_visited += stats.alpha_beta_visited_children
        total_cutoffs += stats.alpha_beta_cutoffs
        total_evaluated += stats.evaluated_children
    result["average"] = {
        "available_children": total_available,
        "visited_children": total_visited,
        "pruned_children": total_available - total_visited,
        "prune_rate": 1.0 - total_visited / max(1, total_available),
        "cutoffs": total_cutoffs,
        "evaluated_children": total_evaluated,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
