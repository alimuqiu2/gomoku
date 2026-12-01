"""Reusable latency, tactical and matchup calibration for Probe-PUCT."""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import load_config
from .factory import build_agent, build_evaluator
from .game import check_move_win
from .match import evaluate_matchup


PROFILES: dict[str, dict[str, Any]] = {
    "fast": {
        "simulations": 48,
        "c_puct": 1.4,
        "reply_probe_topk": 1,
        "reply_probe_width": 6,
        "max_actions": 16,
        "leaf_batch_size": 8,
    },
    "balanced_wave8": {
        "simulations": 96,
        "c_puct": 1.5,
        "reply_probe_topk": 2,
        "reply_probe_width": 8,
        "max_actions": 24,
        "leaf_batch_size": 8,
    },
    "balanced": {
        "simulations": 96,
        "c_puct": 1.5,
        "reply_probe_topk": 2,
        "reply_probe_width": 8,
        "max_actions": 24,
        "leaf_batch_size": 16,
    },
    "balanced_serial": {
        "simulations": 96,
        "c_puct": 1.5,
        "reply_probe_topk": 2,
        "reply_probe_width": 8,
        "max_actions": 24,
        "leaf_batch_size": 1,
    },
    "balanced_wave4": {
        "simulations": 96,
        "c_puct": 1.5,
        "reply_probe_topk": 2,
        "reply_probe_width": 8,
        "max_actions": 24,
        "leaf_batch_size": 4,
    },
    "balanced_wave16": {
        "simulations": 96,
        "c_puct": 1.5,
        "reply_probe_topk": 2,
        "reply_probe_width": 8,
        "max_actions": 24,
        "leaf_batch_size": 16,
    },
    "balanced_wave32": {
        "simulations": 96,
        "c_puct": 1.5,
        "reply_probe_topk": 2,
        "reply_probe_width": 8,
        "max_actions": 24,
        "leaf_batch_size": 32,
    },
    "no_reply": {
        "simulations": 96,
        "c_puct": 1.5,
        "reply_probe_topk": 0,
        "reply_probe_width": 0,
        "max_actions": 24,
        "leaf_batch_size": 8,
    },
    "strong": {
        "simulations": 160,
        "c_puct": 1.6,
        "reply_probe_topk": 2,
        "reply_probe_width": 12,
        "max_actions": 32,
        "leaf_batch_size": 8,
    },
}


def _reachable_position(
    board_size: int, stones: int, rng: np.random.Generator
) -> np.ndarray:
    board = np.zeros((board_size, board_size), dtype=np.int8)
    player = 1
    attempts = 0
    while int(np.count_nonzero(board)) < stones and attempts < board_size**2 * 50:
        attempts += 1
        occupied = np.argwhere(board != 0)
        if len(occupied):
            anchor = occupied[int(rng.integers(len(occupied)))]
            offsets = rng.integers(-2, 3, size=(24, 2))
            candidates = anchor + offsets
            valid = (
                (candidates[:, 0] >= 0)
                & (candidates[:, 0] < board_size)
                & (candidates[:, 1] >= 0)
                & (candidates[:, 1] < board_size)
            )
            candidates = candidates[valid]
            candidates = candidates[board[candidates[:, 0], candidates[:, 1]] == 0]
        else:
            candidates = np.asarray([[board_size // 2, board_size // 2]])
        if not len(candidates):
            candidates = np.argwhere(board == 0)
        row, col = candidates[int(rng.integers(len(candidates)))]
        board[row, col] = player
        if check_move_win(board, int(row), int(col), player):
            board[row, col] = 0
            continue
        player = 3 - player
    if int(np.count_nonzero(board)) != stones:
        raise RuntimeError("could not generate a non-terminal benchmark position")
    return board


def _tactical_positions(n: int) -> list[tuple[str, np.ndarray, int, set[tuple[int, int]]]]:
    center = n // 2
    own_win = np.zeros((n, n), dtype=np.int8)
    own_win[center, center - 2 : center + 2] = 1
    own_win[center - 1, center - 1 : center + 2] = 2

    unique_block = np.zeros((n, n), dtype=np.int8)
    unique_block[center, center - 3 : center + 1] = 1
    unique_block[center, center - 4] = 2
    unique_block[center - 1, center - 1 : center + 2] = 2

    white_win = np.zeros((n, n), dtype=np.int8)
    white_win[center, center - 2 : center + 2] = 2
    white_win[center - 1, center - 1 : center + 2] = 1
    return [
        (
            "black_immediate_win",
            own_win,
            1,
            {(center, center - 3), (center, center + 2)},
        ),
        (
            "white_unique_block",
            unique_block,
            2,
            {(center, center + 1)},
        ),
        (
            "white_immediate_win",
            white_win,
            2,
            {(center, center - 3), (center, center + 2)},
        ),
    ]


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return float("nan")
    return float(np.quantile(np.asarray(values), fraction))


def benchmark_profile(
    base_config: dict[str, Any],
    evaluator,
    profile_name: str,
    positions: dict[str, list[np.ndarray]],
    *,
    max_position_seconds: float,
    seed: int,
) -> dict[str, Any]:
    config = copy.deepcopy(base_config)
    config.setdefault("puct", {}).update(PROFILES[profile_name])
    config["puct"]["parallel_roots"] = 1
    agent = build_agent("puct", config, evaluator, seed=seed)
    tactical = []
    for name, board, player, expected in _tactical_positions(
        int(config["game"]["board_size"])
    ):
        move = tuple(int(value) for value in agent.select_moves(board, player))
        tactical.append(
            {"name": name, "move": list(move), "passed": move in expected}
        )

    latency: dict[str, Any] = {}
    all_seconds: list[float] = []
    timed_out = False
    for phase, phase_positions in positions.items():
        samples: list[float] = []
        evaluated_boards: list[int] = []
        maximum_depths: list[int] = []
        simulation_waves: list[int] = []
        for board in phase_positions:
            player = 1 if int(np.count_nonzero(board)) % 2 == 0 else 2
            started = time.perf_counter()
            agent.select_moves(board, player)
            elapsed = time.perf_counter() - started
            samples.append(elapsed)
            all_seconds.append(elapsed)
            evaluated_boards.append(agent.search.last_stats.evaluated_boards)
            maximum_depths.append(agent.search.last_stats.maximum_depth)
            simulation_waves.append(agent.search.last_stats.simulation_waves)
            if elapsed > max_position_seconds:
                timed_out = True
        latency[phase] = {
            "mean_seconds": float(np.mean(samples)),
            "max_seconds": max(samples),
            "mean_evaluated_boards": float(np.mean(evaluated_boards)),
            "mean_maximum_depth": float(np.mean(maximum_depths)),
            "mean_simulation_waves": float(np.mean(simulation_waves)),
        }
    return {
        "profile": profile_name,
        "parameters": {**PROFILES[profile_name]},
        "tactical": tactical,
        "tactical_pass_rate": sum(item["passed"] for item in tactical)
        / max(1, len(tactical)),
        "latency": latency,
        "mean_seconds": float(np.mean(all_seconds)),
        "p95_seconds": _percentile(all_seconds, 0.95),
        "max_seconds": max(all_seconds),
        "within_limit": not timed_out,
    }


def matchup_profile(
    base_config: dict[str, Any],
    evaluator,
    profile_name: str,
    opponent_name: str,
    *,
    games_per_color: int,
    parallel_games: int,
    seed: int,
) -> dict[str, Any]:
    config = copy.deepcopy(base_config)
    config.setdefault("puct", {}).update(PROFILES[profile_name])
    config["puct"]["parallel_roots"] = parallel_games
    puct = build_agent("puct", config, evaluator, seed=seed)
    opponent = build_agent(opponent_name, config, evaluator, seed=seed + 1)
    started = time.perf_counter()
    result = evaluate_matchup(
        puct,
        opponent,
        games_per_color=games_per_color,
        parallel_games=parallel_games,
        board_size=int(config["game"]["board_size"]),
        win_length=int(config["game"]["win_length"]),
        forbidden_enabled=bool(
            config.get("rules", {}).get("forbidden_enabled", False)
        ),
    )
    return {
        "profile": profile_name,
        "opponent": opponent_name,
        "elapsed_seconds": time.perf_counter() - started,
        **result.as_dict(),
    }


def markdown_report(payload: dict[str, Any]) -> str:
    lines = [
        "# Probe-PUCT 参数评估报告",
        "",
        f"- 设备：`{payload['device']}`",
        f"- 棋盘：`{payload['board_size']}×{payload['board_size']}`",
        f"- 单局面硬上限：`{payload['max_position_seconds']:.1f}s`",
        "",
        "## 单局面延迟与战术正确率",
        "",
        "| 配置 | simulations | 叶波次 | 二层 probe | 战术通过率 | 平均延迟 | P95 | 最大延迟 | 时间限制 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for item in payload["profiles"]:
        parameters = item["parameters"]
        reply = f"{parameters['reply_probe_topk']}×{parameters['reply_probe_width']}"
        lines.append(
            f"| {item['profile']} | {parameters['simulations']} | "
            f"{parameters.get('leaf_batch_size', 16)} | {reply} | "
            f"{item['tactical_pass_rate']:.0%} | {item['mean_seconds']:.3f}s | "
            f"{item['p95_seconds']:.3f}s | {item['max_seconds']:.3f}s | "
            f"{'通过' if item['within_limit'] else '超时'} |"
        )
    lines.extend(
        [
            "",
            "## 分阶段延迟",
            "",
            "| 配置 | 阶段 | 平均延迟 | 最大延迟 | 平均评价局面 | 平均最大树深 | 平均波次数 |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for item in payload["profiles"]:
        for phase, phase_data in item["latency"].items():
            lines.append(
                f"| {item['profile']} | {phase} | "
                f"{phase_data['mean_seconds']:.3f}s | "
                f"{phase_data['max_seconds']:.3f}s | "
                f"{phase_data['mean_evaluated_boards']:.0f} | "
                f"{phase_data['mean_maximum_depth']:.1f} | "
                f"{phase_data['mean_simulation_waves']:.1f} |"
            )
    if payload["matchups"]:
        lines.extend(
            [
                "",
                "## 对战结果",
                "",
                "| 配置 | 对手 | 总局数 | PUCT胜 | 对手胜 | 和棋 | PUCT得分率 | 总耗时 |",
                "|---|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for item in payload["matchups"]:
            lines.append(
                f"| {item['profile']} | {item['opponent']} | {item['games']} | "
                f"{item['player_a_wins']} | {item['player_b_wins']} | "
                f"{item['draws']} | {item['player_a_score_rate']:.1%} | "
                f"{item['elapsed_seconds']:.1f}s |"
            )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate Probe-PUCT parameters")
    parser.add_argument("--config", default=None)
    parser.add_argument("--profiles", default="fast,balanced,no_reply,strong")
    parser.add_argument("--position-samples", type=int, default=2)
    parser.add_argument("--games-per-color", type=int, default=2)
    parser.add_argument("--parallel-games", type=int, default=4)
    parser.add_argument("--opponents", default="random,rule")
    parser.add_argument("--skip-match", action="store_true")
    parser.add_argument("--max-position-seconds", type=float, default=45.0)
    parser.add_argument("--seed", type=int, default=20260809)
    parser.add_argument("--json-output")
    parser.add_argument("--markdown-output")
    args = parser.parse_args()
    selected = [value.strip() for value in args.profiles.split(",") if value.strip()]
    unknown = sorted(set(selected) - set(PROFILES))
    if unknown:
        raise ValueError(f"unknown profiles: {unknown}")
    if args.position_samples <= 0 or args.games_per_color <= 0:
        raise ValueError("sample and game counts must be positive")
    if not math.isfinite(args.max_position_seconds) or args.max_position_seconds <= 0:
        raise ValueError("max-position-seconds must be finite and positive")
    config = load_config(args.config)
    evaluator = build_evaluator(config)
    n = int(config["game"]["board_size"])
    rng = np.random.default_rng(args.seed)
    phase_stones = {
        "opening": max(8, n // 2),
        "middle": max(24, n * 2),
        "late": min(n * n - 10, max(48, n * 4)),
    }
    positions = {
        phase: [
            _reachable_position(n, stones, rng)
            for _ in range(args.position_samples)
        ]
        for phase, stones in phase_stones.items()
    }
    # Warm kernels and pattern inference before timing the first profile.
    evaluator.evaluate_tensor(torch.zeros((1, n, n), dtype=torch.int8, device=evaluator.device))
    profile_results = [
        benchmark_profile(
            config,
            evaluator,
            profile,
            positions,
            max_position_seconds=args.max_position_seconds,
            seed=args.seed + index * 101,
        )
        for index, profile in enumerate(selected)
    ]
    matchups = []
    if not args.skip_match:
        opponents = [value.strip() for value in args.opponents.split(",") if value.strip()]
        if any(value not in ("random", "rule") for value in opponents):
            raise ValueError("benchmark opponents must be random or rule")
        for profile_index, profile in enumerate(selected):
            for opponent_index, opponent in enumerate(opponents):
                matchups.append(
                    matchup_profile(
                        config,
                        evaluator,
                        profile,
                        opponent,
                        games_per_color=args.games_per_color,
                        parallel_games=args.parallel_games,
                        seed=args.seed + 10_000 + profile_index * 101 + opponent_index,
                    )
                )
    payload = {
        "device": str(evaluator.device),
        "board_size": n,
        "max_position_seconds": args.max_position_seconds,
        "position_samples_per_phase": args.position_samples,
        "phase_stones": phase_stones,
        "profiles": profile_results,
        "matchups": matchups,
    }
    rendered = markdown_report(payload)
    print(rendered)
    if args.json_output:
        Path(args.json_output).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    if args.markdown_output:
        Path(args.markdown_output).write_text(rendered, encoding="utf-8")


if __name__ == "__main__":
    main()
