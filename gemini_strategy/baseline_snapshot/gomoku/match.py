"""Parallel match simulation for single games and evaluation batches."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import torch

from .game import has_five
from .rules import analyze_black_moves


@dataclass
class MatchResult:
    games: int
    black_wins: int
    white_wins: int
    draws: int
    player_a_wins: int
    player_b_wins: int

    def as_dict(self) -> dict[str, float | int]:
        total = max(self.games, 1)
        decisive = max(self.black_wins + self.white_wins, 1)
        return {
            "games": self.games,
            "black_wins": self.black_wins,
            "white_wins": self.white_wins,
            "draws": self.draws,
            "black_win_rate": self.black_wins / total,
            "white_win_rate": self.white_wins / total,
            "draw_rate": self.draws / total,
            "black_decisive_win_rate": self.black_wins / decisive,
            "white_decisive_win_rate": self.white_wins / decisive,
            "player_a_wins": self.player_a_wins,
            "player_b_wins": self.player_b_wins,
            "player_a_score_rate": (self.player_a_wins + 0.5 * self.draws) / total,
            "player_b_score_rate": (self.player_b_wins + 0.5 * self.draws) / total,
        }


def _simulate_chunk(
    count: int,
    board_size: int,
    win_length: int,
    player_a,
    player_b,
    a_is_black: np.ndarray,
    forbidden_enabled: bool,
) -> tuple[np.ndarray, np.ndarray]:
    boards = np.zeros((count, board_size, board_size), dtype=np.int8)
    active = np.ones(count, dtype=bool)
    winners = np.zeros(count, dtype=np.int8)
    moves_played = np.zeros(count, dtype=np.int16)
    move_rows = np.full(count, -1, dtype=np.int64)
    move_cols = np.full(count, -1, dtype=np.int64)

    for ply in range(board_size * board_size):
        player = 1 if ply % 2 == 0 else 2
        active_indices = np.flatnonzero(active)
        if not len(active_indices):
            break
        agent_a_turn = a_is_black[active_indices] == (player == 1)
        for choose_a, agent in ((True, player_a), (False, player_b)):
            group = active_indices[agent_a_turn == choose_a]
            if not len(group):
                continue
            group_boards = boards[group]
            moves = agent.select_moves(group_boards, player)
            moves = np.asarray(moves, dtype=np.int64).reshape(-1, 2)
            for local, game_id in enumerate(group):
                row, col = moves[local]
                if row < 0 or boards[game_id, row, col] != 0:
                    legal = np.argwhere(boards[game_id] == 0)
                    if not len(legal):
                        active[game_id] = False
                        continue
                    row, col = legal[0]
                boards[game_id, row, col] = player
                move_rows[game_id] = row
                move_cols[game_id] = col
                moves_played[game_id] += 1

        turn_indices = np.flatnonzero(active)
        if not len(turn_indices):
            break
        current = torch.as_tensor(boards[turn_indices], dtype=torch.int8)
        if forbidden_enabled and player == 1:
            info = analyze_black_moves(
                current,
                torch.as_tensor(move_rows[turn_indices]),
                torch.as_tensor(move_cols[turn_indices]),
            )
            forbidden = info["forbidden"].cpu().numpy()
            forbidden_indices = turn_indices[forbidden]
            winners[forbidden_indices] = 2
            active[forbidden_indices] = False
            won = (info["exact_five"] & ~info["forbidden"]).cpu().numpy()
        else:
            won = has_five(current, player, win_length).cpu().numpy()
        won_indices = turn_indices[won & active[turn_indices]]
        winners[won_indices] = player
        active[won_indices] = False
        remaining = np.flatnonzero(active)
        if len(remaining):
            full = np.all(boards[remaining] != 0, axis=(1, 2))
            active[remaining[full]] = False
    return winners, a_is_black


def evaluate_matchup(
    player_a,
    player_b,
    games_per_color: int = 500,
    parallel_games: int = 64,
    board_size: int = 15,
    win_length: int = 5,
    forbidden_enabled: bool = False,
    progress: bool = False,
) -> MatchResult:
    """Play A-vs-B with each agent taking each color equally often."""
    total_games = 2 * int(games_per_color)
    # Interleave colors so every parallel chunk has comparable search work.
    assignments = np.tile(np.asarray([True, False], dtype=bool), games_per_color)
    winners_parts: list[np.ndarray] = []
    assignment_parts: list[np.ndarray] = []
    for start in range(0, total_games, parallel_games):
        chunk_assignments = assignments[start : start + parallel_games]
        winners, colors = _simulate_chunk(
            len(chunk_assignments),
            board_size,
            win_length,
            player_a,
            player_b,
            chunk_assignments,
            forbidden_enabled,
        )
        winners_parts.append(winners)
        assignment_parts.append(colors)
        if progress:
            completed = min(start + parallel_games, total_games)
            print(f"Completed {completed}/{total_games} games", flush=True)
    winners = np.concatenate(winners_parts)
    a_black = np.concatenate(assignment_parts)
    black_wins = int(np.sum(winners == 1))
    white_wins = int(np.sum(winners == 2))
    draws = int(np.sum(winners == 0))
    a_won = ((winners == 1) & a_black) | ((winners == 2) & ~a_black)
    b_won = ((winners == 2) & a_black) | ((winners == 1) & ~a_black)
    return MatchResult(
        games=total_games,
        black_wins=black_wins,
        white_wins=white_wins,
        draws=draws,
        player_a_wins=int(a_won.sum()),
        player_b_wins=int(b_won.sum()),
    )
