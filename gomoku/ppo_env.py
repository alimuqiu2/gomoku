"""Synchronous truncated Gomoku rollouts for search-opponent PPO."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch

from .evaluator import ParallelBoardEvaluator
from .game import has_five
from .rules import analyze_black_moves


@dataclass
class StepResult:
    rewards: torch.Tensor
    dones: torch.Tensor
    outcomes: torch.Tensor
    search_seconds: float
    completed_black: int
    black_wins: int
    black_losses: int
    black_draws: int
    completed_white: int
    white_wins: int
    white_losses: int
    white_draws: int
    mean_finished_length: float


@dataclass
class SelfPlayStepResult:
    dones: torch.Tensor
    parent_outcomes: torch.Tensor
    winners: torch.Tensor


class VectorizedGomokuPPOEnv:
    """One macro step is a learner move followed by one search reply."""

    def __init__(
        self,
        num_envs_per_color: int,
        board_size: int,
        win_length: int,
        opponent,
        evaluator: ParallelBoardEvaluator,
        forbidden_enabled: bool,
        value_limit: int = 100_000,
        terminal_win: float = 1.0,
        terminal_loss: float = -1.0,
        draw_reward: float = 0.0,
        use_potential_rewards: bool = True,
        initialize: bool = True,
    ) -> None:
        self.num_envs_per_color = int(num_envs_per_color)
        self.num_envs = 2 * self.num_envs_per_color
        self.board_size = int(board_size)
        self.win_length = int(win_length)
        self.opponent = opponent
        self.evaluator = evaluator
        self.device = evaluator.device
        self.forbidden_enabled = bool(forbidden_enabled)
        self.value_limit = float(value_limit)
        self.terminal_win = float(terminal_win)
        self.terminal_loss = float(terminal_loss)
        self.draw_reward = float(draw_reward)
        self.use_potential_rewards = bool(use_potential_rewards)
        self.boards = np.zeros(
            (self.num_envs, self.board_size, self.board_size), dtype=np.int8
        )
        self.learner_players = np.concatenate(
            (
                np.ones(self.num_envs_per_color, dtype=np.int8),
                np.full(self.num_envs_per_color, 2, dtype=np.int8),
            )
        )
        self.last_moves = np.full((self.num_envs, 2), -1, dtype=np.int64)
        self.plies = np.zeros(self.num_envs, dtype=np.int16)
        self.episodes = np.zeros(self.num_envs, dtype=np.int64)
        self.last_black_new_threes = np.zeros(self.num_envs, dtype=np.int8)
        self.last_black_new_fours = np.zeros(self.num_envs, dtype=np.int8)
        self.potentials = np.zeros(self.num_envs, dtype=np.float32)
        if initialize:
            self.reset_all()

    def state_dict(self) -> dict:
        return {
            "boards": self.boards,
            "last_moves": self.last_moves,
            "plies": self.plies,
            "episodes": self.episodes,
            "potentials": self.potentials,
            "last_black_new_threes": self.last_black_new_threes,
            "last_black_new_fours": self.last_black_new_fours,
        }

    def load_state_dict(self, state: dict) -> None:
        for name in (
            "boards",
            "last_moves",
            "plies",
            "episodes",
            "potentials",
            "last_black_new_threes",
            "last_black_new_fours",
        ):
            if name in state:
                target = getattr(self, name)
                value = np.asarray(state[name], dtype=target.dtype)
                if value.shape != target.shape:
                    raise ValueError(f"environment checkpoint shape mismatch for {name}")
                target[...] = value

    def snapshot(
        self, indices: np.ndarray | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if indices is None:
            indices = np.arange(self.num_envs)
        indices = np.asarray(indices, dtype=np.int64).reshape(-1)
        return (
            torch.from_numpy(self.boards[indices].copy()),
            torch.from_numpy(self.learner_players[indices].copy()),
            torch.from_numpy(self.last_moves[indices].copy()),
        )

    def reset_all(self) -> float:
        """Start one fresh episode per environment and return opening search time."""
        self.boards.fill(0)
        self.last_moves.fill(-1)
        self.plies.fill(0)
        self.last_black_new_threes.fill(0)
        self.last_black_new_fours.fill(0)
        self.potentials.fill(0.0)
        white_ids = np.arange(self.num_envs_per_color, self.num_envs)
        search_seconds = self._play_opponent_openings(white_ids)
        if self.use_potential_rewards:
            self.potentials[:] = self._potential(np.arange(self.num_envs))
        return search_seconds

    def _potential(self, indices: np.ndarray) -> np.ndarray:
        if not len(indices):
            return np.empty(0, dtype=np.float32)
        if not self.use_potential_rewards:
            return np.zeros(len(indices), dtype=np.float32)
        boards = torch.as_tensor(self.boards[indices], dtype=torch.int8, device=self.device)
        values = self.evaluator.evaluate_tensor(boards).float() / self.value_limit
        signs = torch.as_tensor(
            np.where(self.learner_players[indices] == 1, 1.0, -1.0),
            dtype=torch.float32,
            device=self.device,
        )
        return (values * signs).cpu().numpy().astype(np.float32)

    def _select_opponent(self, indices: np.ndarray) -> tuple[np.ndarray, float]:
        if not len(indices):
            return np.empty((0, 2), dtype=np.int64), 0.0
        players = 3 - self.learner_players[indices]
        started = time.perf_counter()
        if getattr(self.opponent, "uses_last_moves", False):
            moves = self.opponent.select_moves(
                self.boards[indices], players, self.last_moves[indices]
            )
        else:
            moves = self.opponent.select_moves(self.boards[indices], players)
        elapsed = time.perf_counter() - started
        return np.asarray(moves, dtype=np.int64).reshape(-1, 2), elapsed

    def _play_opponent_openings(self, indices: np.ndarray) -> float:
        if not len(indices):
            return 0.0
        moves, elapsed = self._select_opponent(indices)
        for local, env_id in enumerate(indices):
            row, col = (int(moves[local, 0]), int(moves[local, 1]))
            if row < 0 or self.boards[env_id, row, col] != 0:
                row = col = self.board_size // 2
            self.boards[env_id, row, col] = 1
            self.last_moves[env_id] = (row, col)
            self.plies[env_id] = 1
        return elapsed

    def _resolve_moves(
        self,
        indices: np.ndarray,
        players: np.ndarray,
        rows: np.ndarray,
        cols: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return won, forbidden and draw flags after already-applied moves."""
        count = len(indices)
        won = np.zeros(count, dtype=bool)
        forbidden = np.zeros(count, dtype=bool)
        if not count:
            return won, forbidden, won.copy()
        boards = torch.as_tensor(self.boards[indices], dtype=torch.int8, device=self.device)
        black = players == 1
        white = ~black
        if np.any(black):
            black_local = np.flatnonzero(black)
            black_boards = boards[torch.as_tensor(black_local, device=self.device)]
            if self.forbidden_enabled:
                info = analyze_black_moves(
                    black_boards,
                    torch.as_tensor(rows[black_local], device=self.device),
                    torch.as_tensor(cols[black_local], device=self.device),
                )
                forbidden[black_local] = info["forbidden"].cpu().numpy()
                won[black_local] = (
                    info["exact_five"] & ~info["forbidden"]
                ).cpu().numpy()
                self.last_black_new_threes[indices[black_local]] = (
                    info["new_threes"].clamp_max(127).to(torch.int8).cpu().numpy()
                )
                self.last_black_new_fours[indices[black_local]] = (
                    info["new_fours"].clamp_max(127).to(torch.int8).cpu().numpy()
                )
            else:
                won[black_local] = has_five(
                    black_boards, 1, self.win_length
                ).cpu().numpy()
        if np.any(white):
            white_local = np.flatnonzero(white)
            won[white_local] = has_five(
                boards[torch.as_tensor(white_local, device=self.device)],
                2,
                self.win_length,
            ).cpu().numpy()
        draw = np.all(self.boards[indices] != 0, axis=(1, 2)) & ~won & ~forbidden
        return won, forbidden, draw

    def step(
        self,
        actions: torch.Tensor | np.ndarray,
        indices: np.ndarray | None = None,
    ) -> StepResult:
        """Advance only active environments; terminal environments are not reset."""
        if indices is None:
            indices = np.arange(self.num_envs)
        ids = np.asarray(indices, dtype=np.int64).reshape(-1)
        actions_np = np.asarray(actions, dtype=np.int64).reshape(-1)
        if len(actions_np) != len(ids):
            raise ValueError("actions must contain one flat action per active environment")
        if not len(ids):
            raise ValueError("step requires at least one active environment")
        rows = actions_np // self.board_size
        cols = actions_np % self.board_size
        if np.any(self.boards[ids, rows, cols] != 0):
            raise ValueError("PPO actor selected an occupied cell")

        current_potential = self.potentials[ids].copy()
        active_players = self.learner_players[ids]
        self.boards[ids, rows, cols] = active_players
        self.last_moves[ids] = np.stack((rows, cols), axis=1)
        self.plies[ids] += 1
        learner_won, learner_forbidden, draw = self._resolve_moves(
            ids, active_players, rows, cols
        )
        done = learner_won | learner_forbidden | draw
        outcomes = np.full(len(ids), self.draw_reward, dtype=np.float32)
        outcomes[learner_won] = self.terminal_win
        outcomes[learner_forbidden] = self.terminal_loss

        search_seconds = 0.0
        pending_local = np.flatnonzero(~done)
        pending_ids = ids[pending_local]
        if len(pending_ids):
            opponent_moves, elapsed = self._select_opponent(pending_ids)
            search_seconds += elapsed
            opp_rows = opponent_moves[:, 0].astype(np.int64)
            opp_cols = opponent_moves[:, 1].astype(np.int64)
            for local, env_id in enumerate(pending_ids):
                row, col = int(opp_rows[local]), int(opp_cols[local])
                if row < 0 or self.boards[env_id, row, col] != 0:
                    legal = np.argwhere(self.boards[env_id] == 0)
                    if not len(legal):
                        continue
                    row, col = (int(legal[0, 0]), int(legal[0, 1]))
                    opp_rows[local], opp_cols[local] = row, col
                self.boards[env_id, row, col] = 3 - self.learner_players[env_id]
                self.last_moves[env_id] = (row, col)
                self.plies[env_id] += 1
            opponent_players = 3 - self.learner_players[pending_ids]
            opponent_won, opponent_forbidden, opponent_draw = self._resolve_moves(
                pending_ids, opponent_players, opp_rows, opp_cols
            )
            finished = opponent_won | opponent_forbidden | opponent_draw
            finished_local = pending_local[finished]
            done[finished_local] = True
            outcomes[pending_local[opponent_won]] = self.terminal_loss
            outcomes[pending_local[opponent_forbidden]] = self.terminal_win
            draw[pending_local[opponent_draw]] = True

        next_potential = np.zeros(len(ids), dtype=np.float32)
        continuing_local = np.flatnonzero(~done)
        continuing_ids = ids[continuing_local]
        next_potential[continuing_local] = self._potential(continuing_ids)
        rewards = np.where(done, outcomes - current_potential, next_potential - current_potential)
        finished_lengths = self.plies[ids[done]].astype(np.float32)

        black_group = active_players == 1
        white_group = ~black_group
        completed_black = int(np.sum(done & black_group))
        completed_white = int(np.sum(done & white_group))
        black_wins = int(np.sum(done & black_group & (outcomes > 0)))
        white_wins = int(np.sum(done & white_group & (outcomes > 0)))
        black_losses = int(np.sum(done & black_group & (outcomes < 0)))
        white_losses = int(np.sum(done & white_group & (outcomes < 0)))
        black_draws = completed_black - black_wins - black_losses
        white_draws = completed_white - white_wins - white_losses

        self.episodes[ids[done]] += 1
        self.potentials[continuing_ids] = next_potential[continuing_local]

        return StepResult(
            rewards=torch.from_numpy(rewards.astype(np.float32)),
            dones=torch.from_numpy(done),
            outcomes=torch.from_numpy(outcomes),
            search_seconds=search_seconds,
            completed_black=completed_black,
            black_wins=black_wins,
            black_losses=black_losses,
            black_draws=black_draws,
            completed_white=completed_white,
            white_wins=white_wins,
            white_losses=white_losses,
            white_draws=white_draws,
            mean_finished_length=(float(finished_lengths.mean()) if len(finished_lengths) else 0.0),
        )


class VectorizedGomokuSelfPlayEnv:
    """Ply-level environment used when both self-play color chains are learners."""

    def __init__(
        self,
        num_envs: int,
        board_size: int,
        win_length: int,
        evaluator: ParallelBoardEvaluator,
        forbidden_enabled: bool,
    ) -> None:
        self.num_envs = int(num_envs)
        self.board_size = int(board_size)
        self.win_length = int(win_length)
        self.evaluator = evaluator
        self.device = evaluator.device
        self.forbidden_enabled = bool(forbidden_enabled)
        self.boards = np.zeros(
            (self.num_envs, self.board_size, self.board_size), dtype=np.int8
        )
        self.current_players = np.ones(self.num_envs, dtype=np.int8)
        self.last_moves = np.full((self.num_envs, 2), -1, dtype=np.int64)
        self.plies = np.zeros(self.num_envs, dtype=np.int16)

    def reset_all(self) -> None:
        self.boards.fill(0)
        self.current_players.fill(1)
        self.last_moves.fill(-1)
        self.plies.fill(0)

    def snapshot(
        self, indices: np.ndarray
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ids = np.asarray(indices, dtype=np.int64).reshape(-1)
        return (
            torch.from_numpy(self.boards[ids].copy()),
            torch.from_numpy(self.current_players[ids].copy()),
            torch.from_numpy(self.last_moves[ids].copy()),
        )

    def potential(
        self, indices: np.ndarray, players: np.ndarray, value_limit: float
    ) -> np.ndarray:
        if not len(indices):
            return np.empty(0, dtype=np.float32)
        boards = torch.as_tensor(
            self.boards[indices], dtype=torch.int8, device=self.device
        )
        values = self.evaluator.evaluate_tensor(boards).float() / float(value_limit)
        signs = torch.as_tensor(
            np.where(np.asarray(players) == 1, 1.0, -1.0),
            dtype=torch.float32,
            device=self.device,
        )
        return (values * signs).cpu().numpy().astype(np.float32)

    def step(
        self, actions: torch.Tensor | np.ndarray, indices: np.ndarray
    ) -> SelfPlayStepResult:
        ids = np.asarray(indices, dtype=np.int64).reshape(-1)
        actions_np = np.asarray(actions, dtype=np.int64).reshape(-1)
        rows = actions_np // self.board_size
        cols = actions_np % self.board_size
        if np.any(self.boards[ids, rows, cols] != 0):
            raise ValueError("self-play Actor selected an occupied cell")
        players = self.current_players[ids].copy()
        self.boards[ids, rows, cols] = players
        self.last_moves[ids] = np.stack((rows, cols), axis=1)
        self.plies[ids] += 1
        boards = torch.as_tensor(
            self.boards[ids], dtype=torch.int8, device=self.device
        )
        won = np.zeros(len(ids), dtype=bool)
        forbidden = np.zeros(len(ids), dtype=bool)
        black = players == 1
        if np.any(black):
            local = np.flatnonzero(black)
            selected = torch.as_tensor(local, device=self.device)
            if self.forbidden_enabled:
                info = analyze_black_moves(
                    boards[selected],
                    torch.as_tensor(rows[local], device=self.device),
                    torch.as_tensor(cols[local], device=self.device),
                )
                forbidden[local] = info["forbidden"].cpu().numpy()
                won[local] = (info["exact_five"] & ~info["forbidden"]).cpu().numpy()
            else:
                won[local] = has_five(
                    boards[selected], 1, self.win_length
                ).cpu().numpy()
        white = players == 2
        if np.any(white):
            local = np.flatnonzero(white)
            won[local] = has_five(
                boards[torch.as_tensor(local, device=self.device)],
                2,
                self.win_length,
            ).cpu().numpy()
        draw = np.all(self.boards[ids] != 0, axis=(1, 2)) & ~won & ~forbidden
        done = won | forbidden | draw
        outcomes = np.zeros(len(ids), dtype=np.float32)
        outcomes[won] = 1.0
        outcomes[forbidden] = -1.0
        winners = np.zeros(len(ids), dtype=np.int8)
        winners[won] = players[won]
        winners[forbidden] = 3 - players[forbidden]
        continuing = ~done
        self.current_players[ids[continuing]] = 3 - players[continuing]
        return SelfPlayStepResult(
            dones=torch.from_numpy(done),
            parent_outcomes=torch.from_numpy(outcomes),
            winners=torch.from_numpy(winners),
        )
