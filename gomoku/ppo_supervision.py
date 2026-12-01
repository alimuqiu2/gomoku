"""Search-teacher policies, self-play opponents, and random-replacement replay."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.distributions import Categorical

from .game import candidate_mask


class SupervisionBuffer:
    def __init__(self, capacity: int, board_size: int, seed: int) -> None:
        self.capacity = int(capacity)
        self.board_size = int(board_size)
        self.rng = np.random.default_rng(seed)
        self.size = 0
        self.boards = torch.empty(
            (self.capacity, self.board_size, self.board_size), dtype=torch.int8
        )
        self.players = torch.empty(self.capacity, dtype=torch.int8)
        self.last_moves = torch.empty((self.capacity, 2), dtype=torch.int16)
        self.targets = torch.empty(
            (self.capacity, self.board_size * self.board_size), dtype=torch.float16
        )

    def __len__(self) -> int:
        return self.size

    def add(
        self,
        boards: torch.Tensor | np.ndarray,
        players: torch.Tensor | np.ndarray,
        last_moves: torch.Tensor | np.ndarray,
        targets: torch.Tensor | np.ndarray,
    ) -> None:
        boards = torch.as_tensor(boards, dtype=torch.int8).cpu()
        players = torch.as_tensor(players, dtype=torch.int8).reshape(-1).cpu()
        last_moves = torch.as_tensor(last_moves, dtype=torch.int16).reshape(-1, 2).cpu()
        targets = torch.as_tensor(targets, dtype=torch.float16).cpu()
        count = len(boards)
        if count == 0:
            return
        append_count = min(count, self.capacity - self.size)
        if append_count:
            target_slice = slice(self.size, self.size + append_count)
            self.boards[target_slice] = boards[:append_count]
            self.players[target_slice] = players[:append_count]
            self.last_moves[target_slice] = last_moves[:append_count]
            self.targets[target_slice] = targets[:append_count]
            self.size += append_count
        remaining = count - append_count
        if remaining:
            # Full-buffer updates deliberately use independent random slots,
            # allowing repeated indices; this is random replacement, not FIFO.
            slots = torch.from_numpy(
                self.rng.integers(0, self.capacity, size=remaining, dtype=np.int64)
            )
            source = slice(append_count, count)
            self.boards[slots] = boards[source]
            self.players[slots] = players[source]
            self.last_moves[slots] = last_moves[source]
            self.targets[slots] = targets[source]

    def sample_indices(self, count: int) -> torch.Tensor:
        if self.size == 0:
            return torch.empty(0, dtype=torch.long)
        count = min(int(count), self.size)
        return torch.from_numpy(self.rng.permutation(self.size)[:count].copy())


def search_target_distribution(
    boards: torch.Tensor | np.ndarray,
    scores: torch.Tensor | np.ndarray,
    searched: torch.Tensor | np.ndarray,
    *,
    hardmax: bool,
    temperature: float,
    epsilon: float,
    candidate_radius: int,
    candidate_pooling: bool,
    fallback_moves: torch.Tensor | np.ndarray | None = None,
) -> torch.Tensor:
    boards_tensor = torch.as_tensor(boards, dtype=torch.int8)
    scores_tensor = torch.as_tensor(scores, dtype=torch.float32)
    searched_tensor = torch.as_tensor(searched, dtype=torch.bool)
    batch, n, _ = boards_tensor.shape
    target = torch.zeros((batch, n * n), dtype=torch.float32)
    valid_rows = searched_tensor.any(1)
    if hardmax:
        masked = scores_tensor.masked_fill(~searched_tensor, -torch.inf)
        maxima = masked.amax(1, keepdim=True)
        tied = searched_tensor & scores_tensor.eq(maxima)
        target[valid_rows] = tied[valid_rows].float()
    else:
        # Evaluator/search values are integer centi-scores.  Temperature is
        # defined in the original real-score units.
        logits = scores_tensor / (100.0 * max(float(temperature), 1.0e-12))
        logits = logits.masked_fill(~searched_tensor, -torch.inf)
        target[valid_rows] = torch.softmax(logits[valid_rows], dim=1)
    if fallback_moves is not None and (~valid_rows).any():
        moves = torch.as_tensor(fallback_moves, dtype=torch.long).reshape(-1, 2)
        rows = (~valid_rows).nonzero(as_tuple=True)[0]
        flat = moves[rows, 0] * n + moves[rows, 1]
        target[rows, flat] = 1.0
    if hardmax:
        target /= target.sum(1, keepdim=True).clamp_min(1.0)
    if epsilon > 0:
        candidates = candidate_mask(
            boards_tensor,
            candidate_radius,
            use_pooling=candidate_pooling,
        ).flatten(1)
        target += float(epsilon) * candidates.float()
    return target / target.sum(1, keepdim=True).clamp_min(1.0e-12)


class ModelPolicyOpponent:
    uses_last_moves = True

    def __init__(self, actor, extractor, device, batch_size: int, temperature: float = 1.0):
        self.actor = actor
        self.extractor = extractor
        self.device = torch.device(device)
        self.batch_size = int(batch_size)
        self.temperature = float(temperature)

    @torch.inference_mode()
    def select_moves(self, boards, players, last_moves=None):
        boards = torch.as_tensor(boards, dtype=torch.int8)
        players = torch.as_tensor(players, dtype=torch.int8).reshape(-1)
        if last_moves is None:
            last_moves = torch.full((len(boards), 2), -1, dtype=torch.long)
        else:
            last_moves = torch.as_tensor(last_moves, dtype=torch.long).reshape(-1, 2)
        results = []
        for start in range(0, len(boards), self.batch_size):
            stop = min(start + self.batch_size, len(boards))
            chunk = boards[start:stop].to(self.device)
            features = self.extractor(
                chunk,
                players[start:stop].to(self.device),
                last_moves[start:stop].to(self.device),
            ).float()
            logits = self.actor(features, chunk.eq(0)).float()
            distribution = Categorical(
                logits=logits / max(self.temperature, 1.0e-8)
            )
            results.append(distribution.sample().cpu())
        flat = torch.cat(results)
        n = boards.shape[-1]
        return torch.stack((flat // n, flat % n), dim=1).numpy()


class SearchPolicyOpponent:
    uses_last_moves = True

    def __init__(
        self,
        search_agent,
        *,
        hardmax: bool,
        temperature: float,
        minimum_temperature: float,
        candidate_radius: int,
        candidate_pooling: bool,
        supervision_buffer: SupervisionBuffer | None = None,
    ) -> None:
        self.search_agent = search_agent
        self.hardmax = bool(hardmax)
        self.temperature = float(temperature)
        self.minimum_temperature = float(minimum_temperature)
        self.candidate_radius = int(candidate_radius)
        self.candidate_pooling = bool(candidate_pooling)
        self.supervision_buffer = supervision_buffer

    def select_moves(self, boards, players, last_moves=None):
        deterministic, scores, masks = self.search_agent.select_moves_with_scores(
            boards, players
        )
        deterministic = np.asarray(deterministic, dtype=np.int64).reshape(-1, 2)
        action_distribution = search_target_distribution(
            boards,
            scores,
            masks,
            hardmax=self.hardmax,
            temperature=self.temperature,
            epsilon=0.0,
            candidate_radius=self.candidate_radius,
            candidate_pooling=self.candidate_pooling,
            fallback_moves=deterministic,
        )
        actions = torch.multinomial(action_distribution, 1).squeeze(1)
        n = np.asarray(boards).shape[-1]
        moves = torch.stack((actions // n, actions % n), dim=1)
        if self.supervision_buffer is not None:
            if last_moves is None:
                last_moves = np.full((len(moves), 2), -1, dtype=np.int64)
            # Replay represents the search argmax set, not the stochastic move
            # sampled for this game. Equal maxima therefore receive equal mass.
            hardmax_targets = search_target_distribution(
                boards,
                scores,
                masks,
                hardmax=True,
                temperature=1.0,
                epsilon=0.0,
                candidate_radius=self.candidate_radius,
                candidate_pooling=self.candidate_pooling,
                fallback_moves=deterministic,
            )
            self.supervision_buffer.add(
                boards, players, last_moves, hardmax_targets
            )
        return moves.numpy()


class SearchSupervisedModelOpponent:
    """Model opponent whose states are also labelled by a search teacher."""

    uses_last_moves = True

    def __init__(self, model_opponent, teacher) -> None:
        self.model_opponent = model_opponent
        self.teacher = teacher

    def select_moves(self, boards, players, last_moves=None):
        if last_moves is None:
            last_moves = np.full((len(boards), 2), -1, dtype=np.int64)
        if self.teacher is not None:
            self.teacher.observe(boards, players, last_moves)
        return self.model_opponent.select_moves(boards, players, last_moves)


class HybridOpeningOpponent:
    uses_last_moves = True

    def __init__(self, model_opponent, search_opponent, switch_stones: int = 20) -> None:
        self.model_opponent = model_opponent
        self.search_opponent = search_opponent
        self.switch_stones = int(switch_stones)

    def select_moves(self, boards, players, last_moves=None):
        boards_array = np.asarray(boards)
        players_array = np.asarray(players, dtype=np.int8).reshape(-1)
        if last_moves is None:
            last_moves = np.full((len(boards_array), 2), -1, dtype=np.int64)
        last_array = np.asarray(last_moves)
        use_model = np.count_nonzero(boards_array, axis=(1, 2)) < self.switch_stones
        output = np.empty((len(boards_array), 2), dtype=np.int64)
        for selector, opponent in ((use_model, self.model_opponent), (~use_model, self.search_opponent)):
            ids = np.flatnonzero(selector)
            if len(ids):
                output[ids] = opponent.select_moves(
                    boards_array[ids], players_array[ids], last_array[ids]
                )
        return output


@dataclass
class TeacherObservation:
    target_count: int
    targets: torch.Tensor | None = None


class ModelStateSearchTeacher:
    """Build search targets for model states, optionally storing them in replay."""

    def __init__(
        self,
        search_agent,
        buffer: SupervisionBuffer | None = None,
        *,
        hardmax: bool,
        temperature: float,
        minimum_temperature: float,
        epsilon: float,
        candidate_radius: int,
        candidate_pooling: bool,
    ) -> None:
        self.search_agent = search_agent
        self.buffer = buffer
        self.hardmax = bool(hardmax)
        self.temperature = float(temperature)
        self.minimum_temperature = float(minimum_temperature)
        self.epsilon = float(epsilon)
        self.candidate_radius = int(candidate_radius)
        self.candidate_pooling = bool(candidate_pooling)
        self._target_count = 0

    def consume_metrics(self) -> TeacherObservation:
        observation = TeacherObservation(target_count=self._target_count)
        self._target_count = 0
        return observation

    @torch.inference_mode()
    def observe(self, boards, players, last_moves):
        deterministic, scores, masks = self.search_agent.select_moves_with_scores(
            boards, players
        )
        targets = search_target_distribution(
            boards,
            scores,
            masks,
            hardmax=self.hardmax,
            temperature=self.temperature,
            epsilon=self.epsilon,
            candidate_radius=self.candidate_radius,
            candidate_pooling=self.candidate_pooling,
            fallback_moves=deterministic,
        )
        boards_tensor = torch.as_tensor(boards, dtype=torch.int8)
        players_tensor = torch.as_tensor(players, dtype=torch.int8)
        last_tensor = torch.as_tensor(last_moves, dtype=torch.long)
        if self.buffer is not None:
            self.buffer.add(boards_tensor, players_tensor, last_tensor, targets)
        observation = TeacherObservation(
            target_count=len(boards_tensor),
            targets=targets,
        )
        self._target_count += observation.target_count
        return observation
