"""Serial reference and batched PyTorch implementations of getv1/getv."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .patterns import (
    INITIAL_SCORES,
    encode_pattern,
    load_pattern_checkpoint,
    pattern_is_valuable,
)


SelectionPolicy = Literal["min_valuable", "min_legal", "cpp_open_max"]


@dataclass(frozen=True)
class LineLayout:
    indices: torch.Tensor
    valid: torch.Tensor

    @property
    def number_of_lines(self) -> int:
        return int(self.indices.shape[0])


@lru_cache(maxsize=16)
def _line_layout_cpu(board_size: int) -> LineLayout:
    """Build all horizontal, vertical and diagonal line indices once."""
    n = int(board_size)
    if n < 5:
        raise ValueError("board_size must be at least 5")
    lines: list[list[int]] = []

    for row in range(n):
        lines.append([row * n + col for col in range(n)])
    for col in range(n):
        lines.append([row * n + col for row in range(n)])

    main_starts = [(0, col) for col in range(n)] + [
        (row, 0) for row in range(1, n)
    ]
    for start_row, start_col in main_starts:
        row, col = start_row, start_col
        line: list[int] = []
        while row < n and col < n:
            line.append(row * n + col)
            row += 1
            col += 1
        lines.append(line)

    anti_starts = [(0, col) for col in range(n)] + [
        (row, n - 1) for row in range(1, n)
    ]
    for start_row, start_col in anti_starts:
        row, col = start_row, start_col
        line = []
        while row < n and col >= 0:
            line.append(row * n + col)
            row += 1
            col -= 1
        lines.append(line)

    expected = 6 * n - 2
    if len(lines) != expected:
        raise AssertionError(f"Expected {expected} lines, got {len(lines)}")

    indices = torch.zeros((expected, n), dtype=torch.long)
    valid = torch.zeros((expected, n), dtype=torch.bool)
    for line_id, line in enumerate(lines):
        length = len(line)
        indices[line_id, :length] = torch.tensor(line, dtype=torch.long)
        valid[line_id, :length] = True
    return LineLayout(indices=indices, valid=valid)


class WindowPatternCNN(nn.Module):
    """A strict Conv1d conversion of the fitted compact pattern MLP."""

    def __init__(self, checkpoint: str | Path, device: torch.device) -> None:
        super().__init__()
        model, max_rank, score_levels = load_pattern_checkpoint(checkpoint, device)
        self.max_rank = max_rank
        self.score_levels = score_levels
        self.max_score = int(round(score_levels[max_rank] * 100))
        self.negative_slope = model.negative_slope
        hidden1 = model.fc1.out_features
        hidden2 = model.fc2.out_features
        self.register_buffer("weight1", model.fc1.weight.detach().reshape(hidden1, 1, 6))
        self.register_buffer("bias1", model.fc1.bias.detach())
        self.register_buffer(
            "weight2", model.fc2.weight.detach().reshape(hidden2, hidden1, 1)
        )
        self.register_buffer("bias2", model.fc2.bias.detach())
        self.register_buffer("weight3", model.fc3.weight.detach().reshape(1, hidden2, 1))
        self.register_buffer("bias3", model.fc3.bias.detach())
        self.register_buffer(
            "score_level_centi",
            torch.tensor(
                [round(score * 100) for score in score_levels],
                dtype=torch.int64,
                device=device,
            ),
        )

    def ranks(self, lines: torch.Tensor) -> torch.Tensor:
        """Classify all six-cell windows into exact integer score ranks."""
        x = F.conv1d(lines, self.weight1, self.bias1)
        x = F.leaky_relu(x, negative_slope=self.negative_slope)
        x = F.conv1d(x, self.weight2, self.bias2)
        x = F.leaky_relu(x, negative_slope=self.negative_slope)
        x = F.conv1d(x, self.weight3, self.bias3).squeeze(1)
        return torch.floor(x.clamp(0.0, float(self.max_rank)) + 0.5).long()

    def forward(self, lines: torch.Tensor) -> torch.Tensor:
        """Score all six-cell windows in lines shaped (items, 1, length)."""
        return self.score_level_centi[self.ranks(lines)]


def _normalize_boards(
    boards: np.ndarray | torch.Tensor | list,
) -> tuple[torch.Tensor, bool, bool, torch.device | None]:
    is_numpy = isinstance(boards, np.ndarray)
    original_device = boards.device if isinstance(boards, torch.Tensor) else None
    tensor = boards if isinstance(boards, torch.Tensor) else torch.as_tensor(boards)
    single = tensor.ndim == 2
    if tensor.ndim == 2:
        tensor = tensor.unsqueeze(0)
    elif tensor.ndim == 4:
        if tensor.shape[1] != 1:
            raise ValueError("Four-dimensional boards must have one channel")
        tensor = tensor[:, 0]
    elif tensor.ndim != 3:
        raise ValueError(
            "Boards must have shape (N,N), (B,N,N), or (B,1,N,N)"
        )
    if tensor.shape[-1] != tensor.shape[-2]:
        raise ValueError("Boards must be square")
    if tensor.shape[-1] < 5:
        raise ValueError("Board size must be at least 5")
    if tensor.numel() and not bool(((tensor >= 0) & (tensor <= 2)).all()):
        raise ValueError("Board values must be 0, 1, or 2")
    return tensor.to(torch.int8), single, is_numpy, original_device


def _restore_result(
    value: torch.Tensor,
    single: bool,
    is_numpy: bool,
    original_device: torch.device | None,
):
    value = value.detach()
    if single:
        return value.reshape(-1)[0].cpu().item()
    if is_numpy:
        return value.cpu().numpy()
    if original_device is not None:
        return value.to(original_device)
    return value


class ParallelBoardEvaluator(nn.Module):
    """Batched implementation of the final rule-gated getv1 algorithm."""

    def __init__(
        self,
        checkpoint: str | Path = "fake_cnn/pattern_net.pt",
        device: str | torch.device | None = None,
        defense_weight: float = 1.0,
        bonus_coefficient: float = 1.0,
        selection_policy: SelectionPolicy = "min_valuable",
        inference_batch_size: int = 4096,
        black_value_weight: float = 1.0,
        value_limit: int = 100_000,
    ) -> None:
        super().__init__()
        if device is None or str(device) == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        if not math.isclose(float(defense_weight), 1.0):
            raise ValueError("defense_weight must be 1.0 for symmetric integer evaluation")
        self.defense_weight = 1.0
        self.black_value_weight = float(black_value_weight)
        if self.black_value_weight <= 0:
            raise ValueError("black_value_weight must be positive")
        self.value_limit = int(value_limit)
        self.bonus_coefficient = float(bonus_coefficient)
        if not math.isclose(self.bonus_coefficient, 1.0):
            raise NotImplementedError(
                "Bonus coefficients other than 1.0 are reserved for a later ablation"
            )
        if selection_policy not in {"min_valuable", "min_legal", "cpp_open_max"}:
            raise ValueError(f"Unknown selection policy: {selection_policy}")
        self.selection_policy: SelectionPolicy = selection_policy
        self.inference_batch_size = int(inference_batch_size)
        self.window_cnn = WindowPatternCNN(checkpoint, self.device)
        self.to(self.device)

    def _layout(self, board_size: int) -> LineLayout:
        layout = _line_layout_cpu(board_size)
        return LineLayout(
            indices=layout.indices.to(self.device),
            valid=layout.valid.to(self.device),
        )

    @staticmethod
    def _pack_runs(
        own: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pack maximal runs into at most ceil(N/2) left-to-right slots."""
        batch, line_count, n = own.shape
        max_runs = (n + 1) // 2
        previous = F.pad(own[..., :-1], (1, 0), value=False)
        following = F.pad(own[..., 1:], (0, 1), value=False)
        start_mask = own & ~previous
        end_mask = own & ~following
        start_slot = start_mask.long().cumsum(-1) - 1
        end_slot = end_mask.long().cumsum(-1) - 1
        positions = torch.arange(n, device=own.device).view(1, 1, n)

        packed_start = torch.zeros(
            (batch, line_count, max_runs), dtype=torch.long, device=own.device
        )
        packed_end = torch.zeros_like(packed_start)
        packed_start.scatter_add_(
            -1,
            start_slot.clamp(0, max_runs - 1),
            torch.where(start_mask, positions, 0),
        )
        packed_end.scatter_add_(
            -1,
            end_slot.clamp(0, max_runs - 1),
            torch.where(end_mask, positions, 0),
        )
        number_of_runs = start_mask.sum(-1)
        slot = torch.arange(max_runs, device=own.device).view(1, 1, max_runs)
        run_valid = slot < number_of_runs.unsqueeze(-1)
        run_length = torch.where(
            run_valid, packed_end - packed_start + 1, torch.zeros_like(packed_start)
        )
        return packed_start, run_length, run_valid

    def _window_features(
        self,
        encoded: torch.Tensor,
        own: torch.Tensor,
        blocked: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, line_count, n = encoded.shape
        encoded_pad = F.pad(encoded, (1, 1), value=-1.0)
        window_score = self.window_cnn(
            encoded_pad.reshape(batch * line_count, 1, n + 2)
        ).reshape(batch, line_count, n - 3)

        own_windows = F.pad(own, (1, 1), value=False).unfold(-1, 6, 1)
        blocked_windows = F.pad(blocked, (1, 1), value=True).unfold(-1, 6, 1)
        own_count = own_windows.sum(-1)
        blocked_count = blocked_windows.sum(-1)
        internal_blocked = blocked_windows[..., 1:5].any(-1)
        window_legal = ~internal_blocked
        window_valuable = (
            (own_count >= 2) & (blocked_count <= 1) & ~internal_blocked
        )
        window_open = (~own_windows[..., 0]) & (~blocked_windows[..., 0])
        window_open &= (~own_windows[..., 5]) & (~blocked_windows[..., 5])
        return window_score, window_legal, window_valuable, window_open

    def _score_runs(
        self,
        own: torch.Tensor,
        run_start: torch.Tensor,
        run_length: torch.Tensor,
        run_valid: torch.Tensor,
        window_score: torch.Tensor,
        window_legal: torch.Tensor,
        window_valuable: torch.Tensor,
        window_open: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, line_count, n = own.shape
        max_runs = run_start.shape[-1]
        window_count = window_score.shape[-1]
        offsets = torch.arange(6, device=own.device).view(1, 1, 1, 6)
        first_start = run_start + run_length - 6
        candidate_start = first_start.unsqueeze(-1) + offsets
        candidate_count = (7 - run_length).clamp(0, 6)
        candidate_q = candidate_start + 1
        candidate_exists = offsets < candidate_count.unsqueeze(-1)
        candidate_exists &= run_valid.unsqueeze(-1) & (run_length < 5).unsqueeze(-1)
        candidate_exists &= (candidate_q >= 0) & (candidate_q < window_count)
        gather_index = candidate_q.clamp(0, window_count - 1)

        def gather_windows(source: torch.Tensor) -> torch.Tensor:
            expanded = source.unsqueeze(2).expand(batch, line_count, max_runs, -1)
            return torch.gather(expanded, -1, gather_index)

        candidate_score = gather_windows(window_score)
        candidate_legal = candidate_exists & gather_windows(window_legal)
        candidate_valuable = candidate_exists & gather_windows(window_valuable)
        candidate_open = candidate_exists & gather_windows(window_open)
        effective_score = torch.where(
            candidate_valuable, candidate_score, torch.zeros_like(candidate_score)
        )
        score_max = torch.iinfo(candidate_score.dtype).max
        score_min = torch.iinfo(candidate_score.dtype).min

        if self.selection_policy == "min_valuable":
            selectable = candidate_valuable
            values = candidate_score.masked_fill(~selectable, score_max)
            selected_value, selected_index = values.min(-1)
            has_selected = selectable.any(-1)
        elif self.selection_policy == "min_legal":
            selectable = candidate_legal
            values = effective_score.masked_fill(~selectable, score_max)
            selected_value, selected_index = values.min(-1)
            has_selected = selectable.any(-1)
        else:
            legal_values_for_min = effective_score.masked_fill(
                ~candidate_legal, score_max
            )
            legal_values_for_max = effective_score.masked_fill(
                ~candidate_legal, score_min
            )
            min_value, min_index = legal_values_for_min.min(-1)
            max_value, max_index = legal_values_for_max.max(-1)
            use_max = (candidate_legal & candidate_open).any(-1)
            selected_value = torch.where(use_max, max_value, min_value)
            selected_index = torch.where(use_max, max_index, min_index)
            has_selected = candidate_legal.any(-1)

        has_legal = candidate_legal.any(-1)
        leftmost_legal = candidate_legal.long().argmax(-1)
        selected_index = torch.where(has_selected, selected_index, leftmost_legal)
        selected_start = torch.gather(
            candidate_start, -1, selected_index.unsqueeze(-1)
        ).squeeze(-1)

        winning = run_valid & (run_length >= 5)
        run_score = torch.where(
            winning,
            torch.full_like(selected_value, self.window_cnn.max_score),
            torch.where(has_selected, selected_value, torch.zeros_like(selected_value)),
        )
        run_score = torch.where(run_valid, run_score, torch.zeros_like(run_score))

        positions = torch.arange(n, device=own.device).view(1, 1, 1, n)
        run_cells = (
            (positions >= run_start.unsqueeze(-1))
            & (positions < (run_start + run_length).unsqueeze(-1))
            & run_valid.unsqueeze(-1)
        )
        selected_window_cells = (
            (positions >= selected_start.unsqueeze(-1))
            & (positions < selected_start.unsqueeze(-1) + 6)
        )
        selected_own_cells = selected_window_cells & own.unsqueeze(2)
        mark_directly = winning | ~has_legal
        mark_cells = torch.where(
            mark_directly.unsqueeze(-1), run_cells, selected_own_cells
        )
        return run_score, run_cells, mark_cells, has_legal

    @staticmethod
    def _priority_reduce(
        run_start: torch.Tensor,
        run_length: torch.Tensor,
        run_valid: torch.Tensor,
        run_score: torch.Tensor,
        run_cells: torch.Tensor,
        mark_cells: torch.Tensor,
    ) -> torch.Tensor:
        batch, line_count, max_runs = run_start.shape
        n = run_cells.shape[-1]
        priority = torch.where(
            run_valid,
            (n - run_length) * (n + 1) + run_start,
            torch.full_like(run_start, torch.iinfo(torch.long).max),
        )
        order = torch.argsort(priority, dim=-1, stable=True)
        ordered_valid = torch.gather(run_valid, -1, order)
        ordered_score = torch.gather(run_score, -1, order)
        ordered_runs = torch.gather(
            run_cells, 2, order.unsqueeze(-1).expand(-1, -1, -1, n)
        )
        ordered_marks = torch.gather(
            mark_cells, 2, order.unsqueeze(-1).expand(-1, -1, -1, n)
        )

        visited = torch.zeros((batch, line_count, n), dtype=torch.bool, device=run_start.device)
        line_score = torch.zeros(
            (batch, line_count), dtype=run_score.dtype, device=run_start.device
        )
        # This is the only sequential dependency. Every batch item and line is parallel.
        for slot in range(max_runs):
            current_run = ordered_runs[:, :, slot]
            fully_visited = ((~current_run) | visited).all(-1)
            accepted = ordered_valid[:, :, slot] & ~fully_visited
            line_score += torch.where(
                accepted, ordered_score[:, :, slot], torch.zeros_like(line_score)
            )
            visited |= accepted.unsqueeze(-1) & ordered_marks[:, :, slot]
        return line_score.sum(-1)

    def _getv1_chunk(self, boards: torch.Tensor, player: int) -> torch.Tensor:
        if player not in (1, 2):
            raise ValueError("player must be 1 or 2")
        batch, n, _ = boards.shape
        layout = self._layout(n)
        flat = boards.reshape(batch, n * n)
        lines = flat[:, layout.indices]
        valid = layout.valid.unsqueeze(0)
        own = valid & (lines == player)
        blocked = ~valid | ((lines != 0) & (lines != player))
        encoded = torch.where(
            own,
            torch.ones_like(lines, dtype=torch.float32),
            torch.where(
                blocked,
                -torch.ones_like(lines, dtype=torch.float32),
                torch.zeros_like(lines, dtype=torch.float32),
            ),
        )
        window_data = self._window_features(encoded, own, blocked)
        run_start, run_length, run_valid = self._pack_runs(own)
        run_score, run_cells, mark_cells, _ = self._score_runs(
            own,
            run_start,
            run_length,
            run_valid,
            *window_data,
        )
        return self._priority_reduce(
            run_start,
            run_length,
            run_valid,
            run_score,
            run_cells,
            mark_cells,
        ).clamp_max(self.value_limit)

    @torch.inference_mode()
    def getv1_tensor(self, boards: torch.Tensor, player: int) -> torch.Tensor:
        boards, _, _, _ = _normalize_boards(boards)
        boards = boards.to(self.device)
        outputs = []
        for start in range(0, boards.shape[0], self.inference_batch_size):
            outputs.append(self._getv1_chunk(boards[start : start + self.inference_batch_size], player))
        return (
            torch.cat(outputs)
            if outputs
            else torch.empty(0, dtype=torch.int64, device=self.device)
        )

    @torch.inference_mode()
    def evaluate_tensor(self, boards: torch.Tensor) -> torch.Tensor:
        boards, _, _, _ = _normalize_boards(boards)
        boards = boards.to(self.device)
        outputs = []
        for start in range(0, boards.shape[0], self.inference_batch_size):
            chunk = boards[start : start + self.inference_batch_size]
            black = self._getv1_chunk(chunk, 1)
            white = self._getv1_chunk(chunk, 2)
            weighted_black = torch.round(
                black.to(torch.float64) * self.black_value_weight
            ).to(torch.int64)
            outputs.append((weighted_black - white).clamp(-self.value_limit, self.value_limit))
        return (
            torch.cat(outputs)
            if outputs
            else torch.empty(0, dtype=torch.int64, device=self.device)
        )

    def getv1(self, boards, player: int):
        tensor, single, is_numpy, original_device = _normalize_boards(boards)
        value = self.getv1_tensor(tensor, player)
        return _restore_result(value, single, is_numpy, original_device)

    def getv(self, boards):
        tensor, single, is_numpy, original_device = _normalize_boards(boards)
        value = self.evaluate_tensor(tensor)
        return _restore_result(value, single, is_numpy, original_device)

    forward = evaluate_tensor


class SerialBoardEvaluator:
    """Readable reference implementation of the same settled semantics."""

    def __init__(
        self,
        checkpoint: str | Path = "fake_cnn/pattern_net.pt",
        defense_weight: float = 1.0,
        selection_policy: SelectionPolicy = "min_valuable",
        black_value_weight: float = 1.0,
        value_limit: int = 100_000,
    ) -> None:
        if not math.isclose(float(defense_weight), 1.0):
            raise ValueError("defense_weight must be 1.0 for symmetric integer evaluation")
        self.defense_weight = 1.0
        self.black_value_weight = float(black_value_weight)
        self.value_limit = int(value_limit)
        self.selection_policy = selection_policy
        model, max_rank, score_levels = load_pattern_checkpoint(checkpoint, "cpu")
        self.max_rank = max_rank
        self.max_score = int(round(score_levels[max_rank] * 100))
        patterns = ["".join(values) for values in itertools.product("012", repeat=6)]
        inputs = torch.tensor([encode_pattern(pattern) for pattern in patterns])
        with torch.inference_mode():
            ranks = torch.floor(model(inputs).clamp(0, max_rank) + 0.5).long().squeeze(1)
            levels = torch.tensor(
                [round(score * 100) for score in score_levels], dtype=torch.int64
            )
            values = levels[ranks]
        self.score_lookup = dict(zip(patterns, values.tolist()))

    def _score_line(self, line: np.ndarray, valid_length: int, player: int) -> int:
        values = line[:valid_length]
        own = values == player
        runs: list[tuple[int, int]] = []
        index = 0
        while index < valid_length:
            if not own[index]:
                index += 1
                continue
            end = index + 1
            while end < valid_length and own[end]:
                end += 1
            runs.append((index, end - index))
            index = end
        runs.sort(key=lambda item: (-item[1], item[0]))
        visited = np.zeros(valid_length, dtype=bool)
        total = 0
        for start, length in runs:
            if visited[start : start + length].all():
                continue
            if length >= 5:
                total += self.max_score
                visited[start : start + length] = True
                continue
            candidates: list[tuple[int, int, bool, bool]] = []
            for window_start in range(start + length - 6, start + 1):
                chars: list[str] = []
                for position in range(window_start, window_start + 6):
                    if position < 0 or position >= valid_length:
                        chars.append("2")
                    elif values[position] == player:
                        chars.append("1")
                    elif values[position] == 0:
                        chars.append("0")
                    else:
                        chars.append("2")
                pattern = "".join(chars)
                legal = "2" not in pattern[1:5]
                valuable = pattern_is_valuable(pattern)
                score = self.score_lookup[pattern] if valuable else 0
                candidates.append((window_start, score, legal, valuable))

            legal_candidates = [candidate for candidate in candidates if candidate[2]]
            valuable_candidates = [candidate for candidate in candidates if candidate[3]]
            if self.selection_policy == "min_valuable" and valuable_candidates:
                selected = min(valuable_candidates, key=lambda item: (item[1], item[0]))
            elif self.selection_policy == "min_legal" and legal_candidates:
                selected = min(legal_candidates, key=lambda item: (item[1], item[0]))
            elif self.selection_policy == "cpp_open_max" and legal_candidates:
                open_candidates = []
                for candidate in legal_candidates:
                    window_start = candidate[0]
                    left = 0 <= window_start < valid_length and values[window_start] == 0
                    right_pos = window_start + 5
                    right = 0 <= right_pos < valid_length and values[right_pos] == 0
                    if left and right:
                        open_candidates.append(candidate)
                selected = (
                    max(legal_candidates, key=lambda item: (item[1], -item[0]))
                    if open_candidates
                    else min(legal_candidates, key=lambda item: (item[1], item[0]))
                )
            elif legal_candidates:
                selected = min(legal_candidates, key=lambda item: item[0])
            else:
                visited[start : start + length] = True
                continue

            if self.selection_policy == "min_valuable" and not valuable_candidates:
                score = 0
            else:
                score = selected[1]
            total += score
            window_start = selected[0]
            for position in range(window_start, window_start + 6):
                if 0 <= position < valid_length and own[position]:
                    visited[position] = True
        return total

    def _one(self, board: np.ndarray, player: int) -> float:
        n = board.shape[0]
        layout = _line_layout_cpu(n)
        flat = board.reshape(-1)
        lines = flat[layout.indices.numpy()]
        valid = layout.valid.numpy()
        return min(self.value_limit, sum(
            self._score_line(lines[line_id], int(valid[line_id].sum()), player)
            for line_id in range(lines.shape[0])
        ))

    def getv1(self, boards, player: int):
        tensor, single, is_numpy, original_device = _normalize_boards(boards)
        array = tensor.cpu().numpy()
        result = np.asarray([self._one(board, player) for board in array], dtype=np.int64)
        if single:
            return int(result[0])
        if is_numpy:
            return result
        return torch.from_numpy(result).to(original_device or "cpu")

    def getv(self, boards):
        black = self.getv1(boards, 1)
        white = self.getv1(boards, 2)
        weighted_black = np.rint(np.asarray(black) * self.black_value_weight).astype(np.int64)
        value = np.clip(weighted_black - white, -self.value_limit, self.value_limit)
        return int(value) if np.ndim(value) == 0 else value
