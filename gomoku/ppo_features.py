"""Twenty-channel PPO feature construction and parallel D4 transforms."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .evaluator import ParallelBoardEvaluator


DIRECTION_RANGES = lambda n: ((0, n), (n, 2 * n), (2 * n, 4 * n - 1), (4 * n - 1, 6 * n - 2))


class PPOFeatureExtractor(nn.Module):
    """Create the settled 4 + 12 + 4 current-player feature planes."""

    def __init__(self, evaluator: ParallelBoardEvaluator) -> None:
        super().__init__()
        if evaluator.selection_policy != "min_valuable":
            raise ValueError("PPO integer class maps require min_valuable selection")
        self.evaluator = evaluator

    @staticmethod
    def _directional_three(source: torch.Tensor, padding_value: float) -> torch.Tensor:
        batch = source.shape[0]
        x = source.unsqueeze(1).float()
        horizontal = F.conv2d(F.pad(x, (1, 1, 0, 0), value=padding_value), torch.ones(1, 1, 1, 3, device=x.device))
        vertical = F.conv2d(F.pad(x, (0, 0, 1, 1), value=padding_value), torch.ones(1, 1, 3, 1, device=x.device))
        padded = F.pad(x, (1, 1, 1, 1), value=padding_value)
        diagonal = F.conv2d(padded, torch.eye(3, device=x.device).reshape(1, 1, 3, 3))
        anti = F.conv2d(padded, torch.fliplr(torch.eye(3, device=x.device)).reshape(1, 1, 3, 3))
        return torch.cat((horizontal, vertical, diagonal, anti), dim=1).reshape(batch, 4, source.shape[-2], source.shape[-1])

    def _absolute_side_class_maps(self, boards: torch.Tensor, player: int) -> torch.Tensor:
        batch, n, _ = boards.shape
        layout = self.evaluator._layout(n)
        flat = boards.reshape(batch, n * n)
        lines = flat[:, layout.indices]
        valid = layout.valid.unsqueeze(0)
        own = valid & lines.eq(player)
        blocked = ~valid | ((lines != 0) & (lines != player))
        encoded = torch.where(
            own,
            torch.ones_like(lines, dtype=torch.float32),
            torch.where(blocked, -torch.ones_like(lines, dtype=torch.float32), torch.zeros_like(lines, dtype=torch.float32)),
        )
        encoded_pad = F.pad(encoded, (1, 1), value=-1.0)
        ranks = self.evaluator.window_cnn.ranks(
            encoded_pad.reshape(batch * layout.number_of_lines, 1, n + 2)
        ).reshape(batch, layout.number_of_lines, n - 3)

        own_windows = F.pad(own, (1, 1), value=False).unfold(-1, 6, 1)
        blocked_windows = F.pad(blocked, (1, 1), value=True).unfold(-1, 6, 1)
        valuable = (
            (own_windows.sum(-1) >= 2)
            & (blocked_windows.sum(-1) <= 1)
            & ~blocked_windows[..., 1:5].any(-1)
        )
        legal_windows = ~blocked_windows[..., 1:5].any(-1)

        run_start, run_length, run_valid = self.evaluator._pack_runs(own)
        max_runs = run_start.shape[-1]
        window_count = ranks.shape[-1]
        offsets = torch.arange(6, device=boards.device).view(1, 1, 1, 6)
        candidate_start = (run_start + run_length - 6).unsqueeze(-1) + offsets
        candidate_count = (7 - run_length).clamp(0, 6)
        candidate_q = candidate_start + 1
        exists = offsets < candidate_count.unsqueeze(-1)
        exists &= run_valid.unsqueeze(-1) & (run_length < 5).unsqueeze(-1)
        exists &= (candidate_q >= 0) & (candidate_q < window_count)
        gather_index = candidate_q.clamp(0, window_count - 1)

        expanded_ranks = ranks.unsqueeze(2).expand(batch, layout.number_of_lines, max_runs, -1)
        expanded_valuable = valuable.unsqueeze(2).expand_as(expanded_ranks)
        expanded_legal = legal_windows.unsqueeze(2).expand_as(expanded_ranks)
        candidate_ranks = torch.gather(expanded_ranks, -1, gather_index)
        selectable = exists & torch.gather(expanded_valuable, -1, gather_index)
        candidate_legal = exists & torch.gather(expanded_legal, -1, gather_index)
        score_max = torch.iinfo(torch.long).max
        selected_rank, selected_index = candidate_ranks.masked_fill(~selectable, score_max).min(-1)
        has_selected = selectable.any(-1)
        has_legal = candidate_legal.any(-1)
        leftmost_legal = candidate_legal.long().argmax(-1)
        selected_index = torch.where(has_selected, selected_index, leftmost_legal)
        selected_rank = torch.where(has_selected, selected_rank + 1, torch.zeros_like(selected_rank))
        selected_start = torch.gather(candidate_start, -1, selected_index.unsqueeze(-1)).squeeze(-1)

        winning = run_valid & (run_length >= 5)
        selected_rank = torch.where(
            winning,
            torch.full_like(selected_rank, self.evaluator.window_cnn.max_rank + 1),
            selected_rank,
        )
        positions = torch.arange(n, device=boards.device).view(1, 1, 1, n)
        run_cells = (
            (positions >= run_start.unsqueeze(-1))
            & (positions < (run_start + run_length).unsqueeze(-1))
            & run_valid.unsqueeze(-1)
        )
        selected_cells = (
            (positions >= selected_start.unsqueeze(-1))
            & (positions < selected_start.unsqueeze(-1) + 6)
            & own.unsqueeze(2)
        )
        mark_directly = winning | ~has_legal
        mark_cells = torch.where(mark_directly.unsqueeze(-1), run_cells, selected_cells)

        priority = torch.where(
            run_valid,
            (n - run_length) * (n + 1) + run_start,
            torch.full_like(run_start, torch.iinfo(torch.long).max),
        )
        order = torch.argsort(priority, dim=-1, stable=True)
        ordered_valid = torch.gather(run_valid, -1, order)
        ordered_rank = torch.gather(selected_rank, -1, order)
        ordered_runs = torch.gather(run_cells, 2, order.unsqueeze(-1).expand(-1, -1, -1, n))
        ordered_marks = torch.gather(mark_cells, 2, order.unsqueeze(-1).expand(-1, -1, -1, n))
        visited = torch.zeros((batch, layout.number_of_lines, n), dtype=torch.bool, device=boards.device)
        line_classes = torch.zeros((batch, layout.number_of_lines, n), dtype=torch.int64, device=boards.device)
        for slot in range(max_runs):
            current_run = ordered_runs[:, :, slot]
            accepted = ordered_valid[:, :, slot] & ~((~current_run) | visited).all(-1)
            cells = accepted.unsqueeze(-1) & ordered_marks[:, :, slot]
            line_classes = torch.where(cells, ordered_rank[:, :, slot].unsqueeze(-1), line_classes)
            visited |= cells

        maps = []
        for start, stop in DIRECTION_RANGES(n):
            indices = layout.indices[start:stop]
            direction_valid = layout.valid[start:stop]
            values = line_classes[:, start:stop] * direction_valid.unsqueeze(0)
            output = torch.zeros((batch, n * n), dtype=torch.int64, device=boards.device)
            output.scatter_add_(1, indices.reshape(1, -1).expand(batch, -1), values.reshape(batch, -1))
            maps.append(output.reshape(batch, n, n))
        return torch.stack(maps, dim=1)

    @torch.inference_mode()
    def forward(
        self,
        boards: torch.Tensor,
        current_players: torch.Tensor,
        last_moves: torch.Tensor,
    ) -> torch.Tensor:
        boards = boards.to(self.evaluator.device, dtype=torch.int8)
        current_players = current_players.to(boards.device, dtype=torch.int8).reshape(-1)
        last_moves = last_moves.to(boards.device, dtype=torch.long).reshape(-1, 2)
        self_plane = boards.eq(current_players[:, None, None])
        opponent_players = 3 - current_players
        opponent_plane = boards.eq(opponent_players[:, None, None])
        mixed = self_plane.to(torch.int8) - opponent_plane.to(torch.int8)
        last = torch.zeros_like(mixed)
        valid_last = (last_moves >= 0).all(1)
        if valid_last.any():
            ids = valid_last.nonzero(as_tuple=True)[0]
            last[ids, last_moves[ids, 0], last_moves[ids, 1]] = 1

        raw = torch.stack(
            (mixed, self_plane.to(torch.int8), opponent_plane.to(torch.int8), last),
            dim=1,
        )
        conv = torch.cat(
            (
                self._directional_three(mixed, -1.0),
                self._directional_three(self_plane, 0.0),
                self._directional_three(opponent_plane, 1.0),
            ),
            dim=1,
        )
        black = self._absolute_side_class_maps(boards, 1)
        white = self._absolute_side_class_maps(boards, 2)
        relative = torch.where(current_players[:, None, None, None].eq(1), black - white, white - black)
        return torch.cat((raw, conv, relative), dim=1).to(torch.int8)


def _transform_spatial(x: torch.Tensor, code: int) -> torch.Tensor:
    if code >= 4:
        x = torch.flip(x, dims=(-1,))
    return torch.rot90(x, code % 4, dims=(-2, -1))


def apply_d4_spatial_batch(x: torch.Tensor, codes: torch.Tensor) -> torch.Tensor:
    """Apply per-sample D4 codes to any tensor with trailing spatial axes."""
    output = torch.empty_like(x)
    for code in range(8):
        selected = codes.eq(code)
        if selected.any():
            output[selected] = _transform_spatial(x[selected], code)
    return output


def apply_d4_batch(
    boards: torch.Tensor,
    last_moves: torch.Tensor,
    actions: torch.Tensor,
    codes: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply one of eight D4 transforms independently to every sample."""
    n = boards.shape[-1]
    action_maps = F.one_hot(actions.long(), n * n).reshape(-1, n, n).to(torch.int8)
    last_maps = torch.zeros_like(boards)
    valid_last = (last_moves >= 0).all(1)
    if valid_last.any():
        ids = valid_last.nonzero(as_tuple=True)[0]
        last_maps[ids, last_moves[ids, 0], last_moves[ids, 1]] = 1
    boards_out = apply_d4_spatial_batch(boards, codes)
    action_out = apply_d4_spatial_batch(action_maps, codes)
    last_out = apply_d4_spatial_batch(last_maps, codes)
    transformed_actions = action_out.flatten(1).argmax(1)
    transformed_last = torch.full_like(last_moves, -1)
    still_valid = last_out.flatten(1).any(1)
    if still_valid.any():
        flat = last_out[still_valid].flatten(1).argmax(1)
        transformed_last[still_valid, 0] = torch.div(flat, n, rounding_mode="floor")
        transformed_last[still_valid, 1] = flat.remainder(n)
    return boards_out, transformed_last, transformed_actions
