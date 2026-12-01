"""Batched terminal and Renju-style forbidden-move analysis."""

from __future__ import annotations

import torch

from .patterns import INITIAL_SCORES


DIRECTIONS = ((1, 0), (0, 1), (1, 1), (1, -1))
SPECIAL_101101 = "101101"


def _pattern_code(pattern: str) -> int:
    code = 0
    for value in pattern:
        code = code * 3 + int(value)
    return code


def _score3_lookup(device: torch.device) -> torch.Tensor:
    lookup = torch.zeros(3**6, dtype=torch.bool, device=device)
    indices = [
        _pattern_code(pattern)
        for pattern, score in INITIAL_SCORES.items()
        if score == 3.0
    ]
    lookup[torch.tensor(indices, dtype=torch.long, device=device)] = True
    return lookup


def _move_lines(
    boards: torch.Tensor,
    rows: torch.Tensor,
    cols: torch.Tensor,
    player: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return encoded and own-mask lines through each move, padded as blocked."""
    batch, n, _ = boards.shape
    device = boards.device
    offsets = torch.arange(-(n - 1), n, device=device)
    directions = torch.tensor(DIRECTIONS, dtype=torch.long, device=device)
    line_rows = rows[:, None, None] + directions[None, :, 0, None] * offsets
    line_cols = cols[:, None, None] + directions[None, :, 1, None] * offsets
    valid = (
        (line_rows >= 0)
        & (line_rows < n)
        & (line_cols >= 0)
        & (line_cols < n)
    )
    flat_index = (line_rows.clamp(0, n - 1) * n + line_cols.clamp(0, n - 1)).long()
    flat = boards.reshape(batch, n * n)
    values = torch.gather(flat[:, None, :].expand(-1, 4, -1), -1, flat_index)
    own = valid & values.eq(player)
    encoded = torch.where(
        own,
        torch.ones_like(values),
        torch.where(valid & values.eq(0), torch.zeros_like(values), torch.full_like(values, 2)),
    )
    return encoded, own


def _unique_nonzero_count(masks: torch.Tensor) -> torch.Tensor:
    ordered = torch.sort(masks, dim=-1).values
    nonzero = ordered.ne(0)
    first = nonzero[..., :1]
    changed = nonzero[..., 1:] & ordered[..., 1:].ne(ordered[..., :-1])
    return torch.cat((first, changed), dim=-1).sum(-1)


def _three_counts(encoded: torch.Tensor, own: torch.Tensor) -> torch.Tensor:
    batch, directions, length = encoded.shape
    windows = encoded.unfold(-1, 6, 1)
    window_count = windows.shape[-2]
    powers = torch.tensor([243, 81, 27, 9, 3, 1], device=encoded.device)
    codes = (windows.long() * powers).sum(-1)
    score3 = _score3_lookup(encoded.device)[codes]
    special = codes.eq(_pattern_code(SPECIAL_101101))

    positions = torch.arange(length, device=encoded.device)
    position_windows = positions.unfold(0, 6, 1)
    bit_values = torch.bitwise_left_shift(
        torch.ones_like(position_windows, dtype=torch.int64), position_windows
    )
    ordinary_masks = (
        own.unfold(-1, 6, 1).to(torch.int64) * bit_values
    ).sum(-1)
    ordinary_masks = torch.where(score3 & ~special, ordinary_masks, 0)

    padded = torch.nn.functional.pad(encoded, (1, 1), value=2)
    starts = torch.arange(window_count, device=encoded.device)
    left_empty = padded[..., starts].eq(0)
    right_empty = padded[..., starts + 7].eq(0)
    left_bits = bit_values[:, [0, 2, 3]].sum(-1)
    right_bits = bit_values[:, [2, 3, 5]].sum(-1)
    left_masks = torch.where(special & left_empty, left_bits, 0)
    right_masks = torch.where(special & right_empty, right_bits, 0)
    masks = torch.cat((ordinary_masks, left_masks, right_masks), dim=-1)
    return _unique_nonzero_count(masks)


def _four_counts(encoded: torch.Tensor, own: torch.Tensor) -> torch.Tensor:
    length = encoded.shape[-1]
    own5 = own.unfold(-1, 5, 1)
    encoded5 = encoded.unfold(-1, 5, 1)
    candidates = own5.sum(-1).eq(4) & encoded5.eq(0).sum(-1).eq(1)
    padded_own = torch.nn.functional.pad(own, (1, 1), value=False)
    starts = torch.arange(own5.shape[-2], device=encoded.device)
    candidates &= ~padded_own[..., starts]
    candidates &= ~padded_own[..., starts + 6]

    positions = torch.arange(length, device=encoded.device)
    position_windows = positions.unfold(0, 5, 1)
    bit_values = torch.bitwise_left_shift(
        torch.ones_like(position_windows, dtype=torch.int64), position_windows
    )
    masks = (own5.to(torch.int64) * bit_values).sum(-1)
    return _unique_nonzero_count(torch.where(candidates, masks, 0))


def _run_lengths_through_move(own: torch.Tensor) -> torch.Tensor:
    center = own.shape[-1] // 2
    left = torch.cumprod(own[..., : center + 1].flip(-1).long(), dim=-1).sum(-1)
    right = torch.cumprod(own[..., center:].long(), dim=-1).sum(-1)
    return left + right - 1


def analyze_black_moves(
    boards_after: torch.Tensor,
    rows: torch.Tensor,
    cols: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Analyze black moves on child boards without per-board Python loops."""
    boards_after = boards_after.to(torch.int8)
    rows = rows.to(device=boards_after.device, dtype=torch.long)
    cols = cols.to(device=boards_after.device, dtype=torch.long)
    encoded_after, own_after = _move_lines(boards_after, rows, cols, 1)
    before = boards_after.clone()
    before[torch.arange(len(before), device=before.device), rows, cols] = 0
    encoded_before, own_before = _move_lines(before, rows, cols, 1)

    three_before = _three_counts(encoded_before, own_before)
    three_after = _three_counts(encoded_after, own_after)
    four_before = _four_counts(encoded_before, own_before)
    four_after = _four_counts(encoded_after, own_after)
    new_threes = (three_after - three_before).clamp_min(0).sum(-1)
    new_fours = (four_after - four_before).clamp_min(0).sum(-1)
    run_lengths = _run_lengths_through_move(own_after)
    exact_five = run_lengths.eq(5).any(-1)
    overline = run_lengths.ge(6).any(-1)
    forbidden = overline | (~exact_five & ((new_threes >= 2) | (new_fours >= 2)))
    return {
        "exact_five": exact_five,
        "overline": overline,
        "new_threes": new_threes,
        "new_fours": new_fours,
        "double_three": new_threes >= 2,
        "double_four": new_fours >= 2,
        "forbidden": forbidden,
    }


def is_forbidden_black_move(board, row: int, col: int) -> bool:
    tensor = torch.as_tensor(board, dtype=torch.int8).unsqueeze(0)
    if tensor[0, row, col].item() == 0:
        tensor[0, row, col] = 1
    result = analyze_black_moves(
        tensor,
        torch.tensor([row]),
        torch.tensor([col]),
    )
    return bool(result["forbidden"][0].item())
