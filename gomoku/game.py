"""Vectorized Gomoku board rules and candidate generation."""

from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F


def candidate_mask(
    boards: torch.Tensor,
    radius: int = 2,
    use_pooling: bool = True,
) -> torch.Tensor:
    """Return nearby empty cells for boards shaped (B,N,N)."""
    if boards.ndim != 3 or boards.shape[-1] != boards.shape[-2]:
        raise ValueError("boards must have shape (B,N,N)")
    occupied = boards.ne(0)
    if use_pooling:
        nearby = F.max_pool2d(
            occupied.float().unsqueeze(1),
            kernel_size=2 * radius + 1,
            stride=1,
            padding=radius,
        ).squeeze(1).bool()
        candidates = nearby & ~occupied
    else:
        candidates = ~occupied
    empty_board = ~occupied.flatten(1).any(1)
    if use_pooling and empty_board.any():
        n = boards.shape[-1]
        centers = [n // 2] if n % 2 else [n // 2 - 1, n // 2]
        candidates[empty_board] = False
        for row in centers:
            for col in centers:
                candidates[empty_board, row, col] = True
    return candidates


def _direction_kernels(
    length: int,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, ...]:
    horizontal = torch.ones((1, 1, 1, length), dtype=dtype, device=device)
    vertical = torch.ones((1, 1, length, 1), dtype=dtype, device=device)
    diagonal = torch.eye(length, dtype=dtype, device=device).reshape(1, 1, length, length)
    anti_diagonal = torch.flip(diagonal, dims=(-1,))
    return horizontal, vertical, diagonal, anti_diagonal


def has_five(
    boards: torch.Tensor,
    player: int,
    win_length: int = 5,
) -> torch.Tensor:
    """Return a boolean winner flag for every board in a batch."""
    if boards.ndim != 3:
        raise ValueError("boards must have shape (B,N,N)")
    plane = boards.eq(player).to(torch.float32).unsqueeze(1)
    won = torch.zeros(boards.shape[0], dtype=torch.bool, device=boards.device)
    for kernel in _direction_kernels(win_length, plane.dtype, plane.device):
        if plane.shape[-2] < kernel.shape[-2] or plane.shape[-1] < kernel.shape[-1]:
            continue
        response = F.conv2d(plane, kernel)
        won |= response.flatten(1).ge(float(win_length)).any(1)
    return won


def winner_batch(boards: torch.Tensor, win_length: int = 5) -> torch.Tensor:
    """Return 0 for ongoing/draw, 1 for black, and 2 for white."""
    result = torch.zeros(boards.shape[0], dtype=torch.int8, device=boards.device)
    black = has_five(boards, 1, win_length)
    white = has_five(boards, 2, win_length)
    result[black] = 1
    result[white] = 2
    return result


def check_move_win(
    board: np.ndarray,
    row: int,
    col: int,
    player: int,
    win_length: int = 5,
) -> bool:
    """Fast scalar win check used by the GUI and match runner."""
    n = board.shape[0]
    for delta_row, delta_col in ((1, 0), (0, 1), (1, 1), (1, -1)):
        count = 1
        for sign in (-1, 1):
            current_row = row + sign * delta_row
            current_col = col + sign * delta_col
            while (
                0 <= current_row < n
                and 0 <= current_col < n
                and board[current_row, current_col] == player
            ):
                count += 1
                current_row += sign * delta_row
                current_col += sign * delta_col
        if count >= win_length:
            return True
    return False
