import numpy as np
import torch

from gomoku.rules import analyze_black_moves


def analyze(stones, move=(7, 7)):
    board = np.zeros((15, 15), dtype=np.int8)
    for row, col in stones:
        board[row, col] = 1
    board[move] = 1
    return analyze_black_moves(
        torch.from_numpy(board).unsqueeze(0),
        torch.tensor([move[0]]),
        torch.tensor([move[1]]),
    )


def test_exact_five_is_legal_but_overline_is_forbidden():
    exact = analyze([(7, col) for col in (3, 4, 5, 6)])
    overline = analyze([(7, col) for col in (3, 4, 5, 6, 8)])
    assert exact["exact_five"].item()
    assert not exact["forbidden"].item()
    assert overline["overline"].item()
    assert overline["forbidden"].item()


def test_cross_move_creates_double_three_and_double_four():
    double_three = analyze([(7, 6), (7, 8), (6, 7), (8, 7)])
    double_four = analyze(
        [(7, 5), (7, 6), (7, 8), (5, 7), (6, 7), (8, 7)]
    )
    assert double_three["new_threes"].item() == 2
    assert double_three["forbidden"].item()
    assert double_four["new_fours"].item() == 2
    assert double_four["forbidden"].item()


def test_101101_special_case_counts_two_open_threes():
    result = analyze([(7, 4), (7, 6), (7, 9)])
    assert result["new_threes"].item() == 2
    assert result["double_three"].item()
