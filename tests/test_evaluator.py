import itertools

import numpy as np
import torch

from gomoku.evaluator import ParallelBoardEvaluator, SerialBoardEvaluator
from gomoku.patterns import INITIAL_SCORES, encode_pattern, load_pattern_checkpoint


def make_random_boards(count=48, board_size=15, seed=3):
    rng = np.random.default_rng(seed)
    boards = np.zeros((count, board_size, board_size), dtype=np.int8)
    for board in boards:
        stones = int(rng.integers(0, 45))
        locations = rng.choice(board_size * board_size, stones, replace=False)
        board.flat[locations] = np.arange(stones) % 2 + 1
    return boards


def test_checkpoint_fits_authoritative_table():
    model, max_rank, levels = load_pattern_checkpoint("fake_cnn/pattern_net.pt")
    score_to_rank = {score: rank for rank, score in enumerate(levels)}
    inputs = torch.tensor([encode_pattern(pattern) for pattern in INITIAL_SCORES])
    targets = torch.tensor([score_to_rank[value] for value in INITIAL_SCORES.values()])
    with torch.inference_mode():
        predictions = torch.floor(model(inputs).clamp(0, max_rank) + 0.5).squeeze(1)
    assert torch.equal(predictions, targets)
    assert sum(parameter.numel() for parameter in model.parameters()) == 97


def test_history_adjusted_pattern_values_are_present():
    assert INITIAL_SCORES["101011"] == 3.0
    assert INITIAL_SCORES["110101"] == 3.0
    assert INITIAL_SCORES["101101"] == 3.0
    assert INITIAL_SCORES["110111"] == 5.0
    assert INITIAL_SCORES["111011"] == 5.0


def test_parallel_matches_serial_on_random_boards():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    parallel = ParallelBoardEvaluator(device=device, inference_batch_size=64)
    serial = SerialBoardEvaluator()
    boards = make_random_boards()
    np.testing.assert_array_equal(parallel.getv1(boards, 1), serial.getv1(boards, 1))
    np.testing.assert_array_equal(parallel.getv1(boards, 2), serial.getv1(boards, 2))
    np.testing.assert_array_equal(parallel.getv(boards), serial.getv(boards))


def test_input_shapes_and_types_are_supported():
    evaluator = ParallelBoardEvaluator(device="cpu")
    board = make_random_boards(1)[0]
    scalar = evaluator.getv(board)
    numpy_batch = evaluator.getv(board[None])
    tensor_batch = evaluator.getv(torch.from_numpy(board[None, None]))
    assert isinstance(scalar, int)
    assert numpy_batch.shape == (1,)
    assert tensor_batch.shape == (1,)
    assert scalar == int(numpy_batch[0]) == int(tensor_batch[0])


def test_six_or_more_is_counted_as_one_winning_score():
    evaluator = ParallelBoardEvaluator(device="cpu")
    board = np.zeros((15, 15), dtype=np.int8)
    board[7, 4:10] = 1
    assert evaluator.getv1(board, 1) == evaluator.window_cnn.max_score


def test_evaluator_maps_pattern_rank_to_integer_centi_score():
    evaluator = ParallelBoardEvaluator(device="cpu")
    board = np.zeros((9, 9), dtype=np.int8)
    board[4, 2:5] = 1
    board[4, 5] = 2
    assert evaluator.getv1(board, 1) == 4


def test_order_sensitive_examples_match_serial_reference():
    parallel = ParallelBoardEvaluator(device="cpu")
    serial = SerialBoardEvaluator()
    rows = ("0001110011100", "00111011100", "211101110000", "2111101112")
    boards = np.zeros((len(rows), 15, 15), dtype=np.int8)
    for index, row in enumerate(rows):
        translated = [0 if value == "0" else 1 if value == "1" else 2 for value in row]
        boards[index, 7, : len(translated)] = translated
    np.testing.assert_array_equal(parallel.getv1(boards, 1), serial.getv1(boards, 1))


def test_black_weight_and_total_value_are_integer_clipped():
    board = np.zeros((15, 15), dtype=np.int8)
    board[7, 2:7] = 1
    weighted = ParallelBoardEvaluator(
        device="cpu", black_value_weight=0.8, value_limit=100_000
    )
    assert weighted.getv(board) == 80_000
    amplified = ParallelBoardEvaluator(
        device="cpu", black_value_weight=1.2, value_limit=100_000
    )
    assert amplified.getv(board) == 100_000
