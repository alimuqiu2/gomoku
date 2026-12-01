import numpy as np
import pytest
import torch

from gomoku.agents import RandomAgent, RuleSearchAgent, latest_model_checkpoint
from gomoku.evaluator import ParallelBoardEvaluator
from gomoku.match import _simulate_chunk, evaluate_matchup
from gomoku.puct_search import ProbePUCTSearch
from gomoku.search import ProgressiveMinimaxAgent, SearchNode, SearchStats
from gomoku.game import candidate_mask


def test_latest_model_checkpoint_uses_greatest_iteration(tmp_path):
    (tmp_path / "iteration-000900.pt").touch()
    (tmp_path / "iteration-001200.pt").touch()
    (tmp_path / "notes.txt").touch()
    assert latest_model_checkpoint(tmp_path).name == "iteration-001200.pt"


def test_rule_search_takes_immediate_win():
    evaluator = ParallelBoardEvaluator(device="cpu", inference_batch_size=512)
    agent = ProgressiveMinimaxAgent(
        evaluator,
        depth=1,
        topk_by_height=(30, 16, 12),
        random_tiebreak=False,
    )
    board = np.zeros((9, 9), dtype=np.int8)
    board[4, 2:6] = 1
    board[3, 3:6] = 2
    move = agent.select_moves(board, 1)
    assert move in ((4, 1), (4, 6))
    assert agent.last_stats.evaluated_children == 0


def test_probe_puct_takes_immediate_win_and_preserves_visit_count():
    evaluator = ParallelBoardEvaluator(device="cpu", inference_batch_size=512)
    search = ProbePUCTSearch(
        evaluator,
        simulations=8,
        reply_probe_topk=0,
        reply_probe_width=0,
        random_tiebreak=False,
    )
    board = np.zeros((9, 9), dtype=np.int8)
    board[4, 2:6] = 1
    board[3, 3:6] = 2
    move = search.select_moves(board, 1)
    assert move in ((4, 1), (4, 6))
    assert sum(search.last_root_scores[0]) == 8
    assert search.last_stats.nodes == 1


def test_probe_puct_reply_search_blocks_unique_immediate_loss():
    evaluator = ParallelBoardEvaluator(device="cpu", inference_batch_size=1024)
    search = ProbePUCTSearch(
        evaluator,
        simulations=96,
        reply_probe_topk=2,
        reply_probe_width=8,
        random_tiebreak=False,
    )
    board = np.zeros((9, 9), dtype=np.int8)
    board[4, 1:5] = 1
    board[4, 0] = 2
    board[3, 3:6] = 2
    assert search.select_moves(board, 2) == (4, 5)
    assert search.last_stats.reply_evaluated_boards > 0


def test_probe_puct_returns_no_move_for_full_board():
    evaluator = ParallelBoardEvaluator(device="cpu", inference_batch_size=128)
    search = ProbePUCTSearch(evaluator, simulations=2)
    board = np.ones((5, 5), dtype=np.int8)
    assert search.select_moves(board, 2) == (-1, -1)


def test_probe_puct_leaf_waves_preserve_exact_simulation_count():
    evaluator = ParallelBoardEvaluator(device="cpu", inference_batch_size=512)
    search = ProbePUCTSearch(
        evaluator,
        simulations=10,
        leaf_batch_size=4,
        reply_probe_topk=0,
        reply_probe_width=0,
        random_tiebreak=False,
    )
    board = np.zeros((9, 9), dtype=np.int8)
    board[4, 4] = 1
    search.select_moves(board, 2)
    assert sum(search.last_root_scores[0]) == 10
    assert search.last_stats.simulation_waves == 3
    assert search.last_stats.leaf_batch_size == 4


def test_probe_puct_leaf_wave_can_exceed_retained_action_width():
    evaluator = ParallelBoardEvaluator(device="cpu", inference_batch_size=512)
    search = ProbePUCTSearch(
        evaluator,
        simulations=10,
        leaf_batch_size=10,
        max_actions=3,
        reply_probe_topk=0,
        reply_probe_width=0,
        random_tiebreak=False,
    )
    board = np.zeros((9, 9), dtype=np.int8)
    board[4, 4] = 1
    search.select_moves(board, 2)
    assert sum(search.last_root_scores[0]) == 10
    assert search.last_stats.simulation_waves == 1
    assert search.last_stats.leaf_batch_size == 10


def test_equal_root_values_use_seeded_random_tiebreak():
    board = np.zeros((5, 5), dtype=np.int8)
    moves = ((0, 0), (0, 1), (0, 2))

    def make_root():
        root = SearchNode(board=board, player=1, value=7)
        root.children = [
            SearchNode(board=board, player=2, move=move, value=7)
            for move in moves
        ]
        return root

    evaluator = ParallelBoardEvaluator(device="cpu")
    first = ProgressiveMinimaxAgent(evaluator, random_tiebreak=True, seed=17)
    second = ProgressiveMinimaxAgent(evaluator, random_tiebreak=True, seed=17)
    first_sequence = [first._choose_root_move(make_root()) for _ in range(12)]
    second_sequence = [second._choose_root_move(make_root()) for _ in range(12)]

    assert first_sequence == second_sequence
    assert len(set(first_sequence)) > 1


def test_equal_topk_values_use_seeded_random_order():
    class ZeroEvaluator:
        device = torch.device("cpu")

        @staticmethod
        def evaluate_tensor(boards):
            return torch.zeros(len(boards), dtype=torch.int64)

    board = np.zeros((9, 9), dtype=np.int8)
    board[4, 4] = 1

    def selected(seed):
        agent = ProgressiveMinimaxAgent(
            ZeroEvaluator(), depth=1, topk_by_height=(5,), seed=seed
        )
        root = SearchNode(board=board.copy(), player=2)
        agent._expand_leaves([root], SearchStats(requested_depth=1))
        return [child.move for child in root.children]

    assert selected(23) == selected(23)
    assert selected(23) != selected(24)


def test_candidate_expansion_does_not_generate_hypothetical_opponent_moves(
    monkeypatch,
):
    class ZeroEvaluator:
        device = torch.device("cpu")

        @staticmethod
        def evaluate_tensor(boards):
            return torch.zeros(len(boards), dtype=torch.int64)

    calls = []

    def no_win(boards, player, win_length=5):
        calls.append((int(player), len(boards)))
        return torch.zeros(len(boards), dtype=torch.bool)

    monkeypatch.setattr("gomoku.search.has_five", no_win)
    board = np.zeros((9, 9), dtype=np.int8)
    board[4, 4] = 1
    agent = ProgressiveMinimaxAgent(ZeroEvaluator(), topk_by_height=(5,))
    root = SearchNode(board=board, player=2, root_player=2)
    agent._expand_leaves([root], SearchStats(requested_depth=1))

    assert len(calls) == 1
    assert calls[0][0] == 2


def test_search_modes_are_strictly_exclusive():
    evaluator = ParallelBoardEvaluator(device="cpu")
    with pytest.raises(ValueError, match="exactly one"):
        ProgressiveMinimaxAgent(
            evaluator, counterfactual_priority=False, expert_mode=False
        )
    with pytest.raises(ValueError, match="exactly one"):
        ProgressiveMinimaxAgent(
            evaluator, counterfactual_priority=True, expert_mode=True
        )


def test_parallel_match_runner_plays_both_colors():
    random_a = RandomAgent(seed=1)
    random_b = RandomAgent(seed=2)
    result = evaluate_matchup(
        random_a,
        random_b,
        games_per_color=2,
        parallel_games=4,
        board_size=7,
        win_length=5,
    )
    assert result.games == 4
    assert result.black_wins + result.white_wins + result.draws == 4


def test_unique_depth2_priority_zero_is_selected_immediately():
    evaluator = ParallelBoardEvaluator(device="cpu")
    agent = ProgressiveMinimaxAgent(
        evaluator, depth=4, topk_by_height=(12, 8, 4, 2), seed=9
    )
    board = np.zeros((9, 9), dtype=np.int8)
    board[4, 0:4] = 1
    move = agent.select_moves(board, 2)
    assert move == (4, 4)
    assert agent.last_stats.completed_depth == 2
    assert list(agent.last_priorities.values()).count((0,)) == 1
    selected = move[0] * board.shape[-1] + move[1]
    assert agent.last_root_scores[0][selected] == agent.last_root_scores[0][
        agent.last_root_masks[0]
    ].max()


def test_two_opponent_winning_points_randomize_when_all_depth2_priorities_are_one():
    evaluator = ParallelBoardEvaluator(device="cpu")
    agent = ProgressiveMinimaxAgent(
        evaluator, depth=4, topk_by_height=(12, 8, 4, 2), seed=12
    )
    board = np.zeros((9, 9), dtype=np.int8)
    board[4, 2:6] = 1
    move = agent.select_moves(board, 2)
    assert board[move] == 0
    assert agent.last_stats.completed_depth == 2
    assert set(agent.last_priorities.values()) == {(1,)}
    assert agent.last_stats.evaluated_children > 0


def test_whole_board_and_pooled_candidate_modes_differ():
    board = torch.zeros((1, 9, 9), dtype=torch.int8)
    board[0, 4, 4] = 1
    pooled = candidate_mask(board, radius=2, use_pooling=True)
    whole = candidate_mask(board, radius=2, use_pooling=False)
    assert pooled.sum().item() == 24
    assert whole.sum().item() == 80


def test_expert_mode_uses_alpha_beta_and_disables_counterfactual_choice():
    evaluator = ParallelBoardEvaluator(device="cpu")
    agent = ProgressiveMinimaxAgent(
        evaluator,
        depth=2,
        topk_by_height=(4, 2),
        expert_mode=True,
        counterfactual_priority=False,
        alpha_beta_average_legal_moves=40,
        seed=11,
    )
    board = np.zeros((9, 9), dtype=np.int8)
    board[4, 4] = 1
    move = agent.select_moves(board, 2)
    assert board[move] == 0
    assert agent.last_stats.alpha_beta_split_depth >= 1
    assert agent.last_priorities == {}


def test_forbidden_overline_is_a_loss_in_match_runner():
    class ScriptedAgent:
        def __init__(self, moves):
            self.moves = moves

        def select_moves(self, boards, players):
            array = np.asarray(boards)
            player = int(players)
            result = []
            for board in array:
                count = int(np.sum(board == player))
                result.append(self.moves[min(count, len(self.moves) - 1)])
            return np.asarray(result)

    black = ScriptedAgent([(4, col) for col in (0, 1, 2, 3, 5, 4)])
    white = ScriptedAgent([(0, col) for col in (0, 2, 4, 6, 8, 7)])
    winners, _ = _simulate_chunk(
        1, 9, 5, black, white, np.asarray([True]), forbidden_enabled=True
    )
    assert winners.tolist() == [2]


def test_counterfactual_priority_records_lexicographic_death_depths():
    evaluator = ParallelBoardEvaluator(device="cpu")
    agent = ProgressiveMinimaxAgent(
        evaluator,
        terminal_value=100_000,
        counterfactual_priority_length=3,
    )
    board = np.zeros((5, 5), dtype=np.int8)
    opponent = SearchNode(
        board=board,
        player=2,
        static_value=0,
        value=-100_000,
        ply_from_root=1,
        root_player=1,
    )
    opponent.children = [
        SearchNode(
            board=board,
            player=1,
            move=(0, 0),
            static_value=-100_000,
            value=-100_000,
            terminal=True,
            ply_from_root=2,
        ),
        SearchNode(
            board=board,
            player=1,
            move=(0, 1),
            static_value=400,
            value=400,
            terminal=True,
            ply_from_root=2,
        ),
    ]
    assert agent._counterfactual_priority(
        opponent, root_player=1, search_depth=2
    ) == (2, 3, 3)
