from __future__ import annotations

import numpy as np
import pytest
import torch

from gomoku.config import load_config
from gomoku.factory import build_evaluator
from gomoku.ppo_features import PPOFeatureExtractor, apply_d4_batch
from gomoku.ppo_env import VectorizedGomokuPPOEnv, VectorizedGomokuSelfPlayEnv
from gomoku.ppo_mcts import (
    MCTSFIFOBuffer,
    TensorPUCT,
    q_as_win_rate,
    visit_distribution,
)
from gomoku.ppo_model import GomokuActor, GomokuCritic, trainable_parameter_count
from gomoku.ppo_supervision import (
    SearchPolicyOpponent,
    SearchSupervisedModelOpponent,
    SupervisionBuffer,
    search_target_distribution,
)
from gomoku.ppo_train import (
    _apply_mode_settings,
    _apply_optimizer_config,
    _checkpoint_path,
    _collect_two_sided_self_play_rollout,
    _exponential_anneal,
    _load_checkpoint,
    _load_yaml,
    _latest_checkpoint,
    _mode_supervision_coefficient,
    _policy_inference_batch_size,
    _ppo_update,
    _ppo_update_controls,
    _resolve_training_mode,
    _scheduled_values,
    _search_parallel_roots,
    _search_config,
    _supervised_update,
    _training_control_schedule,
    _validate_config,
    _zero_sum_bootstrap,
)


class _ZeroEvaluator:
    device = torch.device("cpu")

    @staticmethod
    def evaluate_tensor(boards):
        return torch.zeros(len(boards), dtype=torch.int64)


class _FirstLegalOpponent:
    @staticmethod
    def select_moves(boards, players):
        del players
        moves = []
        for board in np.asarray(boards):
            legal = np.argwhere(board == 0)
            moves.append(legal[0] if len(legal) else (-1, -1))
        return np.asarray(moves, dtype=np.int64)


class _CountingEvaluator:
    device = torch.device("cpu")

    def __init__(self):
        self.calls = 0

    def evaluate_tensor(self, boards):
        self.calls += 1
        return torch.zeros(len(boards), dtype=torch.int64)


class _TiedSearchAgent:
    @staticmethod
    def select_moves_with_scores(boards, players):
        del players
        boards = np.asarray(boards)
        count, n, _ = boards.shape
        scores = np.full((count, n * n), -100_000, dtype=np.int64)
        searched = np.zeros((count, n * n), dtype=bool)
        scores[:, :3] = 700
        scores[:, 3] = 600
        searched[:, :4] = True
        deterministic = np.zeros((count, 2), dtype=np.int64)
        return deterministic, scores, searched


class _RecordingTeacher:
    def __init__(self):
        self.calls = 0

    def observe(self, boards, players, last_moves):
        self.calls += len(boards)


class _LastMoveModelOpponent:
    @staticmethod
    def select_moves(boards, players, last_moves):
        del players, last_moves
        return np.asarray([np.argwhere(board == 0)[0] for board in boards])


class _CountingExtractor:
    def __init__(self):
        self.calls = 0

    def __call__(self, boards, players, last_moves):
        del players, last_moves
        self.calls += 1
        return boards.float().unsqueeze(1)


class _CountingActor(torch.nn.Module):
    def __init__(self, board_size=5):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.zeros(board_size * board_size))
        self.calls = 0

    def forward(self, features, legal):
        del features
        self.calls += 1
        logits = self.bias.unsqueeze(0).expand(len(legal), -1)
        return logits.masked_fill(~legal.flatten(1), -torch.inf)


class _CountingCritic(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.zeros(()))
        self.calls = 0

    def forward(self, features):
        self.calls += 1
        return self.bias.expand(len(features))


def _tiny_ppo_batch():
    return {
        "boards": torch.zeros(4, 5, 5, dtype=torch.int8),
        "players": torch.tensor([1, 2, 1, 2], dtype=torch.int8),
        "last_moves": torch.full((4, 2), -1),
        "actions": torch.tensor([0, 1, 2, 3]),
        "advantages": torch.tensor([1.0, -1.0, 0.5, -0.5]),
        "returns": torch.ones(4),
        "old_values": torch.zeros(4),
    }


def _tiny_ppo_config():
    config = _load_yaml("configs/ppo_train.yaml")
    config["device"] = "cpu"
    config["precision"] = "fp32"
    config["features"]["d4_probability"] = 0.0
    config["ppo"]["actor_epochs"] = 1
    config["ppo"]["critic_epochs"] = 1
    config["ppo"]["minibatch_size"] = 2
    return config


def test_ppo_model_parameter_counts_and_shapes():
    actor = GomokuActor()
    critic = GomokuCritic()
    assert trainable_parameter_count(actor) == 1_214_337
    assert trainable_parameter_count(critic) == 1_218_529
    observations = torch.zeros(2, 20, 15, 15)
    legal = torch.ones(2, 15, 15, dtype=torch.bool)
    assert actor(observations, legal).shape == (2, 225)
    assert critic(observations).shape == (2,)


def test_d4_transform_keeps_action_and_last_move_aligned():
    boards = torch.zeros(8, 15, 15, dtype=torch.int8)
    boards[:, 2, 3] = 1
    last_moves = torch.tensor([[2, 3]] * 8)
    actions = torch.full((8,), 4 * 15 + 5)
    transformed, transformed_last, transformed_actions = apply_d4_batch(
        boards, last_moves, actions, torch.arange(8)
    )
    ids = torch.arange(8)
    assert transformed[ids, transformed_last[:, 0], transformed_last[:, 1]].eq(1).all()
    action_rows = torch.div(transformed_actions, 15, rounding_mode="floor")
    action_cols = transformed_actions.remainder(15)
    assert transformed[ids, action_rows, action_cols].eq(0).all()


def test_twenty_channel_features_are_integer_and_current_player_relative():
    config = load_config()
    config["evaluator"]["device"] = "cpu"
    evaluator = build_evaluator(config)
    extractor = PPOFeatureExtractor(evaluator)
    boards = torch.zeros(2, 15, 15, dtype=torch.int8)
    boards[:, 7, 7] = 1
    boards[:, 7, 8] = 2
    players = torch.tensor([1, 2], dtype=torch.int8)
    last = torch.tensor([[7, 8], [7, 7]])
    features = extractor(boards, players, last)
    assert features.shape == (2, 20, 15, 15)
    assert features.dtype == torch.int8
    assert features[0, 0, 7, 7].item() == 1
    assert features[0, 0, 7, 8].item() == -1
    assert features[1, 0, 7, 7].item() == -1
    assert features[1, 0, 7, 8].item() == 1


def test_terminal_environment_stays_finished_until_collective_reset():
    env = VectorizedGomokuPPOEnv(
        num_envs_per_color=1,
        board_size=5,
        win_length=5,
        opponent=_FirstLegalOpponent(),
        evaluator=_ZeroEvaluator(),
        forbidden_enabled=False,
    )
    env.boards[0] = 0
    env.boards[0, 0, :4] = 1
    env.plies[0] = 4
    env.potentials[0] = 0.0

    result = env.step(torch.tensor([4]), np.asarray([0]))

    assert result.dones.tolist() == [True]
    assert env.plies[0] == 5
    assert env.boards[0, 0].tolist() == [1, 1, 1, 1, 1]

    env.reset_all()
    assert env.plies.tolist() == [0, 1]
    assert not env.boards[0].any()
    assert np.count_nonzero(env.boards[1]) == 1


def test_truncated_bootstrap_is_antisymmetric_and_bounded():
    own = torch.tensor([0.8, -0.2, 4.0])
    opponent = torch.tensor([0.4, 0.6, -4.0])
    corrected = _zero_sum_bootstrap(own, opponent, 1.0)
    reversed_view = _zero_sum_bootstrap(opponent, own, 1.0)

    assert torch.allclose(corrected, torch.tensor([0.2, -0.4, 1.0]))
    assert torch.allclose(reversed_view, -corrected)


def test_ppo_config_accepts_experiment_search_and_batch_settings():
    config = _load_yaml("configs/ppo_train.yaml")
    config["environment"]["num_envs_per_color"] = 32
    config["environment"]["rollout_max_stones"] = 20
    config["ppo"]["minibatch_size"] = 32
    config["ppo"]["actor_epochs"] = 5
    config["ppo"]["critic_epochs"] = 5
    config["opponent"]["depth"] = 2
    config["opponent"]["topk_by_height"] = [7, 3, 1]

    _validate_config(config)


def test_checkpoint_ignores_experiment_metadata_and_current_optimizer_config_wins(tmp_path):
    source_actor = torch.nn.Linear(3, 2)
    source_critic = torch.nn.Linear(3, 1)
    source_actor_optimizer = torch.optim.AdamW(source_actor.parameters(), lr=0.5, eps=1e-5)
    source_critic_optimizer = torch.optim.AdamW(source_critic.parameters(), lr=0.6, eps=1e-5)
    path = tmp_path / "iteration-000007.pt"
    torch.save(
        {
            "iteration": 7,
            "actor_state_dict": source_actor.state_dict(),
            "critic_state_dict": source_critic.state_dict(),
            "actor_optimizer_state_dict": source_actor_optimizer.state_dict(),
            "critic_optimizer_state_dict": source_critic_optimizer.state_dict(),
            "metadata": {"opponent_depth": 999, "input_channels": 999},
        },
        path,
    )

    actor = torch.nn.Linear(3, 2)
    critic = torch.nn.Linear(3, 1)
    actor_optimizer = torch.optim.AdamW(actor.parameters(), lr=0.1)
    critic_optimizer = torch.optim.AdamW(critic.parameters(), lr=0.1)
    payload = _load_checkpoint(path, actor, critic, actor_optimizer, critic_optimizer)
    current = {"betas": [0.8, 0.9], "eps": 1e-8, "weight_decay": 0.01}
    _apply_optimizer_config(actor_optimizer, 3e-5, current)

    assert payload["iteration"] == 7
    assert actor_optimizer.param_groups[0]["lr"] == 3e-5
    assert actor_optimizer.param_groups[0]["eps"] == 1e-8
    assert actor_optimizer.param_groups[0]["betas"] == (0.8, 0.9)


def test_training_mode_precedence_and_mode_defaults():
    assert _resolve_training_mode(3, 2, 1, 1) == 3
    assert _resolve_training_mode(None, 2, 1, 1) == 2
    assert _resolve_training_mode(4, 2, 1, 1) == 4
    assert _resolve_training_mode(5, 2, 1, 1) == 5
    assert _resolve_training_mode(6, 2, 1, 1) == 6
    config = _load_yaml("configs/ppo_train.yaml")
    _apply_mode_settings(config, 2)
    assert config["training"]["mode"] == 2
    assert config["environment"]["num_envs_per_color"] == 256
    assert config["ppo"]["minibatch_size"] == 1024

    config["_cli_overrides"] = ["num_envs_per_color", "minibatch_size"]
    config["environment"]["num_envs_per_color"] = 7
    config["ppo"]["minibatch_size"] = 8
    _apply_mode_settings(config, 3)
    assert config["environment"]["num_envs_per_color"] == 7
    assert config["ppo"]["minibatch_size"] == 8

    mode5 = _load_yaml("configs/ppo_train.yaml")
    _apply_mode_settings(mode5, 5)
    assert mode5["environment"]["num_envs_per_color"] == 256
    assert mode5["ppo"]["minibatch_size"] == 1024
    assert mode5["supervision"]["enabled"] is True

    mode5["_cli_overrides"] = ["supervision_enabled"]
    mode5["supervision"]["enabled"] = False
    _apply_mode_settings(mode5, 5)
    assert mode5["supervision"]["enabled"] is False


def test_search_opponent_replay_stores_equal_hardmax_ties_not_sampled_move():
    replay = SupervisionBuffer(capacity=4, board_size=5, seed=11)
    opponent = SearchPolicyOpponent(
        _TiedSearchAgent(),
        hardmax=False,
        temperature=10.0,
        minimum_temperature=1.0e-8,
        candidate_radius=2,
        candidate_pooling=True,
        supervision_buffer=replay,
    )
    boards = np.zeros((1, 5, 5), dtype=np.int8)
    opponent.select_moves(
        boards,
        np.ones(1, dtype=np.int8),
        np.full((1, 2), -1, dtype=np.int64),
    )
    target = replay.targets[0].float()
    assert torch.allclose(target[:3], torch.full((3,), 1.0 / 3.0), atol=2e-4)
    assert target[3:].eq(0).all()
    assert torch.isclose(target.sum(), torch.tensor(1.0), atol=3e-4)


def test_supervised_model_opponent_labels_its_own_states():
    teacher = _RecordingTeacher()
    opponent = SearchSupervisedModelOpponent(_LastMoveModelOpponent(), teacher)
    boards = np.zeros((2, 5, 5), dtype=np.int8)
    moves = opponent.select_moves(
        boards,
        np.asarray([1, 2], dtype=np.int8),
        np.full((2, 2), -1, dtype=np.int64),
    )
    assert teacher.calls == 2
    assert moves.shape == (2, 2)


def test_mode4_sparse_rewards_never_call_board_value_estimator():
    evaluator = _CountingEvaluator()
    env = VectorizedGomokuPPOEnv(
        num_envs_per_color=1,
        board_size=5,
        win_length=5,
        opponent=_FirstLegalOpponent(),
        evaluator=evaluator,
        forbidden_enabled=False,
        use_potential_rewards=False,
    )
    assert evaluator.calls == 0
    env.boards[0] = 0
    env.boards[0, 0, :4] = 1
    env.plies[0] = 4
    result = env.step(torch.tensor([4]), np.asarray([0]))
    assert result.dones.tolist() == [True]
    assert result.rewards.tolist() == [1.0]
    assert evaluator.calls == 0


def test_checkpoints_are_partitioned_only_by_rule_class(tmp_path):
    config = _load_yaml("configs/ppo_train.yaml")
    config["checkpoint"]["root"] = str(tmp_path)
    config["_checkpoint_category"] = "forbidden"
    assert _checkpoint_path(config, 7).parent.name == "forbidden"
    config["_checkpoint_category"] = "freestyle"
    assert _checkpoint_path(config, 7).parent.name == "freestyle"

    legacy = tmp_path / "iteration-000009.pt"
    torch.save({"metadata": {"forbidden_enabled": False}}, legacy)
    assert _latest_checkpoint(config) == legacy
    config["_checkpoint_category"] = "forbidden"
    assert _latest_checkpoint(config) is None


def test_default_teacher_controls_start_at_requested_values():
    config = _load_yaml("configs/ppo_train.yaml")
    assert config["supervision"]["temperature"]["initial"] == 10.0
    assert config["search_temperature"]["initial"] == 10.0
    assert config["supervision"]["coefficient_anneal_iterations"] == 100
    assert config["supervision"]["epsilon_anneal_iterations"] == 100
    assert config["supervision"]["temperature"]["anneal_iterations"] == 100
    assert config["search_temperature"]["anneal_iterations"] == 100
    assert config["supervision"]["replay_coefficient"] == 1.0
    assert config["ppo"]["enabled"] is True
    assert config["ppo"]["actor_loss_coefficient"] == 1.0
    assert config["ppo"]["critic_loss_coefficient"] == 1.0
    assert config["global_evaluation"]["interval"] == 100
    assert config["global_evaluation"]["games_per_color"] == 50
    total = 2 * config["environment"]["num_envs_per_color"]
    assert _policy_inference_batch_size(config) == total
    assert _search_parallel_roots(config) == total
    _apply_mode_settings(config, 2)
    assert _policy_inference_batch_size(config) == 512
    assert _search_parallel_roots(config) == 512


def test_training_controls_are_derived_from_completed_global_iterations():
    config = _load_yaml("configs/ppo_train.yaml")
    config["supervision"].update(
        coefficient=1.0,
        coefficient_minimum=0.0,
        coefficient_anneal_iterations=100,
        epsilon=1.0,
        epsilon_minimum=0.01,
        epsilon_anneal_iterations=100,
    )
    config["supervision"]["temperature"] = {
        "initial": 100.0,
        "minimum": 1.0,
        "anneal_iterations": 100,
    }
    config["search_temperature"] = {
        "policy": "softmax",
        "initial": 10.0,
        "minimum": 0.1,
        "anneal_iterations": 100,
    }
    start = _training_control_schedule(config, 0)
    halfway = _training_control_schedule(config, 50)
    resumed = _training_control_schedule(config, 100)
    assert start == {
        "supervision_coefficient": 1.0,
        "teacher_temperature": 100.0,
        "teacher_epsilon": 1.0,
        "search_temperature": 10.0,
    }
    assert halfway["supervision_coefficient"] == 0.5
    assert np.isclose(halfway["teacher_temperature"], 10.0)
    assert np.isclose(halfway["teacher_epsilon"], 0.1)
    assert np.isclose(halfway["search_temperature"], 1.0)
    assert resumed == {
        "supervision_coefficient": 0.0,
        "teacher_temperature": 1.0,
        "teacher_epsilon": 0.01,
        "search_temperature": 0.1,
    }
    assert _exponential_anneal(10.0, 0.1, 500, 100) == 0.1


def test_supervision_coefficient_is_annealed_only_for_modes_1_and_4():
    config = _load_yaml("configs/ppo_train.yaml")
    config["supervision"]["enabled"] = True
    config["supervision"]["replay_coefficient"] = 0.75
    controls = {"supervision_coefficient": 0.04}
    assert _mode_supervision_coefficient(config, 1, controls) == 0.04
    assert _mode_supervision_coefficient(config, 4, controls) == 0.04
    assert _mode_supervision_coefficient(config, 2, controls) == 0.75
    assert _mode_supervision_coefficient(config, 3, controls) == 0.75
    assert _mode_supervision_coefficient(config, 5, controls) == 0.75


def test_ppo_switch_and_nonpositive_coefficients_resolve_by_mode():
    config = _tiny_ppo_config()
    config["ppo"].update(
        enabled=False,
        actor_loss_coefficient=1.0,
        critic_loss_coefficient=1.0,
    )
    assert _ppo_update_controls(config, 2) == (False, 1.0, 1.0)
    assert _ppo_update_controls(config, 1) == (True, 1.0, 1.0)
    config["ppo"].update(
        enabled=True,
        actor_loss_coefficient=0.0,
        critic_loss_coefficient=-1.0,
    )
    assert _ppo_update_controls(config, 1) == (False, 0.0, -1.0)


def test_ppo_omits_actor_minibatch_forward_when_actor_coefficient_is_zero():
    actor = _CountingActor()
    critic = _CountingCritic()
    extractor = _CountingExtractor()
    metrics = _ppo_update(
        actor,
        critic,
        extractor,
        torch.optim.SGD(actor.parameters(), lr=0.01),
        torch.optim.SGD(critic.parameters(), lr=0.01),
        _tiny_ppo_batch(),
        _tiny_ppo_config(),
        torch.device("cpu"),
        entropy_coefficient=0.01,
        enabled=True,
        actor_coefficient=0.0,
        critic_coefficient=1.0,
    )
    assert actor.calls == 0
    assert critic.calls == 2
    assert metrics["ppo/actor_enabled"] == 0.0
    assert metrics["ppo/critic_enabled"] == 1.0
    assert metrics["ppo/actor_optimizer_updates"] == 0.0
    assert metrics["ppo/critic_optimizer_updates"] == 2.0


def test_ppo_omits_critic_minibatch_forward_when_critic_coefficient_is_zero():
    actor = _CountingActor()
    critic = _CountingCritic()
    extractor = _CountingExtractor()
    metrics = _ppo_update(
        actor,
        critic,
        extractor,
        torch.optim.SGD(actor.parameters(), lr=0.01),
        torch.optim.SGD(critic.parameters(), lr=0.01),
        _tiny_ppo_batch(),
        _tiny_ppo_config(),
        torch.device("cpu"),
        entropy_coefficient=0.01,
        enabled=True,
        actor_coefficient=1.0,
        critic_coefficient=0.0,
    )
    assert actor.calls == 2
    assert critic.calls == 0
    assert metrics["ppo/actor_enabled"] == 1.0
    assert metrics["ppo/critic_enabled"] == 0.0
    assert metrics["ppo/actor_optimizer_updates"] == 2.0
    assert metrics["ppo/critic_optimizer_updates"] == 0.0


def test_ppo_disabled_skips_all_minibatch_inference_and_gradients():
    actor = _CountingActor()
    critic = _CountingCritic()
    extractor = _CountingExtractor()
    metrics = _ppo_update(
        actor,
        critic,
        extractor,
        torch.optim.SGD(actor.parameters(), lr=0.01),
        torch.optim.SGD(critic.parameters(), lr=0.01),
        _tiny_ppo_batch(),
        _tiny_ppo_config(),
        torch.device("cpu"),
        entropy_coefficient=0.01,
        enabled=False,
        actor_coefficient=1.0,
        critic_coefficient=1.0,
    )
    assert actor.calls == critic.calls == extractor.calls == 0
    assert metrics["ppo/enabled"] == 0.0
    assert metrics["ppo/optimizer_updates"] == 0.0


def test_teacher_depth_and_global_evaluation_search_are_independent():
    base = load_config("configs/default.yaml")
    opponent = {
        "depth": 2,
        "topk_by_height": [10, 4, 1, 1, 1, 1, 1, 1],
        "candidate_radius": 2,
        "candidate_pooling": True,
        "counterfactual_priority": False,
        "counterfactual_priority_length": 8,
        "expert_mode": True,
        "parallel_roots": 32,
    }
    training = _search_config(base, opponent, force_counterfactual=True)
    evaluation = _search_config(base, opponent)
    teacher = _search_config(base, opponent, depth=1, force_counterfactual=True)
    assert training["search"]["counterfactual_priority"] is True
    assert training["search"]["expert_mode"] is False
    assert evaluation["search"]["depth"] == 2
    assert evaluation["search"]["topk_by_height"] == opponent["topk_by_height"]
    assert evaluation["search"]["counterfactual_priority"] is False
    assert evaluation["search"]["expert_mode"] is True
    assert evaluation["search"]["parallel_roots"] == 32
    assert teacher["search"]["depth"] == 1


def test_learning_rate_schedule_restarts_per_process_run():
    config = _load_yaml("configs/ppo_train.yaml")
    first = _scheduled_values(config, global_iteration=5000, run_iteration=1)
    later = _scheduled_values(
        config,
        global_iteration=5000,
        run_iteration=4 * int(config["optimizer"]["hold_iterations"]),
    )
    assert first[0] == config["optimizer"]["actor_lr"]
    assert first[1] == config["optimizer"]["critic_lr"]
    assert later[0] < first[0]
    assert later[1] < first[1]


def test_search_targets_use_equal_max_ties_and_candidate_epsilon():
    board = torch.zeros(1, 5, 5, dtype=torch.int8)
    board[0, 2, 2] = 1
    scores = torch.full((1, 25), -100_000, dtype=torch.int64)
    searched = torch.zeros((1, 25), dtype=torch.bool)
    scores[0, 1] = scores[0, 3] = 200
    searched[0, 1] = searched[0, 3] = True

    target = search_target_distribution(
        board,
        scores,
        searched,
        hardmax=True,
        temperature=1.0,
        epsilon=0.0,
        candidate_radius=2,
        candidate_pooling=True,
    )
    assert target[0, 1].item() == 0.5
    assert target[0, 3].item() == 0.5
    assert target.sum().item() == 1.0

    smoothed = search_target_distribution(
        board,
        scores,
        searched,
        hardmax=True,
        temperature=1.0,
        epsilon=0.005,
        candidate_radius=2,
        candidate_pooling=True,
    )
    assert smoothed[0, 0].item() > 0.0
    assert torch.isclose(smoothed.sum(), torch.tensor(1.0))


def test_supervision_buffer_stays_bounded_with_random_replacement():
    replay = SupervisionBuffer(capacity=3, board_size=5, seed=7)
    boards = torch.zeros(7, 5, 5, dtype=torch.int8)
    boards[:, 0, 0] = torch.arange(7, dtype=torch.int8)
    replay.add(
        boards,
        torch.ones(7, dtype=torch.int8),
        torch.full((7, 2), -1),
        torch.nn.functional.one_hot(torch.arange(7) % 25, 25).float(),
    )
    assert len(replay) == 3
    assert replay.boards.shape == (3, 5, 5)
    assert replay.sample_indices(10).numel() == 3


def test_supervised_soft_target_loss_is_finite_with_masked_illegal_logits():
    base = load_config()
    base["evaluator"]["device"] = "cpu"
    evaluator = build_evaluator(base)
    extractor = PPOFeatureExtractor(evaluator)
    actor = GomokuActor()
    optimizer = torch.optim.AdamW(actor.parameters(), lr=1e-5)
    replay = SupervisionBuffer(capacity=2, board_size=15, seed=3)
    boards = torch.zeros(2, 15, 15, dtype=torch.int8)
    boards[:, 7, 7] = 1
    targets = torch.zeros(2, 225)
    targets[:, 7 * 15 + 8] = 1.0
    replay.add(
        boards,
        torch.tensor([1, 2], dtype=torch.int8),
        torch.tensor([[7, 7], [7, 7]]),
        targets,
    )
    config = _load_yaml("configs/ppo_train.yaml")
    config["device"] = "cpu"
    config["precision"] = "fp32"
    config["features"]["d4_probability"] = 1.0
    config["supervision"]["enabled"] = True
    config["supervision"]["minibatch_size"] = 2
    metrics = _supervised_update(
        actor,
        extractor,
        optimizer,
        replay,
        config,
        torch.device("cpu"),
        coefficient=1.0,
        entropy_coefficient=0.01,
    )
    assert np.isfinite(metrics["supervision/loss"])
    assert metrics["supervision/entropy"] > 0.0
    assert metrics["supervision/entropy_loss"] < 0.0
    assert metrics["supervision/total_loss"] < metrics["supervision/loss"]
    assert metrics["supervision/updates"] == 1.0

    transition_metrics = _supervised_update(
        actor,
        extractor,
        optimizer,
        None,
        config,
        torch.device("cpu"),
        coefficient=1.0,
        transition_batch={
            "boards": boards,
            "players": torch.tensor([1, 2], dtype=torch.int8),
            "last_moves": torch.tensor([[7, 7], [7, 7]]),
            "teacher_targets": targets,
        },
    )
    assert np.isfinite(transition_metrics["supervision/loss"])
    assert transition_metrics["supervision/buffer_size"] == 0.0
    assert transition_metrics["supervision/transition_targets"] == 2.0


def test_actor_and_critic_use_independent_epoch_counts():
    actor = _CountingActor()
    critic = _CountingCritic()
    config = _tiny_ppo_config()
    config["ppo"]["actor_epochs"] = 1
    config["ppo"]["critic_epochs"] = 2
    config["ppo"]["kl_limits"]["enabled"] = False
    metrics = _ppo_update(
        actor,
        critic,
        _CountingExtractor(),
        torch.optim.SGD(actor.parameters(), lr=0.01),
        torch.optim.SGD(critic.parameters(), lr=0.01),
        _tiny_ppo_batch(),
        config,
        torch.device("cpu"),
        entropy_coefficient=0.0,
    )
    assert metrics["ppo/actor_epochs_completed"] == 1.0
    assert metrics["ppo/critic_epochs_completed"] == 2.0
    assert metrics["ppo/actor_optimizer_updates"] == 2.0
    assert metrics["ppo/critic_optimizer_updates"] == 4.0


def test_hard_kl_limit_restores_actor_at_epoch_boundary():
    actor = _CountingActor()
    critic = _CountingCritic()
    config = _tiny_ppo_config()
    config["ppo"]["actor_epochs"] = 3
    config["ppo"]["critic_epochs"] = 1
    config["ppo"]["kl_limits"] = {
        "enabled": True,
        "soft_limit": 1.0e-12,
        "hard_limit": 2.0e-12,
    }
    before = actor.bias.detach().clone()
    metrics = _ppo_update(
        actor,
        critic,
        _CountingExtractor(),
        torch.optim.SGD(actor.parameters(), lr=10.0),
        torch.optim.SGD(critic.parameters(), lr=0.01),
        _tiny_ppo_batch(),
        config,
        torch.device("cpu"),
        entropy_coefficient=0.0,
        critic_coefficient=0.0,
    )
    assert metrics["ppo/actor_hard_kl_reverted"] == 1.0
    assert torch.equal(actor.bias, before)


def test_visit_temperature_and_fifo_replay_semantics():
    visits = torch.tensor([[3.0, 3.0, 1.0, 0.0]])
    hard = visit_distribution(visits, 1.0e-9)
    assert torch.equal(hard, torch.tensor([[0.5, 0.5, 0.0, 0.0]]))
    soft = visit_distribution(visits, 1.0)
    assert torch.isclose(soft.sum(), torch.tensor(1.0))

    replay = MCTSFIFOBuffer(capacity=3, board_size=3)
    boards = torch.zeros(5, 3, 3, dtype=torch.int8)
    boards[:, 0, 0] = torch.arange(5, dtype=torch.int8)
    replay.add(
        boards,
        torch.ones(5, dtype=torch.int8),
        torch.full((5, 2), -1),
        torch.full((5, 9), 1.0 / 9.0),
        torch.arange(5, dtype=torch.float32),
    )
    assert len(replay) == 3
    assert set(replay.values.tolist()) == {2.0, 3.0, 4.0}


def test_q_win_rate_mapping_is_centered_and_order_preserving():
    mapped = q_as_win_rate(torch.tensor([-1.0, 0.0, 1.0]), coefficient=3.0)
    assert mapped[0] < mapped[1] < mapped[2]
    assert mapped[1].item() == pytest.approx(0.5)


@pytest.mark.parametrize("exponent", [-0.1, 1.0, float("nan")])
def test_mode6_rejects_invalid_parent_visit_exponent(exponent):
    config = _tiny_ppo_config()
    config["training"]["mode"] = 6
    config["mcts"] = {
        "num_envs": 2,
        "simulations": 2,
        "c_puct": 1.5,
        "parent_visit_exponent": exponent,
        "q_win_rate_coefficient": 3.0,
        "candidate_radius": 1,
        "minibatch_size": 2,
        "buffer_capacity": 8,
        "actor_epochs": 1,
        "critic_epochs": 1,
        "sampling_temperature": {
            "initial": 1.0,
            "minimum": 0.1,
            "anneal_iterations": 1,
        },
        "learning_temperature": 1.0,
    }
    with pytest.raises(ValueError, match="parent_visit_exponent"):
        _validate_config(config)


def test_tensor_puct_uses_integer_node_pool_and_exact_simulation_visits():
    actor = _CountingActor(board_size=3)
    critic = _CountingCritic()
    search = TensorPUCT(
        actor,
        critic,
        _CountingExtractor(),
        device=torch.device("cpu"),
        precision_context=lambda: torch.autocast("cpu", enabled=False),
        board_size=3,
        win_length=3,
        forbidden_enabled=False,
        simulations=3,
        c_puct=1.5,
        parent_visit_exponent=0.5,
        add_one_to_parent_visits=True,
        q_to_win_rate_enabled=True,
        q_win_rate_coefficient=3.0,
        candidate_radius=1,
        candidate_pooling=False,
    )
    result = search.search(
        torch.zeros(2, 3, 3, dtype=torch.int8),
        torch.ones(2, dtype=torch.int8),
        torch.full((2, 2), -1),
        sampling_temperature=1.0,
        learning_temperature=1.0,
    )
    assert result.root_visits.sum(1).tolist() == [3.0, 3.0]
    assert torch.allclose(result.learning_policy.sum(1), torch.ones(2))
    assert result.actions.shape == (2,)


def test_two_sided_self_play_collects_both_color_chains():
    evaluator = _ZeroEvaluator()
    env = VectorizedGomokuSelfPlayEnv(
        num_envs=2,
        board_size=5,
        win_length=5,
        evaluator=evaluator,
        forbidden_enabled=False,
    )
    config = _tiny_ppo_config()
    config["training"]["mode"] = 4
    config["environment"]["num_envs_per_color"] = 1
    config["environment"]["rollout_max_stones"] = 4
    batch, metrics = _collect_two_sided_self_play_rollout(
        env,
        _CountingActor(board_size=5),
        _CountingCritic(),
        _CountingExtractor(),
        config,
        torch.device("cpu"),
    )
    assert metrics["rollout/black_transitions"] > 0
    assert metrics["rollout/white_transitions"] > 0
    assert len(batch["actions"]) == 8
    assert batch["returns"].shape == batch["actions"].shape
