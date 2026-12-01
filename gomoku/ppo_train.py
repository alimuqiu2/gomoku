"""PPO warmup training against the configured counterfactual search agent."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch import nn
from torch.distributions import Categorical
from torch.nn import functional as F

from .config import load_config
from .factory import build_agent, build_evaluator
from .patterns import INITIAL_SCORES, encode_pattern, resolve_checkpoint
from .ppo_env import VectorizedGomokuPPOEnv, VectorizedGomokuSelfPlayEnv
from .ppo_features import PPOFeatureExtractor, apply_d4_batch, apply_d4_spatial_batch
from .ppo_mcts import (
    MCTSFIFOBuffer,
    TensorPUCT,
    collect_mcts_self_play,
    train_mcts_replay,
)
from .ppo_model import GomokuActor, GomokuCritic, trainable_parameter_count
from .ppo_supervision import (
    HybridOpeningOpponent,
    ModelPolicyOpponent,
    ModelStateSearchTeacher,
    SearchPolicyOpponent,
    SearchSupervisedModelOpponent,
    SupervisionBuffer,
)
from .swanlab_logger import SwanLabLogger


DEFAULT_TRAINING_MODE = 1
SELF_PLAY_MODES = (1, 4, 5)
VERSUS_MODES = (2, 3)


def _resolve_training_mode(
    cli_mode: int | None,
    yaml_mode: int | None,
    global_default: int | None = DEFAULT_TRAINING_MODE,
    function_default: int = 1,
) -> int:
    value = next(
        (candidate for candidate in (cli_mode, yaml_mode, global_default, function_default) if candidate is not None),
        None,
    )
    if value not in (1, 2, 3, 4, 5, 6):
        raise ValueError("training mode must be exactly one of 1, 2, 3, 4, 5, or 6")
    return int(value)


def _apply_mode_settings(config: dict[str, Any], mode: int) -> None:
    mode_config = config.get("modes", {}).get(str(mode), {})
    cli_overrides = set(config.get("_cli_overrides", []))
    if "num_envs_per_color" not in cli_overrides and "num_envs_per_color" in mode_config:
        config["environment"]["num_envs_per_color"] = int(mode_config["num_envs_per_color"])
    if "minibatch_size" not in cli_overrides and "ppo_minibatch_size" in mode_config:
        config["ppo"]["minibatch_size"] = int(mode_config["ppo_minibatch_size"])
    if (
        "supervision_enabled" not in cli_overrides
        and "supervision_enabled" in mode_config
    ):
        config.setdefault("supervision", {})["enabled"] = bool(
            mode_config["supervision_enabled"]
        )
    config.setdefault("training", {})["mode"] = mode


def _policy_inference_batch_size(config: dict[str, Any]) -> int:
    total_environments = 2 * int(config["environment"]["num_envs_per_color"])
    configured = config["environment"].get("policy_inference_batch_size")
    return total_environments if configured is None else int(configured)


def _search_parallel_roots(config: dict[str, Any]) -> int:
    configured = config["opponent"].get("parallel_roots")
    if int(config.get("training", {}).get("mode", DEFAULT_TRAINING_MODE)) == 6:
        default_roots = int(config.get("mcts", {}).get("num_envs", 256))
    else:
        default_roots = 2 * int(config["environment"]["num_envs_per_color"])
    return (
        default_roots
        if configured is None
        else int(configured)
    )


def _load_yaml(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise TypeError("PPO YAML root must be a mapping")
    payload["_config_path"] = str(config_path)
    return payload


def _device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(value)


def _validate_config(config: dict[str, Any], *, smoke_test: bool = False) -> None:
    del smoke_test  # Smoke tests use smaller values, but the same validity rules.
    per_color = int(config["environment"]["num_envs_per_color"])
    rollout_max_stones = int(config["environment"].get("rollout_max_stones", 128))
    mode = int(config.get("training", {}).get("mode", DEFAULT_TRAINING_MODE))
    if mode not in (1, 2, 3, 4, 5, 6):
        raise ValueError("training mode must be exactly one of 1, 2, 3, 4, 5, or 6")
    ppo = config["ppo"]
    actor_coefficient = float(ppo.get("actor_loss_coefficient", 1.0))
    critic_coefficient = float(ppo.get("critic_loss_coefficient", 1.0))
    ppo_active = mode != 6 and (
        (mode in (1, 4) or bool(ppo.get("enabled", True)))
        and (actor_coefficient > 0.0 or critic_coefficient > 0.0)
    )
    minibatch = int(ppo["minibatch_size"])
    maximum_transitions = 2 * per_color * math.ceil(rollout_max_stones / 2)
    if per_color <= 0 or rollout_max_stones <= 0:
        raise ValueError("environment sizes must be positive")
    if _policy_inference_batch_size(config) <= 0:
        raise ValueError("environment.policy_inference_batch_size must be positive or null")
    if ppo_active and (minibatch <= 0 or minibatch > maximum_transitions):
        raise ValueError(
            "ppo.minibatch_size must fit at least one theoretical rollout batch"
        )
    if ppo_active and actor_coefficient > 0.0 and int(ppo["actor_epochs"]) <= 0:
        raise ValueError("ppo.actor_epochs must be positive")
    if ppo_active and critic_coefficient > 0.0 and int(ppo["critic_epochs"]) <= 0:
        raise ValueError("ppo.critic_epochs must be positive")
    kl_limits = ppo.get("kl_limits", {})
    if bool(kl_limits.get("enabled", True)):
        soft = float(kl_limits.get("soft_limit", 0.01))
        hard = float(kl_limits.get("hard_limit", 1.0))
        if soft <= 0.0 or hard <= soft:
            raise ValueError("PPO KL limits require 0 < soft_limit < hard_limit")
    if int(config.get("iterations", 0)) <= 0:
        raise ValueError("iterations must be positive")
    opponent = config["opponent"]
    if int(opponent["depth"]) <= 0:
        raise ValueError("opponent.depth must be positive")
    if not list(opponent["topk_by_height"]) or any(
        int(value) <= 0 for value in opponent["topk_by_height"]
    ):
        raise ValueError("opponent.topk_by_height must contain positive values")
    parallel_roots = opponent.get("parallel_roots")
    if parallel_roots is not None and int(parallel_roots) <= 0:
        raise ValueError("opponent.parallel_roots must be positive or null")
    supervision = config.get("supervision", {})
    if str(supervision.get("teacher_policy", "softmax")) not in ("hardmax", "softmax"):
        raise ValueError("supervision.teacher_policy must be hardmax or softmax")
    if int(supervision.get("buffer_capacity", 65536)) <= 0:
        raise ValueError("supervision.buffer_capacity must be positive")
    if int(supervision.get("minibatch_size", 512)) <= 0:
        raise ValueError("supervision.minibatch_size must be positive")
    coefficient = float(supervision.get("coefficient", 1.0))
    coefficient_minimum = float(supervision.get("coefficient_minimum", 0.0))
    if not 0.0 <= coefficient_minimum <= coefficient <= 1.0:
        raise ValueError(
            "supervision coefficient must satisfy 0 <= minimum <= initial <= 1"
        )
    if int(supervision.get("coefficient_anneal_iterations", 100)) <= 0:
        raise ValueError("supervision.coefficient_anneal_iterations must be positive")
    replay_coefficient = float(supervision.get("replay_coefficient", 1.0))
    if not math.isfinite(replay_coefficient):
        raise ValueError("supervision.replay_coefficient must be finite")
    for name in ("actor_loss_coefficient", "critic_loss_coefficient"):
        if not math.isfinite(float(config["ppo"].get(name, 1.0))):
            raise ValueError(f"ppo.{name} must be finite")
    epsilon = float(supervision.get("epsilon", 0.005))
    epsilon_minimum = float(supervision.get("epsilon_minimum", 1.0e-12))
    if epsilon_minimum <= 0.0 or epsilon < epsilon_minimum:
        raise ValueError("supervision epsilon must be positive and above its minimum")
    if int(supervision.get("epsilon_anneal_iterations", 100)) <= 0:
        raise ValueError("supervision.epsilon_anneal_iterations must be positive")
    teacher_temperature = supervision.get("temperature", {})
    teacher_minimum = float(teacher_temperature.get("minimum", 1.0e-8))
    teacher_initial = float(teacher_temperature.get("initial", 10.0))
    if teacher_minimum <= 0.0 or teacher_initial < teacher_minimum:
        raise ValueError("teacher temperature must be positive and above its minimum")
    if int(teacher_temperature.get("anneal_iterations", 100)) <= 0:
        raise ValueError("supervision.temperature.anneal_iterations must be positive")
    if str(config.get("search_temperature", {}).get("policy", "softmax")) not in (
        "hardmax",
        "softmax",
    ):
        raise ValueError("search_temperature.policy must be hardmax or softmax")
    search_temperature = config.get("search_temperature", {})
    search_minimum = float(search_temperature.get("minimum", 1.0e-8))
    search_initial = float(search_temperature.get("initial", 10.0))
    if search_minimum <= 0.0 or search_initial < search_minimum:
        raise ValueError("search temperature must be positive and above its minimum")
    if int(search_temperature.get("anneal_iterations", 100)) <= 0:
        raise ValueError("search_temperature.anneal_iterations must be positive")
    if mode == 3 and int(config.get("mode3", {}).get("switch_stones", 20)) < 0:
        raise ValueError("mode3.switch_stones must be non-negative")
    self_play = config.get("self_play", {})
    if bool(self_play.get("collect_both_players", False)) and mode not in (1, 4, 5):
        raise ValueError("self_play.collect_both_players is only valid in modes 1, 4, and 5")
    if mode == 6:
        mcts = config.get("mcts", {})
        if int(mcts.get("num_envs", 256)) <= 0:
            raise ValueError("mcts.num_envs must be positive")
        if int(mcts.get("simulations", 500)) <= 0:
            raise ValueError("mcts.simulations must be positive")
        c_puct = float(mcts.get("c_puct", 1.5))
        if not math.isfinite(c_puct) or c_puct < 0.0:
            raise ValueError("mcts.c_puct must be finite and non-negative")
        exponent = float(mcts.get("parent_visit_exponent", 0.5))
        if not math.isfinite(exponent) or exponent < 0.0 or exponent >= 1.0:
            raise ValueError("mcts.parent_visit_exponent must satisfy 0 <= value < 1")
        q_coefficient = float(mcts.get("q_win_rate_coefficient", 3.0))
        if not math.isfinite(q_coefficient) or q_coefficient <= 0.0:
            raise ValueError("mcts.q_win_rate_coefficient must be finite and positive")
        if int(mcts.get("candidate_radius", 2)) < 0:
            raise ValueError("mcts.candidate_radius must be non-negative")
        if int(mcts.get("minibatch_size", 512)) <= 0:
            raise ValueError("mcts.minibatch_size must be positive")
        if int(mcts.get("buffer_capacity", 65536)) <= 0:
            raise ValueError("mcts.buffer_capacity must be positive")
        if int(mcts.get("actor_epochs", 2)) <= 0 or int(mcts.get("critic_epochs", 2)) <= 0:
            raise ValueError("MCTS actor and critic epochs must be positive")
        sampling_temperature = mcts.get("sampling_temperature", {})
        sampling_initial = float(sampling_temperature.get("initial", 10.0))
        sampling_minimum = float(sampling_temperature.get("minimum", 1.0e-8))
        if sampling_minimum <= 0.0 or sampling_initial < sampling_minimum:
            raise ValueError("MCTS sampling temperature must be positive")
        if int(sampling_temperature.get("anneal_iterations", 100)) <= 0:
            raise ValueError("MCTS sampling temperature anneal_iterations must be positive")
        if float(mcts.get("learning_temperature", 1.0)) <= 0.0:
            raise ValueError("mcts.learning_temperature must be positive")
    global_evaluation = config.get("global_evaluation", {})
    if int(global_evaluation.get("interval", 100)) <= 0:
        raise ValueError("global_evaluation.interval must be positive")
    if int(global_evaluation.get("games_per_color", 50)) <= 0:
        raise ValueError("global_evaluation.games_per_color must be positive")


def _precision_context(device: torch.device, precision: str):
    if device.type != "cuda":
        return nullcontext()
    if precision == "bf16":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    if precision == "fp16":
        return torch.autocast("cuda", dtype=torch.float16)
    return nullcontext()


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _explained_variance(prediction: torch.Tensor, target: torch.Tensor) -> float:
    prediction = prediction.float()
    target = target.float()
    variance = torch.var(target, unbiased=False)
    if float(variance.item()) <= 1.0e-12:
        return float("nan")
    return float((1.0 - torch.var(target - prediction, unbiased=False) / variance).item())


def _scheduled_values(
    config: dict[str, Any], global_iteration: int, run_iteration: int
) -> tuple[float, float, float]:
    optim = config["optimizer"]
    hold = max(1, int(optim.get("hold_iterations", 50)))
    factor = 1.0 if run_iteration <= hold else math.sqrt(hold / float(run_iteration))
    actor_lr = max(float(optim["actor_lr_min"]), float(optim["actor_lr"]) * factor)
    critic_lr = max(float(optim["critic_lr_min"]), float(optim["critic_lr"]) * factor)
    ppo = config["ppo"]
    duration = max(1, int(ppo.get("entropy_decay_iterations", config["iterations"])))
    progress = min(1.0, max(0.0, (global_iteration - 1) / max(1, duration - 1)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    entropy = float(ppo["entropy_final"]) + (
        float(ppo["entropy_initial"]) - float(ppo["entropy_final"])
    ) * cosine
    return actor_lr, critic_lr, max(0.0, entropy)


def _linear_anneal(
    initial: float, minimum: float, completed_iterations: int, total_iterations: int
) -> float:
    progress = min(1.0, max(0.0, completed_iterations / float(total_iterations)))
    if progress <= 0.0:
        return float(initial)
    if progress >= 1.0:
        return float(minimum)
    return float(initial) + (float(minimum) - float(initial)) * progress


def _exponential_anneal(
    initial: float, minimum: float, completed_iterations: int, total_iterations: int
) -> float:
    progress = min(1.0, max(0.0, completed_iterations / float(total_iterations)))
    initial = float(initial)
    minimum = float(minimum)
    if progress <= 0.0 or initial == minimum:
        return initial
    if progress >= 1.0:
        return minimum
    return initial * math.exp(math.log(minimum / initial) * progress)


def _training_control_schedule(
    config: dict[str, Any], completed_iterations: int
) -> dict[str, float]:
    supervision = config.get("supervision", {})
    teacher_temperature = supervision.get("temperature", {})
    search_temperature = config.get("search_temperature", {})
    return {
        "supervision_coefficient": _linear_anneal(
            float(supervision.get("coefficient", 1.0)),
            float(supervision.get("coefficient_minimum", 0.0)),
            completed_iterations,
            int(supervision.get("coefficient_anneal_iterations", 100)),
        ),
        "teacher_temperature": _exponential_anneal(
            float(teacher_temperature.get("initial", 10.0)),
            float(teacher_temperature.get("minimum", 1.0e-8)),
            completed_iterations,
            int(teacher_temperature.get("anneal_iterations", 100)),
        ),
        "teacher_epsilon": _exponential_anneal(
            float(supervision.get("epsilon", 0.005)),
            float(supervision.get("epsilon_minimum", 1.0e-12)),
            completed_iterations,
            int(supervision.get("epsilon_anneal_iterations", 100)),
        ),
        "search_temperature": _exponential_anneal(
            float(search_temperature.get("initial", 10.0)),
            float(search_temperature.get("minimum", 1.0e-8)),
            completed_iterations,
            int(search_temperature.get("anneal_iterations", 100)),
        ),
    }


def _mode_supervision_coefficient(
    config: dict[str, Any], mode: int, controls: dict[str, float]
) -> float:
    supervision = config.get("supervision", {})
    if not bool(supervision.get("enabled", True)):
        return 0.0
    if mode in (1, 4):
        return float(controls["supervision_coefficient"])
    return float(supervision.get("replay_coefficient", 1.0))


def _ppo_update_controls(config: dict[str, Any], mode: int) -> tuple[bool, float, float]:
    ppo = config["ppo"]
    actor_coefficient = float(ppo.get("actor_loss_coefficient", 1.0))
    critic_coefficient = float(ppo.get("critic_loss_coefficient", 1.0))
    enabled = True if mode in (1, 4) else bool(ppo.get("enabled", True))
    if actor_coefficient <= 0.0 and critic_coefficient <= 0.0:
        enabled = False
    return enabled, actor_coefficient, critic_coefficient


@torch.inference_mode()
def _policy_values(
    actor: GomokuActor,
    critic: GomokuCritic,
    extractor: PPOFeatureExtractor,
    boards: torch.Tensor,
    players: torch.Tensor,
    last_moves: torch.Tensor,
    device: torch.device,
    precision: str,
    batch_size: int,
    sample: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    actions_parts: list[torch.Tensor] = []
    log_prob_parts: list[torch.Tensor] = []
    entropy_parts: list[torch.Tensor] = []
    value_parts: list[torch.Tensor] = []
    for start in range(0, len(boards), batch_size):
        stop = min(start + batch_size, len(boards))
        chunk_boards = boards[start:stop].to(device)
        chunk_players = players[start:stop].to(device)
        chunk_last = last_moves[start:stop].to(device)
        features = extractor(chunk_boards, chunk_players, chunk_last).float()
        legal = chunk_boards.eq(0)
        with _precision_context(device, precision):
            logits = actor(features, legal)
            values = critic(features)
        distribution = Categorical(logits=logits.float())
        actions = distribution.sample() if sample else logits.argmax(1)
        actions_parts.append(actions.cpu())
        log_prob_parts.append(distribution.log_prob(actions).cpu())
        entropy_parts.append(distribution.entropy().cpu())
        value_parts.append(values.float().cpu())
    return (
        torch.cat(actions_parts),
        torch.cat(log_prob_parts),
        torch.cat(entropy_parts),
        torch.cat(value_parts),
    )


@torch.inference_mode()
def _critic_state_values(
    critic: GomokuCritic,
    extractor: PPOFeatureExtractor,
    boards: torch.Tensor,
    players: torch.Tensor,
    last_moves: torch.Tensor,
    device: torch.device,
    precision: str,
    batch_size: int,
) -> torch.Tensor:
    outputs: list[torch.Tensor] = []
    for start in range(0, len(boards), batch_size):
        stop = min(start + batch_size, len(boards))
        features = extractor(
            boards[start:stop].to(device),
            players[start:stop].to(device),
            last_moves[start:stop].to(device),
        ).float()
        with _precision_context(device, precision):
            outputs.append(critic(features).float().cpu())
    return torch.cat(outputs)


def _normalize_advantages(
    advantages: torch.Tensor, players: torch.Tensor, enabled: bool
) -> torch.Tensor:
    if not enabled:
        return advantages
    result = advantages.clone()
    for player in (1, 2):
        mask = players.eq(player)
        if mask.any():
            values = advantages[mask]
            result[mask] = (values - values.mean()) / values.std(unbiased=False).clamp_min(1.0e-8)
    return result


def _zero_sum_bootstrap(
    own_values: torch.Tensor,
    opponent_values: torch.Tensor,
    value_bound: float,
) -> torch.Tensor:
    """Project two viewpoint estimates onto V(s,p) == -V(s,3-p)."""
    return (0.5 * (own_values - opponent_values)).clamp(
        -float(value_bound), float(value_bound)
    )


def _collect_rollout(
    env: VectorizedGomokuPPOEnv,
    actor: GomokuActor,
    critic: GomokuCritic,
    extractor: PPOFeatureExtractor,
    config: dict[str, Any],
    device: torch.device,
    learner_teacher: ModelStateSearchTeacher | None = None,
    teacher_targets_to_transitions: bool = True,
) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    rollout_max_stones = int(config["environment"].get("rollout_max_stones", 128))
    inference_batch = _policy_inference_batch_size(config)
    precision = str(config.get("precision", "bf16"))
    environment_ids_list: list[torch.Tensor] = []
    boards_list: list[torch.Tensor] = []
    players_list: list[torch.Tensor] = []
    last_list: list[torch.Tensor] = []
    actions_list: list[torch.Tensor] = []
    values_list: list[torch.Tensor] = []
    rewards_list: list[torch.Tensor] = []
    dones_list: list[torch.Tensor] = []
    entropy_list: list[torch.Tensor] = []
    teacher_targets_list: list[torch.Tensor] = []
    outcome_totals = {
        "completed_black": 0,
        "black_wins": 0,
        "black_losses": 0,
        "black_draws": 0,
        "completed_white": 0,
        "white_wins": 0,
        "white_losses": 0,
        "white_draws": 0,
    }
    search_seconds = 0.0
    active = np.ones(env.num_envs, dtype=bool)
    completed = np.zeros(env.num_envs, dtype=bool)
    truncated = np.zeros(env.num_envs, dtype=bool)
    sampling_started = time.perf_counter()
    for _ in range(rollout_max_stones):
        active_ids = np.flatnonzero(active)
        if not len(active_ids):
            break
        boards, players, last_moves = env.snapshot(active_ids)
        actions, _, entropy, values = _policy_values(
            actor,
            critic,
            extractor,
            boards,
            players,
            last_moves,
            device,
            precision,
            inference_batch,
            sample=True,
        )
        if learner_teacher is not None:
            observation = learner_teacher.observe(boards, players, last_moves)
            if teacher_targets_to_transitions:
                if observation.targets is None:
                    raise RuntimeError("transition teacher did not return targets")
                teacher_targets_list.append(observation.targets)
        result = env.step(actions, active_ids)
        environment_ids_list.append(torch.from_numpy(active_ids.copy()))
        boards_list.append(boards)
        players_list.append(players)
        last_list.append(last_moves)
        actions_list.append(actions)
        values_list.append(values)
        rewards_list.append(result.rewards)
        dones_list.append(result.dones)
        entropy_list.append(entropy)
        search_seconds += result.search_seconds
        step_done = result.dones.numpy()
        done_ids = active_ids[step_done]
        reached_limit = (~step_done) & (
            env.plies[active_ids] >= rollout_max_stones
        )
        truncated_ids_at_step = active_ids[reached_limit]
        completed[done_ids] = True
        truncated[truncated_ids_at_step] = True
        active[done_ids] = False
        active[truncated_ids_at_step] = False
        for key in outcome_totals:
            outcome_totals[key] += int(getattr(result, key))

    # Defensive fallback for nonstandard environments that advance zero stones.
    if active.any():
        truncated[active] = True
        active[:] = False
    truncated_ids = np.flatnonzero(truncated)
    bootstrap_values = torch.zeros(env.num_envs)
    zero_sum_residual_before = 0.0
    zero_sum_correction = 0.0
    if len(truncated_ids):
        final_boards, final_players, final_last = env.snapshot(truncated_ids)
        own_values = _critic_state_values(
            critic,
            extractor,
            final_boards,
            final_players,
            final_last,
            device,
            precision,
            inference_batch,
        )
        opponent_values = _critic_state_values(
            critic,
            extractor,
            final_boards,
            3 - final_players,
            final_last,
            device,
            precision,
            inference_batch,
        )
        value_bound = max(
            abs(float(config["reward"]["terminal_win"])),
            abs(float(config["reward"]["terminal_loss"])),
        )
        corrected_values = _zero_sum_bootstrap(
            own_values, opponent_values, value_bound
        )
        zero_sum_residual_before = float((own_values + opponent_values).abs().mean().item())
        zero_sum_correction = float((corrected_values - own_values).abs().mean().item())
        bootstrap_values[torch.from_numpy(truncated_ids)] = corrected_values

    advantages_list = [torch.empty_like(rewards) for rewards in rewards_list]
    next_values = bootstrap_values
    next_gae = torch.zeros(env.num_envs)
    gamma = float(config["ppo"]["gamma"])
    gae_lambda = float(config["ppo"]["gae_lambda"])
    for step in range(len(rewards_list) - 1, -1, -1):
        environment_ids = environment_ids_list[step]
        nonterminal = ~dones_list[step]
        delta = (
            rewards_list[step]
            + gamma * nonterminal.float() * next_values[environment_ids]
            - values_list[step]
        )
        current_gae = (
            delta
            + gamma
            * gae_lambda
            * nonterminal.float()
            * next_gae[environment_ids]
        )
        advantages_list[step] = current_gae
        next_values[environment_ids] = values_list[step]
        next_gae[environment_ids] = current_gae

    flat_players = torch.cat(players_list)
    flat_advantages = torch.cat(advantages_list)
    normalized = _normalize_advantages(
        flat_advantages,
        flat_players,
        bool(config["ppo"].get("normalize_advantage_by_color", True)),
    )
    batch = {
        "boards": torch.cat(boards_list),
        "players": flat_players,
        "last_moves": torch.cat(last_list),
        "actions": torch.cat(actions_list),
        "old_values": torch.cat(values_list),
        "returns": torch.cat(
            [advantage + value for advantage, value in zip(advantages_list, values_list)]
        ),
        "advantages": normalized,
        "raw_advantages": flat_advantages,
        "rewards": torch.cat(rewards_list),
        "dones": torch.cat(dones_list),
        "rollout_entropy": torch.cat(entropy_list),
    }
    if teacher_targets_list:
        batch["teacher_targets"] = torch.cat(teacher_targets_list)
    final_plies = env.plies.astype(np.float32).copy()
    black = env.learner_players == 1
    white = ~black
    reset_started = time.perf_counter()
    reset_search_seconds = env.reset_all()
    reset_seconds = time.perf_counter() - reset_started
    teacher_observation = (
        learner_teacher.consume_metrics() if learner_teacher is not None else None
    )
    elapsed = time.perf_counter() - sampling_started
    metrics = {
        "time/sampling_seconds": elapsed,
        "time/search_seconds": search_seconds + reset_search_seconds,
        "time/reset_seconds": reset_seconds,
        "time/reset_search_seconds": reset_search_seconds,
        "environment/completed_black": float(outcome_totals["completed_black"]),
        "environment/completed_white": float(outcome_totals["completed_white"]),
        "environment/completion_rate": float(completed.mean()),
        "environment/truncation_rate": float(truncated.mean()),
        "environment/truncated_black": float(np.sum(truncated & black)),
        "environment/truncated_white": float(np.sum(truncated & white)),
        "environment/black_truncation_rate": float(np.mean(truncated[black])),
        "environment/white_truncation_rate": float(np.mean(truncated[white])),
        "critic/truncated_zero_sum_residual_before": zero_sum_residual_before,
        "critic/truncated_zero_sum_correction": zero_sum_correction,
        "critic/truncated_zero_sum_residual_after": 0.0,
        "environment/mean_stones": float(final_plies.mean()),
        "environment/mean_completed_stones": (
            float(final_plies[completed].mean()) if completed.any() else 0.0
        ),
        "environment/mean_truncated_stones": (
            float(final_plies[truncated].mean()) if truncated.any() else 0.0
        ),
        "outcome/black_win_rate": outcome_totals["black_wins"] / max(1, outcome_totals["completed_black"]),
        "outcome/black_loss_rate": outcome_totals["black_losses"] / max(1, outcome_totals["completed_black"]),
        "outcome/black_draw_rate": outcome_totals["black_draws"] / max(1, outcome_totals["completed_black"]),
        "outcome/white_win_rate": outcome_totals["white_wins"] / max(1, outcome_totals["completed_white"]),
        "outcome/white_loss_rate": outcome_totals["white_losses"] / max(1, outcome_totals["completed_white"]),
        "outcome/white_draw_rate": outcome_totals["white_draws"] / max(1, outcome_totals["completed_white"]),
        "outcome/black_wins_per_started": outcome_totals["black_wins"] / env.num_envs_per_color,
        "outcome/white_wins_per_started": outcome_totals["white_wins"] / env.num_envs_per_color,
        "environment/mean_finished_length": (
            float(final_plies[completed].mean()) if completed.any() else 0.0
        ),
        "rollout/steps_executed": float(len(rewards_list)),
        "rollout/max_stones": float(rollout_max_stones),
        "rollout/transitions": float(len(batch["actions"])),
        "rollout/black_transitions": float(flat_players.eq(1).sum().item()),
        "rollout/white_transitions": float(flat_players.eq(2).sum().item()),
        "rollout/reward_mean": float(batch["rewards"].mean().item()),
        "rollout/advantage_mean": float(flat_advantages.mean().item()),
        "rollout/advantage_std": float(flat_advantages.std(unbiased=False).item()),
        "rollout/entropy": float(batch["rollout_entropy"].mean().item()),
        "supervision/teacher_targets_added": float(
            0 if teacher_observation is None else teacher_observation.target_count
        ),
    }
    return batch, metrics


def _collect_two_sided_self_play_rollout(
    env: VectorizedGomokuSelfPlayEnv,
    actor: GomokuActor,
    critic: GomokuCritic,
    extractor: PPOFeatureExtractor,
    config: dict[str, Any],
    device: torch.device,
    learner_teacher: ModelStateSearchTeacher | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    """Collect both interleaved color chains from the same self-play games."""
    rollout_max_stones = int(config["environment"].get("rollout_max_stones", 128))
    inference_batch = _policy_inference_batch_size(config)
    precision = str(config.get("precision", "bf16"))
    use_potential = int(config["training"]["mode"]) != 4
    value_limit = float(config["reward"]["value_limit"])
    boards_parts: list[torch.Tensor] = []
    players_parts: list[torch.Tensor] = []
    last_parts: list[torch.Tensor] = []
    actions_parts: list[torch.Tensor] = []
    values_parts: list[torch.Tensor] = []
    entropy_parts: list[torch.Tensor] = []
    environment_parts: list[torch.Tensor] = []
    potential_parts: list[torch.Tensor] = []
    teacher_parts: list[torch.Tensor] = []
    active = np.ones(env.num_envs, dtype=bool)
    completed = np.zeros(env.num_envs, dtype=bool)
    truncated = np.zeros(env.num_envs, dtype=bool)
    winners = np.zeros(env.num_envs, dtype=np.int8)
    started = time.perf_counter()
    for _ in range(rollout_max_stones):
        ids = np.flatnonzero(active)
        if not len(ids):
            break
        boards, players, last_moves = env.snapshot(ids)
        actions, _, entropy, values = _policy_values(
            actor,
            critic,
            extractor,
            boards,
            players,
            last_moves,
            device,
            precision,
            inference_batch,
            sample=True,
        )
        potentials = (
            env.potential(ids, players.numpy(), value_limit)
            if use_potential
            else np.zeros(len(ids), dtype=np.float32)
        )
        if learner_teacher is not None:
            observation = learner_teacher.observe(boards, players, last_moves)
            if observation.targets is not None:
                teacher_parts.append(observation.targets)
        result = env.step(actions, ids)
        boards_parts.append(boards)
        players_parts.append(players)
        last_parts.append(last_moves)
        actions_parts.append(actions)
        values_parts.append(values)
        entropy_parts.append(entropy)
        environment_parts.append(torch.from_numpy(ids.copy()))
        potential_parts.append(torch.from_numpy(potentials))
        done = result.dones.numpy()
        finished = ids[done]
        completed[finished] = True
        winners[finished] = result.winners.numpy()[done]
        active[finished] = False
        reached_limit = (~done) & (env.plies[ids] >= rollout_max_stones)
        limited = ids[reached_limit]
        truncated[limited] = True
        active[limited] = False
    if active.any():
        truncated[active] = True
        active[:] = False

    flat_boards = torch.cat(boards_parts)
    flat_players = torch.cat(players_parts)
    flat_last = torch.cat(last_parts)
    flat_actions = torch.cat(actions_parts)
    flat_values = torch.cat(values_parts)
    flat_entropy = torch.cat(entropy_parts)
    flat_envs = torch.cat(environment_parts).long()
    flat_potentials = torch.cat(potential_parts).float()
    chain_ids = flat_envs * 2 + flat_players.long() - 1
    rewards = torch.zeros(len(flat_actions), dtype=torch.float32)
    dones = torch.zeros(len(flat_actions), dtype=torch.bool)
    last_by_chain = torch.full((env.num_envs * 2,), -1, dtype=torch.long)
    for index, chain in enumerate(chain_ids.tolist()):
        previous = int(last_by_chain[chain].item())
        if previous >= 0:
            rewards[previous] = flat_potentials[index] - flat_potentials[previous]
        last_by_chain[chain] = index

    bootstrap = torch.zeros(env.num_envs * 2)
    truncated_ids = np.flatnonzero(truncated)
    if len(truncated_ids):
        final_boards = torch.from_numpy(env.boards[truncated_ids].copy())
        final_last = torch.from_numpy(env.last_moves[truncated_ids].copy())
        black_players = torch.ones(len(truncated_ids), dtype=torch.int8)
        white_players = torch.full((len(truncated_ids),), 2, dtype=torch.int8)
        black_values = _critic_state_values(
            critic,
            extractor,
            final_boards,
            black_players,
            final_last,
            device,
            precision,
            inference_batch,
        )
        white_values = _critic_state_values(
            critic,
            extractor,
            final_boards,
            white_players,
            final_last,
            device,
            precision,
            inference_batch,
        )
        bound = max(
            abs(float(config["reward"]["terminal_win"])),
            abs(float(config["reward"]["terminal_loss"])),
        )
        corrected_black = _zero_sum_bootstrap(black_values, white_values, bound)
        corrected_white = -corrected_black
        ids_tensor = torch.from_numpy(truncated_ids).long()
        bootstrap[ids_tensor * 2] = corrected_black
        bootstrap[ids_tensor * 2 + 1] = corrected_white
        if use_potential:
            black_phi = torch.from_numpy(
                env.potential(truncated_ids, np.ones(len(truncated_ids)), value_limit)
            )
            white_phi = -black_phi
        else:
            black_phi = torch.zeros(len(truncated_ids))
            white_phi = torch.zeros(len(truncated_ids))
        for local, env_id in enumerate(truncated_ids):
            for player_index, final_phi in ((0, black_phi[local]), (1, white_phi[local])):
                sample = int(last_by_chain[env_id * 2 + player_index].item())
                if sample >= 0:
                    rewards[sample] = final_phi - flat_potentials[sample]

    for env_id in np.flatnonzero(completed):
        for player_index in (0, 1):
            sample = int(last_by_chain[env_id * 2 + player_index].item())
            if sample < 0:
                continue
            player = player_index + 1
            outcome = (
                0.0
                if winners[env_id] == 0
                else (1.0 if winners[env_id] == player else -1.0)
            )
            rewards[sample] = outcome - flat_potentials[sample]
            dones[sample] = True

    advantages = torch.empty_like(rewards)
    next_values = bootstrap.clone()
    next_gae = torch.zeros_like(bootstrap)
    gamma = float(config["ppo"]["gamma"])
    gae_lambda = float(config["ppo"]["gae_lambda"])
    for index in range(len(rewards) - 1, -1, -1):
        chain = chain_ids[index]
        nonterminal = ~dones[index]
        delta = rewards[index] + gamma * nonterminal * next_values[chain] - flat_values[index]
        current = delta + gamma * gae_lambda * nonterminal * next_gae[chain]
        advantages[index] = current
        next_values[chain] = flat_values[index]
        next_gae[chain] = current
    normalized = _normalize_advantages(
        advantages,
        flat_players,
        bool(config["ppo"].get("normalize_advantage_by_color", True)),
    )
    batch = {
        "boards": flat_boards,
        "players": flat_players,
        "last_moves": flat_last,
        "actions": flat_actions,
        "old_values": flat_values,
        "returns": advantages + flat_values,
        "advantages": normalized,
        "raw_advantages": advantages,
        "rewards": rewards,
        "dones": dones,
        "rollout_entropy": flat_entropy,
    }
    if teacher_parts:
        batch["teacher_targets"] = torch.cat(teacher_parts)
    final_plies = env.plies.astype(np.float32).copy()
    teacher_observation = (
        learner_teacher.consume_metrics() if learner_teacher is not None else None
    )
    env.reset_all()
    black_wins = int(np.sum(winners == 1))
    white_wins = int(np.sum(winners == 2))
    metrics = {
        "time/sampling_seconds": time.perf_counter() - started,
        "time/search_seconds": 0.0,
        "time/reset_seconds": 0.0,
        "time/reset_search_seconds": 0.0,
        "environment/completion_rate": float(completed.mean()),
        "environment/truncation_rate": float(truncated.mean()),
        "environment/mean_stones": float(final_plies.mean()),
        "environment/mean_completed_stones": (
            float(final_plies[completed].mean()) if completed.any() else 0.0
        ),
        "environment/mean_truncated_stones": (
            float(final_plies[truncated].mean()) if truncated.any() else 0.0
        ),
        "environment/mean_finished_length": (
            float(final_plies[completed].mean()) if completed.any() else 0.0
        ),
        "outcome/black_win_rate": black_wins / max(1, env.num_envs),
        "outcome/white_win_rate": white_wins / max(1, env.num_envs),
        "outcome/black_loss_rate": white_wins / max(1, env.num_envs),
        "outcome/white_loss_rate": black_wins / max(1, env.num_envs),
        "outcome/black_draw_rate": (env.num_envs - black_wins - white_wins) / max(1, env.num_envs),
        "outcome/white_draw_rate": (env.num_envs - black_wins - white_wins) / max(1, env.num_envs),
        "rollout/steps_executed": float(len(boards_parts)),
        "rollout/max_stones": float(rollout_max_stones),
        "rollout/transitions": float(len(flat_actions)),
        "rollout/black_transitions": float(flat_players.eq(1).sum().item()),
        "rollout/white_transitions": float(flat_players.eq(2).sum().item()),
        "rollout/reward_mean": float(rewards.mean().item()),
        "rollout/advantage_mean": float(advantages.mean().item()),
        "rollout/advantage_std": float(advantages.std(unbiased=False).item()),
        "rollout/entropy": float(flat_entropy.mean().item()),
        "supervision/teacher_targets_added": float(
            0 if teacher_observation is None else teacher_observation.target_count
        ),
        "critic/truncated_zero_sum_residual_after": 0.0,
    }
    return batch, metrics


def _ppo_update(
    actor: GomokuActor,
    critic: GomokuCritic,
    extractor: PPOFeatureExtractor,
    actor_optimizer: torch.optim.Optimizer,
    critic_optimizer: torch.optim.Optimizer,
    batch: dict[str, torch.Tensor],
    config: dict[str, Any],
    device: torch.device,
    entropy_coefficient: float,
    *,
    enabled: bool = True,
    actor_coefficient: float = 1.0,
    critic_coefficient: float = 1.0,
    supervision_coefficient: float = 0.0,
) -> dict[str, float]:
    sample_count = len(batch["actions"])
    use_ppo_actor_loss = bool(enabled and actor_coefficient > 0.0)
    use_transition_supervision = bool(
        supervision_coefficient > 0.0 and "teacher_targets" in batch
    )
    update_actor = use_ppo_actor_loss or use_transition_supervision
    update_critic = bool(enabled and critic_coefficient > 0.0)
    started = time.perf_counter()
    if not update_actor and not update_critic:
        return {
            "time/update_seconds": time.perf_counter() - started,
            "loss/actor": 0.0,
            "loss/actor_total": 0.0,
            "loss/critic": 0.0,
            "loss/critic_total": 0.0,
            "loss/entropy": 0.0,
            "policy/entropy": 0.0,
            "policy/normalized_entropy": 0.0,
            "policy/entropy_coefficient": float(entropy_coefficient),
            "policy/clip_fraction": 0.0,
            "policy/first_epoch_kl": 0.0,
            "policy/final_epoch_kl": 0.0,
            "policy/mean_epoch_kl": 0.0,
            "gradient/actor_norm": 0.0,
            "gradient/critic_norm": 0.0,
            "ppo/enabled": 0.0,
            "ppo/actor_enabled": 0.0,
            "ppo/critic_enabled": 0.0,
            "ppo/actor_loss_coefficient": float(actor_coefficient),
            "ppo/critic_loss_coefficient": float(critic_coefficient),
            "ppo/actor_epochs": 0.0,
            "ppo/critic_epochs": 0.0,
            "ppo/actor_epochs_completed": 0.0,
            "ppo/critic_epochs_completed": 0.0,
            "ppo/actor_soft_kl_stopped": 0.0,
            "ppo/actor_hard_kl_reverted": 0.0,
            "ppo/optimizer_updates": 0.0,
            "ppo/actor_optimizer_updates": 0.0,
            "ppo/critic_optimizer_updates": 0.0,
            "ppo/rollout_samples": float(sample_count),
            "ppo/samples_used_per_epoch": 0.0,
            "ppo/samples_dropped_per_epoch": float(sample_count),
            "ppo/dropped_fraction_per_epoch": 1.0 if sample_count else 0.0,
        }

    old_actor = copy.deepcopy(actor).eval() if update_actor else None
    old_critic = copy.deepcopy(critic).eval() if update_critic else None
    for module in (old_actor, old_critic):
        if module is not None:
            for parameter in module.parameters():
                parameter.requires_grad_(False)
    minibatch_size = int(config["ppo"]["minibatch_size"])
    usable_count = (sample_count // minibatch_size) * minibatch_size
    if usable_count == 0:
        raise RuntimeError(
            f"rollout produced {sample_count} transitions, fewer than one "
            f"minibatch of {minibatch_size}"
        )
    actor_epochs = int(config["ppo"]["actor_epochs"])
    critic_epochs = int(config["ppo"]["critic_epochs"])
    clip_ratio = float(config["ppo"]["clip_ratio"])
    value_clip = float(config["ppo"]["value_clip"])
    huber_delta = float(config["ppo"].get("huber_delta", 1.0))
    max_grad_norm = float(config["ppo"]["max_grad_norm"])
    d4_probability = float(config["features"].get("d4_probability", 0.5))
    precision = str(config.get("precision", "bf16"))
    actor_loss_sum = actor_total_sum = supervision_loss_sum = 0.0
    critic_loss_sum = critic_total_sum = entropy_loss_sum = entropy_sum = 0.0
    clip_fraction_sum = normalized_entropy_sum = 0.0
    actor_grad_sum = critic_grad_sum = 0.0
    actor_update_count = critic_update_count = 0
    epoch_kls: list[float] = []
    kl_config = config["ppo"].get("kl_limits", {})
    kl_enabled = bool(kl_config.get("enabled", True))
    soft_kl = float(kl_config.get("soft_limit", 0.01))
    hard_kl = float(kl_config.get("hard_limit", 1.0))
    soft_stopped = False
    hard_reverted = False
    actor_optimizer_before = copy.deepcopy(actor_optimizer.state_dict()) if update_actor else None

    def prepare(index: torch.Tensor, *, include_actions: bool):
        boards = batch["boards"][index].to(device)
        players = batch["players"][index].to(device)
        last_moves = batch["last_moves"][index].to(device)
        actions = batch["actions"][index].to(device)
        codes = torch.zeros(len(index), dtype=torch.long, device=device)
        augment = torch.rand(len(index), device=device) < d4_probability
        if augment.any():
            codes[augment] = torch.randint(
                1, 8, (int(augment.sum().item()),), device=device
            )
        boards, last_moves, actions = apply_d4_batch(
            boards, last_moves, actions, codes
        )
        teacher_targets = None
        if use_transition_supervision:
            teacher_targets = apply_d4_spatial_batch(
                batch["teacher_targets"][index]
                .to(device)
                .reshape(-1, boards.shape[-1], boards.shape[-1]),
                codes,
            ).flatten(1)
        features = extractor(boards, players, last_moves).float().clone()
        return boards, players, actions if include_actions else None, features, teacher_targets

    for _ in range(actor_epochs if update_actor else 0):
        permutation = torch.randperm(sample_count)[:usable_count]
        epoch_kl_weighted = 0.0
        epoch_samples = 0
        for start in range(0, usable_count, minibatch_size):
            index = permutation[start : start + minibatch_size]
            boards, _, actions, features, teacher_targets = prepare(
                index, include_actions=True
            )
            legal = boards.eq(0)
            with torch.inference_mode(), _precision_context(device, precision):
                old_logits = old_actor(features, legal)
            old_distribution = Categorical(logits=old_logits.float())
            old_log_prob = old_distribution.log_prob(actions)
            actor_optimizer.zero_grad(set_to_none=True)
            with _precision_context(device, precision):
                logits = actor(features, legal)
            distribution = Categorical(logits=logits.float())
            new_log_prob = distribution.log_prob(actions)
            entropy_per_sample = distribution.entropy()
            log_ratio = new_log_prob - old_log_prob
            ratio = log_ratio.exp()
            actor_loss = torch.zeros((), device=device)
            if use_ppo_actor_loss:
                advantages = batch["advantages"][index].to(device)
                unclipped = ratio * advantages
                clipped = (
                    ratio.clamp(1.0 - clip_ratio, 1.0 + clip_ratio) * advantages
                )
                actor_loss = -torch.minimum(unclipped, clipped).mean()
            supervision_loss = torch.zeros((), device=device)
            if use_transition_supervision:
                log_probabilities = torch.log_softmax(logits.float(), dim=1)
                supervision_loss = -torch.where(
                    teacher_targets > 0,
                    teacher_targets * log_probabilities,
                    torch.zeros_like(teacher_targets),
                ).sum(1).mean()
            entropy_loss = (
                -float(entropy_coefficient) * entropy_per_sample.mean()
                if entropy_coefficient > 0.0
                else torch.zeros((), device=device)
            )
            actor_total = (
                float(actor_coefficient) * actor_loss
                + float(supervision_coefficient) * supervision_loss
                + entropy_loss
            )
            actor_total.backward()
            actor_grad = nn.utils.clip_grad_norm_(actor.parameters(), max_grad_norm)
            actor_optimizer.step()
            actor_update_count += 1
            with torch.no_grad():
                approx_kl = ((ratio - 1.0) - log_ratio).mean()
                clip_fraction = ((ratio - 1.0).abs() > clip_ratio).float().mean()
                legal_count = legal.flatten(1).sum(1)
                non_forced = legal_count > 1
                normalized_entropy = (
                    entropy_per_sample[non_forced]
                    / legal_count[non_forced].float().log()
                    if non_forced.any()
                    else torch.zeros(1, device=device)
                )
            weight = len(index)
            actor_loss_sum += float(actor_loss.item()) * weight
            supervision_loss_sum += float(supervision_loss.item()) * weight
            actor_total_sum += float(actor_total.item()) * weight
            entropy_loss_sum += float(entropy_loss.item()) * weight
            entropy_sum += float(entropy_per_sample.mean().item()) * weight
            normalized_entropy_sum += float(normalized_entropy.mean().item()) * weight
            clip_fraction_sum += float(clip_fraction.item()) * weight
            actor_grad_sum += float(torch.as_tensor(actor_grad).item())
            epoch_kl_weighted += float(approx_kl.item()) * weight
            epoch_samples += weight
        # The decision point is the epoch boundary; no extra full-rollout
        # inference pass is performed solely for KL control.
        epoch_kl = epoch_kl_weighted / max(1, epoch_samples)
        epoch_kls.append(epoch_kl)
        if kl_enabled and epoch_kl > hard_kl:
            actor.load_state_dict(old_actor.state_dict(), strict=True)
            actor_optimizer.load_state_dict(actor_optimizer_before)
            hard_reverted = True
            break
        if kl_enabled and epoch_kl > soft_kl:
            soft_stopped = True
            break

    critic_epochs_completed = 0
    for _ in range(critic_epochs if update_critic else 0):
        permutation = torch.randperm(sample_count)[:usable_count]
        for start in range(0, usable_count, minibatch_size):
            index = permutation[start : start + minibatch_size]
            boards, _, _, features, _ = prepare(index, include_actions=False)
            returns = batch["returns"][index].to(device)
            with torch.inference_mode(), _precision_context(device, precision):
                old_values = old_critic(features).float()
            critic_optimizer.zero_grad(set_to_none=True)
            with _precision_context(device, precision):
                values = critic(features).float()
            clipped_values = old_values + (values - old_values).clamp(
                -value_clip, value_clip
            )
            loss_unclipped = F.huber_loss(
                values, returns, reduction="none", delta=huber_delta
            )
            loss_clipped = F.huber_loss(
                clipped_values, returns, reduction="none", delta=huber_delta
            )
            critic_loss = torch.maximum(loss_unclipped, loss_clipped).mean()
            critic_total = float(critic_coefficient) * critic_loss
            critic_total.backward()
            critic_grad = nn.utils.clip_grad_norm_(critic.parameters(), max_grad_norm)
            critic_optimizer.step()
            weight = len(index)
            critic_loss_sum += float(critic_loss.item()) * weight
            critic_total_sum += float(critic_total.item()) * weight
            critic_grad_sum += float(torch.as_tensor(critic_grad).item())
            critic_update_count += 1
        critic_epochs_completed += 1

    actor_denominator = usable_count * len(epoch_kls)
    critic_denominator = usable_count * critic_epochs_completed
    del old_actor, old_critic
    return {
        "time/update_seconds": time.perf_counter() - started,
        "loss/actor": actor_loss_sum / max(1, actor_denominator),
        "loss/actor_total": actor_total_sum / max(1, actor_denominator),
        "loss/critic": critic_loss_sum / max(1, critic_denominator),
        "loss/critic_total": critic_total_sum / max(1, critic_denominator),
        "loss/entropy": entropy_loss_sum / max(1, actor_denominator),
        "loss/transition_supervision": supervision_loss_sum / max(1, actor_denominator),
        "policy/entropy": entropy_sum / max(1, actor_denominator),
        "policy/normalized_entropy": normalized_entropy_sum / max(1, actor_denominator),
        "policy/entropy_coefficient": entropy_coefficient,
        "policy/clip_fraction": clip_fraction_sum / max(1, actor_denominator),
        "policy/first_epoch_kl": epoch_kls[0] if epoch_kls else 0.0,
        "policy/final_epoch_kl": epoch_kls[-1] if epoch_kls else 0.0,
        "policy/mean_epoch_kl": sum(epoch_kls) / max(1, len(epoch_kls)),
        "gradient/actor_norm": actor_grad_sum / max(1, actor_update_count),
        "gradient/critic_norm": critic_grad_sum / max(1, critic_update_count),
        "ppo/enabled": float(enabled),
        "ppo/actor_enabled": float(update_actor),
        "ppo/critic_enabled": float(update_critic),
        "ppo/actor_loss_coefficient": float(actor_coefficient),
        "ppo/critic_loss_coefficient": float(critic_coefficient),
        "ppo/actor_epochs": float(actor_epochs),
        "ppo/critic_epochs": float(critic_epochs),
        "ppo/actor_epochs_completed": float(len(epoch_kls)),
        "ppo/critic_epochs_completed": float(critic_epochs_completed),
        "ppo/actor_soft_kl_stopped": float(soft_stopped),
        "ppo/actor_hard_kl_reverted": float(hard_reverted),
        "ppo/kl_limits_enabled": float(kl_enabled),
        "ppo/soft_kl_limit": soft_kl,
        "ppo/hard_kl_limit": hard_kl,
        "ppo/optimizer_updates": float(actor_update_count + critic_update_count),
        "ppo/actor_optimizer_updates": float(actor_update_count),
        "ppo/critic_optimizer_updates": float(critic_update_count),
        "ppo/rollout_samples": float(sample_count),
        "ppo/samples_used_per_epoch": float(usable_count),
        "ppo/samples_dropped_per_epoch": float(sample_count - usable_count),
        "ppo/dropped_fraction_per_epoch": (sample_count - usable_count) / sample_count,
    }


def _supervised_update(
    actor: GomokuActor,
    extractor: PPOFeatureExtractor,
    optimizer: torch.optim.Optimizer,
    buffer: SupervisionBuffer | None,
    config: dict[str, Any],
    device: torch.device,
    coefficient: float,
    transition_batch: dict[str, torch.Tensor] | None = None,
    entropy_coefficient: float = 0.0,
) -> dict[str, float]:
    started = time.perf_counter()
    supervision = config.get("supervision", {})
    transition_targets = (
        None
        if transition_batch is None
        else transition_batch.get("teacher_targets")
    )
    uses_transitions = transition_targets is not None
    source_size = (
        len(transition_targets)
        if uses_transitions
        else (0 if buffer is None else len(buffer))
    )
    if (
        not bool(supervision.get("enabled", True))
        or coefficient <= 0.0
        or source_size == 0
    ):
        return {
            "time/supervision_update_seconds": time.perf_counter() - started,
            "supervision/loss": 0.0,
            "supervision/total_loss": 0.0,
            "supervision/entropy": 0.0,
            "supervision/entropy_loss": 0.0,
            "supervision/entropy_coefficient": float(entropy_coefficient),
            "supervision/coefficient": float(coefficient),
            "supervision/buffer_size": float(0 if buffer is None else len(buffer)),
            "supervision/transition_targets": float(
                0 if transition_targets is None else len(transition_targets)
            ),
            "supervision/updates": 0.0,
        }
    minibatch_size = int(supervision.get("minibatch_size", 512))
    epochs = int(supervision.get("epochs", 1))
    usable = (source_size // minibatch_size) * minibatch_size
    if usable == 0:
        return {
            "time/supervision_update_seconds": time.perf_counter() - started,
            "supervision/loss": 0.0,
            "supervision/total_loss": 0.0,
            "supervision/entropy": 0.0,
            "supervision/entropy_loss": 0.0,
            "supervision/entropy_coefficient": float(entropy_coefficient),
            "supervision/coefficient": float(coefficient),
            "supervision/buffer_size": float(0 if buffer is None else len(buffer)),
            "supervision/transition_targets": float(
                0 if transition_targets is None else len(transition_targets)
            ),
            "supervision/updates": 0.0,
        }
    precision = str(config.get("precision", "bf16"))
    d4_probability = float(config["features"].get("d4_probability", 0.5))
    loss_sum = total_loss_sum = entropy_sum = entropy_loss_sum = 0.0
    updates = 0
    actor.train()
    for _ in range(epochs):
        indices = (
            torch.randperm(source_size)[:usable]
            if uses_transitions
            else buffer.sample_indices(usable)
        )
        for start in range(0, usable, minibatch_size):
            index = indices[start : start + minibatch_size]
            if uses_transitions:
                boards = transition_batch["boards"][index].to(device)
                players = transition_batch["players"][index].to(device)
                last_moves = transition_batch["last_moves"][index].long().to(device)
                targets = transition_targets[index].float().to(device)
            else:
                boards = buffer.boards[index].to(device)
                players = buffer.players[index].to(device)
                last_moves = buffer.last_moves[index].long().to(device)
                targets = buffer.targets[index].float().to(device)
            codes = torch.zeros(len(index), dtype=torch.long, device=device)
            augment = torch.rand(len(index), device=device) < d4_probability
            if augment.any():
                codes[augment] = torch.randint(
                    1, 8, (int(augment.sum().item()),), device=device
                )
            dummy_actions = targets.argmax(1)
            boards, last_moves, _ = apply_d4_batch(
                boards, last_moves, dummy_actions, codes
            )
            n = boards.shape[-1]
            targets = apply_d4_spatial_batch(
                targets.reshape(-1, n, n), codes
            ).flatten(1)
            features = extractor(boards, players, last_moves).float().clone()
            optimizer.zero_grad(set_to_none=True)
            with _precision_context(device, precision):
                logits = actor(features, boards.eq(0)).float()
                log_probabilities = torch.log_softmax(logits, dim=1)
                # Actor logits are -inf on occupied points.  A direct
                # ``0 * -inf`` would make otherwise valid soft-target CE NaN.
                log_probabilities = log_probabilities.masked_fill(
                    targets.eq(0), 0.0
                )
                cross_entropy = -(targets * log_probabilities).sum(1).mean()
                distribution = Categorical(logits=logits)
                entropy = distribution.entropy().mean()
                entropy_loss = -float(entropy_coefficient) * entropy
                loss = float(coefficient) * cross_entropy + entropy_loss
            loss.backward()
            nn.utils.clip_grad_norm_(
                actor.parameters(), float(config["ppo"]["max_grad_norm"])
            )
            optimizer.step()
            loss_sum += float(cross_entropy.item())
            total_loss_sum += float(loss.item())
            entropy_sum += float(entropy.item())
            entropy_loss_sum += float(entropy_loss.item())
            updates += 1
    return {
        "time/supervision_update_seconds": time.perf_counter() - started,
        "supervision/loss": loss_sum / max(1, updates),
        "supervision/total_loss": total_loss_sum / max(1, updates),
        "supervision/entropy": entropy_sum / max(1, updates),
        "supervision/entropy_loss": entropy_loss_sum / max(1, updates),
        "supervision/entropy_coefficient": float(entropy_coefficient),
        "supervision/coefficient": float(coefficient),
        "supervision/buffer_size": float(0 if buffer is None else len(buffer)),
        "supervision/transition_targets": float(
            0 if transition_targets is None else len(transition_targets)
        ),
        "supervision/updates": float(updates),
        "supervision/samples_used_per_epoch": float(usable),
    }


@torch.inference_mode()
def _critic_predictions(
    critic: GomokuCritic,
    extractor: PPOFeatureExtractor,
    batch: dict[str, torch.Tensor],
    device: torch.device,
    precision: str,
    chunk_size: int,
) -> torch.Tensor:
    outputs = []
    for start in range(0, len(batch["boards"]), chunk_size):
        stop = min(start + chunk_size, len(batch["boards"]))
        boards = batch["boards"][start:stop].to(device)
        features = extractor(
            boards,
            batch["players"][start:stop].to(device),
            batch["last_moves"][start:stop].to(device),
        ).float()
        with _precision_context(device, precision):
            outputs.append(critic(features).float().cpu())
    return torch.cat(outputs)


def _checkpoint_root(config: dict[str, Any]) -> Path:
    category = str(config.get("_checkpoint_category", "freestyle"))
    if category not in ("forbidden", "freestyle"):
        raise ValueError("checkpoint category must be forbidden or freestyle")
    return Path(config["checkpoint"]["root"]) / category


def _checkpoint_path(config: dict[str, Any], iteration: int) -> Path:
    return _checkpoint_root(config) / f"iteration-{iteration:06d}.pt"


def _latest_checkpoint(config: dict[str, Any]) -> Path | None:
    root = _checkpoint_root(config)
    index = root / "latest.json"
    if index.exists():
        payload = json.loads(index.read_text(encoding="utf-8"))
        path = root / str(payload["checkpoint"])
        if path.exists():
            return path
    checkpoints = sorted(root.glob("iteration-*.pt")) if root.exists() else []
    if checkpoints:
        return checkpoints[-1]

    # One-time compatibility path for checkpoints created before rule-class
    # directories existed.  A matching legacy checkpoint resumes normally and
    # the next save migrates the run into forbidden/ or freestyle/.
    legacy_root = Path(config["checkpoint"]["root"])
    expected_forbidden = str(config.get("_checkpoint_category")) == "forbidden"
    legacy_candidates = sorted(legacy_root.glob("iteration-*.pt"), reverse=True)
    for path in legacy_candidates:
        try:
            payload = torch.load(path, map_location="cpu", weights_only=False)
            metadata = payload.get("metadata", {})
            if bool(metadata.get("forbidden_enabled", False)) == expected_forbidden:
                print(f"[resume] using legacy checkpoint {path}", flush=True)
                return path
        except (OSError, RuntimeError, TypeError, ValueError):
            continue
    return None


def _save_checkpoint(
    config: dict[str, Any],
    base_config: dict[str, Any],
    iteration: int,
    actor: GomokuActor,
    critic: GomokuCritic,
    actor_optimizer: torch.optim.Optimizer,
    critic_optimizer: torch.optim.Optimizer,
    pattern_hash: str,
    runtime_state: dict[str, Any] | None = None,
) -> Path:
    path = _checkpoint_path(config, iteration)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 5,
        "iteration": int(iteration),
        "actor_state_dict": actor.state_dict(),
        "critic_state_dict": critic.state_dict(),
        "actor_optimizer_state_dict": actor_optimizer.state_dict(),
        "critic_optimizer_state_dict": critic_optimizer.state_dict(),
        "runtime_state": dict(runtime_state or {}),
        "training_config": {key: value for key, value in config.items() if not key.startswith("_")},
        "base_config": base_config,
        "metadata": {
            "feature_schema": config["features"]["schema"],
            "input_channels": int(config["features"]["input_channels"]),
            "forbidden_enabled": bool(base_config["rules"]["forbidden_enabled"]),
            "forbidden_black_value_weight": float(base_config["rules"]["forbidden_black_value_weight"]),
            "normal_black_value_weight": float(base_config["rules"]["normal_black_value_weight"]),
            "value_limit": int(config["reward"]["value_limit"]),
            "pattern_checkpoint_sha256": pattern_hash,
            "opponent_depth": int(config["opponent"]["depth"]),
            "opponent_topk_by_height": list(config["opponent"]["topk_by_height"]),
            "counterfactual_priority": bool(
                config["opponent"].get("counterfactual_priority", True)
            ),
            "forbidden_rule_version": "fast_101101_four_count_v1",
            "pattern_score_levels": list(config["features"]["pattern_score_levels"]),
            "rollout_collection": "truncated_stone_horizon_zero_sum_v4",
        },
        "rng": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
    }
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)
    index = path.parent / "latest.json"
    index.write_text(
        json.dumps({"iteration": iteration, "checkpoint": path.name}, indent=2),
        encoding="utf-8",
    )
    return path


def _load_checkpoint(
    path: Path,
    actor: GomokuActor,
    critic: GomokuCritic,
    actor_optimizer: torch.optim.Optimizer,
    critic_optimizer: torch.optim.Optimizer,
) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    try:
        actor.load_state_dict(payload["actor_state_dict"], strict=True)
        critic.load_state_dict(payload["critic_state_dict"], strict=True)
    except (KeyError, RuntimeError, TypeError, ValueError) as exc:
        raise ValueError(
            f"checkpoint {path} is incompatible with the current Actor/Critic"
        ) from exc
    try:
        actor_optimizer.load_state_dict(payload["actor_optimizer_state_dict"])
        critic_optimizer.load_state_dict(payload["critic_optimizer_state_dict"])
    except (KeyError, RuntimeError, TypeError, ValueError) as exc:
        raise ValueError(
            f"checkpoint {path} is incompatible with the current optimizers"
        ) from exc
    rng = payload.get("rng", {})
    if rng:
        try:
            random.setstate(rng["python"])
            np.random.set_state(rng["numpy"])
            torch.set_rng_state(rng["torch"])
            if torch.cuda.is_available() and rng.get("cuda") is not None:
                torch.cuda.set_rng_state_all(rng["cuda"])
        except (KeyError, RuntimeError, ValueError) as exc:
            print(f"[resume] RNG state skipped: {exc}", flush=True)
    return payload


def _apply_optimizer_config(
    optimizer: torch.optim.Optimizer,
    learning_rate: float,
    config: dict[str, Any],
) -> None:
    """Keep restored moments while honoring the current YAML hyperparameters."""
    settings = {
        "lr": float(learning_rate),
        "betas": tuple(float(value) for value in config["betas"]),
        "eps": float(config["eps"]),
        "weight_decay": float(config["weight_decay"]),
    }
    for group in optimizer.param_groups:
        group.update(settings)


def _memory_estimate(config: dict[str, Any]) -> dict[str, float]:
    batch = int(config["ppo"]["minibatch_size"])
    n = int(config["environment"]["board_size"])
    # Conv outputs total 1536 channels across the backbone. A factor of 3.2
    # covers normalization/activation saves and backward workspaces in BF16.
    activation_gib = batch * n * n * 1536 * 2 * 3.2 / 1024**3
    observation_gib = batch * n * n * 20 * 4 / 1024**3
    return {
        "memory/estimated_training_activation_gib": activation_gib,
        "memory/estimated_feature_batch_gib": observation_gib,
    }


class _RunTextLogger:
    """Small durable JSON-lines log independent of SwanLab availability."""

    def __init__(self, root: str | Path) -> None:
        directory = Path(root)
        directory.mkdir(parents=True, exist_ok=True)
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        self.path = directory / f"run-{timestamp}-{os.getpid()}.log"

    def write(self, event: str, **payload: Any) -> None:
        record = {
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "event": event,
            **payload,
        }
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def _search_config(
    base_config: dict[str, Any],
    opponent_config: dict[str, Any],
    *,
    depth: int | None = None,
    force_counterfactual: bool | None = None,
) -> dict[str, Any]:
    result = copy.deepcopy(base_config)
    selected_depth = int(opponent_config["depth"] if depth is None else depth)
    selected_topk = list(opponent_config["topk_by_height"])
    result["search"].update(
        {
            "depth": selected_depth,
            "topk_by_height": selected_topk,
            # PPO exposes one opponent depth/Top-K pair.  It must remain
            # authoritative when expert mode is selected too.
            "expert_depth": selected_depth,
            "expert_topk_by_height": selected_topk,
            "candidate_radius": int(opponent_config["candidate_radius"]),
            "candidate_pooling": bool(opponent_config["candidate_pooling"]),
            "counterfactual_priority": bool(
                opponent_config.get("counterfactual_priority", True)
            ),
            "counterfactual_priority_length": int(
                opponent_config["counterfactual_priority_length"]
            ),
            "expert_mode": bool(opponent_config.get("expert_mode", False)),
            "parallel_roots": int(opponent_config["parallel_roots"]),
        }
    )
    if force_counterfactual is not None:
        result["search"]["counterfactual_priority"] = bool(force_counterfactual)
        result["search"]["expert_mode"] = not bool(force_counterfactual)
    return result


@torch.inference_mode()
def _evaluate_against_search(
    actor: GomokuActor,
    critic: GomokuCritic,
    extractor: PPOFeatureExtractor,
    evaluator,
    search_agent,
    config: dict[str, Any],
    base_config: dict[str, Any],
    device: torch.device,
    *,
    games_per_color: int | None = None,
    metric_prefix: str = "evaluation",
) -> dict[str, float]:
    supervision = config.get("supervision", {})
    games_per_color = int(
        supervision.get("evaluation_games_per_color", 32)
        if games_per_color is None
        else games_per_color
    )
    if games_per_color <= 0:
        raise ValueError("supervision.evaluation_games_per_color must be positive")
    opponent_cfg = config["opponent"]
    opponent = SearchPolicyOpponent(
        search_agent,
        hardmax=True,
        temperature=1.0,
        minimum_temperature=1.0e-8,
        candidate_radius=int(opponent_cfg["candidate_radius"]),
        candidate_pooling=bool(opponent_cfg["candidate_pooling"]),
    )
    env = VectorizedGomokuPPOEnv(
        num_envs_per_color=games_per_color,
        board_size=int(config["environment"]["board_size"]),
        win_length=int(config["environment"]["win_length"]),
        opponent=opponent,
        evaluator=evaluator,
        forbidden_enabled=bool(base_config["rules"]["forbidden_enabled"]),
        value_limit=int(config["reward"]["value_limit"]),
        terminal_win=float(config["reward"]["terminal_win"]),
        terminal_loss=float(config["reward"]["terminal_loss"]),
        draw_reward=float(config["reward"]["draw"]),
        use_potential_rewards=False,
    )
    active = np.ones(env.num_envs, dtype=bool)
    black_wins = white_wins = 0
    completed_black = completed_white = 0
    search_seconds = 0.0
    actor.eval()
    critic.eval()
    for _ in range(int(config["environment"]["board_size"]) ** 2):
        ids = np.flatnonzero(active)
        if not len(ids):
            break
        boards, players, last_moves = env.snapshot(ids)
        actions, _, _, _ = _policy_values(
            actor,
            critic,
            extractor,
            boards,
            players,
            last_moves,
            device,
            str(config.get("precision", "bf16")),
            _policy_inference_batch_size(config),
            sample=False,
        )
        result = env.step(actions, ids)
        black_wins += result.black_wins
        white_wins += result.white_wins
        completed_black += result.completed_black
        completed_white += result.completed_white
        search_seconds += result.search_seconds
        active[ids[result.dones.numpy()]] = False
    return {
        f"{metric_prefix}/black_win_rate": black_wins / games_per_color,
        f"{metric_prefix}/white_win_rate": white_wins / games_per_color,
        f"{metric_prefix}/black_completion_rate": completed_black / games_per_color,
        f"{metric_prefix}/white_completion_rate": completed_white / games_per_color,
        f"{metric_prefix}/search_seconds": search_seconds,
        f"{metric_prefix}/games_per_color": float(games_per_color),
    }


@torch.inference_mode()
def _verify_pattern_network(evaluator) -> None:
    patterns = list(INITIAL_SCORES)
    inputs = torch.tensor(
        [encode_pattern(pattern) for pattern in patterns],
        dtype=torch.float32,
        device=evaluator.device,
    ).unsqueeze(1)
    predicted = evaluator.window_cnn.ranks(inputs).reshape(-1)
    levels = list(evaluator.window_cnn.score_levels)
    expected = torch.tensor(
        [levels.index(INITIAL_SCORES[pattern]) for pattern in patterns],
        dtype=torch.long,
        device=evaluator.device,
    )
    mismatches = int(predicted.ne(expected).sum().item())
    accuracy = 1.0 - mismatches / max(1, expected.numel())
    if mismatches != 0:
        raise RuntimeError(
            f"pattern checkpoint rounded-rank accuracy is {accuracy:.6f} "
            f"({mismatches} mismatches), expected 1.0"
        )
    print(f"[pattern] rounded-rank accuracy=1.000000 patterns={len(patterns)}", flush=True)


def _train_mcts_mode(
    config: dict[str, Any],
    base_config: dict[str, Any],
    evaluator,
    extractor: PPOFeatureExtractor,
    actor: GomokuActor,
    critic: GomokuCritic,
    actor_optimizer: torch.optim.Optimizer,
    critic_optimizer: torch.optim.Optimizer,
    device: torch.device,
    pattern_hash: str,
    resume_payload: dict[str, Any] | None,
    resume_path: Path | None,
) -> None:
    """Run AlphaZero-style mode 6 while preserving shared global checkpoints."""
    mcts = config["mcts"]
    completed_iterations = 0 if resume_payload is None else int(resume_payload["iteration"])
    buffer = MCTSFIFOBuffer(
        int(mcts.get("buffer_capacity", 65536)),
        int(config["environment"]["board_size"]),
    )
    if resume_payload is not None:
        replay_state = resume_payload.get("runtime_state", {}).get("mcts_buffer")
        if replay_state is not None:
            buffer.load_state_dict(replay_state)
    precision = str(config.get("precision", "bf16"))
    precision_context = lambda: _precision_context(device, precision)
    search = TensorPUCT(
        actor,
        critic,
        extractor,
        device=device,
        precision_context=precision_context,
        board_size=int(config["environment"]["board_size"]),
        win_length=int(config["environment"]["win_length"]),
        forbidden_enabled=bool(base_config["rules"]["forbidden_enabled"]),
        simulations=int(mcts.get("simulations", 500)),
        c_puct=float(mcts.get("c_puct", 1.5)),
        parent_visit_exponent=float(mcts.get("parent_visit_exponent", 0.5)),
        add_one_to_parent_visits=bool(
            mcts.get("add_one_to_parent_visits", True)
        ),
        q_to_win_rate_enabled=bool(mcts.get("q_to_win_rate", True)),
        q_win_rate_coefficient=float(mcts.get("q_win_rate_coefficient", 3.0)),
        candidate_radius=int(mcts.get("candidate_radius", 2)),
        candidate_pooling=bool(mcts.get("candidate_pooling", True)),
    )
    opponent_cfg = config["opponent"]
    evaluation_search_agent = build_agent(
        "rule",
        _search_config(base_config, opponent_cfg),
        evaluator=evaluator,
        seed=int(config["seed"]) + 701,
    )
    run_logger = _RunTextLogger(config["logging"]["root"])
    resolved = {key: value for key, value in config.items() if not key.startswith("_")}
    start_iteration = completed_iterations + 1
    run_iterations = int(config["iterations"])
    if resume_payload is not None:
        print(f"[resume] {resume_path} -> iteration {start_iteration}", flush=True)
    print(
        f"[model] actor={trainable_parameter_count(actor):,} "
        f"critic={trainable_parameter_count(critic):,} device={device} mode=6 "
        f"envs={int(mcts.get('num_envs', 256))} "
        f"simulations={int(mcts.get('simulations', 500))} "
        f"mcts_minibatch={int(mcts.get('minibatch_size', 512))}",
        flush=True,
    )
    run_logger.write(
        "start",
        mode=6,
        mode_group="mcts",
        global_start_iteration=start_iteration,
        run_iterations=run_iterations,
        resumed_from=None if resume_path is None else str(resume_path),
        mcts=mcts,
        opponent=opponent_cfg,
    )
    logger: SwanLabLogger | None = None
    failure: str | None = None
    last_iteration = start_iteration - 1
    try:
        logger = SwanLabLogger(config["swanlab"], resolved)
        temperature_cfg = mcts.get("sampling_temperature", {})
        for run_iteration in range(1, run_iterations + 1):
            iteration = start_iteration + run_iteration - 1
            last_iteration = iteration
            iteration_started = time.perf_counter()
            actor_lr, critic_lr, _ = _scheduled_values(
                config, iteration, run_iteration
            )
            for group in actor_optimizer.param_groups:
                group["lr"] = actor_lr
            for group in critic_optimizer.param_groups:
                group["lr"] = critic_lr
            sampling_temperature = _exponential_anneal(
                float(temperature_cfg.get("initial", 10.0)),
                float(temperature_cfg.get("minimum", 1.0e-8)),
                iteration - 1,
                int(temperature_cfg.get("anneal_iterations", 100)),
            )
            actor.eval()
            critic.eval()
            metrics = collect_mcts_self_play(
                search,
                buffer,
                num_envs=int(mcts.get("num_envs", 256)),
                sampling_temperature=sampling_temperature,
                learning_temperature=float(mcts.get("learning_temperature", 1.0)),
            )
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
            actor.train()
            critic.train()
            update_metrics = train_mcts_replay(
                actor,
                critic,
                extractor,
                actor_optimizer,
                critic_optimizer,
                buffer,
                config,
                device,
                precision_context,
            )
            metrics.update(update_metrics)
            metrics["learning_rate/actor"] = actor_lr
            metrics["learning_rate/critic"] = critic_lr
            metrics["training/mode"] = 6.0
            metrics["training/run_iteration"] = float(run_iteration)
            metrics["training/global_iteration"] = float(iteration)
            metrics["training/mode_group_145"] = 0.0
            metrics["training/mode_group_23"] = 0.0
            metrics["time/iteration_seconds"] = time.perf_counter() - iteration_started
            metrics["throughput/transitions_per_second"] = metrics[
                "rollout/transitions"
            ] / max(1.0e-9, metrics["time/iteration_seconds"])
            if device.type == "cuda":
                metrics["memory/peak_allocated_gib"] = (
                    torch.cuda.max_memory_allocated(device) / 1024**3
                )
                metrics["memory/peak_reserved_gib"] = (
                    torch.cuda.max_memory_reserved(device) / 1024**3
                )
            global_cfg = config.get("global_evaluation", {})
            global_due = iteration % int(global_cfg.get("interval", 100)) == 0
            checkpoint_saved = (
                iteration % int(config["checkpoint"]["save_every"]) == 0
                or run_iteration == run_iterations
                or global_due
            )
            path = None
            if checkpoint_saved:
                path = _save_checkpoint(
                    config,
                    base_config,
                    iteration,
                    actor,
                    critic,
                    actor_optimizer,
                    critic_optimizer,
                    pattern_hash,
                    runtime_state={"mcts_buffer": buffer.state_dict()},
                )
                print(f"[checkpoint] {path}", flush=True)
            if global_due:
                global_metrics = _evaluate_against_search(
                    actor,
                    critic,
                    extractor,
                    evaluator,
                    evaluation_search_agent,
                    config,
                    base_config,
                    device,
                    games_per_color=int(global_cfg.get("games_per_color", 50)),
                    metric_prefix="global_evaluation",
                )
                metrics.update(global_metrics)
                print(
                    f"[global-evaluation {iteration}] "
                    f"black_win={global_metrics['global_evaluation/black_win_rate']:.3f} "
                    f"white_win={global_metrics['global_evaluation/white_win_rate']:.3f}",
                    flush=True,
                )
            logger.log(metrics, iteration)
            if iteration % int(config["logging"].get("print_every", 1)) == 0:
                print(
                    f"[iteration global={iteration} run={run_iteration}/{run_iterations}] "
                    f"mode=6 time={metrics['time/iteration_seconds']:.2f}s "
                    f"search={metrics['time/search_seconds']:.2f}s "
                    f"ACT={metrics['loss/actor']:.5f} CRT={metrics['loss/critic']:.5f} "
                    f"T={sampling_temperature:.4g} replay={len(buffer)} "
                    f"nodes={metrics['mcts/mean_nodes']:.1f} "
                    f"black_win={metrics['outcome/black_win_rate']:.3f} "
                    f"white_win={metrics['outcome/white_win_rate']:.3f} "
                    f"transitions={int(metrics['rollout/transitions'])}",
                    flush=True,
                )
            if (
                iteration % int(config["logging"].get("run_log_every", 100)) == 0
                or checkpoint_saved
            ):
                run_logger.write(
                    "progress",
                    global_iteration=iteration,
                    run_iteration=run_iteration,
                    mode=6,
                    checkpoint=None if path is None else str(path),
                    metrics=metrics,
                )
    except BaseException as exc:
        failure = repr(exc)
        raise
    finally:
        run_logger.write(
            "end",
            status="failed" if failure is not None else "completed",
            error=failure,
            mode=6,
            final_global_iteration=last_iteration,
        )
        if logger is not None:
            logger.finish()


def train(config: dict[str, Any], *, fresh: bool = False, smoke_test: bool = False) -> None:
    _validate_config(config, smoke_test=smoke_test)
    mode = int(config.get("training", {}).get("mode", DEFAULT_TRAINING_MODE))
    if mode == 4:
        if bool(config.get("rules", {}).get("forbidden_enabled", False)):
            print("[mode4] forbidden rules forced off", flush=True)
        config.setdefault("rules", {})["forbidden_enabled"] = False
    seed = int(config["seed"])
    _set_seed(seed)
    device = _device(str(config.get("device", "auto")))
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    base_config = load_config(config.get("base_config"))
    if "rules" in config:
        base_config["rules"].update(config["rules"])
    forbidden_enabled = bool(base_config["rules"]["forbidden_enabled"])
    config["_checkpoint_category"] = (
        "forbidden" if forbidden_enabled else "freestyle"
    )
    base_config["game"]["board_size"] = int(config["environment"]["board_size"])
    base_config["game"]["win_length"] = int(config["environment"]["win_length"])
    opponent_cfg = config["opponent"]
    if opponent_cfg.get("parallel_roots") is None:
        opponent_cfg["parallel_roots"] = _search_parallel_roots(config)
    base_config["evaluator"]["device"] = str(device)
    evaluator = build_evaluator(base_config)
    _verify_pattern_network(evaluator)
    config["features"]["pattern_score_levels"] = list(
        evaluator.window_cnn.score_levels
    )
    extractor = PPOFeatureExtractor(evaluator).to(device)
    actor = GomokuActor(int(config["features"]["input_channels"])).to(device)
    critic = GomokuCritic(int(config["features"]["input_channels"])).to(device)
    optim_cfg = config["optimizer"]
    optimizer_kwargs = {
        "betas": tuple(float(value) for value in optim_cfg["betas"]),
        "eps": float(optim_cfg["eps"]),
        "weight_decay": float(optim_cfg["weight_decay"]),
    }
    actor_optimizer = torch.optim.AdamW(actor.parameters(), lr=float(optim_cfg["actor_lr"]), **optimizer_kwargs)
    critic_optimizer = torch.optim.AdamW(critic.parameters(), lr=float(optim_cfg["critic_lr"]), **optimizer_kwargs)
    pattern_path = resolve_checkpoint(base_config["evaluator"]["checkpoint"])
    pattern_hash = _sha256(pattern_path)
    requested_checkpoint = config["checkpoint"].get("resume_path")
    if fresh:
        resume_path = None
    elif requested_checkpoint:
        resume_path = Path(str(requested_checkpoint))
        if not resume_path.exists():
            raise FileNotFoundError(f"requested checkpoint does not exist: {resume_path}")
    else:
        resume_path = (
            _latest_checkpoint(config)
            if config["checkpoint"].get("auto_resume", True)
            else None
        )
    resume_payload = None
    if resume_path is not None:
        resume_payload = _load_checkpoint(
            resume_path,
            actor,
            critic,
            actor_optimizer,
            critic_optimizer,
        )
        _apply_optimizer_config(
            actor_optimizer, float(optim_cfg["actor_lr"]), optim_cfg
        )
        _apply_optimizer_config(
            critic_optimizer, float(optim_cfg["critic_lr"]), optim_cfg
        )

    if mode == 6:
        _train_mcts_mode(
            config,
            base_config,
            evaluator,
            extractor,
            actor,
            critic,
            actor_optimizer,
            critic_optimizer,
            device,
            pattern_hash,
            resume_payload,
            resume_path,
        )
        return

    supervision_cfg = config.get("supervision", {})
    supervision_enabled = bool(supervision_cfg.get("enabled", True))
    completed_iterations = (
        0 if resume_payload is None else int(resume_payload["iteration"])
    )
    controls = _training_control_schedule(config, completed_iterations)
    supervision_coefficient = _mode_supervision_coefficient(config, mode, controls)
    ppo_enabled, actor_loss_coefficient, critic_loss_coefficient = (
        _ppo_update_controls(config, mode)
    )
    supervision_buffer = (
        SupervisionBuffer(
            int(supervision_cfg.get("buffer_capacity", 65536)),
            int(config["environment"]["board_size"]),
            seed + 31,
        )
        if supervision_enabled
        and supervision_coefficient > 0.0
        and mode in (2, 3, 5)
        else None
    )
    teacher_temperature_cfg = supervision_cfg.get("temperature", {})
    teacher_minimum = float(teacher_temperature_cfg.get("minimum", 1.0e-8))
    teacher_temperature = controls["teacher_temperature"]
    search_temperature_cfg = config.get("search_temperature", {})
    search_minimum = float(search_temperature_cfg.get("minimum", 1.0e-8))
    search_temperature = controls["search_temperature"]
    force_counterfactual = True if mode == 2 else None
    training_search_config = _search_config(
        base_config,
        opponent_cfg,
        force_counterfactual=force_counterfactual,
    )
    # Evaluation is intentionally independent of the selected training mode:
    # it always uses the resolved opponent block exactly as configured.
    evaluation_search_config = _search_config(base_config, opponent_cfg)
    training_search_agent = build_agent(
        "rule", training_search_config, evaluator=evaluator, seed=seed + 1
    )
    evaluation_search_agent = build_agent(
        "rule", evaluation_search_config, evaluator=evaluator, seed=seed + 701
    )
    model_opponent = ModelPolicyOpponent(
        actor,
        extractor,
        device,
        _policy_inference_batch_size(config),
    )
    learner_teacher = None
    supervised_model_opponent = None
    if mode in (1, 4):
        opponent = model_opponent
        if supervision_enabled and supervision_coefficient > 0.0:
            teacher_search_config = _search_config(
                base_config,
                opponent_cfg,
                depth=1,
                force_counterfactual=True,
            )
            teacher_search_agent = build_agent(
                "rule", teacher_search_config, evaluator=evaluator, seed=seed + 101
            )
            learner_teacher = ModelStateSearchTeacher(
                teacher_search_agent,
                hardmax=str(supervision_cfg.get("teacher_policy", "softmax"))
                == "hardmax",
                temperature=teacher_temperature,
                minimum_temperature=teacher_minimum,
                epsilon=controls["teacher_epsilon"],
                candidate_radius=int(opponent_cfg["candidate_radius"]),
                candidate_pooling=bool(opponent_cfg["candidate_pooling"]),
            )
    elif mode == 5:
        opponent = model_opponent
        if supervision_buffer is not None:
            learner_teacher = ModelStateSearchTeacher(
                training_search_agent,
                buffer=supervision_buffer,
                hardmax=True,
                temperature=1.0,
                minimum_temperature=1.0,
                epsilon=0.0,
                candidate_radius=int(opponent_cfg["candidate_radius"]),
                candidate_pooling=bool(opponent_cfg["candidate_pooling"]),
            )
            supervised_model_opponent = SearchSupervisedModelOpponent(
                model_opponent, learner_teacher
            )
            opponent = supervised_model_opponent
    else:
        search_opponent = SearchPolicyOpponent(
            training_search_agent,
            hardmax=str(search_temperature_cfg.get("policy", "softmax"))
            == "hardmax",
            temperature=search_temperature,
            minimum_temperature=search_minimum,
            candidate_radius=int(opponent_cfg["candidate_radius"]),
            candidate_pooling=bool(opponent_cfg["candidate_pooling"]),
            supervision_buffer=supervision_buffer,
        )
        opponent = (
            search_opponent
            if mode == 2
            else HybridOpeningOpponent(
                model_opponent,
                search_opponent,
                int(config.get("mode3", {}).get("switch_stones", 20)),
            )
        )

    collect_both_players = bool(
        config.get("self_play", {}).get("collect_both_players", False)
    )
    if collect_both_players:
        env = VectorizedGomokuSelfPlayEnv(
            num_envs=2 * int(config["environment"]["num_envs_per_color"]),
            board_size=int(config["environment"]["board_size"]),
            win_length=int(config["environment"]["win_length"]),
            evaluator=evaluator,
            forbidden_enabled=bool(base_config["rules"]["forbidden_enabled"]),
        )
    else:
        env = VectorizedGomokuPPOEnv(
            num_envs_per_color=int(config["environment"]["num_envs_per_color"]),
            board_size=int(config["environment"]["board_size"]),
            win_length=int(config["environment"]["win_length"]),
            opponent=opponent,
            evaluator=evaluator,
            forbidden_enabled=bool(base_config["rules"]["forbidden_enabled"]),
            value_limit=int(config["reward"]["value_limit"]),
            terminal_win=float(config["reward"]["terminal_win"]),
            terminal_loss=float(config["reward"]["terminal_loss"]),
            draw_reward=float(config["reward"]["draw"]),
            use_potential_rewards=mode != 4,
            initialize=True,
        )
    start_iteration = completed_iterations + 1
    if resume_payload is not None:
        print(f"[resume] {resume_path} -> iteration {start_iteration}", flush=True)

    resolved = {key: value for key, value in config.items() if not key.startswith("_")}
    run_logger = _RunTextLogger(config["logging"]["root"])
    estimates = _memory_estimate(config)
    run_iterations = int(config["iterations"])
    print(
        f"[model] actor={trainable_parameter_count(actor):,} critic={trainable_parameter_count(critic):,} "
        f"device={device} mode={mode} envs={env.num_envs} minibatch={config['ppo']['minibatch_size']} "
        f"ppo={int(ppo_enabled)} act_coef={actor_loss_coefficient:g} "
        f"crt_coef={critic_loss_coefficient:g} ce_coef={supervision_coefficient:g} "
        f"estimated_train={estimates['memory/estimated_training_activation_gib']:.1f}GiB",
        flush=True,
    )
    run_logger.write(
        "start",
        mode=mode,
        global_start_iteration=start_iteration,
        run_iterations=run_iterations,
        resumed_from=None if resume_path is None else str(resume_path),
        opponent=opponent_cfg,
        ppo=config["ppo"],
        optimizer=config["optimizer"],
        supervision=supervision_cfg,
        search_temperature=search_temperature_cfg,
        global_evaluation=config.get("global_evaluation", {}),
        reward_mode="terminal_only" if mode == 4 else "potential_shaping",
        checkpoint_category=config["_checkpoint_category"],
    )
    failure: str | None = None
    last_iteration = start_iteration - 1
    logger: SwanLabLogger | None = None
    try:
        logger = SwanLabLogger(config["swanlab"], resolved)
        for run_iteration in range(1, run_iterations + 1):
            iteration = start_iteration + run_iteration - 1
            last_iteration = iteration
            iteration_started = time.perf_counter()
            controls = _training_control_schedule(config, iteration - 1)
            supervision_coefficient = _mode_supervision_coefficient(
                config, mode, controls
            )
            if learner_teacher is not None:
                if mode in (1, 4):
                    learner_teacher.temperature = controls["teacher_temperature"]
                    learner_teacher.epsilon = controls["teacher_epsilon"]
                if supervision_coefficient <= 0.0:
                    learner_teacher = None
                    if supervised_model_opponent is not None:
                        supervised_model_opponent.teacher = None
            if mode in (2, 3):
                search_opponent.temperature = controls["search_temperature"]
                if supervision_coefficient <= 0.0:
                    search_opponent.supervision_buffer = None
            actor_lr, critic_lr, entropy_coefficient = _scheduled_values(
                config, iteration, run_iteration
            )
            for group in actor_optimizer.param_groups:
                group["lr"] = actor_lr
            for group in critic_optimizer.param_groups:
                group["lr"] = critic_lr
            actor.eval()
            critic.eval()
            if collect_both_players:
                batch, metrics = _collect_two_sided_self_play_rollout(
                    env,
                    actor,
                    critic,
                    extractor,
                    config,
                    device,
                    learner_teacher=learner_teacher,
                )
            else:
                batch, metrics = _collect_rollout(
                    env,
                    actor,
                    critic,
                    extractor,
                    config,
                    device,
                    learner_teacher=learner_teacher,
                    teacher_targets_to_transitions=mode in (1, 4),
                )
            ev_before = _explained_variance(batch["old_values"], batch["returns"])
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
            actor.train()
            critic.train()
            update_metrics = _ppo_update(
                actor,
                critic,
                extractor,
                actor_optimizer,
                critic_optimizer,
                batch,
                config,
                device,
                entropy_coefficient,
                enabled=ppo_enabled,
                actor_coefficient=actor_loss_coefficient,
                critic_coefficient=critic_loss_coefficient,
                supervision_coefficient=(
                    supervision_coefficient if mode in (1, 4) else 0.0
                ),
            )
            if mode in (1, 4):
                transition_supervision_active = supervision_coefficient > 0.0
                supervision_metrics = {
                    "time/supervision_update_seconds": 0.0,
                    "supervision/loss": update_metrics.get(
                        "loss/transition_supervision", 0.0
                    ),
                    "supervision/total_loss": update_metrics.get(
                        "loss/transition_supervision", 0.0
                    )
                    * supervision_coefficient,
                    "supervision/entropy": (
                        update_metrics["policy/entropy"]
                        if transition_supervision_active
                        else 0.0
                    ),
                    "supervision/entropy_loss": (
                        update_metrics["loss/entropy"]
                        if transition_supervision_active
                        else 0.0
                    ),
                    "supervision/entropy_coefficient": (
                        entropy_coefficient if transition_supervision_active else 0.0
                    ),
                    "supervision/coefficient": supervision_coefficient,
                    "supervision/buffer_size": 0.0,
                    "supervision/transition_targets": float(
                        len(batch.get("teacher_targets", ()))
                    ),
                    "supervision/updates": update_metrics[
                        "ppo/actor_optimizer_updates"
                    ],
                }
            else:
                supervision_metrics = _supervised_update(
                    actor,
                    extractor,
                    actor_optimizer,
                    supervision_buffer,
                    config,
                    device,
                    supervision_coefficient,
                    entropy_coefficient=entropy_coefficient,
                )
            critic.eval()
            predictions_after = (
                _critic_predictions(
                    critic,
                    extractor,
                    batch,
                    device,
                    str(config.get("precision", "bf16")),
                    _policy_inference_batch_size(config),
                )
                if update_metrics["ppo/critic_enabled"] > 0.0
                else batch["old_values"]
            )
            metrics.update(update_metrics)
            metrics.update(supervision_metrics)
            metrics["time/ppo_update_seconds"] = update_metrics[
                "time/update_seconds"
            ]
            metrics["time/update_seconds"] = (
                update_metrics["time/update_seconds"]
                + supervision_metrics["time/supervision_update_seconds"]
            )
            metrics.update(estimates)
            metrics["critic/explained_variance_before"] = ev_before
            metrics["critic/explained_variance_after"] = _explained_variance(predictions_after, batch["returns"])
            metrics["learning_rate/actor"] = actor_lr
            metrics["learning_rate/critic"] = critic_lr
            metrics["training/mode"] = float(mode)
            metrics["training/run_iteration"] = float(run_iteration)
            metrics["training/global_iteration"] = float(iteration)
            metrics["training/potential_rewards_enabled"] = float(mode != 4)
            metrics["training/mode_group_145"] = float(mode in (1, 4, 5))
            metrics["training/mode_group_23"] = float(mode in (2, 3))
            metrics["rollout/collect_both_players"] = float(
                bool(config.get("self_play", {}).get("collect_both_players", False))
            )
            metrics["environment/policy_inference_batch_size"] = float(
                _policy_inference_batch_size(config)
            )

            metrics["supervision/teacher_temperature"] = float(
                controls["teacher_temperature"]
                if supervision_enabled and mode in (1, 4)
                else 0.0
            )
            metrics["supervision/epsilon"] = float(
                controls["teacher_epsilon"]
                if supervision_enabled and mode in (1, 4)
                else 0.0
            )
            metrics["opponent/search_temperature"] = float(
                controls["search_temperature"] if mode in (2, 3) else 0.0
            )
            metrics["supervision/coefficient"] = supervision_coefficient
            global_evaluation_cfg = config.get("global_evaluation", {})
            global_evaluation_interval = int(
                global_evaluation_cfg.get("interval", 100)
            )
            global_evaluation_due = iteration % global_evaluation_interval == 0
            save_every = int(config["checkpoint"]["save_every"])
            checkpoint_saved = (
                iteration % save_every == 0
                or run_iteration == run_iterations
                or global_evaluation_due
            )
            if checkpoint_saved:
                path = _save_checkpoint(
                    config,
                    base_config,
                    iteration,
                    actor,
                    critic,
                    actor_optimizer,
                    critic_optimizer,
                    pattern_hash,
                )
                print(f"[checkpoint] {path}", flush=True)
            if global_evaluation_due:
                global_metrics = _evaluate_against_search(
                    actor,
                    critic,
                    extractor,
                    evaluator,
                    evaluation_search_agent,
                    config,
                    base_config,
                    device,
                    games_per_color=int(
                        global_evaluation_cfg.get("games_per_color", 50)
                    ),
                    metric_prefix="global_evaluation",
                )
                metrics.update(global_metrics)
                print(
                    f"[global-evaluation {iteration}] black_win="
                    f"{global_metrics['global_evaluation/black_win_rate']:.3f} "
                    f"white_win="
                    f"{global_metrics['global_evaluation/white_win_rate']:.3f} "
                    f"games_per_color="
                    f"{int(global_metrics['global_evaluation/games_per_color'])}",
                    flush=True,
                )
            metrics["time/iteration_seconds"] = (
                time.perf_counter() - iteration_started
            )
            metrics["throughput/transitions_per_second"] = len(
                batch["actions"]
            ) / max(1.0e-9, metrics["time/iteration_seconds"])
            if device.type == "cuda":
                metrics["memory/peak_allocated_gib"] = (
                    torch.cuda.max_memory_allocated(device) / 1024**3
                )
                metrics["memory/peak_reserved_gib"] = (
                    torch.cuda.max_memory_reserved(device) / 1024**3
                )
            logger.log(metrics, iteration)
            if iteration % int(config["logging"].get("print_every", 1)) == 0:
                print(
                    f"[iteration global={iteration} run={run_iteration}/{run_iterations}] "
                    f"time={metrics['time/iteration_seconds']:.2f}s sample={metrics['time/sampling_seconds']:.2f}s "
                    f"update={metrics['time/update_seconds']:.2f}s ppo={int(metrics['ppo/enabled'])} "
                    f"ACT={metrics['loss/actor']:.5f} CRT={metrics['loss/critic']:.5f} "
                    f"ENT={metrics['loss/entropy']:.5f} H={metrics['policy/entropy']:.4f} "
                    f"CE={metrics['supervision/loss']:.5f} "
                    f"CE_ENT={metrics['supervision/entropy_loss']:.5f} "
                    f"p={supervision_coefficient:.4g} "
                    f"Tteacher={metrics['supervision/teacher_temperature']:.4g} "
                    f"epsilon={metrics['supervision/epsilon']:.4g} "
                    f"Tsearch={metrics['opponent/search_temperature']:.4g} "
                    f"teacher={int(metrics['supervision/teacher_targets_added'])} "
                    f"replay={int(metrics['supervision/buffer_size'])} "
                    f"KL1={metrics['policy/first_epoch_kl']:.6f} KL3={metrics['policy/final_epoch_kl']:.6f} "
                    f"Aep={int(metrics['ppo/actor_epochs_completed'])}/{int(metrics['ppo/actor_epochs'])} "
                    f"Cep={int(metrics['ppo/critic_epochs_completed'])}/{int(metrics['ppo/critic_epochs'])} "
                    f"KLsoft={int(metrics['ppo/actor_soft_kl_stopped'])} "
                    f"KLhard={int(metrics['ppo/actor_hard_kl_reverted'])} "
                    f"EV={metrics['critic/explained_variance_after']:.4f} "
                    f"black_win={metrics['outcome/black_win_rate']:.3f} "
                    f"white_win={metrics['outcome/white_win_rate']:.3f} "
                    f"transitions={int(metrics['rollout/transitions'])} "
                    f"truncated={metrics['environment/truncation_rate']:.3f} "
                    f"stones={metrics['environment/mean_stones']:.1f}",
                    flush=True,
                )
            if (
                iteration % int(config["logging"].get("run_log_every", 100)) == 0
                or checkpoint_saved
            ):
                run_logger.write(
                    "progress",
                    global_iteration=iteration,
                    run_iteration=run_iteration,
                    mode=mode,
                    checkpoint=None if not checkpoint_saved else str(path),
                    metrics=metrics,
                )
    except BaseException as exc:
        failure = repr(exc)
        raise
    finally:
        run_logger.write(
            "end",
            status="failed" if failure is not None else "completed",
            error=failure,
            mode=mode,
            final_global_iteration=last_iteration,
        )
        if logger is not None:
            logger.finish()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train multi-mode Gomoku policies")
    parser.add_argument("--config", default="configs/ppo_train.yaml")
    parser.add_argument("--mode", type=int, choices=(1, 2, 3, 4, 5, 6))
    parser.add_argument("--checkpoint")
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--num-envs-per-color", type=int)
    parser.add_argument("--policy-inference-batch-size", type=int)
    parser.add_argument("--minibatch-size", type=int)
    parser.add_argument("--search-parallel-roots", type=int)
    parser.add_argument("--search-depth", type=int)
    parser.add_argument("--swanlab", action="store_true")
    parser.add_argument("--no-swanlab", action="store_true")
    parser.add_argument("--enable-supervision", action="store_true")
    parser.add_argument("--disable-supervision", action="store_true")
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    config = _load_yaml(args.config)
    if args.swanlab and args.no_swanlab:
        raise ValueError("--swanlab and --no-swanlab are mutually exclusive")
    if args.enable_supervision and args.disable_supervision:
        raise ValueError(
            "--enable-supervision and --disable-supervision are mutually exclusive"
        )
    yaml_mode = config.get("training", {}).get("mode")
    mode = _resolve_training_mode(args.mode, yaml_mode)
    cli_overrides: list[str] = []
    if args.num_envs_per_color is not None:
        cli_overrides.append("num_envs_per_color")
    if args.minibatch_size is not None:
        cli_overrides.append("minibatch_size")
    if args.enable_supervision or args.disable_supervision:
        cli_overrides.append("supervision_enabled")
    config["_cli_overrides"] = cli_overrides
    _apply_mode_settings(config, mode)
    if args.iterations is not None:
        config["iterations"] = args.iterations
    if args.num_envs_per_color is not None:
        config["environment"]["num_envs_per_color"] = args.num_envs_per_color
    if args.policy_inference_batch_size is not None:
        config["environment"]["policy_inference_batch_size"] = (
            args.policy_inference_batch_size
        )
    if args.minibatch_size is not None:
        config["ppo"]["minibatch_size"] = args.minibatch_size
    if args.search_parallel_roots is not None:
        config["opponent"]["parallel_roots"] = args.search_parallel_roots
    if args.search_depth is not None:
        config["opponent"]["depth"] = args.search_depth
    if args.checkpoint is not None:
        config["checkpoint"]["resume_path"] = args.checkpoint
    if args.swanlab:
        config["swanlab"]["enabled"] = True
    if args.no_swanlab:
        config["swanlab"]["enabled"] = False
    if args.enable_supervision:
        config.setdefault("supervision", {})["enabled"] = True
    if args.disable_supervision:
        config.setdefault("supervision", {})["enabled"] = False
    if args.smoke_test:
        config["iterations"] = 1
        config["environment"]["num_envs_per_color"] = 2
        config["opponent"]["depth"] = 1
        config["opponent"]["parallel_roots"] = 2
        config["ppo"]["minibatch_size"] = 4
        config["supervision"]["buffer_capacity"] = 8
        config["supervision"]["minibatch_size"] = 4
        config["mcts"]["num_envs"] = 2
        config["mcts"]["simulations"] = 2
        config["mcts"]["buffer_capacity"] = 16
        config["mcts"]["minibatch_size"] = 2
        config["mcts"]["actor_epochs"] = 1
        config["mcts"]["critic_epochs"] = 1
        config["checkpoint"]["root"] = "checkpoints/ppo_smoke"
        config["checkpoint"]["save_every"] = 1
        config["checkpoint"]["auto_resume"] = False
        config["swanlab"]["enabled"] = False
    train(config, fresh=args.fresh or args.smoke_test, smoke_test=args.smoke_test)


if __name__ == "__main__":
    main()
