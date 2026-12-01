"""Evaluate one PPO checkpoint in stochastic self-play and aggregate policy entropy."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.distributions import Categorical

from .config import load_config
from .factory import build_evaluator
from .ppo_env import VectorizedGomokuSelfPlayEnv
from .ppo_features import PPOFeatureExtractor
from .ppo_model import GomokuActor
from .ppo_train import _device, _load_yaml, _precision_context, _set_seed


@torch.inference_mode()
def _sample_actor(
    actor: GomokuActor,
    extractor: PPOFeatureExtractor,
    boards: torch.Tensor,
    players: torch.Tensor,
    last_moves: torch.Tensor,
    device: torch.device,
    precision: str,
    batch_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    actions_parts: list[torch.Tensor] = []
    entropy_parts: list[torch.Tensor] = []
    for start in range(0, len(boards), batch_size):
        stop = min(start + batch_size, len(boards))
        chunk_boards = boards[start:stop].to(device)
        chunk_players = players[start:stop].to(device)
        chunk_last = last_moves[start:stop].to(device)
        features = extractor(chunk_boards, chunk_players, chunk_last).float()
        legal = chunk_boards.eq(0)
        with _precision_context(device, precision):
            logits = actor(features, legal)
        distribution = Categorical(logits=logits.float())
        actions = distribution.sample()
        actions_parts.append(actions.cpu())
        entropy_parts.append(distribution.entropy().cpu())
    return torch.cat(actions_parts), torch.cat(entropy_parts)


def evaluate_selfplay(
    checkpoint: str | Path,
    config_path: str | Path,
    *,
    games: int,
    seed: int | None = None,
) -> dict[str, Any]:
    if int(games) <= 0:
        raise ValueError("games must be positive")
    config = _load_yaml(config_path)
    resolved_seed = int(config["seed"] if seed is None else seed)
    _set_seed(resolved_seed)
    device = _device(str(config.get("device", "auto")))
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    base_config = load_config(config.get("base_config"))
    base_config["rules"].update(config.get("rules", {}))
    board_size = int(config["environment"]["board_size"])
    win_length = int(config["environment"]["win_length"])
    base_config["game"]["board_size"] = board_size
    base_config["game"]["win_length"] = win_length
    base_config["evaluator"]["device"] = str(device)
    evaluator = build_evaluator(base_config)
    extractor = PPOFeatureExtractor(evaluator).to(device)

    payload = torch.load(Path(checkpoint), map_location=device, weights_only=False)
    metadata = payload.get("metadata") or {}
    channels = int(metadata.get("input_channels", config["features"]["input_channels"]))
    actor = GomokuActor(channels).to(device)
    actor.load_state_dict(payload["actor_state_dict"], strict=True)
    actor.eval()

    env = VectorizedGomokuSelfPlayEnv(
        num_envs=int(games),
        board_size=board_size,
        win_length=win_length,
        evaluator=evaluator,
        forbidden_enabled=bool(base_config["rules"]["forbidden_enabled"]),
    )
    active = np.ones(int(games), dtype=bool)
    winners = np.zeros(int(games), dtype=np.int8)
    maximum_states = board_size * board_size
    entropy_sum = np.zeros((3, maximum_states), dtype=np.float64)
    entropy_count = np.zeros((3, maximum_states), dtype=np.int64)
    precision = str(config.get("precision", "bf16"))
    inference_batch = int(games)
    started = time.perf_counter()

    for _ in range(maximum_states):
        ids = np.flatnonzero(active)
        if not len(ids):
            break
        boards, players, last_moves = env.snapshot(ids)
        actions, entropies = _sample_actor(
            actor,
            extractor,
            boards,
            players,
            last_moves,
            device,
            precision,
            inference_batch,
        )
        stones = boards.ne(0).sum((1, 2)).numpy().astype(np.int64)
        player_values = players.numpy().astype(np.int64)
        entropy_values = entropies.numpy().astype(np.float64)
        np.add.at(entropy_sum[0], stones, entropy_values)
        np.add.at(entropy_count[0], stones, 1)
        for player in (1, 2):
            selected = player_values == player
            np.add.at(entropy_sum[player], stones[selected], entropy_values[selected])
            np.add.at(entropy_count[player], stones[selected], 1)

        result = env.step(actions.numpy(), ids)
        done = result.dones.numpy()
        if done.any():
            finished_ids = ids[done]
            winners[finished_ids] = result.winners.numpy()[done]
            active[finished_ids] = False

    entropy_by_stones: list[dict[str, Any]] = []
    observed = np.flatnonzero(entropy_count[0] > 0)
    for stones in observed.tolist():
        row: dict[str, Any] = {"stones": stones}
        for index, name in ((0, "overall"), (1, "black"), (2, "white")):
            count = int(entropy_count[index, stones])
            row[f"{name}_count"] = count
            row[f"{name}_mean"] = (
                float(entropy_sum[index, stones] / count) if count else None
            )
        entropy_by_stones.append(row)

    black_wins = int(np.sum(winners == 1))
    white_wins = int(np.sum(winners == 2))
    draws = int(np.sum(winners == 0))
    return {
        "checkpoint": str(checkpoint),
        "iteration": int(payload["iteration"]),
        "games": int(games),
        "seed": resolved_seed,
        "sampling": "actor_probability",
        "entropy_unit": "nats",
        "black_wins": black_wins,
        "white_wins": white_wins,
        "draws": draws,
        "black_win_rate": black_wins / int(games),
        "white_win_rate": white_wins / int(games),
        "draw_rate": draws / int(games),
        "mean_game_stones": float(env.plies.mean()),
        "max_game_stones": int(env.plies.max()),
        "unfinished": int(active.sum()),
        "elapsed_seconds": time.perf_counter() - started,
        "entropy_by_stones": entropy_by_stones,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stochastic PPO checkpoint self-play with entropy statistics"
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", default="configs/ppo_train.yaml")
    parser.add_argument("--games", type=int, default=200)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--json-output")
    args = parser.parse_args()
    result = evaluate_selfplay(
        args.checkpoint, args.config, games=args.games, seed=args.seed
    )
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    if args.json_output:
        output = Path(args.json_output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered, flush=True)


if __name__ == "__main__":
    main()
