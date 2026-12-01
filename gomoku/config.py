"""Configuration loading with safe built-in defaults."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


DEFAULT_CONFIG: dict[str, Any] = {
    "game": {"board_size": 15, "win_length": 5},
    "evaluator": {
        "checkpoint": "fake_cnn/pattern_net.pt",
        "device": "auto",
        "defense_weight": 1.0,
        "bonus_coefficient": 1.0,
        "selection_policy": "min_valuable",
        "inference_batch_size": 8192,
        "reserve_gpu_memory_gb": 1.0,
        "value_limit": 100_000,
    },
    "rules": {
        "forbidden_enabled": False,
        "forbidden_black_value_weight": 0.8,
        "normal_black_value_weight": 1.0,
    },
    "search": {
        "depth": 6,
        "topk_by_height": [30, 10, 6, 4, 2, 2, 1, 1],
        "candidate_radius": 2,
        "parallel_roots": 1,
        "random_tiebreak": True,
        "candidate_pooling": True,
        "counterfactual_priority": True,
        "counterfactual_priority_length": 8,
        "expert_mode": False,
        "expert_depth": 8,
        "expert_topk_by_height": [40, 16, 10, 8, 6, 4, 2, 1],
        "alpha_beta_expected_prune_rate": 0.59,
        "alpha_beta_average_legal_moves": 200,
        "seed": 42,
    },
    "evaluation": {
        "games_per_color": 500,
        "parallel_games": 32,
        "player_a": "rule",
        "player_b": "random",
        "seed": 1234,
    },
    "gui": {
        "cell_size": 36,
        "ai_delay_ms": 350,
        "model_directory": "models",
        "model_checkpoint": None,
        "model_sampling": True,
        "model_temperature": 1.0,
        "model_seed": None,
    },
}


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = value
    return result


def _validate(config: dict[str, Any]) -> None:
    search = config["search"]
    counterfactual = bool(search.get("counterfactual_priority", True))
    expert = bool(search.get("expert_mode", False))
    if counterfactual == expert:
        raise ValueError(
            "exactly one of search.counterfactual_priority and "
            "search.expert_mode must be true"
        )
    rules = config.get("rules", {})
    for key in ("forbidden_black_value_weight", "normal_black_value_weight"):
        if float(rules.get(key, 1.0)) <= 0:
            raise ValueError(f"rules.{key} must be positive")


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML when present, otherwise return the hard-coded defaults."""
    if path is None:
        default_path = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
        path = default_path if default_path.exists() else None
    if path is None:
        result = deepcopy(DEFAULT_CONFIG)
        _validate(result)
        return result
    config_path = Path(path)
    if not config_path.exists():
        result = deepcopy(DEFAULT_CONFIG)
        _validate(result)
        return result
    loaded = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(loaded, dict):
        raise TypeError("The YAML root must be a mapping.")
    result = _merge(DEFAULT_CONFIG, loaded)
    _validate(result)
    return result


def choose_device(value: str) -> str:
    if value != "auto":
        return value
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"
