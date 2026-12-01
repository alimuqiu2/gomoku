"""Command-line parallel match evaluation."""

from __future__ import annotations

import argparse
import json

from .config import load_config
from .factory import build_agent, build_evaluator
from .match import evaluate_matchup


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Gomoku agents in parallel")
    parser.add_argument("--config", default=None)
    parser.add_argument("--player-a", choices=("random", "rule", "puct", "model"))
    parser.add_argument("--player-b", choices=("random", "rule", "puct", "model"))
    parser.add_argument("--games-per-color", type=int)
    parser.add_argument("--parallel-games", type=int)
    parser.add_argument("--depth", type=int)
    args = parser.parse_args()

    config = load_config(args.config)
    evaluation = config["evaluation"]
    if args.depth is not None:
        config["search"]["depth"] = args.depth
    player_a_name = args.player_a or evaluation["player_a"]
    player_b_name = args.player_b or evaluation["player_b"]
    games_per_color = args.games_per_color or evaluation["games_per_color"]
    parallel_games = args.parallel_games or evaluation["parallel_games"]

    evaluator = (
        build_evaluator(config)
        if {player_a_name, player_b_name} & {"rule", "puct"}
        else None
    )
    player_a = build_agent(player_a_name, config, evaluator, evaluation["seed"])
    player_b = build_agent(player_b_name, config, evaluator, evaluation["seed"] + 1)
    result = evaluate_matchup(
        player_a,
        player_b,
        games_per_color=games_per_color,
        parallel_games=parallel_games,
        board_size=config["game"]["board_size"],
        win_length=config["game"]["win_length"],
        forbidden_enabled=config.get("rules", {}).get("forbidden_enabled", False),
        progress=True,
    )
    payload = {
        "player_a": player_a_name,
        "player_b": player_b_name,
        "depth": config["search"]["depth"],
        **result.as_dict(),
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
