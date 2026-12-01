"""Reproducible counterfactual-Minimax and Probe-PUCT tournaments."""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Any

from .config import load_config
from .factory import build_agent, build_evaluator
from .match import evaluate_matchup
from .puct_benchmark import PROFILES as BASE_PUCT_PROFILES


MINIMAX_PROFILES: dict[str, dict[str, Any]] = {
    "cf_default_d1": {"depth": 1, "topk": [10, 4, 1, 1, 1, 1, 1, 1]},
    "cf_fast_d2": {"depth": 2, "topk": [6, 3, 1, 1, 1, 1, 1, 1]},
    "cf_default_d2": {"depth": 2, "topk": [10, 4, 1, 1, 1, 1, 1, 1]},
    "cf_wide_d2": {"depth": 2, "topk": [16, 6, 2, 1, 1, 1, 1, 1]},
    "cf_narrow_d3": {"depth": 3, "topk": [8, 3, 1, 1, 1, 1, 1, 1]},
    "cf_default_d3": {"depth": 3, "topk": [10, 4, 1, 1, 1, 1, 1, 1]},
    "cf_wide_d3": {"depth": 3, "topk": [16, 6, 2, 1, 1, 1, 1, 1]},
    "cf_narrow_d4": {"depth": 4, "topk": [8, 3, 1, 1, 1, 1, 1, 1]},
    "cf_default_d4": {"depth": 4, "topk": [10, 4, 1, 1, 1, 1, 1, 1]},
}


PUCT_PROFILES: dict[str, dict[str, Any]] = {
    **BASE_PUCT_PROFILES,
    "focused": {
        "simulations": 192,
        "c_puct": 1.3,
        "reply_probe_topk": 4,
        "reply_probe_width": 8,
        "max_actions": 16,
    },
    "precise": {
        "simulations": 256,
        "c_puct": 1.5,
        "reply_probe_topk": 4,
        "reply_probe_width": 8,
        "max_actions": 24,
    },
    "exploratory": {
        "simulations": 256,
        "c_puct": 2.0,
        "reply_probe_topk": 4,
        "reply_probe_width": 8,
        "max_actions": 24,
    },
    "deep": {
        "simulations": 384,
        "c_puct": 1.4,
        "reply_probe_topk": 4,
        "reply_probe_width": 8,
        "max_actions": 16,
    },
    "deep_reply": {
        "simulations": 384,
        "c_puct": 1.4,
        "reply_probe_topk": 8,
        "reply_probe_width": 8,
        "max_actions": 16,
    },
    "narrow192": {
        "simulations": 192,
        "c_puct": 1.2,
        "reply_probe_topk": 8,
        "reply_probe_width": 4,
        "max_actions": 8,
    },
    "narrow256": {
        "simulations": 256,
        "c_puct": 1.4,
        "reply_probe_topk": 8,
        "reply_probe_width": 4,
        "max_actions": 8,
    },
    "narrow_explore": {
        "simulations": 256,
        "c_puct": 2.0,
        "reply_probe_topk": 8,
        "reply_probe_width": 4,
        "max_actions": 8,
    },
    "root_tactical": {
        "simulations": 96,
        "c_puct": 1.5,
        "reply_probe_topk": 24,
        "reply_probe_width": 2,
        "reply_probe_root_only": True,
        "max_actions": 24,
    },
    "node_reply": {
        "simulations": 96,
        "c_puct": 1.5,
        "reply_probe_topk": 2,
        "reply_probe_width": 8,
        "reply_probe_root_only": False,
        "max_actions": 24,
    },
    "node_reply_focused": {
        "simulations": 128,
        "c_puct": 1.3,
        "reply_probe_topk": 4,
        "reply_probe_width": 6,
        "reply_probe_root_only": False,
        "max_actions": 16,
    },
}


def _parse_spec(spec: str) -> tuple[str, str]:
    kind, separator, name = spec.partition(":")
    if not separator or kind not in ("puct", "minimax"):
        raise ValueError(f"invalid agent spec {spec!r}; expected puct:name or minimax:name")
    profiles = PUCT_PROFILES if kind == "puct" else MINIMAX_PROFILES
    if name not in profiles:
        raise ValueError(f"unknown {kind} profile: {name}")
    return kind, name


def _build_profile(
    base_config: dict[str, Any],
    evaluator,
    spec: str,
    *,
    parallel_games: int,
    seed: int,
):
    kind, name = _parse_spec(spec)
    config = copy.deepcopy(base_config)
    if kind == "puct":
        config.setdefault("puct", {}).update(PUCT_PROFILES[name])
        config["puct"]["parallel_roots"] = parallel_games
        return build_agent("puct", config, evaluator, seed=seed)
    profile = MINIMAX_PROFILES[name]
    config["search"].update(
        {
            "depth": int(profile["depth"]),
            "topk_by_height": list(profile["topk"]),
            "counterfactual_priority": True,
            "expert_mode": False,
            "parallel_roots": parallel_games,
        }
    )
    return build_agent("rule", config, evaluator, seed=seed)


def run_matchup(
    config: dict[str, Any],
    evaluator,
    first_spec: str,
    second_spec: str,
    *,
    games_per_color: int,
    parallel_games: int,
    seed: int,
) -> dict[str, Any]:
    first = _build_profile(
        config, evaluator, first_spec, parallel_games=parallel_games, seed=seed
    )
    second = _build_profile(
        config,
        evaluator,
        second_spec,
        parallel_games=parallel_games,
        seed=seed + 1,
    )
    started = time.perf_counter()
    result = evaluate_matchup(
        first,
        second,
        games_per_color=games_per_color,
        parallel_games=parallel_games,
        board_size=int(config["game"]["board_size"]),
        win_length=int(config["game"]["win_length"]),
        forbidden_enabled=bool(
            config.get("rules", {}).get("forbidden_enabled", False)
        ),
        progress=True,
    )
    return {
        "first": first_spec,
        "second": second_spec,
        "games_per_color": games_per_color,
        "parallel_games": parallel_games,
        "elapsed_seconds": time.perf_counter() - started,
        **result.as_dict(),
    }


def markdown_report(payload: dict[str, Any]) -> str:
    lines = [
        "# 反事实 Minimax 与 Probe-PUCT 对战记录",
        "",
        f"- 设备：`{payload['device']}`",
        f"- 每组黑白各：`{payload['games_per_color']}` 局",
        f"- 并行对局：`{payload['parallel_games']}`",
        "",
        "| A | B | 总局数 | A胜 | B胜 | 和棋 | A得分率 | 耗时 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for item in payload["results"]:
        lines.append(
            f"| {item['first']} | {item['second']} | {item['games']} | "
            f"{item['player_a_wins']} | {item['player_b_wins']} | "
            f"{item['draws']} | {item['player_a_score_rate']:.1%} | "
            f"{item['elapsed_seconds']:.1f}s |"
        )
    lines.extend(["", "## 参数", "", "```json"])
    used_specs = {
        item[key]
        for item in payload["results"]
        for key in ("first", "second")
    }
    parameters = {}
    for spec in sorted(used_specs):
        kind, name = _parse_spec(spec)
        parameters[spec] = (
            PUCT_PROFILES[name] if kind == "puct" else MINIMAX_PROFILES[name]
        )
    lines.append(json.dumps(parameters, ensure_ascii=False, indent=2))
    lines.extend(["```", ""])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a search profile tournament")
    parser.add_argument("--config", default=None)
    parser.add_argument(
        "--pairs",
        required=True,
        help="comma-separated A>B pairs, e.g. puct:balanced>minimax:cf_default_d2",
    )
    parser.add_argument("--games-per-color", type=int, default=8)
    parser.add_argument("--parallel-games", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20260809)
    parser.add_argument("--json-output")
    parser.add_argument("--markdown-output")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="reuse completed pairs from json-output and append new results",
    )
    args = parser.parse_args()
    if args.games_per_color <= 0 or args.parallel_games <= 0:
        raise ValueError("game counts must be positive")
    pairs = []
    for raw in args.pairs.split(","):
        first, separator, second = raw.strip().partition(">")
        if not separator:
            raise ValueError(f"invalid pair: {raw!r}")
        _parse_spec(first)
        _parse_spec(second)
        pairs.append((first, second))
    config = load_config(args.config)
    evaluator = build_evaluator(config)
    results = []
    if args.resume and args.json_output and Path(args.json_output).exists():
        previous = json.loads(Path(args.json_output).read_text(encoding="utf-8"))
        results = list(previous.get("results", []))
    completed = {
        (item["first"], item["second"], int(item["games_per_color"]))
        for item in results
    }
    for index, (first, second) in enumerate(pairs):
        key = (first, second, args.games_per_color)
        if key in completed:
            print(f"[skip completed] {first} vs {second}", flush=True)
            continue
        print(f"[matchup {index + 1}/{len(pairs)}] {first} vs {second}", flush=True)
        results.append(
            run_matchup(
                config,
                evaluator,
                first,
                second,
                games_per_color=args.games_per_color,
                parallel_games=args.parallel_games,
                seed=args.seed + index * 1009,
            )
        )
        completed.add(key)
        payload = {
            "device": str(evaluator.device),
            "games_per_color": args.games_per_color,
            "parallel_games": args.parallel_games,
            "results": results,
        }
        rendered = markdown_report(payload)
        if args.json_output:
            Path(args.json_output).write_text(
                json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        if args.markdown_output:
            Path(args.markdown_output).write_text(rendered, encoding="utf-8")
    payload = {
        "device": str(evaluator.device),
        "games_per_color": args.games_per_color,
        "parallel_games": args.parallel_games,
        "results": results,
    }
    rendered = markdown_report(payload)
    print(rendered)


if __name__ == "__main__":
    main()
