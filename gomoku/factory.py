"""Construct configured evaluators and agents."""

from __future__ import annotations

from .agents import ModelAgent, RandomAgent, RuleSearchAgent
from .config import choose_device
from .evaluator import ParallelBoardEvaluator
from .puct_search import ProbePUCTAgent, ProbePUCTSearch
from .search import ProgressiveMinimaxAgent


def build_evaluator(config: dict) -> ParallelBoardEvaluator:
    values = config["evaluator"]
    rules = config.get("rules", {})
    forbidden = bool(rules.get("forbidden_enabled", False))
    black_value_weight = (
        rules.get("forbidden_black_value_weight", 0.8)
        if forbidden
        else rules.get("normal_black_value_weight", 1.0)
    )
    return ParallelBoardEvaluator(
        checkpoint=values["checkpoint"],
        device=choose_device(str(values["device"])),
        defense_weight=values["defense_weight"],
        bonus_coefficient=values.get("bonus_coefficient", 1.0),
        selection_policy=values.get("selection_policy", "min_valuable"),
        inference_batch_size=values.get("inference_batch_size", 8192),
        black_value_weight=black_value_weight,
        value_limit=values.get("value_limit", 100_000),
    )


def build_agent(name: str, config: dict, evaluator=None, seed: int | None = None):
    name = name.lower()
    search_config = config["search"]
    if name == "random":
        return RandomAgent(
            candidate_radius=search_config["candidate_radius"],
            seed=search_config["seed"] if seed is None else seed,
        )
    if name == "model":
        gui = config.get("gui", {})
        return ModelAgent(
            evaluator=evaluator,
            checkpoint=gui.get("model_checkpoint"),
            sample=gui.get("model_sampling", True),
            temperature=gui.get("model_temperature", 1.0),
            seed=gui.get("model_seed"),
        )
    if name == "puct":
        if evaluator is None:
            evaluator = build_evaluator(config)
        values = config.get("puct", {})
        search = ProbePUCTSearch(
            evaluator,
            simulations=values.get("simulations", 96),
            c_puct=values.get("c_puct", 1.5),
            parent_visit_exponent=values.get("parent_visit_exponent", 0.5),
            add_one_to_parent_visits=values.get(
                "add_one_to_parent_visits", True
            ),
            q_to_win_rate=values.get("q_to_win_rate", True),
            q_win_rate_coefficient=values.get("q_win_rate_coefficient", 3.0),
            potential_scale=values.get("potential_scale", 30_000.0),
            value_mode=values.get("value_mode", "absolute"),
            prior_temperature=values.get("prior_temperature", 1.0),
            prior_pseudocount=values.get("prior_pseudocount", 0.5),
            reply_prior_pseudocount=values.get(
                "reply_prior_pseudocount", 2.0
            ),
            terminal_prior_pseudocount=values.get(
                "terminal_prior_pseudocount", 4.0
            ),
            leaf_batch_size=values.get("leaf_batch_size", 16),
            virtual_visit=values.get("virtual_visit", 1),
            virtual_loss=values.get("virtual_loss", 0.05),
            reply_probe_topk=values.get("reply_probe_topk", 2),
            reply_probe_width=values.get("reply_probe_width", 8),
            reply_probe_root_only=values.get("reply_probe_root_only", True),
            max_actions=values.get("max_actions", 24),
            candidate_radius=values.get(
                "candidate_radius", search_config["candidate_radius"]
            ),
            candidate_pooling=values.get(
                "candidate_pooling", search_config.get("candidate_pooling", True)
            ),
            win_length=config["game"]["win_length"],
            forbidden_enabled=config.get("rules", {}).get(
                "forbidden_enabled", False
            ),
            random_tiebreak=values.get("random_tiebreak", True),
            seed=values.get("seed", search_config["seed"])
            if seed is None
            else seed,
        )
        return ProbePUCTAgent(
            search,
            parallel_roots=values.get(
                "parallel_roots", search_config.get("parallel_roots", 1)
            ),
        )
    if name != "rule":
        raise ValueError(f"Unknown agent: {name}")
    if evaluator is None:
        evaluator = build_evaluator(config)
    expert_mode = bool(search_config.get("expert_mode", False))
    counterfactual_priority = bool(
        search_config.get("counterfactual_priority", True)
    )
    if counterfactual_priority == expert_mode:
        raise ValueError(
            "exactly one of counterfactual_priority and expert_mode must be enabled"
        )
    depth = (
        search_config.get("expert_depth", search_config["depth"])
        if expert_mode
        else search_config["depth"]
    )
    topk_by_height = (
        search_config.get("expert_topk_by_height", search_config["topk_by_height"])
        if expert_mode
        else search_config["topk_by_height"]
    )
    search = ProgressiveMinimaxAgent(
        evaluator=evaluator,
        depth=depth,
        topk_by_height=topk_by_height,
        candidate_radius=search_config["candidate_radius"],
        win_length=config["game"]["win_length"],
        terminal_value=evaluator.value_limit,
        random_tiebreak=search_config.get("random_tiebreak", True),
        forbidden_enabled=config.get("rules", {}).get("forbidden_enabled", False),
        candidate_pooling=search_config.get("candidate_pooling", True),
        counterfactual_priority=counterfactual_priority,
        counterfactual_priority_length=search_config.get(
            "counterfactual_priority_length", 8
        ),
        expert_mode=expert_mode,
        alpha_beta_expected_prune_rate=search_config.get(
            "alpha_beta_expected_prune_rate", 0.59
        ),
        alpha_beta_average_legal_moves=search_config.get(
            "alpha_beta_average_legal_moves", 200
        ),
        seed=search_config["seed"] if seed is None else seed,
    )
    return RuleSearchAgent(
        search,
        parallel_roots=search_config.get("parallel_roots", 1),
    )
