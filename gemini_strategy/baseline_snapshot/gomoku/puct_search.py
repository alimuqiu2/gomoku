"""Batched value-estimator-driven Probe-PUCT search."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch

from .evaluator import ParallelBoardEvaluator, _normalize_boards
from .game import candidate_mask, has_five
from .rules import analyze_black_moves


@dataclass
class PUCTSearchStats:
    roots: int = 0
    simulations: int = 0
    nodes: int = 0
    probed_nodes: int = 0
    evaluated_boards: int = 0
    reply_evaluated_boards: int = 0
    simulation_waves: int = 0
    leaf_batch_size: int = 1
    maximum_depth: int = 0
    elapsed_seconds: float = 0.0

    @property
    def seconds_per_root(self) -> float:
        return self.elapsed_seconds / max(1, self.roots)


class ProbePUCTSearch:
    """PUCT whose edge priors and cold-start Q values come from board scores.

    Trees use dense ``[root, node, action]`` tensors. A probe evaluates every
    legal one-ply child of each newly created node in one packed evaluator call.
    Optional reply probes refine a few promising root edges without changing
    real visit counts.
    """

    ILLEGAL = -2
    UNVISITED = -1
    TERMINAL = -3
    RESERVED = -4

    def __init__(
        self,
        evaluator: ParallelBoardEvaluator,
        *,
        simulations: int = 96,
        c_puct: float = 1.5,
        parent_visit_exponent: float = 0.5,
        add_one_to_parent_visits: bool = True,
        q_to_win_rate: bool = True,
        q_win_rate_coefficient: float = 3.0,
        potential_scale: float = 30_000.0,
        value_mode: str = "absolute",
        prior_temperature: float = 1.0,
        prior_pseudocount: float = 0.5,
        reply_prior_pseudocount: float = 2.0,
        terminal_prior_pseudocount: float = 4.0,
        reply_probe_topk: int = 2,
        reply_probe_width: int = 8,
        reply_probe_root_only: bool = True,
        max_actions: int = 24,
        leaf_batch_size: int = 16,
        virtual_visit: int = 1,
        virtual_loss: float = 0.05,
        candidate_radius: int = 2,
        candidate_pooling: bool = True,
        win_length: int = 5,
        forbidden_enabled: bool = False,
        random_tiebreak: bool = True,
        seed: int = 42,
    ) -> None:
        if int(simulations) <= 0:
            raise ValueError("puct.simulations must be positive")
        if not math.isfinite(float(c_puct)) or float(c_puct) < 0.0:
            raise ValueError("puct.c_puct must be finite and non-negative")
        exponent = float(parent_visit_exponent)
        if not math.isfinite(exponent) or not 0.0 <= exponent < 1.0:
            raise ValueError(
                "puct.parent_visit_exponent must satisfy 0 <= value < 1"
            )
        positive = {
            "q_win_rate_coefficient": q_win_rate_coefficient,
            "potential_scale": potential_scale,
            "prior_temperature": prior_temperature,
            "prior_pseudocount": prior_pseudocount,
            "reply_prior_pseudocount": reply_prior_pseudocount,
            "terminal_prior_pseudocount": terminal_prior_pseudocount,
        }
        for name, value in positive.items():
            if not math.isfinite(float(value)) or float(value) <= 0.0:
                raise ValueError(f"puct.{name} must be finite and positive")
        if int(reply_probe_topk) < 0 or int(reply_probe_width) < 0:
            raise ValueError("PUCT reply probe sizes must be non-negative")
        if int(max_actions) <= 0:
            raise ValueError("puct.max_actions must be positive")
        if int(leaf_batch_size) <= 0:
            raise ValueError("puct.leaf_batch_size must be positive")
        if int(virtual_visit) <= 0:
            raise ValueError("puct.virtual_visit must be positive")
        if not math.isfinite(float(virtual_loss)) or float(virtual_loss) < 0.0:
            raise ValueError("puct.virtual_loss must be finite and non-negative")
        if int(candidate_radius) < 0:
            raise ValueError("puct.candidate_radius must be non-negative")
        if str(value_mode) not in ("absolute", "incremental"):
            raise ValueError("puct.value_mode must be absolute or incremental")
        self.evaluator = evaluator
        self.device = evaluator.device
        self.simulations = int(simulations)
        self.c_puct = float(c_puct)
        self.parent_visit_exponent = exponent
        self.add_one_to_parent_visits = bool(add_one_to_parent_visits)
        self.q_to_win_rate = bool(q_to_win_rate)
        self.q_win_rate_coefficient = float(q_win_rate_coefficient)
        self.potential_scale = float(potential_scale)
        self.value_mode = str(value_mode)
        self.prior_temperature = float(prior_temperature)
        self.prior_pseudocount = float(prior_pseudocount)
        self.reply_prior_pseudocount = float(reply_prior_pseudocount)
        self.terminal_prior_pseudocount = float(terminal_prior_pseudocount)
        self.reply_probe_topk = int(reply_probe_topk)
        self.reply_probe_width = int(reply_probe_width)
        self.reply_probe_root_only = bool(reply_probe_root_only)
        self.max_actions = int(max_actions)
        self.leaf_batch_size = min(int(leaf_batch_size), self.simulations)
        self.virtual_visit = int(virtual_visit)
        self.virtual_loss = float(virtual_loss)
        self.candidate_radius = int(candidate_radius)
        self.candidate_pooling = bool(candidate_pooling)
        self.win_length = int(win_length)
        self.forbidden_enabled = bool(forbidden_enabled)
        self.random_tiebreak = bool(random_tiebreak)
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))
        self.last_stats = PUCTSearchStats()
        self.last_root_scores: list[np.ndarray] = []
        self.last_root_masks: list[np.ndarray] = []

    def _phi(self, values: torch.Tensor) -> torch.Tensor:
        return torch.tanh(values.float() / self.potential_scale)

    @torch.inference_mode()
    def _terminal_after_moves(
        self,
        boards: torch.Tensor,
        players: torch.Tensor,
        rows: torch.Tensor,
        cols: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return legal, terminal and outcome from the mover's perspective."""
        count = len(boards)
        legal = torch.ones(count, dtype=torch.bool, device=self.device)
        won = torch.zeros_like(legal)
        black = players.eq(1)
        if black.any():
            selected = black.nonzero(as_tuple=True)[0]
            if self.forbidden_enabled:
                info = analyze_black_moves(
                    boards[selected], rows[selected], cols[selected]
                )
                forbidden = info["forbidden"]
                legal[selected] = ~forbidden
                won[selected] = info["exact_five"] & ~forbidden
            else:
                won[selected] = has_five(
                    boards[selected], 1, self.win_length
                )
        white = players.eq(2)
        if white.any():
            selected = white.nonzero(as_tuple=True)[0]
            won[selected] = has_five(boards[selected], 2, self.win_length)
        draw = boards.ne(0).flatten(1).all(1) & ~won
        terminal = (won | draw) & legal
        outcome = won.float()
        return legal, terminal, outcome

    @torch.inference_mode()
    def _limited_reply_probe(
        self,
        parent_boards: torch.Tensor,
        parent_players: torch.Tensor,
        parent_phi: torch.Tensor,
        parent_ply: torch.Tensor,
        q0: torch.Tensor,
        child_codes: torch.Tensor,
        edge_reward: torch.Tensor,
        stats: PUCTSearchStats,
    ) -> torch.Tensor:
        """Refine selected edges by probing a small tactical reply subset."""
        if self.reply_probe_topk == 0 or self.reply_probe_width == 0:
            return torch.zeros_like(q0, dtype=torch.bool)
        eligible_nodes = (
            parent_ply.eq(0)
            if self.reply_probe_root_only
            else torch.ones_like(parent_ply, dtype=torch.bool)
        )
        eligible_edges = child_codes.eq(self.UNVISITED) & eligible_nodes[:, None]
        if not eligible_edges.any():
            return torch.zeros_like(q0, dtype=torch.bool)
        ranking = q0.masked_fill(~eligible_edges, -torch.inf)
        topk = min(self.reply_probe_topk, ranking.shape[1])
        top_actions = ranking.topk(topk, dim=1).indices
        top_values = ranking.gather(1, top_actions)
        selected_parent, selected_slot = top_values.isfinite().nonzero(as_tuple=True)
        if not len(selected_parent):
            return torch.zeros_like(q0, dtype=torch.bool)
        selected_action = top_actions[selected_parent, selected_slot]
        n = parent_boards.shape[-1]
        rows = torch.div(selected_action, n, rounding_mode="floor")
        cols = selected_action.remainder(n)
        child_boards = parent_boards[selected_parent].clone()
        ids = torch.arange(len(child_boards), device=self.device)
        child_boards[ids, rows, cols] = parent_players[selected_parent]
        reply_players = 3 - parent_players[selected_parent]
        reply_masks = candidate_mask(
            child_boards,
            self.candidate_radius,
            use_pooling=self.candidate_pooling,
        )
        reply_parent, reply_row, reply_col = reply_masks.nonzero(as_tuple=True)
        if not len(reply_parent):
            return torch.zeros_like(q0, dtype=torch.bool)
        reply_boards = child_boards[reply_parent].clone()
        reply_ids = torch.arange(len(reply_boards), device=self.device)
        reply_boards[reply_ids, reply_row, reply_col] = reply_players[reply_parent]
        legal, terminal, outcome = self._terminal_after_moves(
            reply_boards,
            reply_players[reply_parent],
            reply_row,
            reply_col,
        )

        # Immediate legal wins come first. Remaining slots prefer moves near the
        # probed action; this keeps the reply batch bounded without hiding wins.
        won = terminal & outcome.gt(0)
        distance = (
            (reply_row - rows[reply_parent]).abs()
            + (reply_col - cols[reply_parent]).abs()
        )
        priority = distance.to(torch.int64) * (n * n) + reply_row * n + reply_col
        priority = priority + (~won).to(torch.int64) * (n**4)
        selected_replies: list[torch.Tensor] = []
        for local in range(len(child_boards)):
            choices = (reply_parent.eq(local) & legal).nonzero(as_tuple=True)[0]
            if not len(choices):
                continue
            order = torch.argsort(priority[choices], stable=True)
            selected_replies.append(choices[order[: self.reply_probe_width]])
        if not selected_replies:
            return torch.zeros_like(q0, dtype=torch.bool)
        chosen = torch.cat(selected_replies)
        chosen_parent = reply_parent[chosen]
        chosen_boards = reply_boards[chosen]
        chosen_terminal = terminal[chosen]
        reply_values = torch.zeros(len(chosen), device=self.device)
        reply_values[chosen_terminal] = outcome[chosen][chosen_terminal]
        nonterminal = ~chosen_terminal
        if nonterminal.any():
            evaluated = self.evaluator.evaluate_tensor(chosen_boards[nonterminal])
            reply_phi = self._phi(evaluated)
            reply_sign = torch.where(
                reply_players[chosen_parent[nonterminal]].eq(1), 1.0, -1.0
            )
            if self.value_mode == "absolute":
                reply_values[nonterminal] = reply_sign * reply_phi
            else:
                child_phi = (
                    parent_phi[selected_parent]
                    + torch.where(
                        parent_players[selected_parent].eq(1),
                        edge_reward[selected_parent, selected_action],
                        -edge_reward[selected_parent, selected_action],
                    )
                )
                reply_values[nonterminal] = reply_sign * (
                    reply_phi - child_phi[chosen_parent[nonterminal]]
                )
            stats.evaluated_boards += int(nonterminal.sum().item())
            stats.reply_evaluated_boards += int(nonterminal.sum().item())
        maximum_reply = torch.full(
            (len(child_boards),), -torch.inf, device=self.device
        )
        maximum_reply.scatter_reduce_(
            0, chosen_parent, reply_values, reduce="amax", include_self=True
        )
        valid = maximum_reply.isfinite()
        refined = torch.zeros_like(q0, dtype=torch.bool)
        target_parent = selected_parent[valid]
        target_action = selected_action[valid]
        if self.value_mode == "absolute":
            q0[target_parent, target_action] = -maximum_reply[valid]
        else:
            q0[target_parent, target_action] = (
                edge_reward[target_parent, target_action] - maximum_reply[valid]
            ).clamp(-1.0, 1.0)
        refined[target_parent, target_action] = True
        return refined

    @torch.inference_mode()
    def _probe_nodes(
        self,
        env_ids: torch.Tensor,
        node_ids: torch.Tensor,
        *,
        node_boards: torch.Tensor,
        node_players: torch.Tensor,
        node_ply: torch.Tensor,
        node_phi: torch.Tensor,
        node_bootstrap: torch.Tensor,
        priors: torch.Tensor,
        q0: torch.Tensor,
        prior_weight: torch.Tensor,
        visits: torch.Tensor,
        value_sums: torch.Tensor,
        children: torch.Tensor,
        edge_reward: torch.Tensor,
        terminal_child_value: torch.Tensor,
        stats: PUCTSearchStats,
    ) -> None:
        del visits, value_sums  # Kept explicit: probes never alter real N/W.
        boards = node_boards[env_ids, node_ids]
        players = node_players[env_ids, node_ids]
        scores = self.evaluator.evaluate_tensor(boards)
        parent_phi = self._phi(scores)
        node_phi[env_ids, node_ids] = parent_phi
        stats.evaluated_boards += len(boards)
        masks = candidate_mask(
            boards,
            self.candidate_radius,
            use_pooling=self.candidate_pooling,
        )
        local_parent, rows, cols = masks.nonzero(as_tuple=True)
        if not len(local_parent):
            node_bootstrap[env_ids, node_ids] = 0.0
            return
        n = boards.shape[-1]
        actions = rows * n + cols
        child_boards = boards[local_parent].clone()
        edge_ids = torch.arange(len(child_boards), device=self.device)
        movers = players[local_parent]
        child_boards[edge_ids, rows, cols] = movers
        legal, terminal, outcome = self._terminal_after_moves(
            child_boards, movers, rows, cols
        )
        local_codes = torch.full(
            (len(boards), n * n), self.ILLEGAL, dtype=torch.int32, device=self.device
        )
        local_q0 = torch.full(
            (len(boards), n * n), -torch.inf, device=self.device
        )
        local_reward = torch.zeros_like(local_q0)
        local_terminal_child = torch.zeros_like(local_q0)
        legal_parent = local_parent[legal]
        legal_action = actions[legal]
        local_codes[legal_parent, legal_action] = torch.where(
            terminal[legal],
            torch.full_like(legal_action, self.TERMINAL, dtype=torch.int32),
            torch.full_like(legal_action, self.UNVISITED, dtype=torch.int32),
        )
        terminal_legal = terminal & legal
        if terminal_legal.any():
            terminal_parent = local_parent[terminal_legal]
            terminal_action = actions[terminal_legal]
            terminal_outcome = outcome[terminal_legal]
            local_q0[terminal_parent, terminal_action] = terminal_outcome
            local_terminal_child[terminal_parent, terminal_action] = -terminal_outcome
        nonterminal = legal & ~terminal
        if nonterminal.any():
            evaluated = self.evaluator.evaluate_tensor(child_boards[nonterminal])
            child_phi = self._phi(evaluated)
            sign = torch.where(movers[nonterminal].eq(1), 1.0, -1.0)
            if self.value_mode == "absolute":
                value = sign * child_phi
                reward = torch.zeros_like(value)
            else:
                reward = sign * (
                    child_phi - parent_phi[local_parent[nonterminal]]
                )
                reward = reward.clamp(-1.0, 1.0)
                value = reward
            target_parent = local_parent[nonterminal]
            target_action = actions[nonterminal]
            local_reward[target_parent, target_action] = reward
            local_q0[target_parent, target_action] = value
            stats.evaluated_boards += int(nonterminal.sum().item())

        # A pooled forbidden-rule position can exceptionally expose only
        # forbidden black moves even though empty cells remain elsewhere. Keep
        # one pooled move as a proven loss so selection stays well-defined; the
        # normal case always has at least one legal edge.
        no_legal = ~local_codes.ne(self.ILLEGAL).any(1)
        for local in no_legal.nonzero(as_tuple=True)[0].tolist():
            choices = local_parent.eq(local).nonzero(as_tuple=True)[0]
            if not len(choices):
                continue
            selected = choices[0]
            action = actions[selected]
            local_codes[local, action] = self.TERMINAL
            local_q0[local, action] = -1.0
            local_terminal_child[local, action] = 1.0

        # If a legal immediate win exists, all non-winning alternatives are
        # irrelevant. This also guarantees a forced win with very few simulations.
        own_win = local_q0.eq(1.0) & local_codes.eq(self.TERMINAL)
        has_own_win = own_win.any(1)
        if has_own_win.any():
            local_codes[has_own_win] = torch.where(
                own_win[has_own_win],
                local_codes[has_own_win],
                torch.full_like(local_codes[has_own_win], self.ILLEGAL),
            )
            local_q0[has_own_win] = local_q0[has_own_win].masked_fill(
                ~own_win[has_own_win], -torch.inf
            )

        refined = self._limited_reply_probe(
            boards,
            players,
            parent_phi,
            node_ply[env_ids, node_ids],
            local_q0,
            local_codes,
            local_reward,
            stats,
        )
        legal_edges = local_codes.ne(self.ILLEGAL)
        if self.max_actions < local_codes.shape[1]:
            keep_count = min(self.max_actions, local_codes.shape[1])
            ranking = local_q0.masked_fill(~legal_edges, -torch.inf)
            if self.random_tiebreak:
                random_keys = torch.rand(
                    ranking.shape, device=self.device, generator=self.generator
                )
                tie_order = torch.argsort(random_keys, dim=1, stable=True)
                ordered = ranking.gather(1, tie_order)
                value_order = torch.argsort(
                    ordered, dim=1, descending=True, stable=True
                )[:, :keep_count]
                retained_actions = tie_order.gather(1, value_order)
            else:
                retained_actions = torch.argsort(
                    ranking, dim=1, descending=True, stable=True
                )[:, :keep_count]
            retained_values = ranking.gather(1, retained_actions)
            retained = torch.zeros_like(legal_edges)
            retained.scatter_(1, retained_actions, retained_values.isfinite())
            removed = legal_edges & ~retained
            local_codes[removed] = self.ILLEGAL
            local_q0[removed] = -torch.inf
            refined[removed] = False
            legal_edges = retained
        finite_q = local_q0.masked_fill(~legal_edges, -torch.inf)
        count = legal_edges.sum(1, keepdim=True).clamp_min(1)
        mean = finite_q.masked_fill(~legal_edges, 0.0).sum(1, keepdim=True) / count
        variance = (
            (finite_q - mean).masked_fill(~legal_edges, 0.0).square().sum(1, keepdim=True)
            / count
        )
        standardized = (finite_q - mean) / variance.sqrt().clamp_min(1.0e-6)
        logits = standardized / self.prior_temperature
        logits.masked_fill_(~legal_edges, -torch.inf)
        local_priors = torch.softmax(logits, dim=1)
        empty = ~legal_edges.any(1)
        if empty.any():
            local_priors[empty] = 0.0
        local_weights = torch.full_like(local_q0, self.prior_pseudocount)
        local_weights[refined] = self.reply_prior_pseudocount
        local_weights[local_codes.eq(self.TERMINAL)] = self.terminal_prior_pseudocount
        q0[env_ids, node_ids] = local_q0.masked_fill(~legal_edges, 0.0)
        priors[env_ids, node_ids] = local_priors
        prior_weight[env_ids, node_ids] = local_weights.masked_fill(~legal_edges, 0.0)
        children[env_ids, node_ids] = local_codes
        edge_reward[env_ids, node_ids] = local_reward.masked_fill(~legal_edges, 0.0)
        terminal_child_value[env_ids, node_ids] = local_terminal_child
        node_bootstrap[env_ids, node_ids] = finite_q.amax(1).nan_to_num(0.0)
        stats.probed_nodes += len(boards)

    @torch.inference_mode()
    def select_moves(self, boards, players: int | Sequence[int]):
        started = time.perf_counter()
        normalized, single, is_numpy, input_device = _normalize_boards(boards)
        input_tensor = isinstance(boards, torch.Tensor)
        root_boards = normalized.to(self.device)
        roots, n, _ = root_boards.shape
        if isinstance(players, (int, np.integer)):
            root_players = torch.full(
                (roots,), int(players), dtype=torch.int8, device=self.device
            )
        else:
            root_players = torch.as_tensor(
                players, dtype=torch.int8, device=self.device
            ).reshape(-1)
            if len(root_players) != roots:
                raise ValueError("players length must match board batch")
        if not bool(root_players.eq(1).logical_or(root_players.eq(2)).all()):
            raise ValueError("players must contain only 1 or 2")
        actions_count = n * n
        max_nodes = self.simulations + 1
        shape = (roots, max_nodes, actions_count)
        priors = torch.zeros(shape, device=self.device)
        q0 = torch.zeros(shape, device=self.device)
        prior_weight = torch.zeros(shape, device=self.device)
        visits = torch.zeros(shape, dtype=torch.int32, device=self.device)
        value_sums = torch.zeros(shape, device=self.device)
        children = torch.full(shape, self.ILLEGAL, dtype=torch.int32, device=self.device)
        edge_reward = torch.zeros(shape, device=self.device)
        terminal_child_value = torch.zeros(shape, device=self.device)
        pending_children = torch.full(
            shape, -1, dtype=torch.int32, device=self.device
        )
        node_boards = torch.empty(
            (roots, max_nodes, n, n), dtype=torch.int8, device=self.device
        )
        node_players = torch.empty(
            (roots, max_nodes), dtype=torch.int8, device=self.device
        )
        node_ply = torch.zeros(
            (roots, max_nodes), dtype=torch.int16, device=self.device
        )
        node_phi = torch.zeros((roots, max_nodes), device=self.device)
        node_bootstrap = torch.zeros((roots, max_nodes), device=self.device)
        node_boards[:, 0] = root_boards
        node_players[:, 0] = root_players
        node_count = torch.ones(roots, dtype=torch.int32, device=self.device)
        root_ids = torch.arange(roots, device=self.device)
        stats = PUCTSearchStats(
            roots=roots,
            simulations=self.simulations,
            leaf_batch_size=self.leaf_batch_size,
        )
        self._probe_nodes(
            root_ids,
            torch.zeros(roots, dtype=torch.long, device=self.device),
            node_boards=node_boards,
            node_players=node_players,
            node_ply=node_ply,
            node_phi=node_phi,
            node_bootstrap=node_bootstrap,
            priors=priors,
            q0=q0,
            prior_weight=prior_weight,
            visits=visits,
            value_sums=value_sums,
            children=children,
            edge_reward=edge_reward,
            terminal_child_value=terminal_child_value,
            stats=stats,
        )
        searchable_roots = children[:, 0].ne(self.ILLEGAL).any(1)

        completed_simulations = 0
        while completed_simulations < self.simulations:
            wave_size = min(
                self.leaf_batch_size,
                self.simulations - completed_simulations,
            )
            stats.simulation_waves += 1
            wave_path_nodes = torch.full(
                (wave_size, roots, max_nodes),
                -1,
                dtype=torch.int32,
                device=self.device,
            )
            wave_path_actions = torch.full_like(wave_path_nodes, -1)
            wave_path_length = torch.zeros(
                (wave_size, roots), dtype=torch.int32, device=self.device
            )
            wave_leaf_value = torch.zeros(
                (wave_size, roots), device=self.device
            )
            new_node_ids = torch.full(
                (wave_size, roots), -1, dtype=torch.int32, device=self.device
            )
            new_parent_nodes = torch.full_like(new_node_ids, -1)
            new_parent_actions = torch.full_like(new_node_ids, -1)
            pending_node_ids = torch.full_like(new_node_ids, -1)

            # Select several paths against stale real statistics plus temporary
            # virtual statistics. A reserved edge may be selected again, but
            # every colliding path reuses its pending leaf value so the leaf is
            # generated and probed only once.
            for lane in range(wave_size):
                current = torch.zeros(
                    roots, dtype=torch.int32, device=self.device
                )
                active = searchable_roots.clone()
                for depth in range(max_nodes):
                    env_ids = active.nonzero(as_tuple=True)[0]
                    if not len(env_ids):
                        break
                    nodes = current[env_ids].long()
                    codes = children[env_ids, nodes]
                    selectable = ~codes.eq(self.ILLEGAL)
                    has_choice = selectable.any(1)
                    if (~has_choice).any():
                        blocked = env_ids[~has_choice]
                        wave_leaf_value[lane, blocked] = node_bootstrap[
                            blocked, nodes[~has_choice]
                        ]
                        active[blocked] = False
                    if not has_choice.any():
                        continue
                    selected_envs = env_ids[has_choice]
                    selected_nodes = nodes[has_choice]
                    edge_n = visits[selected_envs, selected_nodes].float()
                    weights = prior_weight[selected_envs, selected_nodes]
                    edge_q = (
                        value_sums[selected_envs, selected_nodes]
                        + weights * q0[selected_envs, selected_nodes]
                    ) / (edge_n + weights).clamp_min(1.0e-12)
                    if self.q_to_win_rate:
                        edge_q = torch.sigmoid(
                            self.q_win_rate_coefficient * edge_q
                        )
                    total = edge_n.sum(1, keepdim=True)
                    base = total + (
                        1.0 if self.add_one_to_parent_visits else 0.0
                    )
                    exploration = (
                        self.c_puct
                        * priors[selected_envs, selected_nodes]
                        * base.pow(self.parent_visit_exponent)
                        / (1.0 + edge_n)
                    )
                    scores = edge_q + exploration
                    selected_codes = codes[has_choice]
                    selected_mask = selectable[has_choice]
                    scores.masked_fill_(~selected_mask, -torch.inf)
                    if self.random_tiebreak:
                        maxima = scores.amax(1, keepdim=True)
                        tied = scores.eq(maxima)
                        random_keys = torch.rand(
                            scores.shape,
                            device=self.device,
                            generator=self.generator,
                        ).masked_fill(~tied, -1.0)
                        actions = random_keys.argmax(1)
                    else:
                        actions = scores.argmax(1)
                    next_nodes = selected_codes[
                        torch.arange(len(selected_envs), device=self.device),
                        actions,
                    ]
                    wave_path_nodes[lane, selected_envs, depth] = (
                        selected_nodes.to(torch.int32)
                    )
                    wave_path_actions[lane, selected_envs, depth] = (
                        actions.to(torch.int32)
                    )
                    wave_path_length[lane, selected_envs] = depth + 1
                    stats.maximum_depth = max(stats.maximum_depth, depth + 1)

                    visits[selected_envs, selected_nodes, actions] += (
                        self.virtual_visit
                    )
                    value_sums[selected_envs, selected_nodes, actions] -= (
                        self.virtual_loss
                    )

                    terminal = next_nodes.eq(self.TERMINAL)
                    if terminal.any():
                        terminal_envs = selected_envs[terminal]
                        wave_leaf_value[lane, terminal_envs] = (
                            terminal_child_value[
                                terminal_envs,
                                selected_nodes[terminal],
                                actions[terminal],
                            ]
                        )
                        active[terminal_envs] = False
                    reserved = next_nodes.eq(self.RESERVED)
                    if reserved.any():
                        reserved_envs = selected_envs[reserved]
                        pending_node_ids[lane, reserved_envs] = pending_children[
                            reserved_envs,
                            selected_nodes[reserved],
                            actions[reserved],
                        ]
                        if (pending_node_ids[lane, reserved_envs] < 0).any():
                            raise RuntimeError("reserved PUCT edge has no pending child")
                        active[reserved_envs] = False
                    unvisited = next_nodes.eq(self.UNVISITED)
                    if unvisited.any():
                        leaf_envs = selected_envs[unvisited]
                        parents = selected_nodes[unvisited]
                        leaf_actions = actions[unvisited]
                        allocated = node_count[leaf_envs].long()
                        if (allocated >= max_nodes).any():
                            raise RuntimeError("PUCT node pool exhausted")
                        rows = torch.div(
                            leaf_actions, n, rounding_mode="floor"
                        )
                        cols = leaf_actions.remainder(n)
                        new_boards = node_boards[leaf_envs, parents].clone()
                        ids = torch.arange(len(leaf_envs), device=self.device)
                        new_boards[ids, rows, cols] = node_players[
                            leaf_envs, parents
                        ]
                        node_boards[leaf_envs, allocated] = new_boards
                        node_players[leaf_envs, allocated] = (
                            3 - node_players[leaf_envs, parents]
                        )
                        node_ply[leaf_envs, allocated] = (
                            node_ply[leaf_envs, parents] + 1
                        )
                        children[leaf_envs, parents, leaf_actions] = self.RESERVED
                        pending_children[leaf_envs, parents, leaf_actions] = (
                            allocated.to(torch.int32)
                        )
                        new_node_ids[lane, leaf_envs] = allocated.to(torch.int32)
                        new_parent_nodes[lane, leaf_envs] = parents.to(torch.int32)
                        new_parent_actions[lane, leaf_envs] = leaf_actions.to(
                            torch.int32
                        )
                        pending_node_ids[lane, leaf_envs] = allocated.to(
                            torch.int32
                        )
                        node_count[leaf_envs] += 1
                        active[leaf_envs] = False
                    continuing = next_nodes.ge(0)
                    if continuing.any():
                        continuing_envs = selected_envs[continuing]
                        current[continuing_envs] = next_nodes[continuing]
                if active.any():
                    raise RuntimeError("PUCT selection exceeded node pool depth")

            new_lane, new_envs = new_node_ids.ge(0).nonzero(as_tuple=True)
            if len(new_envs):
                allocated = new_node_ids[new_lane, new_envs].long()
                self._probe_nodes(
                    new_envs,
                    allocated,
                    node_boards=node_boards,
                    node_players=node_players,
                    node_ply=node_ply,
                    node_phi=node_phi,
                    node_bootstrap=node_bootstrap,
                    priors=priors,
                    q0=q0,
                    prior_weight=prior_weight,
                    visits=visits,
                    value_sums=value_sums,
                    children=children,
                    edge_reward=edge_reward,
                    terminal_child_value=terminal_child_value,
                    stats=stats,
                )
                parents = new_parent_nodes[new_lane, new_envs].long()
                actions = new_parent_actions[new_lane, new_envs].long()
                children[new_envs, parents, actions] = allocated.to(torch.int32)
                pending_children[new_envs, parents, actions] = -1

                pending_lane, pending_envs = pending_node_ids.ge(0).nonzero(
                    as_tuple=True
                )
                pending_nodes = pending_node_ids[
                    pending_lane, pending_envs
                ].long()
                wave_leaf_value[pending_lane, pending_envs] = node_bootstrap[
                    pending_envs, pending_nodes
                ]

            # Remove every virtual update before committing real results.
            for lane in range(wave_size):
                for depth in range(
                    int(wave_path_length[lane].max().item()) - 1, -1, -1
                ):
                    valid = wave_path_length[lane] > depth
                    if not valid.any():
                        continue
                    env_ids = root_ids[valid]
                    nodes = wave_path_nodes[lane, valid, depth].long()
                    actions = wave_path_actions[lane, valid, depth].long()
                    visits[env_ids, nodes, actions] -= self.virtual_visit
                    value_sums[env_ids, nodes, actions] += self.virtual_loss

            # Commit lanes in their selection order. This is the only source of
            # wave staleness: later lanes did not see earlier real leaf values.
            for lane in range(wave_size):
                value = wave_leaf_value[lane].clone()
                for depth in range(
                    int(wave_path_length[lane].max().item()) - 1, -1, -1
                ):
                    valid = wave_path_length[lane] > depth
                    if not valid.any():
                        continue
                    env_ids = root_ids[valid]
                    nodes = wave_path_nodes[lane, valid, depth].long()
                    actions = wave_path_actions[lane, valid, depth].long()
                    value[valid] = (
                        edge_reward[env_ids, nodes, actions] - value[valid]
                    ).clamp(-1.0, 1.0)
                    visits[env_ids, nodes, actions] += 1
                    value_sums[env_ids, nodes, actions] += value[valid]
            completed_simulations += wave_size

        root_visits = visits[:, 0].float()
        if children.eq(self.RESERVED).any():
            raise RuntimeError("PUCT wave ended with a reserved edge")
        root_legal = children[:, 0].ne(self.ILLEGAL)
        maxima = root_visits.masked_fill(~root_legal, -1.0).amax(1, keepdim=True)
        tied = root_visits.eq(maxima) & root_legal
        if self.random_tiebreak:
            random_keys = torch.rand(
                root_visits.shape, device=self.device, generator=self.generator
            ).masked_fill(~tied, -1.0)
            chosen = random_keys.argmax(1)
        else:
            chosen = tied.to(torch.int8).argmax(1)
        rows = torch.div(chosen, n, rounding_mode="floor")
        cols = chosen.remainder(n)
        moves = torch.stack((rows, cols), dim=1)
        no_root_action = ~root_legal.any(1)
        if no_root_action.any():
            moves[no_root_action] = -1
        stats.nodes = int(node_count.sum().item())
        stats.elapsed_seconds = time.perf_counter() - started
        self.last_stats = stats
        self.last_root_scores = [value.copy() for value in root_visits.cpu().numpy()]
        self.last_root_masks = [value.copy() for value in root_legal.cpu().numpy()]
        if input_tensor:
            moves = moves.to(input_device)
            return tuple(int(v) for v in moves[0].tolist()) if single else moves
        result = moves.cpu().numpy()
        if single:
            return tuple(int(v) for v in result[0])
        return result if is_numpy or not input_tensor else moves


class ProbePUCTAgent:
    """Chunk root boards while retaining one reusable Probe-PUCT search object."""

    def __init__(self, search: ProbePUCTSearch, parallel_roots: int = 1) -> None:
        self.search = search
        self.parallel_roots = max(1, int(parallel_roots))

    def select_moves(self, boards, players: int | Sequence[int]):
        array = boards.detach().cpu().numpy() if isinstance(boards, torch.Tensor) else np.asarray(boards)
        single = array.ndim == 2
        if single:
            return self.search.select_moves(boards, players)
        if isinstance(players, (int, np.integer)):
            player_array = np.full(len(array), int(players), dtype=np.int8)
        else:
            player_array = np.asarray(players, dtype=np.int8).reshape(-1)
        parts = []
        score_parts: list[np.ndarray] = []
        mask_parts: list[np.ndarray] = []
        aggregate = PUCTSearchStats()
        for start in range(0, len(array), self.parallel_roots):
            stop = min(start + self.parallel_roots, len(array))
            parts.append(
                np.asarray(
                    self.search.select_moves(
                        array[start:stop], player_array[start:stop]
                    ),
                    dtype=np.int64,
                ).reshape(-1, 2)
            )
            score_parts.extend(self.search.last_root_scores)
            mask_parts.extend(self.search.last_root_masks)
            stats = self.search.last_stats
            for field in (
                "roots",
                "simulations",
                "simulation_waves",
                "nodes",
                "probed_nodes",
                "evaluated_boards",
                "reply_evaluated_boards",
            ):
                setattr(aggregate, field, getattr(aggregate, field) + getattr(stats, field))
            aggregate.leaf_batch_size = max(
                aggregate.leaf_batch_size, stats.leaf_batch_size
            )
            aggregate.maximum_depth = max(aggregate.maximum_depth, stats.maximum_depth)
            aggregate.elapsed_seconds += stats.elapsed_seconds
        self.search.last_stats = aggregate
        self.search.last_root_scores = score_parts
        self.search.last_root_masks = mask_parts
        combined = np.concatenate(parts)
        if isinstance(boards, torch.Tensor):
            return torch.as_tensor(combined, device=boards.device)
        return combined

    def select_moves_with_scores(self, boards, players: int | Sequence[int]):
        moves = self.select_moves(boards, players)
        scores = np.stack(self.search.last_root_scores)
        masks = np.stack(self.search.last_root_masks)
        return moves, scores, masks
