"""Tensorized PUCT self-play and finite FIFO replay for training mode 6."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torch.distributions import Categorical
from torch.nn import functional as F

from .game import candidate_mask, has_five
from .ppo_features import PPOFeatureExtractor, apply_d4_spatial_batch
from .rules import analyze_black_moves


@dataclass
class MCTSSearchResult:
    actions: torch.Tensor
    sampling_policy: torch.Tensor
    learning_policy: torch.Tensor
    root_visits: torch.Tensor
    mean_nodes: float


def visit_distribution(visits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Convert root visit counts to a policy, preserving exact hardmax ties."""
    visits = visits.float()
    positive = visits > 0
    if float(temperature) <= 1.0e-8:
        maxima = visits.amax(1, keepdim=True)
        tied = positive & visits.eq(maxima)
        result = tied.float()
        return result / result.sum(1, keepdim=True).clamp_min(1.0)
    logits = visits.clamp_min(1.0).log() / float(temperature)
    logits = logits.masked_fill(~positive, -torch.inf)
    result = torch.softmax(logits, dim=1)
    empty = ~positive.any(1)
    if empty.any():
        result[empty] = 1.0 / visits.shape[1]
    return result


def q_as_win_rate(q: torch.Tensor, coefficient: float) -> torch.Tensor:
    """Map centered search values to a [0, 1] win-rate scale for PUCT."""
    return torch.sigmoid(float(coefficient) * q)


class MCTSFIFOBuffer:
    """A bounded circular FIFO buffer; old samples are evicted in arrival order."""

    def __init__(self, capacity: int, board_size: int) -> None:
        self.capacity = int(capacity)
        self.board_size = int(board_size)
        self.size = 0
        self.write_index = 0
        actions = self.board_size * self.board_size
        self.boards = torch.empty(
            (self.capacity, self.board_size, self.board_size), dtype=torch.int8
        )
        self.players = torch.empty(self.capacity, dtype=torch.int8)
        self.last_moves = torch.empty((self.capacity, 2), dtype=torch.int16)
        self.policies = torch.empty((self.capacity, actions), dtype=torch.float16)
        self.values = torch.empty(self.capacity, dtype=torch.float32)

    def __len__(self) -> int:
        return self.size

    def add(
        self,
        boards: torch.Tensor,
        players: torch.Tensor,
        last_moves: torch.Tensor,
        policies: torch.Tensor,
        values: torch.Tensor,
    ) -> None:
        boards = torch.as_tensor(boards, dtype=torch.int8).cpu()
        players = torch.as_tensor(players, dtype=torch.int8).reshape(-1).cpu()
        last_moves = torch.as_tensor(last_moves, dtype=torch.int16).reshape(-1, 2).cpu()
        policies = torch.as_tensor(policies, dtype=torch.float16).cpu()
        values = torch.as_tensor(values, dtype=torch.float32).reshape(-1).cpu()
        count = len(boards)
        if count == 0:
            return
        if count >= self.capacity:
            boards = boards[-self.capacity :]
            players = players[-self.capacity :]
            last_moves = last_moves[-self.capacity :]
            policies = policies[-self.capacity :]
            values = values[-self.capacity :]
            count = self.capacity
        first = min(count, self.capacity - self.write_index)
        second = count - first
        destinations = (
            (slice(self.write_index, self.write_index + first), slice(0, first)),
            (slice(0, second), slice(first, count)),
        )
        for destination, source in destinations:
            if source.start == source.stop:
                continue
            self.boards[destination] = boards[source]
            self.players[destination] = players[source]
            self.last_moves[destination] = last_moves[source]
            self.policies[destination] = policies[source]
            self.values[destination] = values[source]
        self.write_index = (self.write_index + count) % self.capacity
        self.size = min(self.capacity, self.size + count)

    def state_dict(self) -> dict[str, Any]:
        return {
            "capacity": self.capacity,
            "board_size": self.board_size,
            "size": self.size,
            "write_index": self.write_index,
            "boards": self.boards[: self.size].clone(),
            "players": self.players[: self.size].clone(),
            "last_moves": self.last_moves[: self.size].clone(),
            "policies": self.policies[: self.size].clone(),
            "values": self.values[: self.size].clone(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if int(state.get("board_size", -1)) != self.board_size:
            raise ValueError("MCTS replay board size is incompatible")
        stored = min(int(state.get("size", 0)), self.capacity)
        if stored:
            self.boards[:stored] = torch.as_tensor(state["boards"])[-stored:]
            self.players[:stored] = torch.as_tensor(state["players"])[-stored:]
            self.last_moves[:stored] = torch.as_tensor(state["last_moves"])[-stored:]
            self.policies[:stored] = torch.as_tensor(state["policies"])[-stored:]
            self.values[:stored] = torch.as_tensor(state["values"])[-stored:]
        self.size = stored
        self.write_index = int(state.get("write_index", stored)) % self.capacity


class TensorPUCT:
    """One dense integer-indexed PUCT tree per root, vectorized over roots."""

    ILLEGAL = -2
    UNVISITED = -1
    TERMINAL = -3

    def __init__(
        self,
        actor: nn.Module,
        critic: nn.Module,
        extractor: PPOFeatureExtractor,
        *,
        device: torch.device,
        precision_context,
        board_size: int,
        win_length: int,
        forbidden_enabled: bool,
        simulations: int,
        c_puct: float,
        parent_visit_exponent: float,
        add_one_to_parent_visits: bool,
        q_to_win_rate_enabled: bool,
        q_win_rate_coefficient: float,
        candidate_radius: int,
        candidate_pooling: bool,
    ) -> None:
        exponent = float(parent_visit_exponent)
        if not math.isfinite(exponent) or exponent < 0.0 or exponent >= 1.0:
            raise ValueError("mcts.parent_visit_exponent must satisfy 0 <= value < 1")
        if not math.isfinite(float(c_puct)) or float(c_puct) < 0.0:
            raise ValueError("mcts.c_puct must be finite and non-negative")
        if (
            not math.isfinite(float(q_win_rate_coefficient))
            or float(q_win_rate_coefficient) <= 0.0
        ):
            raise ValueError(
                "mcts.q_win_rate_coefficient must be finite and positive"
            )
        if int(candidate_radius) < 0:
            raise ValueError("mcts.candidate_radius must be non-negative")
        self.actor = actor
        self.critic = critic
        self.extractor = extractor
        self.device = torch.device(device)
        self.precision_context = precision_context
        self.board_size = int(board_size)
        self.actions = self.board_size * self.board_size
        self.win_length = int(win_length)
        self.forbidden_enabled = bool(forbidden_enabled)
        self.simulations = int(simulations)
        self.c_puct = float(c_puct)
        self.parent_visit_exponent = exponent
        self.add_one_to_parent_visits = bool(add_one_to_parent_visits)
        self.q_to_win_rate_enabled = bool(q_to_win_rate_enabled)
        self.q_win_rate_coefficient = float(q_win_rate_coefficient)
        self.candidate_radius = int(candidate_radius)
        self.candidate_pooling = bool(candidate_pooling)

    @torch.inference_mode()
    def _evaluate_nodes(
        self, boards: torch.Tensor, players: torch.Tensor, last_moves: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        legal = candidate_mask(
            boards,
            self.candidate_radius,
            use_pooling=self.candidate_pooling,
        )
        features = self.extractor(boards, players, last_moves).float()
        with self.precision_context():
            logits = self.actor(features, legal)
            values = self.critic(features)
        priors = torch.softmax(logits.float(), dim=1)
        return priors, torch.tanh(values.float()), legal

    @torch.inference_mode()
    def transition(
        self, boards: torch.Tensor, players: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply moves and return child boards, terminal flags, parent values, last moves."""
        count = len(boards)
        rows = torch.div(actions, self.board_size, rounding_mode="floor")
        cols = actions.remainder(self.board_size)
        children = boards.clone()
        ids = torch.arange(count, device=boards.device)
        children[ids, rows, cols] = players
        terminal = torch.zeros(count, dtype=torch.bool, device=boards.device)
        parent_values = torch.zeros(count, dtype=torch.float32, device=boards.device)
        black = players.eq(1)
        if black.any():
            selected = black.nonzero(as_tuple=True)[0]
            black_boards = children[selected]
            if self.forbidden_enabled:
                info = analyze_black_moves(
                    black_boards, rows[selected], cols[selected]
                )
                forbidden = info["forbidden"]
                won = info["exact_five"] & ~forbidden
                terminal[selected] = forbidden | won
                parent_values[selected] = torch.where(
                    forbidden,
                    torch.full_like(parent_values[selected], -1.0),
                    won.float(),
                )
            else:
                won = has_five(black_boards, 1, self.win_length)
                terminal[selected] = won
                parent_values[selected] = won.float()
        white = players.eq(2)
        if white.any():
            selected = white.nonzero(as_tuple=True)[0]
            won = has_five(children[selected], 2, self.win_length)
            terminal[selected] = won
            parent_values[selected] = won.float()
        draw = children.ne(0).flatten(1).all(1) & ~terminal
        terminal |= draw
        last_moves = torch.stack((rows, cols), dim=1)
        return children, terminal, parent_values, last_moves

    @torch.inference_mode()
    def search(
        self,
        root_boards: torch.Tensor,
        root_players: torch.Tensor,
        root_last_moves: torch.Tensor,
        *,
        sampling_temperature: float,
        learning_temperature: float,
    ) -> MCTSSearchResult:
        root_boards = root_boards.to(self.device, dtype=torch.int8)
        root_players = root_players.to(self.device, dtype=torch.int8).reshape(-1)
        root_last_moves = root_last_moves.to(self.device, dtype=torch.long).reshape(-1, 2)
        roots = len(root_boards)
        max_nodes = self.simulations + 1
        shape = (roots, max_nodes, self.actions)
        priors = torch.zeros(shape, dtype=torch.float32, device=self.device)
        visits = torch.zeros(shape, dtype=torch.int32, device=self.device)
        value_sums = torch.zeros(shape, dtype=torch.float32, device=self.device)
        children = torch.full(
            shape, self.ILLEGAL, dtype=torch.int32, device=self.device
        )
        terminal_child_values = torch.zeros(
            shape, dtype=torch.float32, device=self.device
        )
        node_boards = torch.empty(
            (roots, max_nodes, self.board_size, self.board_size),
            dtype=torch.int8,
            device=self.device,
        )
        node_players = torch.empty(
            (roots, max_nodes), dtype=torch.int8, device=self.device
        )
        node_last = torch.empty(
            (roots, max_nodes, 2), dtype=torch.int16, device=self.device
        )
        node_boards[:, 0] = root_boards
        node_players[:, 0] = root_players
        node_last[:, 0] = root_last_moves.to(torch.int16)
        node_count = torch.ones(roots, dtype=torch.int32, device=self.device)
        root_prior, _, root_legal = self._evaluate_nodes(
            root_boards, root_players, root_last_moves
        )
        priors[:, 0] = root_prior
        children[:, 0] = torch.where(
            root_legal.flatten(1),
            torch.full_like(children[:, 0], self.UNVISITED),
            children[:, 0],
        )
        root_ids = torch.arange(roots, device=self.device)

        for _ in range(self.simulations):
            current = torch.zeros(roots, dtype=torch.int32, device=self.device)
            active = torch.ones(roots, dtype=torch.bool, device=self.device)
            path_nodes = torch.full(
                (roots, max_nodes), -1, dtype=torch.int32, device=self.device
            )
            path_actions = torch.full_like(path_nodes, -1)
            path_length = torch.zeros(roots, dtype=torch.int32, device=self.device)
            leaf_values = torch.zeros(roots, dtype=torch.float32, device=self.device)

            for depth in range(max_nodes):
                env_ids = active.nonzero(as_tuple=True)[0]
                if not len(env_ids):
                    break
                nodes = current[env_ids].long()
                edge_visits = visits[env_ids, nodes].float()
                edge_sums = value_sums[env_ids, nodes]
                q = torch.where(
                    edge_visits > 0,
                    edge_sums / edge_visits.clamp_min(1.0),
                    torch.zeros_like(edge_sums),
                )
                if self.q_to_win_rate_enabled:
                    q = q_as_win_rate(q, self.q_win_rate_coefficient)
                total = edge_visits.sum(1, keepdim=True)
                base = total + (1.0 if self.add_one_to_parent_visits else 0.0)
                numerator = base.clamp_min(0.0).pow(self.parent_visit_exponent)
                score = q + self.c_puct * priors[env_ids, nodes] * numerator / (
                    1.0 + edge_visits
                )
                edge_children = children[env_ids, nodes]
                score.masked_fill_(edge_children.eq(self.ILLEGAL), -torch.inf)
                actions = score.argmax(1)
                next_nodes = edge_children[
                    torch.arange(len(env_ids), device=self.device), actions
                ]
                path_nodes[env_ids, depth] = nodes.to(torch.int32)
                path_actions[env_ids, depth] = actions.to(torch.int32)
                path_length[env_ids] = depth + 1

                cached_terminal = next_nodes.eq(self.TERMINAL)
                if cached_terminal.any():
                    selected = env_ids[cached_terminal]
                    leaf_values[selected] = terminal_child_values[
                        selected, nodes[cached_terminal], actions[cached_terminal]
                    ]
                    active[selected] = False

                unvisited = next_nodes.eq(self.UNVISITED)
                if unvisited.any():
                    selected = env_ids[unvisited]
                    parent_nodes = nodes[unvisited]
                    selected_actions = actions[unvisited]
                    child_boards, terminal, parent_values, child_last = self.transition(
                        node_boards[selected, parent_nodes],
                        node_players[selected, parent_nodes],
                        selected_actions,
                    )
                    child_values = -parent_values
                    if terminal.any():
                        terminal_envs = selected[terminal]
                        terminal_parents = parent_nodes[terminal]
                        terminal_actions = selected_actions[terminal]
                        children[
                            terminal_envs, terminal_parents, terminal_actions
                        ] = self.TERMINAL
                        terminal_child_values[
                            terminal_envs, terminal_parents, terminal_actions
                        ] = child_values[terminal]
                    nonterminal = ~terminal
                    if nonterminal.any():
                        new_envs = selected[nonterminal]
                        new_nodes = node_count[new_envs].long()
                        if (new_nodes >= max_nodes).any():
                            raise RuntimeError("MCTS node pool exhausted")
                        new_boards = child_boards[nonterminal]
                        new_players = 3 - node_players[new_envs, parent_nodes[nonterminal]]
                        new_last = child_last[nonterminal]
                        node_boards[new_envs, new_nodes] = new_boards
                        node_players[new_envs, new_nodes] = new_players
                        node_last[new_envs, new_nodes] = new_last.to(torch.int16)
                        children[
                            new_envs,
                            parent_nodes[nonterminal],
                            selected_actions[nonterminal],
                        ] = new_nodes.to(torch.int32)
                        new_prior, new_values, new_legal = self._evaluate_nodes(
                            new_boards, new_players, new_last
                        )
                        priors[new_envs, new_nodes] = new_prior
                        children[new_envs, new_nodes] = torch.where(
                            new_legal.flatten(1),
                            torch.full_like(
                                children[new_envs, new_nodes], self.UNVISITED
                            ),
                            children[new_envs, new_nodes],
                        )
                        child_values[nonterminal] = new_values
                        node_count[new_envs] += 1
                    leaf_values[selected] = child_values
                    active[selected] = False

                continuing = next_nodes >= 0
                if continuing.any():
                    selected = env_ids[continuing]
                    current[selected] = next_nodes[continuing]
                active[env_ids[~continuing & ~unvisited & ~cached_terminal]] = False
            if active.any():
                raise RuntimeError("MCTS selection exceeded its node pool depth")

            value = leaf_values
            maximum_depth = int(path_length.max().item())
            for depth in range(maximum_depth - 1, -1, -1):
                valid = path_length > depth
                if not valid.any():
                    continue
                env_ids = root_ids[valid]
                nodes = path_nodes[valid, depth].long()
                actions = path_actions[valid, depth].long()
                value[valid] = -value[valid]
                visits[env_ids, nodes, actions] += 1
                value_sums[env_ids, nodes, actions] += value[valid]

        root_visits = visits[:, 0].float()
        sampling_policy = visit_distribution(root_visits, sampling_temperature)
        learning_policy = visit_distribution(root_visits, learning_temperature)
        actions = Categorical(probs=sampling_policy).sample()
        return MCTSSearchResult(
            actions=actions,
            sampling_policy=sampling_policy,
            learning_policy=learning_policy,
            root_visits=root_visits,
            mean_nodes=float(node_count.float().mean().item()),
        )


@torch.inference_mode()
def collect_mcts_self_play(
    search: TensorPUCT,
    buffer: MCTSFIFOBuffer,
    *,
    num_envs: int,
    sampling_temperature: float,
    learning_temperature: float,
) -> dict[str, float]:
    """Play a synchronized complete self-play batch and append labelled samples."""
    started = time.perf_counter()
    device = search.device
    n = search.board_size
    boards = torch.zeros((num_envs, n, n), dtype=torch.int8, device=device)
    players = torch.ones(num_envs, dtype=torch.int8, device=device)
    last_moves = torch.full((num_envs, 2), -1, dtype=torch.long, device=device)
    active = torch.ones(num_envs, dtype=torch.bool, device=device)
    winners = torch.zeros(num_envs, dtype=torch.int8, device=device)
    plies = torch.zeros(num_envs, dtype=torch.int16, device=device)
    saved_boards: list[torch.Tensor] = []
    saved_players: list[torch.Tensor] = []
    saved_last: list[torch.Tensor] = []
    saved_policies: list[torch.Tensor] = []
    saved_envs: list[torch.Tensor] = []
    mean_nodes: list[float] = []
    search_seconds = 0.0
    for _ in range(n * n):
        env_ids = active.nonzero(as_tuple=True)[0]
        if not len(env_ids):
            break
        search_started = time.perf_counter()
        result = search.search(
            boards[env_ids],
            players[env_ids],
            last_moves[env_ids],
            sampling_temperature=sampling_temperature,
            learning_temperature=learning_temperature,
        )
        search_seconds += time.perf_counter() - search_started
        saved_boards.append(boards[env_ids].cpu())
        saved_players.append(players[env_ids].cpu())
        saved_last.append(last_moves[env_ids].cpu())
        saved_policies.append(result.learning_policy.cpu())
        saved_envs.append(env_ids.cpu())
        mean_nodes.append(result.mean_nodes)
        children, terminal, parent_values, child_last = search.transition(
            boards[env_ids], players[env_ids], result.actions
        )
        boards[env_ids] = children
        last_moves[env_ids] = child_last
        plies[env_ids] += 1
        if terminal.any():
            finished = env_ids[terminal]
            parent_players = players[finished]
            outcomes = parent_values[terminal]
            winners[finished] = torch.where(
                outcomes > 0,
                parent_players,
                torch.where(outcomes < 0, 3 - parent_players, torch.zeros_like(parent_players)),
            )
            active[finished] = False
        players[env_ids[~terminal]] = 3 - players[env_ids[~terminal]]
    if active.any():
        active[:] = False

    sample_envs = torch.cat(saved_envs)
    sample_players = torch.cat(saved_players)
    sample_winners = winners.cpu()[sample_envs]
    values = torch.where(
        sample_winners.eq(0),
        torch.zeros_like(sample_players, dtype=torch.float32),
        torch.where(
            sample_winners.eq(sample_players),
            torch.ones_like(sample_players, dtype=torch.float32),
            -torch.ones_like(sample_players, dtype=torch.float32),
        ),
    )
    buffer.add(
        torch.cat(saved_boards),
        sample_players,
        torch.cat(saved_last),
        torch.cat(saved_policies),
        values,
    )
    black_wins = int(winners.eq(1).sum().item())
    white_wins = int(winners.eq(2).sum().item())
    draws = num_envs - black_wins - white_wins
    return {
        "time/sampling_seconds": time.perf_counter() - started,
        "time/search_seconds": search_seconds,
        "outcome/black_win_rate": black_wins / max(1, num_envs),
        "outcome/white_win_rate": white_wins / max(1, num_envs),
        "outcome/draw_rate": draws / max(1, num_envs),
        "environment/mean_stones": float(plies.float().mean().item()),
        "environment/truncation_rate": 0.0,
        "rollout/transitions": float(len(sample_envs)),
        "rollout/black_transitions": float(sample_players.eq(1).sum().item()),
        "rollout/white_transitions": float(sample_players.eq(2).sum().item()),
        "mcts/mean_nodes": sum(mean_nodes) / max(1, len(mean_nodes)),
        "mcts/buffer_size": float(len(buffer)),
        "mcts/sampling_temperature": float(sampling_temperature),
        "mcts/learning_temperature": float(learning_temperature),
    }


def train_mcts_replay(
    actor: nn.Module,
    critic: nn.Module,
    extractor: PPOFeatureExtractor,
    actor_optimizer: torch.optim.Optimizer,
    critic_optimizer: torch.optim.Optimizer,
    buffer: MCTSFIFOBuffer,
    config: dict[str, Any],
    device: torch.device,
    precision_context,
) -> dict[str, float]:
    """Train policy and value independently over complete FIFO replay epochs."""
    started = time.perf_counter()
    mcts = config["mcts"]
    minibatch = int(mcts.get("minibatch_size", 512))
    usable = (len(buffer) // minibatch) * minibatch
    actor_epochs = int(mcts.get("actor_epochs", 2))
    critic_epochs = int(mcts.get("critic_epochs", 2))
    actor_coefficient = float(mcts.get("actor_loss_coefficient", 1.0))
    critic_coefficient = float(mcts.get("critic_loss_coefficient", 1.0))
    entropy_coefficient = max(0.0, float(mcts.get("entropy_coefficient", 0.0)))
    maximum_norm = float(mcts.get("max_grad_norm", config["ppo"]["max_grad_norm"]))
    d4_probability = float(config["features"].get("d4_probability", 0.5))
    policy_loss_sum = value_loss_sum = entropy_sum = entropy_loss_sum = 0.0
    actor_updates = critic_updates = 0
    if usable == 0:
        return {
            "time/update_seconds": time.perf_counter() - started,
            "loss/actor": 0.0,
            "loss/critic": 0.0,
            "loss/entropy": 0.0,
            "policy/entropy": 0.0,
            "policy/entropy_coefficient": entropy_coefficient,
            "mcts/actor_epochs": float(actor_epochs),
            "mcts/critic_epochs": float(critic_epochs),
            "mcts/actor_optimizer_updates": 0.0,
            "mcts/critic_optimizer_updates": 0.0,
            "mcts/samples_used_per_epoch": 0.0,
            "mcts/samples_dropped_per_epoch": float(len(buffer)),
        }

    def transformed_batch(index: torch.Tensor):
        boards = buffer.boards[index].to(device)
        players = buffer.players[index].to(device)
        last = buffer.last_moves[index].long().to(device)
        policies = buffer.policies[index].float().to(device)
        codes = torch.zeros(len(index), dtype=torch.long, device=device)
        augment = torch.rand(len(index), device=device) < d4_probability
        if augment.any():
            codes[augment] = torch.randint(1, 8, (int(augment.sum().item()),), device=device)
        boards = apply_d4_spatial_batch(boards, codes)
        policy_maps = apply_d4_spatial_batch(
            policies.reshape(-1, search_board_size, search_board_size), codes
        )
        policies = policy_maps.flatten(1)
        last_maps = torch.zeros_like(boards)
        valid = (last >= 0).all(1)
        if valid.any():
            ids = valid.nonzero(as_tuple=True)[0]
            last_maps[ids, last[ids, 0], last[ids, 1]] = 1
        last_maps = apply_d4_spatial_batch(last_maps, codes)
        transformed_last = torch.full_like(last, -1)
        valid = last_maps.flatten(1).any(1)
        if valid.any():
            flat = last_maps[valid].flatten(1).argmax(1)
            transformed_last[valid, 0] = torch.div(flat, search_board_size, rounding_mode="floor")
            transformed_last[valid, 1] = flat.remainder(search_board_size)
        return boards, players, transformed_last, policies

    search_board_size = buffer.board_size
    if actor_coefficient > 0.0:
        for _ in range(actor_epochs):
            permutation = torch.randperm(len(buffer))[:usable]
            for start in range(0, usable, minibatch):
                index = permutation[start : start + minibatch]
                boards, players, last, targets = transformed_batch(index)
                features = extractor(boards, players, last).float().clone()
                actor_optimizer.zero_grad(set_to_none=True)
                with precision_context():
                    logits = actor(features, boards.eq(0)).float()
                log_probabilities = torch.log_softmax(logits, dim=1)
                cross_entropy = -torch.where(
                    targets > 0, targets * log_probabilities, torch.zeros_like(targets)
                ).sum(1).mean()
                distribution = Categorical(logits=logits)
                entropy = distribution.entropy().mean()
                entropy_loss = -entropy_coefficient * entropy
                loss = actor_coefficient * cross_entropy + entropy_loss
                loss.backward()
                nn.utils.clip_grad_norm_(actor.parameters(), maximum_norm)
                actor_optimizer.step()
                policy_loss_sum += float(cross_entropy.item())
                entropy_sum += float(entropy.item())
                entropy_loss_sum += float(entropy_loss.item())
                actor_updates += 1
    if critic_coefficient > 0.0:
        for _ in range(critic_epochs):
            permutation = torch.randperm(len(buffer))[:usable]
            for start in range(0, usable, minibatch):
                index = permutation[start : start + minibatch]
                boards, players, last, _ = transformed_batch(index)
                targets = buffer.values[index].to(device)
                features = extractor(boards, players, last).float().clone()
                critic_optimizer.zero_grad(set_to_none=True)
                with precision_context():
                    predictions = critic(features).float()
                value_loss = F.huber_loss(predictions, targets)
                (critic_coefficient * value_loss).backward()
                nn.utils.clip_grad_norm_(critic.parameters(), maximum_norm)
                critic_optimizer.step()
                value_loss_sum += float(value_loss.item())
                critic_updates += 1
    return {
        "time/update_seconds": time.perf_counter() - started,
        "loss/actor": policy_loss_sum / max(1, actor_updates),
        "loss/critic": value_loss_sum / max(1, critic_updates),
        "loss/entropy": entropy_loss_sum / max(1, actor_updates),
        "policy/entropy": entropy_sum / max(1, actor_updates),
        "policy/entropy_coefficient": entropy_coefficient,
        "mcts/actor_epochs": float(actor_epochs),
        "mcts/critic_epochs": float(critic_epochs),
        "mcts/actor_optimizer_updates": float(actor_updates),
        "mcts/critic_optimizer_updates": float(critic_updates),
        "mcts/samples_used_per_epoch": float(usable),
        "mcts/samples_dropped_per_epoch": float(len(buffer) - usable),
    }
