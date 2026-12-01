"""Height-conditioned progressive Top-K minimax search."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np
import torch

from .evaluator import ParallelBoardEvaluator, _normalize_boards
from .game import candidate_mask, has_five
from .rules import analyze_black_moves, is_forbidden_black_move


@dataclass
class SearchNode:
    board: np.ndarray
    player: int
    move: tuple[int, int] | None = None
    static_value: int = 0
    value: int = 0
    terminal: bool = False
    height: int = 0
    ply_from_root: int = 0
    root_move: tuple[int, int] | None = None
    root_player: int | None = None
    forced_move: bool = False
    children: list["SearchNode"] = field(default_factory=list)


@dataclass
class SearchStats:
    requested_depth: int
    completed_depth: int = 0
    expanded_parents: int = 0
    generated_children: int = 0
    evaluated_children: int = 0
    retained_nodes: int = 0
    alpha_beta_nodes: int = 0
    alpha_beta_cutoffs: int = 0
    alpha_beta_split_depth: int = 0
    alpha_beta_visited_children: int = 0
    alpha_beta_available_children: int = 0
    expected_batch_calls: float = 0.0

    @property
    def alpha_beta_prune_rate(self) -> float:
        if self.alpha_beta_available_children == 0:
            return 0.0
        return 1.0 - (
            self.alpha_beta_visited_children / self.alpha_beta_available_children
        )


class ProgressiveMinimaxAgent:
    """Progressively deepen and narrow every node according to subtree height."""

    def __init__(
        self,
        evaluator: ParallelBoardEvaluator,
        depth: int = 2,
        topk_by_height: Sequence[int] = (30, 16, 12, 8, 6, 4, 2, 1),
        candidate_radius: int = 2,
        win_length: int = 5,
        terminal_value: int = 100_000,
        expansion_batch_size: int = 32768,
        random_tiebreak: bool = True,
        forbidden_enabled: bool = False,
        candidate_pooling: bool = True,
        counterfactual_priority: bool = True,
        counterfactual_priority_length: int = 8,
        expert_mode: bool = False,
        alpha_beta_expected_prune_rate: float = 0.75,
        alpha_beta_average_legal_moves: int = 200,
        seed: int = 42,
    ) -> None:
        if depth <= 0:
            raise ValueError("depth must be positive")
        if not topk_by_height or any(value <= 0 for value in topk_by_height):
            raise ValueError("topk_by_height must contain positive integers")
        self.evaluator = evaluator
        self.depth = int(depth)
        self.topk_by_height = tuple(int(value) for value in topk_by_height)
        self.candidate_radius = int(candidate_radius)
        self.win_length = int(win_length)
        self.terminal_value = int(terminal_value)
        self.expansion_batch_size = int(expansion_batch_size)
        self.random_tiebreak = bool(random_tiebreak)
        self.forbidden_enabled = bool(forbidden_enabled)
        self.candidate_pooling = bool(candidate_pooling)
        self.expert_mode = bool(expert_mode)
        self.counterfactual_priority = bool(counterfactual_priority)
        if self.counterfactual_priority == self.expert_mode:
            raise ValueError(
                "exactly one of counterfactual_priority and expert_mode must be enabled"
            )
        self.counterfactual_priority_length = max(
            1, int(counterfactual_priority_length)
        )
        self.alpha_beta_expected_prune_rate = min(
            0.99, max(0.0, float(alpha_beta_expected_prune_rate))
        )
        self.alpha_beta_average_legal_moves = max(
            1, int(alpha_beta_average_legal_moves)
        )
        self.rng = np.random.default_rng(seed)
        self.tie_rng = torch.Generator(device=self.evaluator.device)
        self.tie_rng.manual_seed(seed)
        self.last_stats = SearchStats(requested_depth=self.depth)
        self.last_priorities: dict[tuple[int, int], tuple[int, ...]] = {}
        self.last_root_scores: list[np.ndarray] = []
        self.last_root_masks: list[np.ndarray] = []

    def _k_for_height(self, height: int) -> int:
        index = min(max(height, 1) - 1, len(self.topk_by_height) - 1)
        return self.topk_by_height[index]

    def _collect_expandable_leaves(self, roots: Iterable[SearchNode]) -> list[SearchNode]:
        leaves: list[SearchNode] = []
        stack = list(roots)
        while stack:
            node = stack.pop()
            if node.terminal:
                continue
            if not node.children:
                leaves.append(node)
            else:
                stack.extend(node.children)
        return leaves

    @torch.inference_mode()
    def _expand_leaves(
        self,
        leaves: list[SearchNode],
        stats: SearchStats,
        topk_offset: int = 0,
    ) -> None:
        if not leaves:
            return
        device = self.evaluator.device
        parent_boards = torch.as_tensor(
            np.stack([node.board for node in leaves]), dtype=torch.int8, device=device
        )
        players = torch.tensor([node.player for node in leaves], dtype=torch.int8, device=device)
        batch, n, _ = parent_boards.shape
        candidates = candidate_mask(
            parent_boards,
            self.candidate_radius,
            use_pooling=self.candidate_pooling,
        )
        parent_index, row, col = candidates.nonzero(as_tuple=True)
        if parent_index.numel() == 0:
            for node in leaves:
                node.terminal = True
            return

        move_index = row * n + col
        invalid_utility = torch.iinfo(torch.int64).min
        raw_matrix = torch.zeros(
            (batch, n * n), dtype=torch.int64, device=device
        )
        utility_matrix = torch.full(
            (batch, n * n), invalid_utility, dtype=torch.int64, device=device
        )
        own_win_matrix = torch.zeros((batch, n * n), dtype=torch.bool, device=device)
        terminal_matrix = torch.zeros_like(own_win_matrix)

        edge_count = int(parent_index.numel())
        stats.expanded_parents += len(leaves)
        stats.generated_children += edge_count
        for start in range(0, edge_count, self.expansion_batch_size):
            stop = min(start + self.expansion_batch_size, edge_count)
            edge_parent = parent_index[start:stop]
            edge_row = row[start:stop]
            edge_col = col[start:stop]
            edge_move = move_index[start:stop]
            edge_player = players[edge_parent]

            children = parent_boards[edge_parent].clone()
            child_id = torch.arange(children.shape[0], device=device)
            children[child_id, edge_row, edge_col] = edge_player
            black_edges = edge_player.eq(1)
            white_edges = ~black_edges
            black_won = torch.zeros(len(children), dtype=torch.bool, device=device)
            white_won = torch.zeros_like(black_won)
            if black_edges.any():
                black_won[black_edges] = has_five(
                    children[black_edges], 1, self.win_length
                )
            if white_edges.any():
                white_won[white_edges] = has_five(
                    children[white_edges], 2, self.win_length
                )
            black_forbidden = torch.zeros_like(black_won)
            if self.forbidden_enabled:
                if black_edges.any():
                    black_info = analyze_black_moves(
                        children[black_edges], edge_row[black_edges], edge_col[black_edges]
                    )
                    black_forbidden[black_edges] = black_info["forbidden"]
                    black_won[black_edges] = (
                        black_info["exact_five"] & ~black_info["forbidden"]
                    )
            terminal = black_won | white_won | black_forbidden
            values = torch.zeros(children.shape[0], dtype=torch.int64, device=device)
            values[black_won] = self.terminal_value
            values[white_won] = -self.terminal_value
            values[black_forbidden] = -self.terminal_value

            raw_matrix[edge_parent, edge_move] = values
            perspective = torch.where(edge_player == 1, values, -values)
            move_legal = ~black_forbidden
            utility_matrix[edge_parent, edge_move] = torch.where(
                move_legal,
                perspective,
                torch.full_like(perspective, invalid_utility),
            )
            legal_own_win = (
                (black_won & edge_player.eq(1))
                | (white_won & edge_player.eq(2))
            ) & ~black_forbidden
            own_win_matrix[edge_parent, edge_move] = legal_own_win
            terminal_matrix[edge_parent, edge_move] = terminal

        has_own_win = own_win_matrix.any(-1, keepdim=True)
        utility_matrix = torch.where(
            has_own_win & ~own_win_matrix,
            torch.full_like(utility_matrix, invalid_utility),
            utility_matrix,
        )
        own_win_count = own_win_matrix.sum(-1)
        for parent_id, node in enumerate(leaves):
            node.forced_move = bool(own_win_count[parent_id].eq(1).item())

        evaluation_mask = (
            utility_matrix.ne(invalid_utility)
            & ~terminal_matrix
        )
        eval_parent, eval_move = evaluation_mask.nonzero(as_tuple=True)
        eval_count = int(eval_parent.numel())
        stats.evaluated_children += eval_count
        for start in range(0, eval_count, self.expansion_batch_size):
            stop = min(start + self.expansion_batch_size, eval_count)
            chunk_parent = eval_parent[start:stop]
            chunk_move = eval_move[start:stop]
            chunk_row = torch.div(chunk_move, n, rounding_mode="floor")
            chunk_col = chunk_move.remainder(n)
            chunk_player = players[chunk_parent]
            children = parent_boards[chunk_parent].clone()
            child_id = torch.arange(len(children), device=device)
            children[child_id, chunk_row, chunk_col] = chunk_player
            values = self.evaluator.evaluate_tensor(children)
            raw_matrix[chunk_parent, chunk_move] = values
            utility_matrix[chunk_parent, chunk_move] = torch.where(
                chunk_player.eq(1), values, -values
            )

        k = min(self._k_for_height(1 + topk_offset), n * n)
        if self.random_tiebreak:
            random_keys = torch.randint(
                0,
                torch.iinfo(torch.int32).max,
                utility_matrix.shape,
                dtype=torch.int64,
                device=device,
                generator=self.tie_rng,
            )
            tie_order = torch.argsort(random_keys, dim=-1, stable=True)
            ordered_utility = torch.gather(utility_matrix, -1, tie_order)
            value_order = torch.argsort(
                ordered_utility, dim=-1, descending=True, stable=True
            )[:, :k]
            best_moves = torch.gather(tie_order, -1, value_order)
        else:
            best_moves = torch.argsort(
                utility_matrix, dim=-1, descending=True, stable=True
            )[:, :k]
        best_utility = torch.gather(utility_matrix, -1, best_moves)
        selected_valid = best_utility != invalid_utility
        selected_parent, selected_slot = selected_valid.nonzero(as_tuple=True)
        selected_moves = best_moves[selected_parent, selected_slot]
        selected_values = raw_matrix[selected_parent, selected_moves]
        selected_rows = torch.div(selected_moves, n, rounding_mode="floor")
        selected_cols = selected_moves.remainder(n)

        child_boards = parent_boards[selected_parent].clone()
        child_players = players[selected_parent]
        selected_id = torch.arange(child_boards.shape[0], device=device)
        child_boards[selected_id, selected_rows, selected_cols] = child_players
        child_terminal = selected_values.abs() >= self.terminal_value
        child_terminal |= child_boards.ne(0).flatten(1).all(1)

        boards_cpu = child_boards.cpu().numpy()
        parent_cpu = selected_parent.cpu().numpy()
        rows_cpu = selected_rows.cpu().numpy()
        cols_cpu = selected_cols.cpu().numpy()
        values_cpu = selected_values.cpu().numpy()
        terminal_cpu = child_terminal.cpu().numpy()
        for index in range(len(parent_cpu)):
            parent = leaves[int(parent_cpu[index])]
            value = int(values_cpu[index])
            parent.children.append(
                SearchNode(
                    board=boards_cpu[index].copy(),
                    player=3 - parent.player,
                    move=(int(rows_cpu[index]), int(cols_cpu[index])),
                    static_value=value,
                    value=value,
                    terminal=bool(terminal_cpu[index]),
                    ply_from_root=parent.ply_from_root + 1,
                    root_move=parent.root_move or (int(rows_cpu[index]), int(cols_cpu[index])),
                    root_player=parent.root_player or parent.player,
                )
            )

    def _backup_and_prune(
        self, node: SearchNode, topk_offset: int = 0
    ) -> tuple[int, int, int]:
        if not node.children:
            node.value = node.static_value
            node.height = 0
            return node.value, node.height, 1

        retained_count = 1
        for child in node.children:
            _, _, child_count = self._backup_and_prune(child, topk_offset)
            retained_count += child_count
        reverse = node.player == 1
        if self.random_tiebreak and len(node.children) > 1:
            order = self.rng.permutation(len(node.children))
            node.children = [node.children[int(index)] for index in order]
            node.children.sort(
                key=lambda child: -child.value if reverse else child.value
            )
        else:
            node.children.sort(
                key=lambda child: (
                    -child.value if reverse else child.value,
                    child.move[0] if child.move else -1,
                    child.move[1] if child.move else -1,
                )
            )
        node.height = 1 + max(child.height for child in node.children)
        keep = self._k_for_height(node.height + topk_offset)
        if (
            self.counterfactual_priority
            and not self.expert_mode
            and node.root_player is not None
            and node.player != node.root_player
        ):
            # The finalized counterfactual rule needs the opponent's currently
            # second-ranked action after a refutation is found.
            keep = max(keep, 2)
        node.children = node.children[:keep]
        node.value = node.children[0].value
        retained_count = 1 + sum(self._count_nodes(child) for child in node.children)
        return node.value, node.height, retained_count

    @staticmethod
    def _count_nodes(node: SearchNode) -> int:
        return 1 + sum(ProgressiveMinimaxAgent._count_nodes(child) for child in node.children)

    def _choose_root_move(self, root: SearchNode) -> tuple[int, int]:
        if not root.children:
            return self._fallback_move(root.board, root.player)
        target = root.value
        tied = [child for child in root.children if child.value == target]
        chosen = (
            tied[int(self.rng.integers(len(tied)))]
            if self.random_tiebreak and len(tied) > 1
            else tied[0]
        )
        if chosen.move is None:
            raise RuntimeError("A root child has no move")
        return chosen.move

    def _fallback_move(self, board: np.ndarray, player: int) -> tuple[int, int]:
        empty = np.argwhere(board == 0)
        if self.forbidden_enabled and player == 1:
            empty = np.asarray(
                [
                    (row, col)
                    for row, col in empty
                    if not is_forbidden_black_move(board, int(row), int(col))
                ],
                dtype=np.int64,
            ).reshape(-1, 2)
        if not len(empty):
            return (-1, -1)
        index = int(self.rng.integers(len(empty))) if self.random_tiebreak else 0
        row, col = empty[index]
        return int(row), int(col)

    def _counterfactual_backup(
        self,
        node: SearchNode,
        locks: dict[int, tuple[int, int]],
        choices: dict[int, SearchNode],
        rankings: dict[int, list[SearchNode]],
        depth_limit: int,
    ) -> int:
        if not node.children or node.ply_from_root >= depth_limit:
            return node.static_value
        locked_move = locks.get(id(node))
        available = (
            [child for child in node.children if child.move == locked_move]
            if locked_move is not None
            else list(node.children)
        )
        if not available:
            return node.static_value
        valued_children = [
            (
                child,
                self._counterfactual_backup(
                    child, locks, choices, rankings, depth_limit
                ),
            )
            for child in available
        ]
        valued_children.sort(
            key=lambda item: -item[1] if node.player == 1 else item[1]
        )
        rankings[id(node)] = [child for child, _ in valued_children]
        selected, target = valued_children[0]
        choices[id(node)] = selected
        return int(target)

    @staticmethod
    def _deepest_counterfactual_node(
        root: SearchNode,
        root_player: int,
        locks: dict[int, tuple[int, int]],
        choices: dict[int, SearchNode],
        rankings: dict[int, list[SearchNode]],
    ) -> tuple[SearchNode, SearchNode] | None:
        candidate = None
        node = root
        while id(node) in choices:
            selected = choices[id(node)]
            ranked = rankings.get(id(node), [])
            if (
                node.player != root_player
                and id(node) not in locks
                and len(ranked) >= 2
                and ranked[1].move is not None
            ):
                candidate = (node, ranked[1])
            node = selected
        return candidate

    def _counterfactual_priority(
        self,
        root_child: SearchNode,
        root_player: int,
        search_depth: int,
    ) -> tuple[int, ...]:
        losing_value = -self.terminal_value if root_player == 1 else self.terminal_value
        infinite_depth = search_depth + 1
        priority = [infinite_depth] * self.counterfactual_priority_length
        locks: dict[int, tuple[int, int]] = {}
        next_depth = 1

        for slot in range(self.counterfactual_priority_length):
            death_depth = None
            death_choices: dict[int, SearchNode] = {}
            death_rankings: dict[int, list[SearchNode]] = {}
            for depth_limit in range(next_depth, search_depth + 1):
                choices: dict[int, SearchNode] = {}
                rankings: dict[int, list[SearchNode]] = {}
                value = self._counterfactual_backup(
                    root_child, locks, choices, rankings, depth_limit
                )
                if value == losing_value:
                    death_depth = depth_limit
                    death_choices = choices
                    death_rankings = rankings
                    break
            if death_depth is None:
                break

            priority[slot] = death_depth
            critical = self._deepest_counterfactual_node(
                root_child,
                root_player,
                locks,
                death_choices,
                death_rankings,
            )
            if critical is None:
                priority[slot + 1 :] = [death_depth] * (
                    self.counterfactual_priority_length - slot - 1
                )
                break
            node, second_best = critical
            locks[id(node)] = second_best.move
            next_depth = death_depth

        return tuple(priority)

    def _estimated_progressive_batches(self, depth: int, topk_offset: int = 0) -> float:
        """Expected evaluator calls for one progressively batched subtree."""
        if depth <= 0:
            return 0.0
        batch_size = max(1, int(getattr(self.evaluator, "inference_batch_size", 8192)))
        frontier = 1.0
        calls = 0.0
        for current in range(depth):
            evaluated = self.alpha_beta_average_legal_moves * frontier
            calls += float(np.ceil(evaluated / batch_size))
            frontier *= float(self._k_for_height(topk_offset + current + 1))
        return max(1.0, calls)

    def _choose_alpha_beta_split(self, depth: int, prune_rate: float) -> tuple[int, float]:
        """Choose the alpha-beta prefix minimizing expected evaluator calls.

        The root's children must all be scored for move ordering.  Below the
        root, ``prune_rate`` discounts the expected number of children visited
        at each alpha-beta node.  The remaining suffix is evaluated by the
        existing parallel progressive minimax routine.
        """
        best_split = 1
        best_cost = float("inf")
        per_node_calls = float(
            np.ceil(
                self.alpha_beta_average_legal_moves
                / max(1, int(getattr(self.evaluator, "inference_batch_size", 8192)))
            )
        )
        for split in range(1, depth + 1):
            expanded_nodes = 1.0
            frontier = float(self._k_for_height(1))
            for level in range(1, split):
                expanded_nodes += frontier
                frontier *= max(
                    1.0,
                    self._k_for_height(level + 1) * (1.0 - prune_rate),
                )
            suffix_cost = self._estimated_progressive_batches(
                depth - split, topk_offset=split
            )
            cost = expanded_nodes * per_node_calls + frontier * suffix_cost
            if cost < best_cost:
                best_cost = cost
                best_split = split
        return best_split, best_cost

    def _progressive_value(
        self,
        board: np.ndarray,
        player: int,
        depth: int,
        stats: SearchStats,
        topk_offset: int = 0,
    ) -> int:
        if depth <= 0:
            tensor = torch.as_tensor(board, dtype=torch.int8, device=self.evaluator.device)
            return int(self.evaluator.evaluate_tensor(tensor.unsqueeze(0))[0].item())
        root = SearchNode(board=board.copy(), player=player, root_player=player)
        for _ in range(depth):
            leaves = self._collect_expandable_leaves([root])
            if not leaves:
                break
            self._expand_leaves(leaves, stats, topk_offset=topk_offset)
            self._backup_and_prune(root, topk_offset=topk_offset)
        return int(root.value)

    def _alpha_beta_value(
        self,
        board: np.ndarray,
        player: int,
        depth: int,
        suffix_depth: int,
        alpha: int,
        beta: int,
        stats: SearchStats,
        ply: int,
    ) -> int:
        stats.alpha_beta_nodes += 1
        if depth <= 0:
            return self._progressive_value(
                board, player, suffix_depth, stats, topk_offset=ply
            )
        node = SearchNode(board=board.copy(), player=player, root_player=player)
        self._expand_leaves([node], stats, topk_offset=ply)
        if not node.children:
            empty = np.argwhere(board == 0)
            if not len(empty):
                return 0
            return self._progressive_value(
                board, player, suffix_depth, stats, topk_offset=ply
            )
        stats.alpha_beta_available_children += len(node.children)
        if player == 1:
            value = -self.terminal_value
            for child in node.children:
                stats.alpha_beta_visited_children += 1
                child_value = (
                    child.value
                    if child.terminal or (depth == 1 and suffix_depth == 0)
                    else self._alpha_beta_value(
                        child.board,
                        2,
                        depth - 1,
                        suffix_depth,
                        alpha,
                        beta,
                        stats,
                        ply + 1,
                    )
                )
                value = max(value, child_value)
                alpha = max(alpha, value)
                if alpha >= beta:
                    stats.alpha_beta_cutoffs += 1
                    break
            return value
        value = self.terminal_value
        for child in node.children:
            stats.alpha_beta_visited_children += 1
            child_value = (
                child.value
                if child.terminal or (depth == 1 and suffix_depth == 0)
                else self._alpha_beta_value(
                    child.board,
                    1,
                    depth - 1,
                    suffix_depth,
                    alpha,
                    beta,
                    stats,
                    ply + 1,
                )
            )
            value = min(value, child_value)
            beta = min(beta, value)
            if alpha >= beta:
                stats.alpha_beta_cutoffs += 1
                break
        return value

    def _select_expert_single(self, board: np.ndarray, player: int, depth: int) -> tuple[int, int]:
        split, expected_calls = self._choose_alpha_beta_split(
            depth, self.alpha_beta_expected_prune_rate
        )
        suffix = max(0, depth - split)
        stats = SearchStats(
            requested_depth=depth,
            alpha_beta_split_depth=split,
            expected_batch_calls=expected_calls,
        )
        root = SearchNode(board=board.copy(), player=player, root_player=player)
        self._expand_leaves([root], stats)
        if not root.children:
            self.last_stats = stats
            return self._fallback_move(board, player)
        if root.forced_move and len(root.children) == 1:
            stats.completed_depth = 1
            self.last_stats = stats
            return root.children[0].move or (-1, -1)
        alpha, beta = -self.terminal_value, self.terminal_value
        best_value = -self.terminal_value if player == 1 else self.terminal_value
        best_children: list[SearchNode] = []
        stats.alpha_beta_available_children += len(root.children)
        for child in root.children:
            stats.alpha_beta_visited_children += 1
            value = (
                child.value
                if child.terminal or (split == 1 and suffix == 0)
                else self._alpha_beta_value(
                    child.board,
                    3 - player,
                    split - 1,
                    suffix,
                    alpha,
                    beta,
                    stats,
                    1,
                )
            )
            better = value > best_value if player == 1 else value < best_value
            if better:
                best_value = value
                best_children = [child]
            elif value == best_value:
                best_children.append(child)
            if player == 1:
                alpha = max(alpha, best_value)
            else:
                beta = min(beta, best_value)
            if best_value == (self.terminal_value if player == 1 else -self.terminal_value):
                stats.alpha_beta_cutoffs += 1
                break
        chosen = best_children[
            int(self.rng.integers(len(best_children)))
            if self.random_tiebreak and len(best_children) > 1
            else 0
        ]
        stats.completed_depth = depth
        self.last_stats = stats
        return chosen.move or (-1, -1)

    def measure_alpha_beta_pruning(
        self,
        boards: np.ndarray | torch.Tensor | list,
        players: int | Sequence[int] | np.ndarray | torch.Tensor,
        depth: int = 3,
    ) -> SearchStats:
        """Measure full-prefix alpha-beta pruning on representative positions.

        This diagnostic deliberately uses no progressive suffix so the result
        measures alpha-beta itself rather than the configured split heuristic.
        Counts are aggregated across all supplied positions.
        """
        board_tensor, _, _, _ = _normalize_boards(boards)
        board_array = board_tensor.cpu().numpy()
        if isinstance(players, (int, np.integer)):
            player_array = np.full(len(board_array), int(players), dtype=np.int8)
        elif isinstance(players, torch.Tensor):
            player_array = players.detach().cpu().numpy().astype(np.int8).reshape(-1)
        else:
            player_array = np.asarray(players, dtype=np.int8).reshape(-1)
        if len(player_array) != len(board_array):
            raise ValueError("players must provide one value per board")

        stats = SearchStats(requested_depth=int(depth), alpha_beta_split_depth=int(depth))
        for board, player_value in zip(board_array, player_array):
            player = int(player_value)
            root = SearchNode(board=board.copy(), player=player, root_player=player)
            self._expand_leaves([root], stats)
            if not root.children:
                continue
            stats.alpha_beta_available_children += len(root.children)
            alpha, beta = -self.terminal_value, self.terminal_value
            best = -self.terminal_value if player == 1 else self.terminal_value
            for child in root.children:
                stats.alpha_beta_visited_children += 1
                value = (
                    child.value
                    if child.terminal or depth <= 1
                    else self._alpha_beta_value(
                        child.board,
                        3 - player,
                        depth - 1,
                        0,
                        alpha,
                        beta,
                        stats,
                        1,
                    )
                )
                best = max(best, value) if player == 1 else min(best, value)
                if player == 1:
                    alpha = max(alpha, best)
                else:
                    beta = min(beta, best)
                if best == (self.terminal_value if player == 1 else -self.terminal_value):
                    stats.alpha_beta_cutoffs += 1
                    break
        stats.completed_depth = int(depth)
        self.last_stats = stats
        return stats

    def select_moves(
        self,
        boards: np.ndarray | torch.Tensor | list,
        players: int | Sequence[int] | np.ndarray | torch.Tensor,
        depth: int | None = None,
    ):
        """Return one move per board while batching every frontier expansion."""
        board_tensor, single, is_numpy, original_device = _normalize_boards(boards)
        board_array = board_tensor.cpu().numpy()
        batch = board_array.shape[0]
        if isinstance(players, (int, np.integer)):
            player_array = np.full(batch, int(players), dtype=np.int8)
        elif isinstance(players, torch.Tensor):
            player_array = players.detach().cpu().numpy().astype(np.int8).reshape(-1)
        else:
            player_array = np.asarray(players, dtype=np.int8).reshape(-1)
        if len(player_array) != batch or not np.isin(player_array, (1, 2)).all():
            raise ValueError("players must provide one value in {1,2} per board")

        search_depth = self.depth if depth is None else int(depth)
        if self.expert_mode:
            expert_moves = np.asarray(
                [
                    self._select_expert_single(board_array[index], int(player_array[index]), search_depth)
                    for index in range(batch)
                ],
                dtype=np.int64,
            )
            n = board_array.shape[-1]
            self.last_root_scores = []
            self.last_root_masks = []
            for move in expert_moves:
                scores = np.full(n * n, -self.terminal_value, dtype=np.int64)
                mask = np.zeros(n * n, dtype=bool)
                if move[0] >= 0:
                    flat_move = int(move[0]) * n + int(move[1])
                    scores[flat_move] = self.terminal_value
                    mask[flat_move] = True
                self.last_root_scores.append(scores)
                self.last_root_masks.append(mask)
            if single:
                return tuple(int(value) for value in expert_moves[0])
            if isinstance(boards, torch.Tensor):
                return torch.as_tensor(expert_moves, device=original_device or "cpu")
            return expert_moves
        roots = [
            SearchNode(
                board=board_array[index].copy(),
                player=int(player_array[index]),
                root_player=int(player_array[index]),
            )
            for index in range(batch)
        ]
        depth2_decisions: list[tuple[int, int] | None] = [None] * batch
        depth2_priorities: list[dict[tuple[int, int], tuple[int, ...]]] = [
            {} for _ in roots
        ]
        stats = SearchStats(requested_depth=search_depth)
        for current_depth in range(1, search_depth + 1):
            leaves = self._collect_expandable_leaves(roots)
            if not leaves:
                break
            self._expand_leaves(leaves, stats)
            retained = 0
            for root in roots:
                _, _, count = self._backup_and_prune(root)
                retained += count
            stats.completed_depth = current_depth
            stats.retained_nodes = retained
            if current_depth == 1 and all(
                root.forced_move and len(root.children) == 1 for root in roots
            ):
                break
            if self.counterfactual_priority and current_depth == 2:
                for root_index, root in enumerate(roots):
                    if not root.children:
                        continue
                    losing_value = (
                        -self.terminal_value
                        if root.player == 1
                        else self.terminal_value
                    )
                    surviving_children = []
                    for child in root.children:
                        if child.move is None:
                            continue
                        priority = 1 if child.value == losing_value else 0
                        depth2_priorities[root_index][child.move] = (priority,)
                        if priority == 0:
                            surviving_children.append(child)
                    chosen = None
                    if len(surviving_children) == 1:
                        chosen = surviving_children[0]
                    elif not surviving_children:
                        chosen = root.children[
                            int(self.rng.integers(len(root.children)))
                            if self.random_tiebreak and len(root.children) > 1
                            else 0
                        ]
                    if chosen is not None and chosen.move is not None:
                        depth2_decisions[root_index] = chosen.move
                        root.terminal = True
                if all(move is not None for move in depth2_decisions):
                    break
        self.last_stats = stats
        priority_lists: list[dict[tuple[int, int], tuple[int, ...]]] = [
            dict(depth2_priorities[index]) for index in range(len(roots))
        ]
        # Depth-2's special priority is a refutation flag (0 is best).  The
        # full counterfactual depth string instead prefers larger death depths.
        priority_descending = [False] * len(roots)

        chosen_moves = []
        for index, root in enumerate(roots):
            if depth2_decisions[index] is not None:
                chosen_moves.append(depth2_decisions[index])
                continue
            if self.counterfactual_priority and not self.expert_mode:
                losing_value = (
                    -self.terminal_value if root.player == 1 else self.terminal_value
                )
                if root.value == losing_value and root.children:
                    priority_lists[index] = {}
                    priority_descending[index] = True
                    for child in root.children:
                        if child.move is not None:
                            priority_lists[index][child.move] = (
                                self._counterfactual_priority(
                                    child, root.player, search_depth
                                )
                            )
                    best_priority = max(
                        priority_lists[index][child.move] for child in root.children
                    )
                    tied = [
                        child for child in root.children
                        if priority_lists[index][child.move] == best_priority
                    ]
                    chosen = tied[
                        int(self.rng.integers(len(tied)))
                        if self.random_tiebreak and len(tied) > 1
                        else 0
                    ]
                    chosen_moves.append(chosen.move)
                    continue
            chosen_moves.append(self._choose_root_move(root))
        self.last_priorities = priority_lists[0] if batch == 1 else {}
        n = board_array.shape[-1]
        self.last_root_scores = []
        self.last_root_masks = []
        for root, priority_map, descending in zip(
            roots, priority_lists, priority_descending
        ):
            scores = np.full(n * n, -self.terminal_value, dtype=np.int64)
            mask = np.zeros(n * n, dtype=bool)
            priorities = {
                child.move: priority_map.get(child.move, (0,))
                for child in root.children
                if child.move is not None
            }
            ordered_priorities = sorted(
                set(priorities.values()), reverse=descending
            )
            priority_penalty = {
                priority: rank for rank, priority in enumerate(ordered_priorities)
            }
            for child in root.children:
                if child.move is None:
                    continue
                flat_move = child.move[0] * n + child.move[1]
                perspective_value = (
                    child.value if root.player == 1 else -child.value
                )
                penalty = priority_penalty.get(priorities[child.move], 0)
                scores[flat_move] = perspective_value - penalty * self.terminal_value
                mask[flat_move] = True
            self.last_root_scores.append(scores)
            self.last_root_masks.append(mask)

        moves = np.asarray(chosen_moves, dtype=np.int64)
        if single:
            return tuple(int(value) for value in moves[0])
        if isinstance(boards, torch.Tensor):
            return torch.as_tensor(moves, device=original_device or "cpu")
        return moves
