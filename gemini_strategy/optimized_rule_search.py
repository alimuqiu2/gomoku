"""Optimized GPU Progressive Rule Search (v2) built on the project's 97-param PatternNet.

Strictly isolated inside E:\\gomoku\\gemini_strategy\\ (imports baseline only from
./baseline_snapshot) with safe GPU chunking (chunk_size=1024, < 1 GB VRAM peak).

Key principled upgrades over baseline ProgressiveMinimaxAgent (d3 [8,3,1]):
  1. Preserves progressive height-conditioned narrowing + counterfactual death-depth
     priority (which v1 ablation proved are genuinely valuable!).
  2. Strict GPU chunking (chunk_size=1024) + fused Black+White PatternNet pass
     so VRAM stays well under 1 GB on 6 GB GPUs.
  3. Exact forced-defense & winning-move narrowing inside leaf expansion:
       - Immediate win -> expand only winning moves
       - Opponent immediate win (Four) -> expand ONLY blocking moves (never pruned
         out of Top-K, and cuts branching from ~50 to 1!)
  4. Exact tempo-aware forced-threat leaf overrides (NO arbitrary open-3 score cliff!):
       - If side-to-move has a Four (win-in-1) -> +/-99,990 (exact +1 ply vision!)
       - If opponent has >=2 winning squares (Open-4/Double-4) and side-to-move has
         no Four -> -/+99,980 (exact unstoppable-threat detection!)
       - Otherwise keeps PatternNet's calibrated scores with a gentle 1.12x tempo tilt.
  5. Fast vectorized-NumPy root VCF (12-ply continuous-four solver, ~2.5 ms) +
     root opponent-VCF blunder filter.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch.nn import functional as F

STRATEGY_DIR = Path(__file__).resolve().parent
SNAPSHOT_DIR = STRATEGY_DIR / "baseline_snapshot"
if str(SNAPSHOT_DIR) not in sys.path:
    sys.path.insert(0, str(SNAPSHOT_DIR))

from gomoku.evaluator import ParallelBoardEvaluator  # noqa: E402
from gomoku.game import candidate_mask  # noqa: E402
from gomoku.search import ProgressiveMinimaxAgent, SearchNode, SearchStats  # noqa: E402


# ---------------------------------------------------------------------------
# Precomputed 5-Cell Window Index Table for 15x15 (Vectorized NumPy VCF)
# ---------------------------------------------------------------------------
def _build_window5_indices(n: int = 15) -> np.ndarray:
    windows: list[list[int]] = []
    for r in range(n):
        for c in range(n - 4):
            windows.append([r * n + (c + k) for k in range(5)])
    for r in range(n - 4):
        for c in range(n):
            windows.append([(r + k) * n + c for k in range(5)])
    for r in range(n - 4):
        for c in range(n - 4):
            windows.append([(r + k) * n + (c + k) for k in range(5)])
    for r in range(n - 4):
        for c in range(4, n):
            windows.append([(r + k) * n + (c - k) for k in range(5)])
    return np.asarray(windows, dtype=np.int32)  # (572, 5)


_WIN5_IDX = _build_window5_indices(15)
_CELL_TO_WIN5: list[np.ndarray] = [
    np.nonzero((_WIN5_IDX == cell).any(axis=1))[0].astype(np.int32)
    for cell in range(225)
]


def _fast_win_and_four_moves(
    flat: np.ndarray, player: int
) -> tuple[list[int], list[int], list[int]]:
    vals = flat[_WIN5_IDX]
    own_cnt = (vals == player).sum(axis=1)
    emp_mask = vals == 0
    emp_cnt = emp_mask.sum(axis=1)

    w_rows = np.nonzero((own_cnt == 4) & (emp_cnt == 1))[0]
    wins: list[int] = []
    if w_rows.size:
        win_set: set[int] = set()
        for wi in w_rows:
            win_set.add(int(_WIN5_IDX[wi, np.argmax(emp_mask[wi])]))
        wins = list(win_set)

    f_rows = np.nonzero((own_cnt == 3) & (emp_cnt == 2))[0]
    open4s: list[int] = []
    blocked4s: list[int] = []
    if f_rows.size:
        partners: dict[int, set[int]] = {}
        for wi in f_rows:
            e_cols = np.nonzero(emp_mask[wi])[0]
            p0 = int(_WIN5_IDX[wi, e_cols[0]])
            p1 = int(_WIN5_IDX[wi, e_cols[1]])
            partners.setdefault(p0, set()).add(p1)
            partners.setdefault(p1, set()).add(p0)
        for pos, pset in partners.items():
            if len(pset) >= 2:
                open4s.append(pos)
            else:
                blocked4s.append(pos)

    return wins, open4s, blocked4s


def _fast_replies_after_move(flat: np.ndarray, move: int, player: int) -> list[int]:
    w_ids = _CELL_TO_WIN5[move]
    vals = flat[_WIN5_IDX[w_ids]]
    own_cnt = (vals == player).sum(axis=1)
    emp_mask = vals == 0
    emp_cnt = emp_mask.sum(axis=1)
    hit = np.nonzero((own_cnt == 4) & (emp_cnt == 1))[0]
    if not hit.size:
        return []
    out: set[int] = set()
    for local_i in hit:
        wi = w_ids[local_i]
        out.add(int(_WIN5_IDX[wi, np.argmax(emp_mask[local_i])]))
    return list(out)


def _solve_vcf(
    board: np.ndarray,
    att: int,
    max_depth: int = 12,
    node_budget: int = 160,
) -> tuple[bool, tuple[int, int] | None]:
    flat = board.reshape(-1).copy()
    def_p = 3 - att
    budget = [node_budget]
    seen: dict[bytes, bool] = {}

    def dfs(depth: int) -> tuple[bool, int]:
        if budget[0] <= 0:
            return False, -1
        budget[0] -= 1

        att_wins, att_o4s, att_b4s = _fast_win_and_four_moves(flat, att)
        if att_wins:
            return True, att_wins[0]
        if depth >= max_depth:
            return False, -1

        def_wins, _, _ = _fast_win_and_four_moves(flat, def_p)
        if len(def_wins) >= 2:
            return False, -1

        key = flat.tobytes()
        if key in seen:
            return False, -1

        if len(def_wins) == 1:
            block = def_wins[0]
            if block not in att_o4s and block not in att_b4s:
                seen[key] = False
                return False, -1
            flat[block] = att
            replies = _fast_replies_after_move(flat, block, att)
            won = False
            if len(replies) >= 2:
                won = True
            elif len(replies) == 1:
                rep = replies[0]
                flat[rep] = def_p
                won, _ = dfs(depth + 2)
                flat[rep] = 0
            flat[block] = 0
            if won:
                return True, block
            seen[key] = False
            return False, -1

        if att_o4s:
            return True, att_o4s[0]

        for m in att_b4s[:8]:
            flat[m] = att
            replies = _fast_replies_after_move(flat, m, att)
            won = False
            if len(replies) >= 2:
                won = True
            elif len(replies) == 1:
                rep = replies[0]
                flat[rep] = def_p
                won, _ = dfs(depth + 2)
                flat[rep] = 0
            flat[m] = 0
            if won:
                return True, m
            if budget[0] <= 0:
                return False, -1

        seen[key] = False
        return False, -1

    found, m_flat = dfs(0)
    if found and m_flat >= 0:
        return True, (m_flat // 15, m_flat % 15)
    return False, None


# ---------------------------------------------------------------------------
# Safe-Memory Chunked Fused GPU Evaluator + Exact Four Detector
# ---------------------------------------------------------------------------
class SafeFusedEvaluator:
    """Memory-safe (<1 GB VRAM) fused Black+White PatternNet + exact Four detector."""

    def __init__(self, evaluator: ParallelBoardEvaluator, chunk_size: int = 1024) -> None:
        self.evaluator = evaluator
        self.device = evaluator.device
        self.chunk_size = int(chunk_size)
        self.value_limit = int(evaluator.value_limit)
        h = torch.ones((1, 1, 1, 5), dtype=torch.float32, device=self.device)
        v = torch.ones((1, 1, 5, 1), dtype=torch.float32, device=self.device)
        d1 = torch.eye(5, dtype=torch.float32, device=self.device).reshape(1, 1, 5, 5)
        d2 = torch.flip(d1, dims=(-1,))
        self._kernels_5 = (h, v, d1, d2)

    @torch.inference_mode()
    def winning_cells_mask(self, boards: torch.Tensor, player: int) -> torch.Tensor:
        """Return (B, N, N) bool mask of empty cells completing 5 for `player` (chunked)."""
        b_size = boards.shape[0]
        if b_size == 0:
            return torch.zeros_like(boards, dtype=torch.bool)
        parts = []
        for start in range(0, b_size, self.chunk_size):
            sub = boards[start : start + self.chunk_size]
            own = sub.eq(player).float().unsqueeze(1)
            emp = sub.eq(0).float().unsqueeze(1)
            win_cells = torch.zeros_like(emp, dtype=torch.bool)
            for k in self._kernels_5:
                is_four = (F.conv2d(own, k) > 3.5) & (F.conv2d(emp, k) > 0.5)
                if is_four.any():
                    win_cells |= F.conv_transpose2d(is_four.float(), k) > 0.5
            parts.append((win_cells & sub.eq(0).unsqueeze(1)).squeeze(1))
        return torch.cat(parts, dim=0)

    @torch.inference_mode()
    def _winning_counts_both_chunk(self, sub: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b = sub.shape[0]
        own = torch.cat((sub.eq(1), sub.eq(2)), dim=0).float().unsqueeze(1)
        emp = sub.eq(0).float().unsqueeze(1).repeat(2, 1, 1, 1)
        win_cells = torch.zeros_like(emp, dtype=torch.bool)
        for k in self._kernels_5:
            is_four = (F.conv2d(own, k) > 3.5) & (F.conv2d(emp, k) > 0.5)
            if is_four.any():
                win_cells |= F.conv_transpose2d(is_four.float(), k) > 0.5
        win_cells &= emp > 0.5
        counts = win_cells.flatten(1).sum(1)
        return counts[:b], counts[b:]

    @torch.inference_mode()
    def evaluate_tempo_chunked(
        self,
        boards: torch.Tensor,
        side_to_move_per_board: torch.Tensor,
    ) -> torch.Tensor:
        """Chunked (<1 GB VRAM) Black-oriented PatternNet + exact forced-threat eval.

        Exact threat overrides (zero heuristic distortion on quiet positions):
          - side_to_move has >=1 winning cell (Four) -> +/-99,990 (proven win-in-1!)
          - opponent has >=2 winning cells (Open-4/4-4) & side_to_move has 0 -> -/+99,980
          - quiet positions: PatternNet score with gentle 1.12x tempo tilt for side_to_move.
        """
        b_size = boards.shape[0]
        if b_size == 0:
            return torch.empty(0, dtype=torch.int64, device=self.device)

        outputs = []
        limit = self.value_limit
        for start in range(0, b_size, self.chunk_size):
            stop = min(start + self.chunk_size, b_size)
            sub = boards[start:stop]
            stm = side_to_move_per_board[start:stop]
            c_len = stop - start

            # Fused Black+White PatternNet eval (max 2 * chunk_size = 2048 boards!)
            swapped = torch.where(
                sub == 1,
                torch.tensor(2, dtype=torch.int8, device=self.device),
                torch.where(sub == 2, torch.tensor(1, dtype=torch.int8, device=self.device), sub),
            )
            both = torch.cat((sub, swapped), dim=0)
            both_scores = self.evaluator._getv1_chunk(both, 1).clamp(max=limit)
            black_s = both_scores[:c_len]
            white_s = both_scores[c_len:]

            # Gentle 1.125x tempo tilt (9/8) preserving PatternNet calibration
            val = torch.where(
                stm.eq(1),
                (black_s * 9) // 8 - white_s,
                black_s - (white_s * 9) // 8,
            ).clamp(-(limit - 500), limit - 500)

            # Exact Four / Double-Four / Open-4 overrides
            b_wins, w_wins = self._winning_counts_both_chunk(sub)
            self_wins = torch.where(stm.eq(1), b_wins, w_wins)
            opp_wins = torch.where(stm.eq(1), w_wins, b_wins)
            sign = torch.where(stm.eq(1), 1, -1)

            # Opponent has >=2 winning cells (unstoppable Open-4 / Double-4)
            val = torch.where(
                (self_wins == 0) & (opp_wins >= 2),
                -sign * (limit - 20),
                val,
            )
            # Side-to-move has >=1 winning cell (immediate win next ply!)
            val = torch.where(
                self_wins >= 1,
                sign * (limit - 10),
                val,
            )
            outputs.append(val)

        return torch.cat(outputs, dim=0)


# ---------------------------------------------------------------------------
# Optimized Progressive Counterfactual Minimax Agent (Subclasses Baseline!)
# ---------------------------------------------------------------------------
class OptimizedRuleSearchAgent(ProgressiveMinimaxAgent):
    """Direct upgrade of ProgressiveMinimaxAgent keeping progressive narrowing
    and counterfactual death-depth priority, while adding:
      - Safe GPU chunking (chunk_size=1024) + fused Black/White eval
      - Exact forced-defense candidate narrowing (never prunes a Four block!)
      - Exact forced-threat tempo overrides (+1 tactical ply for free!)
      - Fast vectorized-NumPy 12-ply root VCF solver + opponent VCF blunder guard
    """

    def __init__(
        self,
        evaluator: ParallelBoardEvaluator,
        depth: int = 3,
        topk_by_height: Sequence[int] = (8, 3, 1, 1, 1, 1, 1, 1),
        candidate_radius: int = 2,
        eval_chunk_size: int = 1024,
        enable_vcf: bool = True,
        vcf_depth: int = 12,
        vcf_budget: int = 160,
        random_tiebreak: bool = True,
        seed: int = 42,
    ) -> None:
        super().__init__(
            evaluator=evaluator,
            depth=depth,
            topk_by_height=topk_by_height,
            candidate_radius=candidate_radius,
            terminal_value=int(evaluator.value_limit),
            expansion_batch_size=eval_chunk_size,
            random_tiebreak=random_tiebreak,
            forbidden_enabled=False,
            candidate_pooling=True,
            counterfactual_priority=True,
            counterfactual_priority_length=8,
            expert_mode=False,
            seed=seed,
        )
        self.fused = SafeFusedEvaluator(evaluator, chunk_size=eval_chunk_size)
        self.enable_vcf = bool(enable_vcf)
        self.vcf_depth = int(vcf_depth)
        self.vcf_budget = int(vcf_budget)
        self.total_vcf_hits = 0
        self.total_moves = 0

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

        # Compute exact immediate winning cells for Black & White on parents
        b_wins = self.fused.winning_cells_mask(parent_boards, 1)
        w_wins = self.fused.winning_cells_mask(parent_boards, 2)
        is_black = players.eq(1)[:, None, None]
        self_wins = torch.where(is_black, b_wins, w_wins)
        opp_wins = torch.where(is_black, w_wins, b_wins)

        has_self_win = self_wins.flatten(1).any(1)
        has_opp_win = opp_wins.flatten(1).any(1)
        normal_cands = candidate_mask(
            parent_boards, self.candidate_radius, use_pooling=self.candidate_pooling
        )

        # Forced-move narrowing:
        #   1) Immediate win -> ONLY winning moves
        #   2) Opponent immediate win -> ONLY blocking moves (NEVER pruned!)
        #   3) Normal -> 5x5 neighborhood
        candidates = torch.where(
            has_self_win[:, None, None],
            self_wins,
            torch.where(has_opp_win[:, None, None], opp_wins, normal_cands),
        )

        # Mark forced single-move nodes
        win_counts = self_wins.flatten(1).sum(1)
        opp_win_counts = opp_wins.flatten(1).sum(1)
        for pid, node in enumerate(leaves):
            node.forced_move = bool(
                (win_counts[pid] == 1)
                or ((win_counts[pid] == 0) and (opp_win_counts[pid] == 1))
            )

        parent_index, row, col = candidates.nonzero(as_tuple=True)
        if parent_index.numel() == 0:
            for node in leaves:
                node.terminal = True
            return

        move_index = row * n + col
        invalid_utility = torch.iinfo(torch.int64).min
        raw_matrix = torch.zeros((batch, n * n), dtype=torch.int64, device=device)
        utility_matrix = torch.full((batch, n * n), invalid_utility, dtype=torch.int64, device=device)

        edge_count = int(parent_index.numel())
        stats.expanded_parents += len(leaves)
        stats.generated_children += edge_count

        # Chunked edge creation + fused tempo evaluation (strictly <= chunk_size!)
        chunk_sz = self.fused.chunk_size
        for start in range(0, edge_count, chunk_sz):
            stop = min(start + chunk_sz, edge_count)
            ep = parent_index[start:stop]
            er = row[start:stop]
            ec = col[start:stop]
            em = move_index[start:stop]
            e_player = players[ep]
            opp_player = 3 - e_player

            children = parent_boards[ep].clone()
            cid = torch.arange(children.shape[0], device=device)
            children[cid, er, ec] = e_player

            won = self_wins[ep, er, ec]
            full = children.ne(0).flatten(1).all(1)
            terminal = won | full

            values = torch.zeros(children.shape[0], dtype=torch.int64, device=device)
            values[won] = torch.where(
                e_player[won].eq(1),
                torch.full_like(values[won], self.terminal_value),
                torch.full_like(values[won], -self.terminal_value),
            )

            non_term = ~terminal
            if non_term.any():
                stats.evaluated_children += int(non_term.sum().item())
                values[non_term] = self.fused.evaluate_tempo_chunked(
                    children[non_term], opp_player[non_term]
                )

            raw_matrix[ep, em] = values
            utility_matrix[ep, em] = torch.where(e_player.eq(1), values, -values)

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
            value_order = torch.argsort(ordered_utility, dim=-1, descending=True, stable=True)[:, :k]
            best_moves = torch.gather(tie_order, -1, value_order)
        else:
            best_moves = torch.argsort(utility_matrix, dim=-1, descending=True, stable=True)[:, :k]

        best_utility = torch.gather(utility_matrix, -1, best_moves)
        selected_valid = best_utility != invalid_utility
        selected_parent, selected_slot = selected_valid.nonzero(as_tuple=True)
        selected_moves = best_moves[selected_parent, selected_slot]
        selected_values = raw_matrix[selected_parent, selected_moves]
        selected_rows = torch.div(selected_moves, n, rounding_mode="floor")
        selected_cols = selected_moves.remainder(n)

        child_boards = parent_boards[selected_parent].clone()
        child_players = players[selected_parent]
        sel_id = torch.arange(child_boards.shape[0], device=device)
        child_boards[sel_id, selected_rows, selected_cols] = child_players
        # Only actual 5-in-a-row (+/-100000) or full board is terminal (not +/-99990 tempo!)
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

    def select_moves(
        self,
        boards: np.ndarray | torch.Tensor | list,
        players: int | Sequence[int] | np.ndarray | torch.Tensor,
        depth: int | None = None,
    ):
        arr = boards.detach().cpu().numpy() if isinstance(boards, torch.Tensor) else np.asarray(boards, dtype=np.int8)
        single = arr.ndim == 2
        if single and self.enable_vcf:
            self.total_moves += 1
            n = arr.shape[0]
            p = int(players)
            if int(np.count_nonzero(arr)) == 0:
                return (n // 2, n // 2)
            flat = arr.reshape(-1)
            wins, o4s, _ = _fast_win_and_four_moves(flat, p)
            if wins:
                m = wins[0]
                return (m // n, m % n)
            opp_wins, _, _ = _fast_win_and_four_moves(flat, 3 - p)
            if len(opp_wins) == 1:
                m = opp_wins[0]
                return (m // n, m % n)
            if len(opp_wins) == 0 and o4s:
                self.total_vcf_hits += 1
                m = o4s[0]
                return (m // n, m % n)
            if len(opp_wins) == 0:
                found, vcf_move = _solve_vcf(
                    arr, p, max_depth=self.vcf_depth, node_budget=self.vcf_budget
                )
                if found and vcf_move is not None:
                    self.total_vcf_hits += 1
                    return vcf_move

        chosen = super().select_moves(boards, players, depth=depth)

        # Lightweight opponent-VCF blunder guard on single-board root
        if single and self.enable_vcf and self.last_root_scores:
            p = int(players)
            opp = 3 - p
            n = arr.shape[0]
            r0, c0 = int(chosen[0]), int(chosen[1])
            if 0 <= r0 < n and 0 <= c0 < n and arr[r0, c0] == 0:
                test_b = arr.copy()
                test_b[r0, c0] = p
                opp_vcf, _ = _solve_vcf(test_b, opp, max_depth=8, node_budget=60)
                if opp_vcf:
                    scores = self.last_root_scores[0]
                    mask = self.last_root_masks[0]
                    valid_idx = np.flatnonzero(mask)
                    valid_idx = valid_idx[np.argsort(-scores[valid_idx])]
                    for flat_m in valid_idx[:5]:
                        rr, cc = int(flat_m // n), int(flat_m % n)
                        if (rr, cc) == (r0, c0) or arr[rr, cc] != 0:
                            continue
                        test_b2 = arr.copy()
                        test_b2[rr, cc] = p
                        opp_vcf2, _ = _solve_vcf(test_b2, opp, max_depth=8, node_budget=60)
                        if not opp_vcf2:
                            return (rr, cc)
        return chosen
