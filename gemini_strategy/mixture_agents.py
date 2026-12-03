"""Mixture Gomoku Agents (Plans A, B, and C) inside E:\\gomoku\\gemini_strategy\\.

  - GeminiMixtureAgent:
      * Plan A (num_threads=1): Dual-Track Eval (Empty-Cell Threat + Exact 109-Pattern
        visited-mask Dedup Line Eval) + Counterfactual Death-Depth Defense + VCT-lite
        + Regime Gating.
      * Plan C (num_threads=4): Plan A + 4-thread Lazy SMP lock-free Shared-TT search.
  - HybridCPUGPUArbiterAgent (Plan B):
      * Stage 1: CPU Multi-PV PVS (returns Top-M close candidates + exact scores).
      * Stage 2 (Disagreement-Gated): Only when Top candidates are close on a quiet
        position (no mate/VCF/VCT), batches Top-M candidates x opponent replies on GPU
        via SafeFusedEvaluator (chunk_size=1024, <200 MB VRAM, ~12-15 ms) to verify
        2-ply wide-horizon robustness and deduplicated PatternNet positional balance.
"""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

STRATEGY_DIR = Path(__file__).resolve().parent
SNAPSHOT_DIR = STRATEGY_DIR / "baseline_snapshot"
if str(SNAPSHOT_DIR) not in sys.path:
    sys.path.insert(0, str(SNAPSHOT_DIR))

from gomoku.game import candidate_mask  # noqa: E402
from optimized_rule_search import SafeFusedEvaluator  # noqa: E402

_DLL_PATH = STRATEGY_DIR / "gemini_mixture.dll"


def _load_mix_lib() -> ctypes.CDLL:
    if not _DLL_PATH.is_file():
        raise FileNotFoundError(f"Compiled mixture DLL not found: {_DLL_PATH}")
    lib = ctypes.CDLL(str(_DLL_PATH))
    lib.gmix_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.gmix_create.restype = ctypes.c_void_p

    lib.gmix_destroy.argtypes = [ctypes.c_void_p]
    lib.gmix_destroy.restype = None

    lib.gmix_clear.argtypes = [ctypes.c_void_p]
    lib.gmix_clear.restype = None

    lib.gmix_eval_dedup.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.gmix_eval_dedup.restype = None

    lib.gmix_search_multipv.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int8),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.gmix_search_multipv.restype = ctypes.c_int
    return lib


class GeminiMixtureAgent:
    """C++17 Mixture Engine supporting Plan A (1-thread) and Plan C (Lazy SMP)."""

    def __init__(
        self,
        time_limit_ms: int = 50,
        max_depth: int = 12,
        dedup_weight_pct: int = 80,
        enable_vct: bool = True,
        enable_cf_defense: bool = True,
        regime_gating: bool = True,
        num_threads: int = 1,
        clear_tt_each_move: bool = False,
    ) -> None:
        self._lib = _load_mix_lib()
        self._handle = self._lib.gmix_create(
            int(dedup_weight_pct),
            int(bool(enable_vct)),
            int(bool(enable_cf_defense)),
            int(bool(regime_gating)),
            int(num_threads),
        )
        self.time_limit_ms = int(time_limit_ms)
        self.max_depth = int(max_depth)
        self.clear_tt_each_move = bool(clear_tt_each_move)

        self.last_stats: dict[str, int] = {}
        self.total_moves = 0
        self.total_nodes = 0
        self.total_depth = 0
        self.total_vcf_hits = 0
        self.total_vct_hits = 0
        self.total_cf_hits = 0

    def __del__(self) -> None:
        handle = getattr(self, "_handle", None)
        lib = getattr(self, "_lib", None)
        if handle and lib:
            lib.gmix_destroy(handle)
            self._handle = None

    def clear_tables(self) -> None:
        if self._handle:
            self._lib.gmix_clear(self._handle)

    def eval_dedup(self, board: np.ndarray) -> tuple[int, int]:
        flat = np.ascontiguousarray(board, dtype=np.int8).reshape(225)
        out = (ctypes.c_int32 * 2)()
        self._lib.gmix_eval_dedup(
            self._handle,
            flat.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            out,
        )
        return int(out[0]), int(out[1])

    def search_multipv(
        self,
        board: np.ndarray,
        player: int,
        max_pv: int = 1,
        time_limit_ms: int | None = None,
    ) -> tuple[list[tuple[int, int]], list[int], dict[str, int]]:
        if self.clear_tt_each_move:
            self._lib.gmix_clear(self._handle)
        flat = np.ascontiguousarray(board, dtype=np.int8).reshape(225)
        k = max(1, min(int(max_pv), 16))
        out_moves = (ctypes.c_int * k)()
        out_scores = (ctypes.c_int * k)()
        stats = (ctypes.c_int * 7)()
        cnt = int(
            self._lib.gmix_search_multipv(
                self._handle,
                flat.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                int(player),
                int(self.time_limit_ms if time_limit_ms is None else time_limit_ms),
                self.max_depth,
                k,
                out_moves,
                out_scores,
                stats,
            )
        )
        st = {
            "nodes": int(stats[0]),
            "vcf_nodes": int(stats[1]),
            "depth": int(stats[2]),
            "score": int(stats[3]),
            "found_vcf": int(stats[4]),
            "found_vct": int(stats[5]),
            "used_cf_defense": int(stats[6]),
        }
        self.last_stats = st
        self.total_moves += 1
        self.total_nodes += st["nodes"]
        self.total_depth += st["depth"]
        self.total_vcf_hits += st["found_vcf"]
        self.total_vct_hits += st["found_vct"]
        self.total_cf_hits += st["used_cf_defense"]
        moves = [(int(out_moves[i]) // 15, int(out_moves[i]) % 15) for i in range(cnt)]
        scores = [int(out_scores[i]) for i in range(cnt)]
        return moves, scores, st

    def select_moves(self, boards, players: int | Sequence[int]):
        array = np.asarray(boards, dtype=np.int8)
        single = array.ndim == 2
        if single:
            moves, _, _ = self.search_multipv(array, int(players), max_pv=1)
            return moves[0] if moves else (-1, -1)
        if array.ndim == 4:
            array = array[:, 0]
        if isinstance(players, (int, np.integer)):
            p_arr = np.full(len(array), int(players), dtype=np.int8)
        else:
            p_arr = np.asarray(players, dtype=np.int8).reshape(-1)
        out = []
        for i in range(len(array)):
            moves, _, _ = self.search_multipv(array[i], int(p_arr[i]), max_pv=1)
            out.append(moves[0] if moves else (-1, -1))
        return np.asarray(out, dtype=np.int64)


class HybridCPUGPUArbiterAgent:
    """Plan B: Disagreement-Gated CPU Multi-PV + GPU Wide-Layer Arbitration.

    - Runs CPU Multi-PV (`cpu_time_ms`, default 32ms) to get Top-M candidates.
    - If a forced mate/VCF/VCT is found or Top-1 leads clearly (`gap >= gate_margin`),
      returns Top-1 immediately with 0 GPU overhead.
    - Otherwise (close quiet/ambiguous midgame!), batches Top-M candidates x ALL 5x5
      opponent replies (~120-200 boards total) in ONE safe GPU pass (~12 ms, <200 MB
      VRAM) using the main project's exact 97-param PatternNet + forced-threat tempo
      evaluator, and combines CPU deep score with GPU wide-layer worst-case &
      second-best-case (counterfactual-inspired) robustness!
    """

    def __init__(
        self,
        evaluator,
        cpu_time_ms: int = 32,
        max_depth: int = 12,
        num_threads: int = 1,
        max_pv: int = 4,
        gate_margin: int = 600,
        gpu_weight: float = 0.35,
        eval_chunk_size: int = 1024,
    ) -> None:
        self.cpu_agent = GeminiMixtureAgent(
            time_limit_ms=cpu_time_ms,
            max_depth=max_depth,
            dedup_weight_pct=80,
            enable_vct=True,
            enable_cf_defense=True,
            regime_gating=True,
            num_threads=num_threads,
        )
        self.fused = SafeFusedEvaluator(evaluator, chunk_size=eval_chunk_size)
        self.device = evaluator.device
        self.max_pv = int(max_pv)
        self.gate_margin = int(gate_margin)
        self.gpu_weight = float(gpu_weight)
        self.total_moves = 0
        self.gpu_arbiter_calls = 0
        self.gpu_overrides = 0

    def clear_tables(self) -> None:
        self.cpu_agent.clear_tables()

    @property
    def total_vcf_hits(self) -> int:
        return self.cpu_agent.total_vcf_hits

    @property
    def total_vct_hits(self) -> int:
        return self.cpu_agent.total_vct_hits

    @property
    def total_cf_hits(self) -> int:
        return self.cpu_agent.total_cf_hits

    @property
    def total_depth(self) -> int:
        return self.cpu_agent.total_depth

    @property
    def total_nodes(self) -> int:
        return self.cpu_agent.total_nodes

    @torch.inference_mode()
    def _gpu_wide_score(
        self,
        board_np: np.ndarray,
        player: int,
        cand_moves: list[tuple[int, int]],
    ) -> np.ndarray:
        """Compute 2-ply wide GPU PatternNet robustness for each candidate move.

        For each candidate m_i, generates ALL 5x5 opponent replies (typically 30-50),
        evaluates all M * ~40 boards in ONE safe GPU pass, and returns for each m_i
        a blend of worst-case (minimax) and 2nd-worst-case (counterfactual robustness).
        """
        n = board_np.shape[0]
        opp = 3 - player
        m_cnt = len(cand_moves)

        after_us = np.repeat(board_np[None], m_cnt, axis=0)
        for i, (r, c) in enumerate(cand_moves):
            after_us[i, r, c] = player

        parent_t = torch.as_tensor(after_us, dtype=torch.int8, device=self.device)
        opp_wins = self.fused.winning_cells_mask(parent_t, opp)
        has_opp_win = opp_wins.flatten(1).any(1)
        normal = candidate_mask(parent_t, radius=2, use_pooling=True)
        cands = torch.where(has_opp_win[:, None, None], opp_wins, normal)

        p_idx, rows, cols = cands.nonzero(as_tuple=True)
        if p_idx.numel() == 0:
            return np.zeros(m_cnt, dtype=np.float64)

        children = parent_t[p_idx].clone()
        e_id = torch.arange(children.shape[0], device=self.device)
        children[e_id, rows, cols] = opp

        won_opp = opp_wins[p_idx, rows, cols]
        raw_vals = torch.zeros(children.shape[0], dtype=torch.int64, device=self.device)
        limit = self.fused.value_limit
        raw_vals[won_opp] = limit if opp == 1 else -limit

        non_term = ~won_opp
        if non_term.any():
            stm = torch.full((int(non_term.sum().item()),), player, dtype=torch.int8, device=self.device)
            raw_vals[non_term] = self.fused.evaluate_tempo_chunked(children[non_term], stm)

        # Perspective of `player`: higher is better for `player`
        persp = (raw_vals if player == 1 else -raw_vals).cpu().numpy()
        p_cpu = p_idx.cpu().numpy()

        out = np.zeros(m_cnt, dtype=np.float64)
        for i in range(m_cnt):
            vals = persp[p_cpu == i]
            if not len(vals):
                out[i] = 0.0
            elif len(vals) == 1:
                out[i] = float(vals[0])
            else:
                vals.sort()
                # 0.75 * worst-case (true minimax) + 0.25 * 2nd-worst (counterfactual robustness)
                out[i] = 0.75 * float(vals[0]) + 0.25 * float(vals[1])
        return out

    def _select_one(self, board_np: np.ndarray, player: int) -> tuple[int, int]:
        self.total_moves += 1
        moves, scores, st = self.cpu_agent.search_multipv(
            board_np, player, max_pv=self.max_pv
        )
        if not moves:
            return (-1, -1)
        if len(moves) == 1:
            return moves[0]

        # Do NOT arbitrate forced mates, VCF/VCT kills, or clear winners!
        top_score = scores[0]
        if (
            st["found_vcf"]
            or st["found_vct"]
            or st["used_cf_defense"]
            or abs(top_score) >= 1_500_000
        ):
            return moves[0]

        # Collect close candidates within `gate_margin` of top_score
        close_idx = [i for i, sc in enumerate(scores) if top_score - sc <= self.gate_margin]
        if len(close_idx) <= 1:
            return moves[0]

        self.gpu_arbiter_calls += 1
        cand_moves = [moves[i] for i in close_idx]
        cpu_sc = np.asarray([scores[i] for i in close_idx], dtype=np.float64)
        gpu_sc = self._gpu_wide_score(board_np, player, cand_moves)

        # Reject any candidate where GPU wide check spots an immediate forced loss
        # while another candidate survives!
        surviving = gpu_sc > -90000.0
        if surviving.any() and not surviving.all():
            gpu_sc = np.where(surviving, gpu_sc, -1e9)

        # Standardize & combine CPU deep score + GPU wide score
        cpu_std = float(np.std(cpu_sc)) + 1e-6
        gpu_std = float(np.std(gpu_sc)) + 1e-6
        combined = (1.0 - self.gpu_weight) * ((cpu_sc - cpu_sc.mean()) / cpu_std) + (
            self.gpu_weight * ((gpu_sc - gpu_sc.mean()) / gpu_std)
        )
        best_local = int(np.argmax(combined))
        if best_local != 0:
            self.gpu_overrides += 1
        return cand_moves[best_local]

    def select_moves(self, boards, players: int | Sequence[int]):
        array = np.asarray(boards, dtype=np.int8)
        single = array.ndim == 2
        if single:
            return self._select_one(array, int(players))
        if array.ndim == 4:
            array = array[:, 0]
        if isinstance(players, (int, np.integer)):
            p_arr = np.full(len(array), int(players), dtype=np.int8)
        else:
            p_arr = np.asarray(players, dtype=np.int8).reshape(-1)
        return np.asarray(
            [self._select_one(array[i], int(p_arr[i])) for i in range(len(array))],
            dtype=np.int64,
        )
