"""Python ctypes wrapper for the Pure-CPU GeminiApexV2 Engine."""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Sequence

import numpy as np

_DLL_PATH = Path(__file__).resolve().parent / "gemini_apex_v2.dll"


def _load_apex2_lib() -> ctypes.CDLL:
    if not _DLL_PATH.is_file():
        raise FileNotFoundError(f"Compiled ApexV2 DLL not found: {_DLL_PATH}")
    lib = ctypes.CDLL(str(_DLL_PATH))
    lib.gapex2_create.argtypes = [ctypes.c_int]
    lib.gapex2_create.restype = ctypes.c_void_p

    lib.gapex2_destroy.argtypes = [ctypes.c_void_p]
    lib.gapex2_destroy.restype = None

    lib.gapex2_clear.argtypes = [ctypes.c_void_p]
    lib.gapex2_clear.restype = None

    lib.gapex2_select_move.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int8),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.gapex2_select_move.restype = ctypes.c_int
    return lib


class GeminiApexV2Agent:
    """Pure-CPU 8-Thread Persistent Pool + 2-Way TT + Lazy TT-First + df-pn + Weighted Consensus."""

    def __init__(
        self,
        time_limit_ms: int = 50,
        max_depth: int = 16,
        num_threads: int = 8,
        clear_tt_each_move: bool = False,
    ) -> None:
        self._lib = _load_apex2_lib()
        self._handle = self._lib.gapex2_create(int(num_threads))
        self.time_limit_ms = int(time_limit_ms)
        self.max_depth = int(max_depth)
        self.num_threads = int(num_threads)
        self.clear_tt_each_move = bool(clear_tt_each_move)

        self._prev_board: np.ndarray | None = None
        self.last_stats: dict[str, int] = {}
        self.total_moves = 0
        self.total_nodes = 0
        self.total_depth = 0
        self.total_vcf_hits = 0
        self.total_vct_hits = 0  # df-pn VCT hits
        self.total_cf_hits = 0
        self.total_tt_fast_cutoffs = 0
        self.worker_wins: dict[int, int] = {}

    def __del__(self) -> None:
        handle = getattr(self, "_handle", None)
        lib = getattr(self, "_lib", None)
        if handle and lib:
            lib.gapex2_destroy(handle)
            self._handle = None

    def clear_tables(self) -> None:
        self._prev_board = None
        if self._handle:
            self._lib.gapex2_clear(self._handle)

    def _infer_last_move(self, board: np.ndarray, player: int) -> int:
        if self._prev_board is None:
            return -1
        opp = 3 - player
        diff = np.argwhere((board == opp) & (self._prev_board == 0))
        if len(diff) == 1:
            return int(diff[0, 0]) * 15 + int(diff[0, 1])
        return -1

    def _select_one(self, board: np.ndarray, player: int, last_move: int | None = None) -> tuple[int, int]:
        if self.clear_tt_each_move:
            self._lib.gapex2_clear(self._handle)
        lm = self._infer_last_move(board, player) if last_move is None else int(last_move)
        flat = np.ascontiguousarray(board, dtype=np.int8).reshape(225)
        stats = (ctypes.c_int * 8)()
        mv = int(
            self._lib.gapex2_select_move(
                self._handle,
                flat.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                int(player),
                self.time_limit_ms,
                self.max_depth,
                lm,
                stats,
            )
        )
        st = {
            "nodes": int(stats[0]),
            "depth": int(stats[1]),
            "score": int(stats[2]),
            "found_vcf": int(stats[3]),
            "found_dfpn": int(stats[4]),
            "used_cf_defense": int(stats[5]),
            "winning_worker": int(stats[6]),
            "tt_fast_cutoffs": int(stats[7]),
        }
        self.last_stats = st
        self.total_moves += 1
        self.total_nodes += st["nodes"]
        self.total_depth += st["depth"]
        self.total_vcf_hits += st["found_vcf"]
        self.total_vct_hits += st["found_dfpn"]
        self.total_cf_hits += st["used_cf_defense"]
        self.total_tt_fast_cutoffs += st["tt_fast_cutoffs"]
        ww = st["winning_worker"]
        self.worker_wins[ww] = self.worker_wins.get(ww, 0) + 1

        if mv >= 0:
            nxt = board.copy()
            nxt[mv // 15, mv % 15] = player
            self._prev_board = nxt
            return (mv // 15, mv % 15)
        return (-1, -1)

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
            [self._select_one(array[i], int(p_arr[i]), last_move=-1) for i in range(len(array))],
            dtype=np.int64,
        )
