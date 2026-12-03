"""Python ctypes wrapper for the standalone C++17 GeminiGomoku engine."""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Sequence

import numpy as np


_DLL_PATH = Path(__file__).resolve().parent / "gemini_engine.dll"


def _load_library() -> ctypes.CDLL:
    if not _DLL_PATH.is_file():
        raise FileNotFoundError(f"Compiled engine DLL not found: {_DLL_PATH}")
    lib = ctypes.CDLL(str(_DLL_PATH))
    lib.gemini_create.argtypes = []
    lib.gemini_create.restype = ctypes.c_void_p

    lib.gemini_destroy.argtypes = [ctypes.c_void_p]
    lib.gemini_destroy.restype = None

    lib.gemini_clear.argtypes = [ctypes.c_void_p]
    lib.gemini_clear.restype = None

    lib.gemini_select_move.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int8),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.gemini_select_move.restype = ctypes.c_int
    return lib


class GeminiGomokuAgent:
    """Standalone tactical + PVS + VCF Freestyle 15x15 Gomoku agent."""

    def __init__(
        self,
        time_limit_ms: int = 50,
        max_depth: int = 10,
        clear_tt_each_move: bool = False,
    ) -> None:
        self._lib = _load_library()
        self._handle = self._lib.gemini_create()
        self.time_limit_ms = int(time_limit_ms)
        self.max_depth = int(max_depth)
        self.clear_tt_each_move = bool(clear_tt_each_move)
        self.last_stats: dict[str, int] = {}
        self.total_moves = 0
        self.total_nodes = 0
        self.total_vcf_hits = 0
        self.total_depth = 0

    def __del__(self) -> None:
        handle = getattr(self, "_handle", None)
        lib = getattr(self, "_lib", None)
        if handle and lib:
            lib.gemini_destroy(handle)
            self._handle = None

    def clear_tables(self) -> None:
        if self._handle:
            self._lib.gemini_clear(self._handle)

    def _select_one(self, board: np.ndarray, player: int) -> tuple[int, int]:
        if board.shape != (15, 15):
            raise ValueError(f"GeminiGomokuAgent expects (15, 15) board, got {board.shape}")
        if self.clear_tt_each_move:
            self._lib.gemini_clear(self._handle)
        flat = np.ascontiguousarray(board, dtype=np.int8).reshape(225)
        stats = (ctypes.c_int * 5)()
        move = int(
            self._lib.gemini_select_move(
                self._handle,
                flat.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                int(player),
                self.time_limit_ms,
                self.max_depth,
                stats,
            )
        )
        self.last_stats = {
            "nodes": int(stats[0]),
            "vcf_nodes": int(stats[1]),
            "depth": int(stats[2]),
            "score": int(stats[3]),
            "found_vcf": int(stats[4]),
        }
        self.total_moves += 1
        self.total_nodes += int(stats[0])
        self.total_vcf_hits += int(stats[4])
        self.total_depth += int(stats[2])
        if move < 0:
            return (-1, -1)
        return (move // 15, move % 15)

    def select_moves(self, boards, players: int | Sequence[int]):
        array = np.asarray(boards, dtype=np.int8)
        single = array.ndim == 2
        if single:
            return self._select_one(array, int(players))
        if array.ndim == 4:
            array = array[:, 0]
        if isinstance(players, (int, np.integer)):
            player_arr = np.full(len(array), int(players), dtype=np.int8)
        else:
            player_arr = np.asarray(players, dtype=np.int8).reshape(-1)
        moves = [
            self._select_one(array[i], int(player_arr[i]))
            for i in range(len(array))
        ]
        return np.asarray(moves, dtype=np.int64)
