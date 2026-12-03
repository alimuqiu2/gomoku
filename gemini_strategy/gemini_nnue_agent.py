"""Python ctypes wrapper for the Pure-CPU AVX2 Incremental GeminiNNUE Engine."""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Sequence

import numpy as np

_DLL_V1_PATH = Path(__file__).resolve().parent / "gemini_nnue.dll"
_DLL_V2_PATH = Path(__file__).resolve().parent / "gemini_nnue_v2.dll"
_DLL_V3_PATH = Path(__file__).resolve().parent / "gemini_nnue_v3.dll"


def _detect_magic(weights_path: str | Path) -> bytes:
    p = Path(weights_path)
    if p.is_file():
        with p.open("rb") as f:
            return f.read(4)
    return b"1NMG"


def _load_nnue_lib(weights_path: str | Path = "") -> ctypes.CDLL:
    magic = _detect_magic(weights_path) if weights_path else b"1NMG"
    if magic == b"3NMG":
        dll_path = _DLL_V3_PATH
    elif magic == b"2NMG":
        dll_path = _DLL_V2_PATH
    else:
        dll_path = _DLL_V1_PATH
    if not dll_path.is_file():
        raise FileNotFoundError(f"Compiled NNUE DLL not found: {dll_path}")
    lib = ctypes.CDLL(str(dll_path))
    lib.gnnue_create.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_float, ctypes.c_float, ctypes.c_float]
    lib.gnnue_create.restype = ctypes.c_void_p

    lib.gnnue_destroy.argtypes = [ctypes.c_void_p]
    lib.gnnue_destroy.restype = None

    lib.gnnue_is_loaded.argtypes = [ctypes.c_void_p]
    lib.gnnue_is_loaded.restype = ctypes.c_int

    lib.gnnue_set_params.argtypes = [ctypes.c_void_p, ctypes.c_float, ctypes.c_float, ctypes.c_float]
    lib.gnnue_set_params.restype = None

    lib.gnnue_clear.argtypes = [ctypes.c_void_p]
    lib.gnnue_clear.restype = None

    lib.gnnue_eval_board.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int8),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.gnnue_eval_board.restype = ctypes.c_float

    lib.gnnue_select_move.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int8),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.gnnue_select_move.restype = ctypes.c_int
    return lib


class GeminiNNUEAgent:
    """Pure-CPU 8-Thread AVX2 Incremental GomokuMixNNUE Engine."""

    def __init__(
        self,
        weights_path: str | Path,
        time_limit_ms: int = 50,
        max_depth: int = 16,
        num_threads: int = 8,
        eval_scale: float = 1200.0,
        policy_weight: float = 0.0,
        nnue_blend: float = 1.0,
    ) -> None:
        self._lib = _load_nnue_lib(weights_path)
        w_bytes = str(weights_path).encode("utf-8") if weights_path else b""
        self._handle = self._lib.gnnue_create(
            int(num_threads), w_bytes, float(eval_scale), float(policy_weight), float(nnue_blend)
        )
        if weights_path and not self._lib.gnnue_is_loaded(self._handle):
            raise RuntimeError(f"Failed to load NNUE binary weights: {weights_path}")
        self.weights_path = str(weights_path)
        self.time_limit_ms = int(time_limit_ms)
        self.max_depth = int(max_depth)
        self.num_threads = int(num_threads)
        self.eval_scale = float(eval_scale)
        self.policy_weight = float(policy_weight)
        self.nnue_blend = float(nnue_blend)

        self._prev_board: np.ndarray | None = None
        self.last_stats: dict[str, int] = {}
        self.total_moves = 0
        self.total_nodes = 0
        self.total_depth = 0
        self.total_vcf_hits = 0
        self.total_vct_hits = 0
        self.total_cf_hits = 0
        self.total_tt_fast_cutoffs = 0
        self.worker_wins: dict[int, int] = {}

    def __del__(self) -> None:
        handle = getattr(self, "_handle", None)
        lib = getattr(self, "_lib", None)
        if handle and lib:
            lib.gnnue_destroy(handle)
            self._handle = None

    def set_params(self, eval_scale: float, policy_weight: float, nnue_blend: float) -> None:
        self.eval_scale = float(eval_scale)
        self.policy_weight = float(policy_weight)
        self.nnue_blend = float(nnue_blend)
        self._lib.gnnue_set_params(self._handle, self.eval_scale, self.policy_weight, self.nnue_blend)

    def clear_tables(self) -> None:
        self._prev_board = None
        if self._handle:
            self._lib.gnnue_clear(self._handle)

    def eval_board(self, board: np.ndarray, player: int) -> tuple[float, np.ndarray, float]:
        flat = np.ascontiguousarray(board, dtype=np.int8).reshape(225)
        pol = np.empty(225, dtype=np.float32)
        inc_err = ctypes.c_float(0.0)
        val = float(
            self._lib.gnnue_eval_board(
                self._handle,
                flat.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                int(player),
                pol.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.byref(inc_err),
            )
        )
        return val, pol, float(inc_err.value)

    def _infer_last_move(self, board: np.ndarray, player: int) -> int:
        if self._prev_board is None:
            return -1
        opp = 3 - player
        diff = np.argwhere((board == opp) & (self._prev_board == 0))
        if len(diff) == 1:
            return int(diff[0, 0]) * 15 + int(diff[0, 1])
        return -1

    def _select_one(self, board: np.ndarray, player: int, last_move: int | None = None) -> tuple[int, int]:
        lm = self._infer_last_move(board, player) if last_move is None else int(last_move)
        flat = np.ascontiguousarray(board, dtype=np.int8).reshape(225)
        stats = (ctypes.c_int * 8)()
        mv = int(
            self._lib.gnnue_select_move(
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
        w = st["winning_worker"]
        self.worker_wins[w] = self.worker_wins.get(w, 0) + 1

        r, c = divmod(mv, 15)
        next_b = board.copy()
        next_b[r, c] = player
        self._prev_board = next_b
        return r, c

    def select_moves(self, boards: np.ndarray, players: int | Sequence[int]) -> np.ndarray:
        arr = np.asarray(boards, dtype=np.int8)
        if arr.ndim == 2:
            r, c = self._select_one(arr, int(players))
            return np.array([r, c], dtype=np.int64)
        if arr.ndim == 3:
            p_list = [int(players)] * arr.shape[0] if isinstance(players, (int, np.integer)) else [int(p) for p in players]
            out = np.zeros((arr.shape[0], 2), dtype=np.int64)
            for idx in range(arr.shape[0]):
                r, c = self._select_one(arr[idx], p_list[idx], last_move=-1)
                out[idx, 0] = r
                out[idx, 1] = c
            return out
        raise ValueError(f"Unsupported board shape: {arr.shape}")
