"""Correctness, throughput, and capacity benchmarks for the evaluator."""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from .config import load_config
from .evaluator import ParallelBoardEvaluator, SerialBoardEvaluator
from .factory import build_evaluator


def random_reachable_boards(
    count: int,
    board_size: int,
    seed: int = 0,
    max_stones: int | None = None,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    boards = np.zeros((count, board_size, board_size), dtype=np.int8)
    maximum = max_stones or min(board_size * board_size, 60)
    for index in range(count):
        stones = int(rng.integers(0, maximum + 1))
        locations = rng.choice(board_size * board_size, stones, replace=False)
        boards[index].flat[locations] = np.arange(stones) % 2 + 1
    return boards


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def benchmark_throughput(
    evaluator: ParallelBoardEvaluator,
    boards: np.ndarray,
    serial_count: int = 256,
) -> dict[str, float]:
    evaluator.getv(boards[: min(32, len(boards))])
    synchronize(evaluator.device)
    start = time.perf_counter()
    evaluator.getv(boards)
    synchronize(evaluator.device)
    batch_seconds = time.perf_counter() - start

    count = min(serial_count, len(boards))
    start = time.perf_counter()
    for board in boards[:count]:
        evaluator.getv(board)
    synchronize(evaluator.device)
    loop_seconds = time.perf_counter() - start
    loop_per_board = loop_seconds / max(count, 1)
    return {
        "batch_size": len(boards),
        "batch_seconds": batch_seconds,
        "batch_boards_per_second": len(boards) / batch_seconds,
        "loop_sample_size": count,
        "loop_seconds": loop_seconds,
        "loop_boards_per_second": 1.0 / loop_per_board,
        "parallel_speedup": loop_per_board / (batch_seconds / len(boards)),
    }


def probe_capacity(
    evaluator: ParallelBoardEvaluator,
    board_size: int,
    reserve_gb: float,
    maximum: int = 65536,
) -> dict[str, int | float | str]:
    if evaluator.device.type != "cuda":
        return {"device": "cpu", "maximum_tested_batch": 0}
    reserve = int(reserve_gb * 1024**3)
    successful = 0
    candidate = 256
    failure = "reached configured maximum"
    original_batch_size = evaluator.inference_batch_size
    while candidate <= maximum:
        free_before, total = torch.cuda.mem_get_info(evaluator.device)
        if free_before <= reserve:
            failure = "reserved memory threshold reached before allocation"
            break
        try:
            evaluator.inference_batch_size = candidate
            boards = torch.zeros(
                (candidate, board_size, board_size),
                dtype=torch.int8,
                device=evaluator.device,
            )
            evaluator.getv1_tensor(boards, 1)
            synchronize(evaluator.device)
            free_after, _ = torch.cuda.mem_get_info(evaluator.device)
            if free_after < reserve:
                failure = "successful batch would violate reserve"
                del boards
                torch.cuda.empty_cache()
                break
            successful = candidate
            del boards
            torch.cuda.empty_cache()
            candidate *= 2
        except torch.cuda.OutOfMemoryError:
            failure = "CUDA out of memory"
            torch.cuda.empty_cache()
            break
    evaluator.inference_batch_size = original_batch_size
    free, total = torch.cuda.mem_get_info(evaluator.device)
    return {
        "device": torch.cuda.get_device_name(evaluator.device),
        "total_memory_bytes": total,
        "free_memory_bytes_after_probe": free,
        "reserved_memory_bytes": reserve,
        "maximum_tested_batch": successful,
        "stop_reason": failure,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark the parallel evaluator")
    parser.add_argument("--config", default=None)
    parser.add_argument("--boards", type=int, default=4096)
    parser.add_argument("--correctness-boards", type=int, default=256)
    parser.add_argument("--max-probe-batch", type=int, default=65536)
    args = parser.parse_args()
    config = load_config(args.config)
    evaluator = build_evaluator(config)
    serial = SerialBoardEvaluator(
        checkpoint=config["evaluator"]["checkpoint"],
        defense_weight=config["evaluator"]["defense_weight"],
        selection_policy=config["evaluator"]["selection_policy"],
    )
    board_size = config["game"]["board_size"]
    correctness_boards = random_reachable_boards(
        args.correctness_boards, board_size, seed=7
    )
    parallel_values = evaluator.getv(correctness_boards)
    serial_values = serial.getv(correctness_boards)
    error = np.abs(parallel_values - serial_values)
    submission_reference = SerialBoardEvaluator(
        checkpoint=config["evaluator"]["checkpoint"],
        defense_weight=config["evaluator"]["defense_weight"],
        selection_policy="min_legal",
    ).getv(correctness_boards)
    cpp_reference = SerialBoardEvaluator(
        checkpoint=config["evaluator"]["checkpoint"],
        defense_weight=config["evaluator"]["defense_weight"],
        selection_policy="cpp_open_max",
    ).getv(correctness_boards)
    throughput_boards = random_reachable_boards(args.boards, board_size, seed=8)
    result = {
        "device": str(evaluator.device),
        "correctness": {
            "boards": args.correctness_boards,
            "exact_matches": int(np.sum(error == 0)),
            "max_absolute_error": float(error.max(initial=0.0)),
            "mean_absolute_error": float(error.mean() if len(error) else 0.0),
        },
        "reference_semantics": {
            "submission_changed_fraction": float(
                np.mean(parallel_values != submission_reference)
            ),
            "submission_mean_absolute_delta": float(
                np.mean(np.abs(parallel_values - submission_reference))
            ),
            "cpp_changed_fraction": float(np.mean(parallel_values != cpp_reference)),
            "cpp_mean_absolute_delta": float(
                np.mean(np.abs(parallel_values - cpp_reference))
            ),
        },
        "throughput": benchmark_throughput(evaluator, throughput_boards),
        "capacity": probe_capacity(
            evaluator,
            board_size,
            config["evaluator"].get("reserve_gpu_memory_gb", 1.0),
            args.max_probe_batch,
        ),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
