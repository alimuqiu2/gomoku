"""Verify GeminiGomokuEngine tactical puzzles, VCF solver, and speed."""

from __future__ import annotations

import time
import numpy as np

from gemini_agent import GeminiGomokuAgent


def run_tests() -> None:
    agent = GeminiGomokuAgent(time_limit_ms=50, max_depth=10, clear_tt_each_move=True)

    tests = []

    # 1. Immediate win (open 4)
    b = np.zeros((15, 15), dtype=np.int8)
    b[7, 5:9] = 1
    b[6, 6:9] = 2
    tests.append(("immediate_win_black", b, 1, {(7, 4), (7, 9)}))

    # 2. Unique forced block against sleeping 4
    b = np.zeros((15, 15), dtype=np.int8)
    b[7, 4:8] = 1
    b[7, 3] = 2
    b[6, 6:9] = 2
    tests.append(("unique_block_white", b, 2, {(7, 8)}))

    # 3. Block broken 4 (1 1 0 1 1)
    b = np.zeros((15, 15), dtype=np.int8)
    b[7, 5] = 1; b[7, 6] = 1; b[7, 8] = 1; b[7, 9] = 1
    b[6, 6] = 2; b[6, 7] = 2; b[8, 6] = 2
    tests.append(("block_broken_four", b, 2, {(7, 7)}))

    # 4. Block open 3 (0 0 1 1 1 0 0)
    b = np.zeros((15, 15), dtype=np.int8)
    b[7, 6:9] = 1
    b[6, 6] = 2; b[8, 8] = 2
    tests.append(("block_open_three", b, 2, {(7, 5), (7, 9)}))

    # 5. Block broken open 3 (0 1 0 1 1 0)
    b = np.zeros((15, 15), dtype=np.int8)
    b[7, 5] = 1; b[7, 7] = 1; b[7, 8] = 1
    b[6, 5] = 2; b[8, 8] = 2
    tests.append(("block_broken_open3", b, 2, {(7, 4), (7, 6), (7, 9)}))

    # 6. Create 4-3 winning fork!
    # Black has (7,5),(7,6),(7,7) with (7,4)=2 -> (7,8) makes sleeping-4 along row 7
    # AND Black has (5,8),(6,8) open at (4,8),(8,8),(9,8) -> (7,8) ALSO makes open-3 along col 8!
    b = np.zeros((15, 15), dtype=np.int8)
    b[7, 5:8] = 1; b[7, 4] = 2
    b[5, 8] = 1; b[6, 8] = 1
    b[6, 6] = 2; b[8, 6] = 2; b[5, 6] = 2
    tests.append(("create_43_fork", b, 1, {(7, 8)}))

    # 7. 5-ply VCF (Two consecutive blocked fours leading to an open-4!)
    # Step 1: Black plays (7, 8) making blocked-4 along row 7: (7,4)=2, (7,5..8)=1 -> White MUST play (7,9)
    # Step 2: Black plays (8, 8) making open-4 along col 8! Wait: col 8 has (5,8)=1,(6,8)=1,(7,8)=1 -> (8,8) makes 4 in col 8 with (4,8)=0,(9,8)=0 -> OPEN FOUR!
    # Wait: that's already a 4-3 at (7,8)! Let's build a true 2-step VCF (not a 4-3!):
    # Row 7: (7,4)=2, (7,5)=1, (7,6)=1, (7,7)=1 -> (7,8) is blocked-4, White forced to (7,9)
    # Col 8: (5,8)=1, (6,8)=1, (4,8)=2 (blocked top!) -> (7,8) is ONLY sleeping-3 in col 8, NOT open-3!
    # Diag down-right through (8,8): (6,6)=1, (7,7)=1, (9,9)=1 -> wait (8,8) completes 4 along diag AND completes 4 along col 8 -> DOUBLE FOUR (4-4)!!
    b = np.zeros((15, 15), dtype=np.int8)
    b[7, 4] = 2; b[7, 5] = 1; b[7, 6] = 1; b[7, 7] = 1
    b[4, 8] = 2; b[5, 8] = 1; b[6, 8] = 1
    b[6, 6] = 1; b[9, 9] = 1
    b[10, 10] = 2; b[8, 5] = 2; b[9, 6] = 2
    tests.append(("two_step_vcf_to_44", b, 1, {(7, 8)}))

    # 8. Defend opponent's 4-3 threat!
    # White has the exact 4-3 setup at (7,8); Black must play (7,8) (or counter-attack)
    b = np.zeros((15, 15), dtype=np.int8)
    b[7, 5:8] = 2; b[7, 4] = 1
    b[5, 8] = 2; b[6, 8] = 2
    b[6, 6] = 1; b[8, 6] = 1; b[5, 6] = 1
    tests.append(("defend_opp_43_fork", b, 1, {(7, 8)}))

    passed = 0
    for name, board, player, expected in tests:
        t0 = time.perf_counter()
        move = agent.select_moves(board, player)
        ms = (time.perf_counter() - t0) * 1000.0
        ok = move in expected
        passed += int(ok)
        print(
            f"{name:22s} | move={move} | {'PASS' if ok else 'FAIL'} | "
            f"{ms:6.2f} ms | stats={agent.last_stats}"
        )

    print(f"\nTactical tests passed: {passed}/{len(tests)}")

    # Midgame speed & depth check
    rng = np.random.default_rng(123)
    b = np.zeros((15, 15), dtype=np.int8)
    coords = [(7,7),(6,6),(7,6),(7,8),(6,7),(8,7),(6,8),(8,6),(5,7),(8,8),(5,6),(5,8),(9,7),(7,5),(8,5),(9,6)]
    for idx, (r, c) in enumerate(coords):
        b[r, c] = 1 if idx % 2 == 0 else 2
    t0 = time.perf_counter()
    mv = agent.select_moves(b, 1)
    ms = (time.perf_counter() - t0) * 1000.0
    print(f"\nMidgame 16-stone test: move={mv}, time={ms:.2f} ms, stats={agent.last_stats}")


if __name__ == "__main__":
    run_tests()
