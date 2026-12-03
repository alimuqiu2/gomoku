# Gemini Strategy (`gemini_strategy/`)

Self-contained high-performance **Pure-CPU C++17 + AVX2** Freestyle 15×15 Gomoku engine suite, culminating in **`GomokuMixNNUE-V3-Gen3-Q16`** — a strictly $D_4$-symmetric, L1/L2-cache-resident `INT16 AVX2` incremental neural network engine (`440 KB` weights, zero GPU at runtime).

## Architecture Highlights (`GomokuMixNNUE-V3-Gen3-Q16`)

1. **Incremental Bitboard & 9-Cell Pattern Engine (`gemini_nnue_v3.cpp`)**:
   - 32-bit line bitboards + 225-bit (`4 × uint64_t`) threat bitboards (`near_bb_`, `cat_bb_[2][9]`) with `ctzll` iteration.
   - Persistent 8-thread pool (matched 1:1 to physical cores), 2-Way cache-line shared TT (64 MB, lock-free XOR-verified, 6-bit generation aging), Stage-0 zero-generation TT-first lazy move picking.
   - Dedicated Thread 7 running **24-ply BitBoard VCF + true `df-pn` VCT solver** (256K proof/disproof TT), automatically falling back to defensive PVS when no immediate mate exists.
   - Depth-gated pure-strategy weighted portfolio consensus across Anchor / Wide / Defensive / Deep / Diverse roles.
2. **Strictly $D_4$-Symmetric Dual-Head Incremental NNUE (`nnue_train_v3.py`, `models/nnue_v3_gen3_q16.bin`)**:
   - 3,321 mirror-canonical 9-cell pattern embeddings (`T_own`, `T_opp`, `C = 32`), shared across all 4 directions and both colors (`0.0000e+00` $D_4$ symmetry spread).
   - Exact $O(1)$ incremental **L1 (`sum`) + L2 (`sum_sq`)** `int32` accumulators (`0.0000e+00` incremental `make/unmake` drift).
   - **Critic Head** (`144 -> 64 -> 32 -> 1`) + **Lightweight Actor Policy Ordering Head** (`64 -> 16 -> 1`) accelerated via AVX2 `_mm256_madd_epi16`.
   - `cell_feat` (`28.8 KB`) fits inside per-core L1 cache; `T_own + T_opp` (`425 KB`) fits inside per-core L2 cache.
   - Trained offline on RTX 3060 across 4 iterative self-play generations (**54,000 games / 759,741 pure-NNUE elite positions**, equivalent to **6.08M** $D_4$ samples).

## Verified Pure-CPU Benchmark Summary (`results/benchmark_nnue_final.json`)

All matches are swapped-color 15×15 Freestyle Gomoku on Pure CPU (zero GPU at runtime):

| Matchup | Games | Score | Win Rate | Black | White | Mean Depth |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`MixNNUE-V3-Gen3-Q16 (8T 50ms)` vs `GeminiApexV2 (8T 50ms)`** | 128 | **107W-21L-0D** | **83.59%** (+283 Elo) | 61W-3L (95.3%) | 46W-18L (71.9%) | 5.41 vs 4.59 |
| **`MixNNUE-V3-Gen3-Q16 (1T 50ms)` vs `GeminiApexV2 (1T 50ms)`** | 64 | **52W-12L-0D** | **81.25%** (+255 Elo) | 29W-3L (90.6%) | 23W-9L (71.9%) | 3.48 vs 4.04 |
| **`MixNNUE-V3-Gen3-Q16 (8T 50ms)` vs `Gemini v2 (1T 50ms)`** | 64 | **52W-12L-0D** | **81.25%** | 32W-0L (100%) | 20W-12L (62.5%) | 6.18 vs 3.96 |
| **`MixNNUE-V3-Gen3-Q16 (8T 200ms)` vs `GeminiApexV2 (8T 200ms)`** | 32 | **26W-6L-0D** | **81.25%** (+255 Elo) | 15W-1L (93.8%) | 11W-5L (68.8%) | 6.67 vs 6.21 |
| **`MixNNUE-V3-Gen3-Q16 (8T 200ms)` vs Self (`8T 50ms`)** | 32 | **26W-6L-0D** | **81.25%** (+255 Elo) | 14W-2L (87.5%) | 12W-4L (75.0%) | 6.64 vs 4.72 |

## Build & Usage (Windows MSYS2/MinGW-w64)

```powershell
# 1. Build the champion INT16 AVX2 NNUE DLL
g++ -O3 -std=c++17 -march=native -mavx2 -mfma -pthread -shared -static `
    gemini_strategy/gemini_nnue_v3.cpp -o gemini_strategy/gemini_nnue_v3.dll

# (Optional) Build the handcrafted ApexV2 engine & self-play/training helpers
g++ -O3 -std=c++17 -march=native -pthread -shared -static `
    gemini_strategy/gemini_apex_v2.cpp -o gemini_strategy/gemini_apex_v2.dll
g++ -O3 -std=c++17 -march=native -mavx2 -mfma -pthread -static `
    gemini_strategy/nnue_datagen_v3.cpp -o gemini_strategy/nnue_datagen_v3.exe
g++ -O3 -std=c++17 -march=native -shared -static `
    gemini_strategy/nnue_fe.cpp -o gemini_strategy/nnue_fe.dll
```

```python
import numpy as np
from gemini_strategy.gemini_nnue_agent import GeminiNNUEAgent

agent = GeminiNNUEAgent(
    weights_path="gemini_strategy/models/nnue_v3_gen3_q16.bin",
    time_limit_ms=50,
    num_threads=8,
    policy_weight=12000.0,
)
board = np.zeros((15, 15), dtype=np.int8)
move = agent.select_moves(board, players=1)  # returns np.array([row, col])
```
