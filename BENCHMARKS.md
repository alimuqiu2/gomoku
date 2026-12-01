# Local benchmark report

Date: 2026-08-03

Hardware and runtime:

- NVIDIA GeForce RTX 3060 Laptop GPU, 6 GB VRAM
- PyTorch 2.6.0 + CUDA 12.4
- Board size 15
- One GB of GPU memory reserved for a future model

## Evaluator correctness

The parallel evaluator was compared against the independent serial reference
on 256 randomly generated reachable-style boards.

| Metric | Result |
|---|---:|
| Exact matches | 256 / 256 |
| Maximum absolute error | 0.0 |
| Mean absolute error | 0.0 |

The fitted pattern checkpoint also rounds to the correct rank on all 109
authoritative entries from `fake_cnn/main.py`.

The final `min_valuable` semantics were also compared with the two historical
branches. Against the historical `min_legal` variant, 59.8% of random boards had
some numeric change, but the mean absolute delta was 1.87 rank-sum points and
the Pearson correlation was 0.952. Against the later C++ open-pattern branch,
56.3% changed, the mean delta was 1.45, and correlation was 0.969. These are
expected semantic differences rather than parallelization errors.

## Evaluator throughput and capacity

| Metric | Result |
|---|---:|
| Batch size | 8192 boards |
| Batch time | 0.407 s |
| Batch throughput | 20,106 boards/s |
| One-board-call throughput | 60.1 boards/s |
| Measured batching speedup | 334.6x |
| Largest simultaneous batch preserving 1 GB free | 8192 boards |

The runtime therefore uses 8192 as the local evaluator chunk size. Larger
logical inputs remain supported and are split into chunks.

## Match parallelism

Two hundred random-vs-random games took 16.70 seconds one game at a time and
1.35 seconds with 64 games in flight, a 12.4x speedup.

Depth-2 rule search behaves differently because one game already produces a
large GPU batch. Four rule-vs-random games took 6.98 seconds when searched one
root at a time and 8.11 seconds with four roots merged. The local default is
therefore `parallel_roots: 1`; the multi-root implementation remains available
for larger accelerators.

## Rule search versus random

The complete default evaluation was run at depth 2 with the height schedule
`[30,16,12,8,6,4,2,1]`, 500 games per color, and 32 games per match scheduling
chunk.

| Metric | Result |
|---|---:|
| Total games | 1000 |
| Rule-search wins | 1000 |
| Random wins | 0 |
| Draws | 0 |
| Rule search as black | 500 / 500 |
| Rule search as white | 500 / 500 |
| Wall-clock time | 3034.2 s |

The command is:

```powershell
python -m gomoku.evaluate --player-a rule --player-b random
```

## Alpha-beta pruning calibration

Date: 2026-08-05

The expert schedule `[40,16,10,8,6,4,2,1]` was measured with a full
depth-3 alpha-beta prefix on three independently generated, non-terminal
positions from each phase. Candidate ordering used the integer evaluator.

| Phase | Stones | Available children | Visited | Pruned | Prune rate |
|---|---:|---:|---:|---:|---:|
| Opening | 7 | 4040 | 1618 | 2422 | 59.95% |
| Middle | 30 | 3316 | 1338 | 1978 | 59.65% |
| Late | 60 | 980 | 485 | 495 | 50.51% |
| Weighted average | - | 8336 | 3441 | 4895 | 58.72% |

The default expected pruning rate is therefore 0.59. With depth 8, average
legal count 200, and evaluator batch limit 8192, the cost model selects an
alpha-beta prefix of four plies; the remaining four plies use the parallel
progressive evaluator. Both the measured rate and average legal count are YAML
settings, so calibration can be rerun for a different model or machine:

```powershell
python -m gomoku.search_benchmark --samples-per-phase 3 --depth 3
```
