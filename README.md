# Gomoku parallel baseline

This repository contains a reusable parallel implementation of the historical
`getv1` board evaluator, a height-conditioned progressive Top-K minimax search,
parallel match evaluation, and a small Tkinter GUI.

## Core behavior

- Input boards may be NumPy arrays or PyTorch tensors shaped `(N,N)`,
  `(B,N,N)`, or `(B,1,N,N)` with `0=empty`, `1=black`, and `2=white`.
- The evaluator extracts all `6N-2` directional lines in one indexed tensor
  operation and evaluates every six-cell window with the fitted
  `6 -> 8 -> 4 -> 1` network (97 parameters) from
  `fake_cnn/pattern_net.pt`. Its rounded rank accuracy is 100% on the complete
  authoritative table.
- Rounded pattern ranks are mapped to integer centi-scores before aggregation:
  `0.01 -> 1`, `0.04 -> 4`, `3 -> 300`, `20 -> 2000`, and `1000 -> 100000`.
- Rule masks remove valueless patterns. Maximal runs are processed by length
  descending and start position ascending. Only the selected window's own
  stones enter the visited mask.
- The only sequential evaluator step is at most `ceil(N/2)` visited-mask
  reductions. All boards and all directional lines remain parallel inside
  every reduction.
- Every side score and the final black-oriented value are clipped to 100000.
  Legal wins map to 100000 and losses (including black forbidden moves) to
  -100000; there is no separate out-of-range terminal constant.
- Candidate expansion checks only the side that actually made each move for a
  terminal win (and black forbidden status when enabled). It does not generate
  a second batch of hypothetical opponent moves or run a separate four-threat
  pre-pass.
- Candidate generation is selectable between the union of 5x5 neighborhoods
  around all stones (default) and every empty board cell. If fewer than Top-K
  candidates exist, all candidates are retained.
- Probe-PUCT selects sixteen paths per single-tree wave by default, reserves new
  edges with virtual visits/loss, probes the packed leaves once, then removes
  virtual statistics before committing exactly 96 real backups. Set
  `puct.leaf_batch_size: 1` for the serial, zero-staleness behavior.
- Normal mode uses progressive Top-K minimax plus root-only counterfactual
  death-depth lists. After each discovered refutation, its critical opponent
  node is permanently locked to the then second-ranked move. Fixed-length
  lists are compared in descending lexicographic order; exact ties are random.
  After depth 2, a unique non-losing (priority-0) root move is returned
  immediately; if every retained root move is priority 1, one is chosen with
  the seeded random tie-breaker.
  Expert mode disables counterfactual ranking and uses heuristic move ordering,
  alpha-beta/extreme-value cutoffs, and a dynamically chosen alpha-beta prefix
  with a parallel progressive suffix.

## Commands

```powershell
python -m pytest
python -m gomoku.benchmark
python -m gomoku.search_benchmark --samples-per-phase 3 --depth 3
python -m gomoku.evaluate --player-a rule --player-b random
python -m gomoku.evaluate --player-a puct --player-b rule --games-per-color 8
python -m gomoku.puct_benchmark --profiles balanced_serial,balanced_wave8,balanced,balanced_wave32 --position-samples 2 --skip-match
python -m gomoku.search_tournament --pairs "puct:balanced>minimax:cf_narrow_d3" --games-per-color 8 --parallel-games 16
python -m gomoku.gui
python -m gomoku.ppo_train --config configs/ppo_train.yaml --swanlab
```

All options have code defaults and may be overridden in
`configs/default.yaml`. The stepwise GUI exposes counterfactual Minimax,
Probe-PUCT, and the PPO model independently for Black and White. AI-vs-AI play
advances only when **Step AI** is pressed; only a human (or substitute) move
triggers one automatic AI reply. The GUI selects the greatest numbered
`models/iteration-*.pt` checkpoint by default, while also allowing an explicit
checkpoint file. Search shape and PUCT parameters remain YAML-controlled.
Model decisions can be switched in the GUI between probability sampling and
greedy argmax. Sampling uses a model-local RNG and supports either a fresh seed
for every new game or a user-entered fixed seed for repeatable play.

PPO supports six manually selected modes: model self-play (`--mode 1`), model
against counterfactual search (`--mode 2`), and a hybrid opponent that uses the
model for the first 20 stones and search afterwards (`--mode 3`). Mode 4 uses
the same self-play/supervision settings as mode 1 but forcibly disables forbidden
rules and uses only terminal `+1/-1/0` rewards, without board-value potential
shaping. Mode 5 is model self-play with the complete configured search opponent
acting as a hardmax teacher for both players. Modes 1 and 4 use the shared
`environment.num_envs_per_color` setting (8192 per color in the current
experiment YAML). Modes 2, 3, and 5 default to 256
learner-as-black plus 256 learner-as-white environments and 1024-sample PPO
minibatches. All modes share Actor/Critic checkpoints and the global iteration.
Mode 6 is AlphaZero-style self-play: 256 tensorized PUCT roots run 500
simulations per move by default, actions and policy labels are derived from root
visit counts with independent sampling/learning temperatures, and final game
results label the critic. Its bounded 65536-sample replay is a FIFO queue, and
its Actor and Critic each default to two independent full replay epochs with an
incomplete final minibatch discarded. Mode 6 also shares the same Actor/Critic
checkpoint stream; its FIFO contents are restored when present in a checkpoint.
The `iterations` setting is the number of iterations in the current process,
so learning-rate decay restarts when a new job resumes the global checkpoint.
Actor and critic PPO losses have independent coefficients. A non-positive
coefficient removes that network completely from PPO minibatch forward/backward;
if both are non-positive, PPO is disabled. Modes 2/3/5 also expose a `ppo.enabled`
switch, while modes 1/4 keep PPO active whenever either coefficient is positive.
Actor and Critic have separate PPO epoch counts. Optional PPO Actor KL control
checks the minibatch-aggregated approximation only at complete epoch boundaries:
crossing the soft limit stops later Actor epochs, while crossing the hard limit
restores the pre-PPO Actor and Actor optimizer. In modes 1/4, transition teacher
CE and entropy are part of that same constrained Actor update; the separate
replay CE phase used by modes 2/3/5 is logged but is not KL-constrained.

Active games advance together until the board reaches the 128-stone rollout
horizon; a finished game stops without restarting inside that rollout. GAE is
computed on the resulting variable-length trajectories. A truncated state uses
the antisymmetric zero-sum bootstrap `(V(self)-V(opponent))/2`; black and white
buffers are normalized separately, concatenated, and jointly shuffled for PPO.
Optional search supervision adds soft-target cross entropy from a bounded
source: modes 1/4 attach depth-one teacher targets directly to the current
iteration's PPO transitions and discard them after updating, while modes 2/3/5
use a bounded random-replacement replay buffer. Modes 2/3 store the equal-mass
hardmax action set returned by search rather than the sampled search move. Mode 5
does the same for both model players using the full configured search depth.
Policy/critic rollout inference
defaults to one batch containing every active environment; PPO optimizer
minibatches remain independent. Search `parallel_roots` likewise defaults to
the total environment count, so independent roots share each layer expansion.
Teacher temperature and epsilon use exponential schedules, while the
cross-entropy coefficient uses a linear schedule. All three are derived from
the number of completed global iterations, so resuming a checkpoint reproduces
the same values without restoring mutable curriculum state. Once the coefficient
reaches zero, teacher target collection stops. Metrics and checkpoints use the
global iteration; the default checkpoint interval is 100 iterations. Independently,
every mode runs a global evaluation after each synchronized 100-iteration
checkpoint, using 50 games as black and 50 as white. Modes 1/4 still use a
separate depth-one teacher, while global evaluation always uses the complete
resolved `opponent` block from YAML.
Modes 1/4 use the annealed supervision coefficient. Modes 2/3/5 instead use the
fixed `supervision.replay_coefficient` (default 1.0); their replay fitting loss is
`CE - entropy_coefficient * entropy`, so entropy regularization is applied in both
the PPO actor phase and the replay-supervision phase. Disabling supervision in
modes 2/3/5 removes the post-PPO replay fitting phase and its target collection.
Set `SWANLAB_API_KEY` in the environment to authenticate when SwanLab logging is enabled.
Automatic resume restores the latest compatible Actor, Critic, optimizer moments,
and global iteration. The current YAML remains authoritative for environment,
search, rollout, and optimizer hyperparameters; fresh episodes are created after
every resume, so those experiment settings and the mode may be changed between
jobs. Use `--checkpoint PATH` to select a checkpoint explicitly.
Automatic checkpoint discovery is separated into `forbidden/` and `freestyle/`
subdirectories, so modes may share checkpoints only within the same rule class.
Modes 1/4/5 additionally expose `self_play.collect_both_players`; it is disabled
by default, while enabling it trains from both interleaved color chains in each
self-play game.

The proposed value-estimator-based PUCT variant, including its initial numeric
choices and batched probe design, is documented in
`docs/PUCT_HEURISTIC_SEARCH_DESIGN.md`.
The implemented strategy and its Minimax/PUCT tournament results are recorded
in `docs/PUCT_MINIMAX_EVALUATION.md`. The default counterfactual search is the
tournament-selected depth-3 `[8,3,1,1,1,1,1,1]` profile; Probe-PUCT remains a
separate `puct` agent rather than replacing the stronger default rule agent.
The stochastic self-play evaluation summary for the bundled actor-only PPO
checkpoint (`models/iteration-005300-actor.pt`) is recorded in
`docs/PPO_SELFPLAY_EVALUATION.md`.

## Python API

```python
import numpy as np

from gomoku import ParallelBoardEvaluator, ProgressiveMinimaxAgent

evaluator = ParallelBoardEvaluator(
    checkpoint="fake_cnn/pattern_net.pt",
    device="auto",
    defense_weight=1.0,
)

boards = np.zeros((32, 15, 15), dtype=np.int8)
values = evaluator.getv(boards)          # shape: (32,)
black_values = evaluator.getv1(boards, 1)

search = ProgressiveMinimaxAgent(
    evaluator,
    depth=2,
    topk_by_height=[30, 10, 6, 4, 2, 2, 1, 1],
)
moves = search.select_moves(boards, players=1)  # shape: (32,2)
```

The evaluator uses black-oriented values:

```text
getv(board) = getv1(board, black) - getv1(board, white)
```

With forbidden rules enabled, the configurable black factor is applied once
to the black board score before this subtraction (default `0.8`); otherwise it
is `1.0`. The factor is fixed for the whole search, so alpha-beta and minimax
continue to compare one consistent black-oriented value function.
The two YAML keys are `rules.forbidden_black_value_weight` and
`rules.normal_black_value_weight`; both accept any positive numeric value.

The default `selection_policy=min_valuable` follows the final design decision:
rule-gated zero-value windows are ignored when a valuable representation of the
same maximal run exists. `min_legal` reproduces the historical choice of
including legal zero-value windows in the minimum, while `cpp_open_max` keeps
the later C++ open-pattern maximum branch for comparison.
