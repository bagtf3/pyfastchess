# Arena upgrade notes

Branch `arena`, cut from `sticky_bounds` at `bcc705e`. Each stage is gated by
review before the next starts.

## Target design

Every position in the tree has a **slot** (a record in its parent's children
run) and, once descended into, a **body**. A position's search stats live in
its slot; its body holds only what it needs as a parent (its children run,
Qmm, must-visit, zobrist, NN value, flags, window_sum, proof_move, root+1
EMAs). The root has no parent run, so the tree owns the root's slot.

Slot, 32 B, single source of truth for each stat (nothing duplicated):

| field | bytes | |
|---|---|---|
| W_nt, W_t, D | 12 | value sums: network leaves, terminal/proven leaves, draw |
| N | 4 | visits incl. in-flight (u32) |
| body | 4 | child body id, 0 = not created |
| move, prior, raw_prior, end_plies | 8 | packed move, fudged / raw prior (f16) |
| not_done | 1 | in-flight visits; n_done = N - not_done |
| flags | 1 | sharp:2, lo:2, hi:2, spare:2 |
| penalty | 1 | u8, saturating |
| spare | 1 | |

Derived, never stored: n_done, Q = (W_nt + W_t) / n_done,
Q_eff = (W - k D) / n_done with k = contempt_k(), select_q with vscale.

Arenas, per tree: a body pool and a slot pool, each chunked (fixed blocks, ids
are u32, 0 = none, blocks never move). Children are one contiguous run per
body (first_slot, n_children) that never straddles a block. Bump allocation;
the counters reset at each non-reuse move, and blocks past what the last move
used (plus a spare) are freed then. Pool usage, block counts and growth are
counted for tuning.

Single-threaded per tree: atomics are dropped.

## Stages

| stage | change | check vs the previous stage |
|---|---|---|
| S1 | Q_eff computed at read time; contempt tree walk removed | bit-identical search |
| S1b | contempt_k() live from the root's stats; latch state removed | identical at contempt_fight_c = 0; a fight_c > 0 test shows the change |
| S2 | child stats moved into 32 B slots (vector + pointers kept) | bit-identical |
| S3 | arena pools, u32 ids | bit-identical |
| S4 | drop atomics; must_visit cut if dead under sticky_bounds | identical or explained |

Side by side: `bench/mcts_bench` built from base and from each stage for
speed, sizeof, pool usage and the per-search leaf-token hash. The Python
install stays on `sticky_bounds` until the arena work passes.

## S1: Q_eff at read time

- `MCTSNode::Q_eff` is gone. `q_eff(k)` and `select_q(vscale, k)` compute it;
  `MCTSTree::contempt_k()` is `contempt_dir_ * contempt_fight_c * contempt_t_`.
- `refresh_contempt_nolock()` (a full-tree walk at each contempt latch, reuse
  advance and contempt param change) and `contempt_q_eff()` are deleted.
- Why bit-identical: the stored Q_eff was always `contempt_q_eff(n)` on the
  node's current inputs (rewritten at every backup and at each latch), and
  `Q - k * (p_draw / n)` with `k = (dir * c) * t` keeps the old multiply
  order. Selection never reads Q_eff of a child with no completed backup (it
  uses `parent_q - fpu_reduction`).
- One reported value changes: a created child with no completed backup reports
  Q_eff = Q (its creation copy of the parent's Q) instead of the parent's
  Q_eff minus the FPU offset. Only ChildDetail / logging can see it.
- Python: `node.Q_eff` is replaced by `tree.q_eff(node)` (a node no longer
  knows the tree's contempt). `ChildDetail.Q_eff` is unchanged.
  `test_vscale_selection.py` is updated to match.
- The contempt latch stays in S1 so the search is bit-identical. It existed
  partly so the restamp walk ran once per move; with the walk gone its only
  job is holding k fixed for the move. S1b replaces it with a live k (zero
  below contempt_min_completed root results, else the same dir and ramp from
  the root's current Q). The ramp is zero inside contempt_zero_q, so k stays
  continuous when the root's Q changes sign.
- Review nit taken: `k` is read once per descent in `descend_and_resolve`, next
  to `vscale`. It can only change at a latch, which happens in backup, never
  mid-descent, so this is still bit-identical.
## Test protocol (every stage)

Builds: `bench/mcts_bench.exe` from the base checkout and from the stage, both
`-DBENCH_NEW=ON -DBENCH_STAGE2=ON`, MSVC Release. Base for S1 is `bcc705e`.

Positions: `gauntlet.txt` written from `tests/data/gauntlet/games.pkl.gz`
(13 game lines, 1895 positions; G init_fen / M moves / P plies).

1. **Correctness, bench `check`:** `mcts_bench check gauntlet.txt <out>.bin 3 600`
   on each build. 1895 positions x 3 reps x 5 configs = 28425 searches, fake
   NN, a 64-bit hash of the leaf tokens per search. Configs: plain, sticky,
   reuse, sticky_reuse, and contempt (sticky, `contempt_fight_c = 0.3`; the
   default 0 leaves the contempt path at k = 0). Pass: the two .bin files
   are byte-identical.
2. **Speed, bench `perf`:** `mcts_bench perf gauntlet.txt 3 800 0 16` and
   `perf gauntlet.txt 1 3200 0 16` on each build, run one at a time with
   nothing else running. Reported: tree time, leaves/s, sizeof(MCTSNode), heap.
3. **pytest:** the stage installed with `pip install -e . --no-deps`, then
   `python -m pytest tests -q`. Pass: every test passes.

The bench harness gained the contempt config for S1. The same patch is
applied to the base copy, so both builds run identical harness code.

## S1 results (2026-11-29)

1. **check:** PASS. `chk_base.bin` and `chk_s1.bin` are byte-identical
   (175 MB each): 28425 searches, 14,685,152 leaf rows each. Contempt was
   really exercised: against plain sticky, the contempt config changes the
   leaf hash on 1867-1869 of 1895 searches per rep (about 99%).
2. **perf** (median of 3 reps at 800 sims; 1 rep at 3200):

| | base 800 | S1 800 | base 3200 | S1 3200 |
|---|---|---|---|---|
| sizeof(MCTSNode) | 208 | 208 | 208 | 208 |
| collect us/descent | 2.180 | 2.202 (+1.0%) | 2.408 | 2.448 (+1.7%) |
| leaves/s | 182,740 | 181,619 (-0.6%) | 164,272 | 163,157 (-0.7%) |
| peak heap MB | 769.7 | 769.7 | 790.9 | 790.9 |

   S1 is about 1% slower in collect. Selection now does a divide and a
   multiply per child per selection (`k * (p_draw / n_done)`) where it read a
   stored float. The contempt walk it removes runs only about once per move,
   so it doesn't show at these sizes. Possible fix: skip the draw term when
   `k == 0` (the live setting), one predictable branch; it keeps S1
   bit-identical. Not applied, pending review.
3. **pytest:** PASS, 93 passed.

sizeof(MCTSNode) = 208 is now measured, matching the layout estimate (224
before the root-only fields left the node).
