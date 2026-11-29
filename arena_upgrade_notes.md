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
| S2a | child stats moved verbatim into the child entry (fat slot), k == 0 skip | bit-identical to S1 |
| S2b | slot shrunk to 32 B (W_nt, W_t, D, not_done), cache-line layout | statistical, bar agreed first |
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

## S2 split

The 32 B slot stores different sums from today (W_nt as one running sum of
win - loss instead of p_win_nt - p_loss_nt from two sums; Q from W_nt + W_t;
the latch's completed count from n_done). Same algorithm, but float rounding
differs, so the leaf hash can't be checked against S1. S2 is split:
S2a moves the existing fields verbatim and is hash-checked; S2b changes the
representation and is judged statistically against S2a.

## S2a: child stats in the child entry

- New `NodeStats` (mcts.hpp): N, n_done, p_win/p_draw/p_loss, the four nt/t
  sums, W, Q, performance_penalty, lo, hi, end_plies, plus is_proven,
  proven_wdl, q_eff and select_q. All moved verbatim from MCTSNode; none
  duplicated.
- `ChildEntry` gains `NodeStats s` (the child's stats, whether or not the
  child node exists). The tree holds `root_stats_` for the root.
- `MCTSNode` loses those fields and gains `NodeStats* s`, pointing at its
  entry's stats (or root_stats_). visit_count, add_visit, is_proven,
  proven_wdl, q_eff and select_q forward to it. S3 replaces the pointer with
  ids.
- Keeping `s` valid: `relink_children()` repoints every created child after
  each reorder: the prior sort in apply_result, the root-noise sort, the
  visit resort, and the erase in advance_root reuse. Expansion clears the
  list before any child exists. advance_root copies the chosen entry's stats
  into root_stats_ (reuse) or resets them (fresh root).
- PUCT reads each child's N, n_done, select_q, bounds and penalty from the
  entry; it no longer follows the child pointer to score a child.
- update_bounds reads children's bounds from entries, gated on the child
  existing exactly as before (a missing child counts as unbounded). Its
  local `s` (stm sign) is renamed `sgn`.
- N and performance_penalty are plain ints: the tree is single-threaded and
  std::atomic can't live in a vector entry (entries move). This pulls S4's
  atomic drop forward for these two fields; must_visit and qmm_force stay
  atomic on the node for now.
- q_eff skips the draw term when k == 0 (contempt off). Bit-identical:
  Q - (+/-0 * x) == Q for finite x.
- ChildEntry is no longer 16 B (its static_assert is removed); S2b sets the
  32 B layout.
- A child's creation-time Q (the parent's Q) is written into its entry, as it
  was written into the node.

## S2b: 32 B entry (test layout)

**A test layout, not the production one.** The production slot keeps
raw_prior in the 32 B and reaches 32 B in S3, when the child link becomes a
u32 id. S2b still holds an 8 B unique_ptr, so it moves the fields PUCT never
reads to a cold parallel array to give the 32 B scan a fair speed read.

- `NodeStats` (20 B): W_nt, W_t, D (f32), N (u32), end_plies (i16), not_done
  (u8), flags (u8: sharp 2 bits, lo 2, hi 2, has_penalty 1). Stored +1 for
  lo/hi. Derived: n_done = N - not_done, W = W_nt + W_t, Q = W / n_done,
  p_draw = D, p_win / p_loss = (n_done - D +/- W) / 2.
- `ChildEntry` (32 B, static_assert): NodeStats | packed_move | prior (f16) |
  child unique_ptr. Hot: everything PUCT scans.
- `ChildAux` (cold, parallel to ordered_children in `MCTSNode::aux`):
  move_idx, raw_prior, penalty count. PUCT reads aux only when has_penalty is
  set. Expansion fills both arrays; `sort_children()` stable-sorts an index
  permutation and applies it to both, then relinks; the advance_root erase
  removes from both.
- Visits: a descent's add_visit raises N and not_done; a blocked descent's
  undo lowers both; backup lowers not_done (debug assert it was > 0). Every
  visit is backed up or undone (a second descent into a pending leaf blocks,
  since the leaf has no priors yet), so not_done is bounded by the leaves in
  flight, far under 255.
- Backup: D += draw; W_t or W_nt += (win - loss); not_done--. No stored Q.
- q_eff = (W - k D) / n; select_q = (vscale W_nt + W_t - k D) / n; both skip
  the D term at k == 0. A position with no completed backup reads Q = 0 (it
  read the parent's Q copied at creation; selection never used it).
- The contempt latch's completed count is now exactly n_done (it was the
  float sum p_win + p_draw + p_loss).
- Penalty: a terminal loss raises the count in the parent's aux (saturating
  at 255) and sets the hot flag; PUCT subtracts the count and clears the
  flag at 0.

**Same algorithm, different float rounding** (one running sum of win - loss
instead of two sums differenced), so S2b is judged against S2a statistically
on the check run's dumps (same 28425 searches):

- best-move agreement per search
- root visit distribution: total-variation distance per search
- root Q: mean absolute and mean signed difference (a bias check)

Speed: S2b collect us/descent vs S1 is the go/no-go for the slot design.

### S2b review fixes

- **Latch:** the code summed the derived p_win() + p_draw() + p_loss() (close
  to n_done, not exact) while these notes said n_done. Now
  `r->s->n_done() >= contempt_min_completed`, exact.
- **not_done cap:** collect_many_leaves stops while the root has
  kMaxInFlight (255) descents in flight, so the u8 can't wrap. Every node's
  not_done is at most the root's.
- **set_sharp** masks to 2 bits.
- **sort_children** sorts a stack permutation (`uint16_t[256]`, asserted)
  and applies it in place cycle by cycle: no heap use per sort.
- Note: calling apply_result on a node no descent visited trips the
  not_done assert in debug builds (no test or caller does this).

### S2b first check (before the review fixes)

| config | best agree | mean TV | mean abs dQ | mean dQ |
|---|---|---|---|---|
| plain | 99.96% | 0.0001 | 2.1e-06 | -2.0e-07 |
| reuse | 100.00% | 0.0000 | 6.2e-10 | 5.9e-11 |
| sticky | 100.00% | 0.0000 | 4.1e-10 | 6.3e-11 |
| sticky_reuse | 100.00% | 0.0000 | 5.8e-10 | -7.9e-11 |
| contempt | 78.28% | 0.0592 | 3.0e-03 | 1.6e-04 |

Contempt traced to the latch: an S2a build changed only to latch on n_done
(scratch, not committed) agrees with plain S2a on 79.05% of contempt best
moves and 100% elsewhere, so one backup of latch timing alone reshuffles
about a fifth of contempt searches. S2a-with-n_done-latch vs S2b: contempt
90.84%, mean dQ 7.8e-05; the rest is per-selection rounding of the contempt
term. Contempt search is chaotic under any perturbation; it has no bias here.

### S2b results after the review fixes (2026-11-29)

1. **check:** PASS on the agreed bar.

| config | vs S2a: best agree | mean TV | mean dQ | vs S2a with n_done latch: best agree | mean dQ |
|---|---|---|---|---|---|
| plain | 99.96% | 0.0001 | -2.0e-07 | 99.96% | -2.0e-07 |
| reuse | 100.00% | 0.0000 | 5.9e-11 | 100.00% | 5.9e-11 |
| sticky | 100.00% | 0.0000 | 6.3e-11 | 100.00% | 6.3e-11 |
| sticky_reuse | 100.00% | 0.0000 | -7.9e-11 | 100.00% | -7.9e-11 |
| contempt (info) | 79.05% | 0.0579 | 7.9e-05 | **100.00%** | -3.7e-12 |

   With the latch matched, contempt agrees on every search: all of its
   divergence was the production latch's float count, none was S2b's
   contempt arithmetic.
2. **pytest:** PASS, 93 passed (post-fix build).
3. **perf**, S1 and post-fix S2b back to back (median of 3 at 800; 1 rep at
   3200):

| | S1 800 | S2b 800 | S1 3200 | S2b 3200 |
|---|---|---|---|---|
| sizeof(MCTSNode) | 208 | 184 | 208 | 184 |
| collect us/descent | 2.215 | 2.419 (+9%) | 2.439 | 2.597 (+6%) |
| leaves/s | 181,631 | 165,945 (-9%) | 163,880 | 150,455 (-8%) |
| allocs/descent | 2.75 | 3.71 | 2.75 | 3.71 |
| advance ms/move | 0.116 | 0.164 | 0.520 | 0.788 |

   The in-place sort didn't move allocs: the extra heap allocation per
   descent is the aux vector, one more per expansion, and its teardown shows
   in advance. collect includes expansion, so the alloc cost lands there
   too. S2b's scan speed can't be separated from that alloc in this bench.

### Bar (agreed)

- Pass/fail on the non-contempt configs (plain, reuse, sticky,
  sticky_reuse), vs S2a: best-move agreement at least 99.5% per config, mean
  TV at most 0.002, mean signed dQ within 1e-5.
- Contempt is reported, not gated. Base, S1 and S2a latch contempt when the
  float sum p_win + p_draw + p_loss crosses contempt_min_completed, which can
  land a backup off the exact count; S2b latches on the exact n_done. That
  production looseness, plus per-selection rounding of the contempt term,
  makes contempt search diverge; live play runs contempt_fight_c = 0.
- pytest passes.

Cache lines: entries are 32 B, two per 64 B line, so one child costs one
line for PUCT and backup alike. A parent's children are contiguous, so the
scan is sequential. Finer ordering inside the entry matters little at this
size; it matters again if fields are added past 32 B.

## S2a results (2026-11-29)

1. **check:** PASS. `chk_s2a.bin` is byte-identical to `chk_s1.bin`
   (28425 searches, 14,685,152 leaf rows, contempt config included).
2. **perf** (median of 3 reps at 800 sims; 1 rep at 3200; S1 rerun back to
   back for a fair pair):

| | S1 800 | S2a 800 | S1 3200 | S2a 3200 |
|---|---|---|---|---|
| sizeof(MCTSNode) | 208 | 160 | 208 | 160 |
| collect us/descent | 2.205 | 2.376 (+7.8%) | 2.545 | 2.783 (+9.4%) |
| leaves/s | 181,743 | 167,340 (-7.9%) | 157,263 | 139,388 (-11.4%) |
| advance ms/move | 0.117 | 0.133 | 0.563 | 0.780 |
| peak heap MB | 769.7 | 771.1 | 790.9 | 797.7 |

   S2a is slower, as expected for the fat entry. ChildEntry grows from 16 to
   72 B (NodeStats is 56 B), and PUCT scans an entry for every child in the
   cap, visited or not. Before, an unvisited child cost 16 B and only visited
   ones paid the pointer chase; now every child costs 72 B. Expansion also
   zero-fills 72 B per legal move, and teardown frees larger vectors
   (advance up). Heap is flat: nodes are 48 B smaller, entries 56 B larger.
   This stage proves the move is correct, not that it is fast; S2b's 32 B
   slot (and its cache-line ordering) is where the speed is meant to come
   back. Run-to-run noise on this box is about 4% (S1 at 3200 measured
   2.448 earlier, 2.545 here).
3. **pytest:** PASS, 93 passed.

## S3: arena pools

Production layout: the cold array is gone, and the child link is a u32 id.

- **ChildEntry (32 B):** NodeStats (20) | packed_move | prior (f16) |
  raw_prior (f16) | penalty (u8) | spare (u8) | body (u32 id, 0 = not
  created). Everything PUCT and backup touch for a child is in this entry.
  The has_penalty flag bit is gone (the count is in the entry).
- **move_idx** is recomputed where it's needed, from (packed move, side to
  move), by `backend::policy_index`: building priors from NN logits,
  writing the priors cache, the PV, emulate_nn_result and the Python
  apply_result path.
- **TreePools** (one per tree): bodies (MCTSNode) in blocks of 2048, child
  entries in blocks of 32768 (1 MB). Blocks never move, so pointers into them
  hold until reset. A body id is (block << 11) | offset; 0 is never handed
  out. A node's children are one run that never straddles a block. Nothing is
  freed one at a time.
- **MCTSNode:** `ordered_children` is a {pointer, count} view of its run;
  `pool` points at its tree's pools; `kid(entry)` gives the child node. The
  node is now trivially copyable and destructible (static_asserts):
  must_visit_packed and qmm_force_packed are plain u16 (S4's atomic drop,
  pulled forward because compaction copies nodes).
- **Tree:** `root_` is a raw pointer into the pools; `make_root(b)` builds a
  fresh root and resets root_stats_.
- **Fresh root** (advance_root without reuse): pools reset (counters to
  zero) and trimmed: blocks beyond this cycle's use plus one spare of each
  are freed, so a 30k-sim validation move gives its memory back on the next
  move.
- **Reused root** (tree_reuse, or the mate-lock reuse with the controller
  off): the old tree stays in the pools, dead. Once the pools hold more than
  one block of bodies and more than kCompactFactor (4) times the new root's
  visits, `compact_pools()` copies the live subtree into fresh pools
  (memcpy nodes and runs, rewrite ids, parent, stats pointers and the pool
  pointer), remaps the pending and in-flight queues, and swaps the pools in.
- **make_expanded_node** (tests, controller-feature benches) returns its node
  with pools of its own.
- **Bench:** `-DBENCH_COUNT_ALLOC=OFF` drops the global operator new
  accounting (heap columns read 0) for the fair final S3 vs S1 perf run.
  Perf prints a pool line per rep: largest pool held by one tree, peak
  bodies and entries in one tree, block allocations and frees summed over
  trees, allocations per search, resets, compactions.

Expected: bit-identical to S2b. Every value S3 reads is the one S2b read
(raw_prior and the penalty count moved into the entry unchanged; move_idx
recomputes the same index; sorts apply the same permutation; compaction
copies values). The check compares S3 to S2b byte for byte, reuse configs
included, which exercise compaction.

### S3 review fixes

1. compact_pools carries the pools' lifetime counters across the swap
   (`inherit_counters`: peaks, block allocations, frees including the old
   pools' blocks, resets).
2. advance_root clears per-move state (last_path_, enc_leaf_, noise_added_,
   sharp_by_depth_) in `start_new_move_nolock()`, only once the move is
   known good, so a failed advance_root changes nothing.
3. compact_pools points the copies at pools_ while copying (fresh's blocks
   move into pools_ unchanged), dropping the second walk.
4. new_run returns nullptr for n == 0 and asserts n <= kSlotBlock.

## S3 results (2026-11-29)

1. **check:** PASS. Byte-identical to S2b (28425 searches, 14,685,886 leaf
   rows, both before and after the review fixes). The reuse configs compact.
2. **pytest:** PASS, 93 passed (after the review fixes).
3. **perf**, S1 (rebuilt from an export of c31b6cf with the same harness) vs
   S3, back to back. Counting off is the fair wall-clock run; counting on
   shows the heap.

| 800 sims, median of 3 | S1 off | S3 off | S1 on | S3 on |
|---|---|---|---|---|
| sizeof(MCTSNode) | 208 | 160 | 208 | 160 |
| wall s | 6.828 | 6.850 | 7.174 | 7.112 |
| collect us/descent | 2.135 | 1.925 (-10%) | 2.222 | 1.943 (-13%) |
| resolve s | 3.10 | 3.63 (+17%) | | |
| advance s, whole run | 0.197 | 0.004 | | |
| leaves/s | 190,304 | 189,428 | 181,446 | 182,916 |
| heap allocs/descent | | | 2.75 | 0.84 |

| 3200 sims, 1 rep | S1 off | S3 off |
|---|---|---|
| wall s | 29.30 | 28.97 (-1.1%) |
| collect us/descent | 2.378 | 2.133 (-10%) |
| resolve s | 12.77 | 14.81 (+16%) |
| advance s | 0.898 | 0.008 |

   Pools (no reuse): largest pool one tree held 2.3 MB at 800 sims, 3.6 MB at
   3200; peak 800 / 3200 bodies and 37k / 148k entries per tree; 0.019 block
   allocations per search at 800 (0.046 at 3200, with 30 blocks freed by
   trimming).

   Collect is 10% faster and teardown is gone, but wall is flat: resolve got
   16-17% slower. That is the move_idx recompute: build_priors and the cache
   write in apply_result each call policy_index for every child of every
   resolved leaf (about 90M calls a run), and build_priors heap-allocates a
   temporary index vector. Proposed (not applied): apply_result reuses the
   indices it already receives in move_priors, and build_priors keeps its
   temporary on the stack.

4. **reuse** (tree_reuse on, 800 sims, 1 rep, counting off): S1 wall 6.678,
   S3 7.233 (+8%). 546 compactions in 1873 moves: dead bodies pass 4x the
   root's visits within two or three moves at 800 sims. With the review fix
   the counters include compaction's own blocks: 2490 block allocations
   (1.31 per search). Proposed (not applied): a higher trigger, such as 16x
   or an absolute block count. Only non-controller reuse games compact.
