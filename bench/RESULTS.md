# Single-board MCTS: results

Change: bf9d68e (nodes hold no board; one walk board per tree). Bench: 4533441.
Baseline: f310b04. Date: 2026-11-28.

## Setup

- Machine: the shared Windows 10 dev box, MSVC Release (/O2 /arch:AVX2),
  single-threaded, CPU only, nothing else running during the perf runs.
- Positions: the selfplay13 gauntlet (13 game lines, 1895 positions), each
  built from init_fen plus the moves played, so history and repetitions are
  real. Consecutive plies are searched as a game line with advance_root.
- Fake NN: WDL and 1858 logits from a hash of the leaf key and a per-rep salt,
  written to the raw cache. Its time is excluded from every figure.
- Search loop per position, as the forest loop does it: resolve_inflight,
  collect_many_leaves(16, 1024), pop_pending_to_inflight, encode each leaf,
  fake NN, until the search trips at sims_max.
- Per pending leaf the bench encodes with history tokens (K = 6) only:
  - baseline: `board_to_history_tokens(n->board, 6)`
  - new: `tree.with_board(n, ...)`, which walks the parent chain, pushes the
    path onto the walk board, calls `board_to_history_tokens(b, 6)` and pops
  The encoder copies its input board internally in both builds. The encode
  timer covers pop_pending_to_inflight plus that whole per-leaf call, so the
  new figure includes path replay + encode + the encoder's copy + the pops.
  No numpy arrays are built: the Python binding layer is not timed.
- Heap figures come from a counting global operator new in the bench; that
  adds a small cost per allocation, which slightly favours the new build
  (3.8x fewer allocations).

## Perf

3 interleaved rounds base/new, 3 reps each; 800 sims, tree_reuse off, batch
16. Tree CPU = wall time with the fake NN excluded.

| metric | base mean (range) | new mean (range) | change |
|---|---|---|---|
| tree CPU, s | 9.12 (9.06-9.21) | 7.90 (7.83-7.99) | -13.4% |
| descents/s during collect | 382k (378-385k) | 563k (556-571k) | +47% |
| collect, us/descent | 2.61 | 1.77 | -32% |
| encode, us/leaf | 0.775 | 0.944 | +22% |
| resolve_inflight, s | 3.46 | 3.53 | +2% |
| advance_root (teardown), ms | 0.234 | 0.123 | -47% |
| heap allocs per descent | 10.4 | 2.76 | -73% |
| sizeof(MCTSNode), B | 488 | 216 | -56% |
| heap freed per node at advance, B | 1513 | 671 | -56% |
| peak working set, MB | 848-852 | 846-850 | about 0 |

One run each at 3200 sims:

| metric | base | new | change |
|---|---|---|---|
| tree CPU, s | 39.2 | 33.5 | -14.7% |
| descents/s | 348k | 501k | +44% |
| advance_root, ms | 1.25 | 0.55 | -56% |
| bytes/node | 1529 | 670 | -56% |
| peak working set, MB | 915 | 918 | about 0 |

Spread between runs is under 1.5% on every metric.

Commands (from pyfastchess_wt, builds per bench/CMakeLists.txt):
`bench_builds/{base,new}/Release/mcts_bench.exe perf gauntlet.txt 3 800 0 16`
and `... perf gauntlet.txt 1 3200 0 16`.

## Correctness

- C++ sweep (`mcts_bench check`): 1895 positions x 3 reps (salted fake NN,
  shuffled game order, caches kept within a rep) x 4 configs (sticky_bounds
  on/off x tree_reuse on/off; qmm_force on with sticky; sharp_boost 0.05;
  600 sims), advance_root along the game lines: 22740 searches per build.
  Baseline, new, and new with MCTS_WALK_CHECK give byte-identical dumps.
  0 crashes; each build ran in its own process.
- The dumps hold root N, Q, WDL, bounds, proof_move, zobrist; best move;
  every visited child's stats (Q_eff, priors, Qmm, bounds, boosted_N,
  forced_N, visit_share); PV; depth and node count; root controller context
  and check-in features. Coverage: 144 terminal roots, 325 proven win/loss
  roots, 84 proven-draw roots, 253 roots with a proof_move, about 52k
  sharp-boosted and 176k Qmm-forced child records.
- The C++ sweep compares leaf keys (they drive the fake NN) but not encoder
  output: the history tokens it computes go only into a checksum sink.
- Encoder output is compared by a Python dump run in both builds (276
  positions): pending_encoded_64_tokens, pending_encoded(5),
  MCTSForest.get_all_encoded, get_all_lc0_features and
  get_all_history_tokens(6) (hashes of keys and arrays), plus node.board
  (fen, history, ply), get_prior, Python apply_result, priors, and node and
  root search_context_features. Byte-identical. This is correctness only and
  is not timed.
- Negative controls: an unwind that leaves one move on the walk board trips
  the walk check (exit 4) and segfaults with the check off (exit 139).
- pytest: 78/78 on both builds; golden_search.json unchanged.

## Caveats

- Process RAM is dominated by the global caches (raw policy cache about
  535 MB plus the priors cache). A tree is about 1.2 MB at 800 sims and
  4.8 MB at 3200, so the per-node saving does not show in the working set
  here; it would with much bigger trees (tree_reuse, long searches).
- Encoding costs +0.17 us per NN leaf for the path replay.
- resolve_inflight is about 2% slower in every round. It touches no board;
  allocation or layout effects are possible but were not investigated.
- Only the history-token encoder is timed. The other encoders, numpy
  conversion and the Python bindings were checked for correctness only.

# Stage 2: leaf tokens written during the descent

Change: 666bea0. Baseline: e04026b (before single-board, with the mate
scout and the combined cache). Stage 1: bb44121. Date: 2026-11-28.

- `HISTORY_K` = 6 is fixed in C++. When a descent ends at a new NN leaf,
  its tokens are written on the walk board at the leaf (uint8 per value,
  widened to int16 at gather), so the gather replays no path.
- The encoder unmakes up to K - 1 moves from the leaf, past the root into
  the game history when needed, then pushes them back; the descent's undo
  then returns to the root.
- Leaves without a stored row still use the stage-1 replay; in the sweep
  below every row was stored (3,918,901 stored, 0 replayed).

## Perf

Same setup as stage 1: 800 sims, batch 16, tree_reuse off, 3 interleaved
rounds of base / stage 1 / stage 2, fake NN excluded.

| metric | base | stage 1 | stage 2 | stage 2 vs base |
|---|---|---|---|---|
| tree CPU, s | 8.94 | 7.81 | 7.27 | -19% |
| collect + encode, us/descent | 3.19 | 2.53 | 2.18 | -32% |
| encode, us/leaf | 0.79 | 0.96 | 0.056 | -93% |
| collect, us/descent | 2.52 | 1.73 | 2.13 | -15% |
| leaves/s | 145k | 166k | 179k | +23% |
| sizeof(MCTSNode), B | 496 | 224 | 224 | -55% |
| heap allocs per descent | 10.4 | 2.8 | 2.8 | -73% |

Collect rises from stage 1 because the encode moved into it; collect +
encode is the fair comparison. Rounds agree within about 1%.

## Correctness

- C++ sweep (`mcts_bench check`), same 22740 searches per build: stage 1,
  stage 2, and both with MCTS_WALK_CHECK give dumps byte-identical to the
  baseline. The dump carries an FNV hash of every NN leaf's key and tokens
  per search, so encoder output is compared without writing the tokens.
- pytest: the stub eval hashes each leaf's tokens as well as its key, so a
  wrong encoding changes the search. golden_search.json was regenerated on
  the baseline; 89 passed on base, stage 1 and stage 2.

## Compromise

- The encoder pushes the moves back to the leaf and the descent's undo then
  pops to the root, rather than stopping at the root. That is a few extra
  board moves per leaf; not worth the extra coupling.
