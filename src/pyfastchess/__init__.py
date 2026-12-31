import os
from importlib import import_module
from importlib.util import find_spec
import numpy as np

# _core links onnxruntime.dll, installed next to it (which, in an editable
# install, is site-packages rather than this source dir); load that copy
# rather than any other onnxruntime.dll on the search path
if hasattr(os, "add_dll_directory"):
    os.add_dll_directory(os.path.dirname(find_spec("pyfastchess._core").origin))

_core = import_module("pyfastchess._core")

# Core types
Board = _core.Board
MCTSNode = _core.MCTSNode
MCTSTree = _core.MCTSTree
MCTSForest = _core.MCTSForest
SearchParams = _core.SearchParams

# Raw policy cache API (bulk upload, clear, stats) — may raise if not built into the module
raw_cache_bulk_insert = _core.raw_cache_bulk_insert
raw_cache_bulk_insert_np = _core.raw_cache_bulk_insert_np
raw_cache_lookup = _core.raw_cache_lookup
raw_cache_clear = _core.raw_cache_clear
raw_cache_stats = _core.raw_cache_stats

# priors cache controls
priors_cache_stats = _core.priors_cache_stats
priors_cache_clear = _core.priors_cache_clear
priors_cache_override = _core.priors_cache_override
priors_cache_set_override = _core.priors_cache_set_override
FlatCache = _core.FlatCache
FLAT_K = _core.FLAT_K
FLAT_TOP = _core.FLAT_TOP
FLAT_EMPTY_IDX = _core.FLAT_EMPTY_IDX
SIZEOF_MCTS_NODE = _core.SIZEOF_MCTS_NODE
SIZEOF_FLAT_ENTRY = _core.SIZEOF_FLAT_ENTRY
SIZEOF_CHILD_ENTRY = _core.SIZEOF_CHILD_ENTRY
SIZEOF_NODE_STATS = _core.SIZEOF_NODE_STATS

# mate transposition table controls
mate_tt_stats = _core.mate_tt_stats
mate_tt_clear = _core.mate_tt_clear
mate_tt_lookup = _core.mate_tt_lookup
mate_scout = _core.mate_scout
extract_proven_pv = _core.extract_proven_pv

# misc helpers
terminal_value_white_pov = _core.terminal_value_white_pov
build_sometimes_legal_mask = _core.build_sometimes_legal_mask
LEAF_XC0H = _core.LEAF_XC0H
LEAF_XC0HA = _core.LEAF_XC0HA
LEAF_XC0BPA = _core.LEAF_XC0BPA
LEAF_NONE = _core.LEAF_NONE
XC0BPA_WIDTH = _core.XC0BPA_WIDTH

# search-controller root features
BOARD_FEATURE_NAMES = _core.BOARD_FEATURE_NAMES
NN_FEATURE_NAMES = _core.NN_FEATURE_NAMES
CHECK_IN_FEATURE_NAMES = _core.CHECK_IN_FEATURE_NAMES
search_context_features_for = _core.search_context_features_for
bench_search_context_features = _core.bench_search_context_features


# search controller
CTRL_FEATURE_VERSION = _core.CTRL_FEATURE_VERSION
CTRL_CHECK_EVERY = _core.CTRL_CHECK_EVERY
CTRL_RULES = _core.CTRL_RULES
search_controller_loaded = _core.search_controller_loaded
controller_run = _core.controller_run


def load_search_controller(ctrl_dir):
    """Load an exported controller (<checkpoint>.ctrl/ from xerces'
    export_controller) for every tree in this process. The context layout
    and check-in interval must match the build exactly; every check-in name
    in meta.json must be one this build computes, and the model is fed those
    columns in meta.json's order. Any mismatch raises."""
    import json
    with open(os.path.join(ctrl_dir, "meta.json")) as f:
        meta = json.load(f)
    want = {"check_every": CTRL_CHECK_EVERY,
            "context_names": list(NN_FEATURE_NAMES) + list(BOARD_FEATURE_NAMES)}
    for key, value in want.items():
        if meta.get(key) != value:
            raise ValueError(f"search controller {ctrl_dir}: {key} does not match this "
                             f"build ({meta.get(key)!r} vs {value!r})")
    allowed_versions = ("context48-v1/checkin64-v2", CTRL_FEATURE_VERSION)
    if meta.get("feature_version") not in allowed_versions:
        raise ValueError(f"search controller {ctrl_dir}: feature_version does not match this "
                         f"build ({meta.get('feature_version')!r} not in {allowed_versions!r})")
    built = list(CHECK_IN_FEATURE_NAMES)
    names = meta.get("checkin_names") or []
    missing = [n for n in names if n not in built]
    if not names or missing or len(set(names)) != len(names):
        raise ValueError(f"search controller {ctrl_dir}: checkin_names not computed by "
                         f"this build ({CTRL_FEATURE_VERSION}): missing {missing!r}")
    if meta.get("heads") not in ("two_head", "quality_only"):
        raise ValueError(f"search controller {ctrl_dir}: unknown heads {meta.get('heads')!r}")
    _core._load_search_controller(os.path.join(ctrl_dir, "init.onnx"),
                                  os.path.join(ctrl_dir, "step.onnx"),
                                  [int(r) for r in meta["cache_rows"]],
                                  meta["heads"] == "two_head",
                                  [built.index(n) for n in names])
    return meta


def lc0_features_float(board):
    """Return board.lc0_features() as float32 (112, 8, 8) with rule50 scaled by /99.0."""
    arr = board.lc0_features().astype(np.float32)
    arr[109] /= 99.0
    return arr

__all__ = [
    "Board",
    "MCTSNode",
    "MCTSTree",
    "MCTSForest",
    "SearchParams",
    "raw_cache_bulk_insert",
    "raw_cache_bulk_insert_np",
    "raw_cache_lookup",
    "raw_cache_clear",
    "raw_cache_stats",
    "priors_cache_stats",
    "priors_cache_clear",
    "priors_cache_override",
    "priors_cache_set_override",
    "FlatCache",
    "mate_tt_stats",
    "mate_tt_clear",
    "mate_tt_lookup",
    "mate_scout",
    "extract_proven_pv",
    "terminal_value_white_pov",
    "build_sometimes_legal_mask",
    "lc0_features_float",
]
