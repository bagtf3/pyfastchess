"""Record per-child N / n_done / Q for the GOLDEN_CASES searches into
tests/data/golden_search.json. Run once on a known-good build; tests compare
later builds against it.

python tests/make_golden_search.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from search_harness import GOLDEN_CASES, root_summary, run_search  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "data", "golden_search.json")


def record():
    out = {}
    for name, fen, params in GOLDEN_CASES:
        tree = run_search(fen, params)
        children, root_n = root_summary(tree)
        out[name] = {"root_n": root_n, "stop": tree.es_stop_reason, "children": children}
    return out


if __name__ == "__main__":
    a, b = record(), record()
    if a != b:
        sys.exit("searches are not deterministic; refusing to write a golden file")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(a, f, indent=1)
    for name, case in a.items():
        print(f"{name:<14} root N {case['root_n']:>5}  stop {case['stop']!r:<8}  "
              f"{len(case['children'])} children")
    print(f"-> {OUT}")
