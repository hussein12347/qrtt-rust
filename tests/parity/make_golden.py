"""make_golden.py QURAN_RECITE_TO_TEXT_DIR [cases] : writes tests/golden.json for `cargo test`.

The values come from the numpy, numba and qiraat code the Python pipeline runs on. Inputs
are produced by the same small generator in tests/golden.rs, so only results are stored.
"""

import inspect, json, os, sys
import numpy as np
from numba import njit

sys.path.insert(0, sys.argv[1])
from src.matching.kernels import _global_viterbi_fast
from src.matching.phonetics import _compute_deletion_costs_fast, _compute_insertion_costs_fast, get_sub_cost_table
from src.matching.qiraat_mapper import RAWI_REGISTRY, normalize_qiraat_name

CASES = int(sys.argv[2]) if len(sys.argv) > 2 else 400
OUT = sys.argv[3] if len(sys.argv) > 3 else os.path.join(os.path.dirname(__file__), "..", "golden.json")


class Lcg:
    def __init__(self, seed):
        self.x = seed

    def next(self):
        self.x = (self.x * 6364136223846793005 + 1442695040888963407) % 2**64
        return self.x >> 33

    def floats(self, n):
        return np.array([self.next() for _ in range(n)], np.float32) * np.float32(-3e-8)


bits = lambda v: int(np.float32(v).view(np.uint32))
numpy_cases = []
for seed in range(CASES):
    g = Lcg(seed)
    a = g.floats(1 + g.next() % 200)
    numpy_cases.append(
        [bits(np.percentile(a, q)) for q in (1, 5, 25, 50, 75, 80, 85)] + [bits(np.median(a)), bits(np.mean(a))]
    )


def viterbi_input(seed):
    """Short words made of few letters, recited with repeats: many equally good paths."""
    g = Lcg(seed)
    letters = [0x643, 0x64E, 0x628, 0x627]
    words = [[letters[g.next() % 4] for _ in range(2 + g.next() % 3)] for _ in range(20 + g.next() % 40)]
    said = []
    for _ in range(6):
        a = g.next() % len(words)
        b = a + 1 + g.next() % min(12, len(words) - a)
        for w in words[a:b]:
            said += w
            if g.next() % 4 == 0:
                said.append(letters[g.next() % 4])
    return words, said


def viterbi(words, said, fn):
    r = np.array([c for w in words for c in w], np.int32)
    p = np.array(said, np.int32)
    n = len(r)
    own = np.array([i for i, w in enumerate(words) for _ in w], np.int32)
    starts = np.zeros(n + 1, bool)
    ends = np.zeros(n + 1, bool)
    d = own[1:] != own[:-1]
    starts[0] = ends[n] = True
    starts[1:n] = d
    ends[1:n] = d
    out = fn(
        p,
        r,
        own,
        starts,
        ends,
        _compute_deletion_costs_fast(r, 1.0, 0.25),
        _compute_insertion_costs_fast(p, 0.75, 0.25),
        get_sub_cost_table(0.25),
        0.8,
        0.05,
    )
    return [int(x) for x in out[4]]


# numba fuses multiply-adds in the real kernel; keep passages whose best path depends on it.
source = inspect.getsource(_global_viterbi_fast.py_func)
scope = {"np": np, "Tuple": tuple, "List": list}
exec(source[source.index("def ") :], scope)
strict = njit(scope["_global_viterbi_fast"])
ties = []
for seed in range(20000):
    words, said = viterbi_input(seed)
    fused = viterbi(words, said, _global_viterbi_fast)
    if seed < 4 or fused != viterbi(words, said, strict):
        ties.append([seed, fused])
        if len(ties) == 12:
            break

names = [
    "",
    "Hafs",
    "WARSH",
    "al-duri-kisai",
    "Khalaf al Ashir",
    "ad-duri",
    "ibn kathir",
    "unknown",
    "ورش",
    "رواية قالون",
    "الدوري عن الكسائي",
    *RAWI_REGISTRY,
]
qiraat = [[n, normalize_qiraat_name(n), RAWI_REGISTRY[normalize_qiraat_name(n)][1]] for n in names]
json.dump(
    {"numpy": numpy_cases, "viterbi": ties, "qiraat": qiraat},
    open(OUT, "w", encoding="utf-8"),
    ensure_ascii=False,
    separators=(",", ":"),
)
print(
    len(numpy_cases),
    "numpy cases,",
    len(ties) - 4,
    "alignments that depend on fused rounding,",
    len(qiraat),
    "qiraat names",
)
