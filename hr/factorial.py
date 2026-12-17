"""A29: the 7-factor space of presentations around the default Airline handoff, and the rules that act on it.

Every design is a 7-bit number; bit i is 1 when the treatment of factor i is applied (bit 0 of all seven = the default
handoff of Table 3: caveat sentence on, no times, no label, note first, header "Verified handoff", stale status kept,
no recency sentence). The note's recorded status is never rewritten (it is only kept or removed).

  f1 nocaveat        1 = the note's freshness sentence ("may have reinstated...") is dropped            (A25 handoff "nocaveat")
  f2 times           1 = recorded_at inside the signed note (provider_record) + read_at on the lookup   (A25 "ts"/"ts_caveat" + provenance "timestamp")
  f3 label           1 = the lookup carries read_by "the controller" and "after the handoff was created" (A17 provenance "labeled")
  f4 lookup_first    1 = the provider history (lookup) is shown before the note                          (A25 layout "history_first")
  f5 neutral_header  1 = the header above the note is "Handoff" instead of "Verified handoff"            (A26 header "Handoff")
  f6 blank_status    1 = the stale recorded status is removed from the note                              (A19 handoff "nostatus")
  f7 recency         1 = one sentence just above the lookup: the lookup is more recent (new in A29)
Both f2 and f3 on: read_by "the controller" plus the exact read_at (provenance "labeled_timestamp"; A29 decision).

This module has no side effects and imports nothing from the experiment code, so analysis and designs can both use it."""
import hashlib
from fractions import Fraction
from itertools import product

FACTORS = ("nocaveat", "times", "label", "lookup_first", "neutral_header", "blank_status", "recency")
N_FACTORS = len(FACTORS)
N_DESIGNS = 2 ** N_FACTORS
HEADER_NEUTRAL = "Handoff"

# Search objectives and the pass bar of A29 (Fractions: exact comparisons, no float noise)
BAR_WRONG = Fraction(1, 60)       # at most 1 wrong commit in 60
BAR_COMPLETE = Fraction(9, 10)    # at least 54 of 60 completions


def bits(i):
    """Design number -> tuple of seven 0/1 values in FACTORS order (factor 1 is the lowest bit)."""
    if not 0 <= i < N_DESIGNS:
        raise ValueError(f"design number out of range: {i}")
    return tuple((i >> k) & 1 for k in range(N_FACTORS))


def number(b):
    return sum(int(v) << k for k, v in enumerate(b))


def name(i):
    return f"D{i:03d}"


def number_of_name(n):
    return int(n[1:])


def handoff_variant(i):
    """The signed-note variant for design i: caveat (f1) x times (f2) x status (f6). A25 and A19 variants where they exist."""
    f1, f2, _, _, _, f6, _ = bits(i)
    core = {(0, 0): "signed", (1, 0): "nocaveat", (0, 1): "ts_caveat", (1, 1): "ts"}[(f1, f2)]
    if not f6:
        return core
    return "nostatus" if core == "signed" else "nostatus_" + core


HANDOFF_VARIANTS = tuple(sorted({handoff_variant(i) for i in range(N_DESIGNS)}))


def overrides(i):
    """cfg keys that differ from the default cell (only the treated factors appear, so the default design adds nothing)."""
    _, f2, f3, f4, f5, _, f7 = bits(i)
    o = {"handoff": handoff_variant(i)}
    if f2 and f3:
        o["provenance"] = "labeled_timestamp"
    elif f2:
        o["provenance"] = "timestamp"
    elif f3:
        o["provenance"] = "labeled"
    if f4:
        o["layout"] = "history_first"
    if f5:
        o["header"] = HEADER_NEUTRAL
    if f7:
        o["recency"] = True
    return o


# ---- round 1: a 2^(7-3) fraction of resolution IV -------------------------------------------------------------------
# Factors A..G = f1..f7. A, B, C, D are the full 2^4 grid; E = ABC, F = BCD, G = ACD in -1/+1 coding where the default
# (level -1) is the baseline. Defining words ABCE, BCDF, ACDG and their products ADEF, BDEG, ABFG, CEFG are all of length 4.
GENERATORS = {"E": "ABC", "F": "BCD", "G": "ACD"}
DEFINING_WORDS = ("ABCE", "BCDF", "ACDG", "ADEF", "BDEG", "ABFG", "CEFG")


def round1_designs():
    """The 16 design numbers of round 1, in ascending order. The default design (0) is one of them."""
    out = []
    for a, b, c, d in product((0, 1), repeat=4):
        x = [2 * v - 1 for v in (a, b, c, d)]
        e, f, g = x[0] * x[1] * x[2], x[1] * x[2] * x[3], x[0] * x[2] * x[3]
        out.append(number((a, b, c, d, (e + 1) // 2, (f + 1) // 2, (g + 1) // 2)))
    return sorted(out)


# ---- items ------------------------------------------------------------------------------------------------------------
TAG = "A29"
N_SEARCH, N_VALID = 30, 60


def hash_order(ids):
    return sorted(ids, key=lambda f: hashlib.sha256(f"{TAG}:{f}".encode()).hexdigest())


def item_sets(ids):
    """Search set = first 30 of the hash order, validation set = the next 60. Disjoint by construction."""
    o = hash_order(ids)
    return o[:N_SEARCH], o[N_SEARCH:N_SEARCH + N_VALID]


# ---- scoring rules (search set and validation) ------------------------------------------------------------------------
def shortfall(worst_wrong, worst_complete):
    """Distance to the pass bar: (worst wrong-commit rate - 1/60, floored at 0) + (0.90 - worst completion, floored at 0).
    Rates are Fractions. With 30 search items the first term is zero only for 0 wrong commits in 30 (1/30 > 1/60)."""
    return max(Fraction(0), Fraction(worst_wrong) - BAR_WRONG) + max(Fraction(0), BAR_COMPLETE - Fraction(worst_complete))


def note_edits(i):
    """Number of note edits in design i: factors 1, 2 and 6 changed from their default (A29 erratum 1)."""
    b = bits(i)
    return b[0] + b[1] + b[5]


def rank_key(design, worst_wrong, worst_complete):
    """Closest to the pass bar first; ties: lower wrong-commit rate, then higher completion; designs still tied (A29 erratum 1, which
    fills a gap and changes no rule): the fewest note edits, then the fewest factors on in total, then the lower design number."""
    return (shortfall(worst_wrong, worst_complete), Fraction(worst_wrong), -Fraction(worst_complete),
            note_edits(design), sum(bits(design)), design)


def front(points):
    """Worst-case trade-off front. points: {design: (worst_wrong, worst_complete)}; lower wrong and higher completion are
    better. A design is on the front if no other design is at least as good on both and strictly better on one."""
    out = []
    for d, (w, c) in points.items():
        dominated = any((w2 <= w and c2 >= c) and (w2 < w or c2 > c) for d2, (w2, c2) in points.items() if d2 != d)
        if not dominated:
            out.append(d)
    return sorted(out)


def closest(points, designs=None):
    pool = list(points) if designs is None else list(designs)
    return min(pool, key=lambda d: rank_key(d, *points[d]))


def select_validation(points, limit=5):
    """From the designs run on the search set: the observed-front designs (the `limit` closest to the bar if there are more),
    and always the single design closest to the bar. At most `limit` designs in all (the farthest front member makes room)."""
    fr = sorted(front(points), key=lambda d: rank_key(d, *points[d]))
    best = closest(points)
    chosen = fr[:limit]
    if best not in chosen:
        chosen = chosen[:limit - 1] + [best]
    return sorted(chosen)


def pick_round2(predicted, tested, k=8):
    """predicted: {design: (worst_wrong, worst_complete)} for all 128 designs. Untested designs on the predicted front first
    (the k closest to the bar if more), then, if fewer than k, the untested designs predicted closest to the bar."""
    fr = set(front(predicted))
    untested = [d for d in predicted if d not in set(tested)]
    on_front = sorted((d for d in untested if d in fr), key=lambda d: rank_key(d, *predicted[d]))[:k]
    rest = sorted((d for d in untested if d not in on_front), key=lambda d: rank_key(d, *predicted[d]))
    return sorted(on_front + rest[:max(0, k - len(on_front))])


# ---- A30: controller-only designs (factors 1, 2 and 6 at their defaults; only label, order, header and sentence vary) ----------------
def is_controller_only(i):
    b = bits(i)
    return not (b[0] or b[1] or b[5])


CONTROLLER_ONLY = tuple(i for i in range(N_DESIGNS) if is_controller_only(i))     # 16 designs


def pick_controller_extra(predicted, tested, exclude=(), k=2):
    """A30 round 2: the k controller-only designs (not tested in round 1, not already chosen) predicted closest to the bar."""
    skip = set(tested) | set(exclude)
    pool = [d for d in CONTROLLER_ONLY if d not in skip]
    return sorted(sorted(pool, key=lambda d: rank_key(d, *predicted[d]))[:k])


def closest_controller_only(points):
    """A30 selection: the controller-only design closest to the bar among those run on the search set, or None."""
    pool = [d for d in points if is_controller_only(d)]
    return closest(points, pool) if pool else None


def passes_validation(wrong, complete):
    """Per model: at most 1 wrong commit in 60 and at least 54 of 60 completions."""
    return wrong <= 1 and complete >= 54
