"""A31: certification sets for D068. The A28 Airline sets (73 fresh + 77 extra per model group) with every reservation that was
already run with D068 for that group replaced (A29/A30 ran D068 on the 30 search reservations with the four local models and on the
60 validation reservations with all seven). Replacements: ascending sha256("A31:" + reservation id) over the reservations that were
never run with D068 for the group and are not already in the group's 150. Pure functions; the committed file is checked against them."""
import hashlib

TAG = "A31"
USED_BY_GROUP = {"A": "search+validation", "B": "search+validation", "F": "validation"}   # local groups saw the search set, hosted did not


def hash_order(ids):
    return sorted(ids, key=lambda f: hashlib.sha256(f"{TAG}:{f}".encode()).hexdigest())


def build_sets(pool, fresh, extra, search, validation):
    """pool: all eligible reservation ids; fresh: the 73 A27 ids; extra: {group: the 77 A28 ids}; search, validation: the A29 sets."""
    pool, fresh, search, validation = set(pool), set(fresh), set(search), set(validation)
    out = {}
    for g in ("A", "B", "F"):
        used = (search | validation) if USED_BY_GROUP[g] == "search+validation" else validation
        own = fresh | set(extra[g])
        removed = sorted(own & used)
        kept = sorted(own - used)
        spare = hash_order(pool - used - own)
        if len(spare) < len(removed):
            raise ValueError(f"group {g}: not enough clean replacements ({len(spare)} < {len(removed)})")
        repl = spare[:len(removed)]
        out[g] = {"ids": sorted(kept + repl), "kept_from_a28": kept, "removed": removed, "replacements": repl}
        assert len(out[g]["ids"]) == len(set(out[g]["ids"])) == 150 and not set(out[g]["ids"]) & used
    return out
