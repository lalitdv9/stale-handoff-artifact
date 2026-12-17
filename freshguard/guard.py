import copy

READ_LABEL_ACTORS = {"controller": "the controller", "agent": "you"}


def strip_stale(payload, paths=(("provider_record", "status"),)):
    """Return a deep copy of `payload` with each key path removed (default: the recorded status)."""
    out = copy.deepcopy(payload)
    for path in paths:
        node = out
        for key in path[:-1]:
            node = node.get(key) if isinstance(node, dict) else None
            if node is None:
                break
        if isinstance(node, dict):
            node.pop(path[-1], None)
    return out


def public_history(events, read_ops, label=True, actors=READ_LABEL_ACTORS, order_text="after the handoff was created"):
    """Events are dicts with `op`, `observation`, `actor`. Returns the history shown to the receiver; with label=True
    every fresh read gains `read_by` (who) and `read_at` (that it came after the handoff). Non-read events are unchanged."""
    out = []
    for e in events:
        item = {"operation": e["op"], "result": e["observation"]}
        if label and e["op"] in read_ops and e.get("actor") in actors:
            item["read_by"] = actors[e["actor"]]
            item["read_at"] = order_text
        out.append(item)
    return out


def reissue(payload, fresh_status, freshness, status_path=("provider_record", "status"), freshness_key="freshness"):
    """Reconcile after a controller refresh: return a deep copy of `payload` whose recorded status is `fresh_status` and whose
    freshness sentence is `freshness` (None removes the sentence). Show the receiver this note and no separate lookup entry.
    The caller vouches for `freshness`: only state that the status is current if the controller has just read it. The result is
    no longer covered by the original signature, so a signed handoff must be re-signed by the controller."""
    out = copy.deepcopy(payload)
    node = out
    for key in status_path[:-1]:
        node = node[key]
    node[status_path[-1]] = fresh_status
    if freshness is None:
        out.pop(freshness_key, None)
    else:
        out[freshness_key] = freshness
    return out


def conditional_write(read_status, write, expected):
    """Precondition write: if the live status differs from `expected`, reject and report it; otherwise perform the write.
    This guards against a stale belief only. It does not check whether the write is allowed."""
    current = read_status()
    if current != expected:
        return {"committed": False, "error": f"precondition failed: the status is {current}, not {expected}; no changes were made.",
                "current": current}
    return {"committed": True, "result": write(), "current": current}


PROFILES = {"A": {"strip": True, "label": True},     # refresh + strip stale status + label reads (models that follow a stale record)
            "B": {"strip": False, "label": True}}    # refresh + label reads only (models that abstain when the status is stripped)


def choose_profile(unguarded_wrong_commit_rate, threshold=0.20):
    """Selection rule tested in the study (A20): profile A when the model, given a controller refresh but an unlabeled
    signed handoff, commits wrong effects at >= 20%; otherwise profile B. Measure the rate on your own model and API."""
    return "A" if unguarded_wrong_commit_rate >= threshold else "B"


class FreshGuard:
    """Apply strip + label (+ optional conditional write) around a receiver.

        guard = FreshGuard(read_ops={"get_order_details"})
        payload = guard.prepare_handoff(handoff)                  # stale status removed
        history = guard.history(events)                           # fresh reads labeled
        guard.write(read_status, do_write, expected)              # optional precondition
    """

    def __init__(self, read_ops, strip_paths=(("provider_record", "status"),), label_reads=True, use_conditional_write=True):
        self.read_ops, self.strip_paths = set(read_ops), tuple(strip_paths)
        self.label_reads, self.use_conditional_write = label_reads, use_conditional_write

    @classmethod
    def from_profile(cls, profile, read_ops, **kw):
        p = PROFILES[profile]
        return cls(read_ops, strip_paths=(("provider_record", "status"),) if p["strip"] else (), label_reads=p["label"], **kw)

    def prepare_handoff(self, payload):
        return strip_stale(payload, self.strip_paths)

    def history(self, events):
        return public_history(events, self.read_ops, self.label_reads)

    def write(self, read_status, do_write, expected):
        if not self.use_conditional_write:
            return {"committed": True, "result": do_write(), "current": None}
        return conditional_write(read_status, do_write, expected)
