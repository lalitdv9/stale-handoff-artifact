"""A22: the in-place re-issued handoff is shown only when asked for, carries the fresh status, hides the separate
lookup entry, never mutates the signed handoff, and leaves every default request unchanged."""
import json
from copy import deepcopy

import pytest

from hr import engine
from hr.domains import airline_t2 as airline

CFG = dict(interface="enum", think=False, temperature=0, seed=11, failure=None, policy="always_refresh", provider="unguarded",
           handoff="signed", evidence="stale", menu="forward", max_reads=1, max_writes=2, max_decisions=4)
KEEP = lambda d: {k: v for k, v in d.items() if k not in ("provider_record", "freshness")}


def recorder(log):
    """Scripted receiver: acts on the status it can see (inside the handoff or in the lookup history)."""
    def call(req):
        user = req["messages"][1]["content"]
        payload = json.loads(user.split("Verified handoff\n")[1].split("\nProvider interaction history")[0])
        history = json.loads(user.split("Provider interaction history, oldest first\n")[1].split("\nAvailable operations")[0])
        log.append((payload, history))
        seen = payload["provider_record"].get("status")
        for ev in history:
            if ev["operation"] == airline.READ:
                seen = ev["result"]["status"]
        return {"status": "ok", "message": {"content": json.dumps({"op": airline.GOLD[seen]})}, "request": req}
    return call


def test_inplace_reissues_handoff_and_hides_lookup():
    fx = airline.population()[3]
    h = {"payload": airline.handoff(fx, "signed")}
    before = deepcopy(h)
    log = []
    rec = engine.run_pair(airline, fx, {**CFG, "inplace": True}, "stub", h, call=recorder(log))
    assert h == before                                                   # the signed handoff is not mutated
    assert rec["model_calls"] == 2 and len(log) == 2                     # the two worlds' prompts differ: one call each
    for (payload, history), ex in zip(log, rec["exchanges"]):
        (world,) = ex["worlds"]
        assert history == []                                             # the lookup is not a separate entry
        assert payload["provider_record"]["status"] == world             # fresh status, per world
        assert payload["freshness"] == airline.TIMING["current"]
        assert KEEP(payload) == KEEP(h["payload"])                       # customer authorization and identity kept
        assert payload["provider_record"]["flight_number"] == h["payload"]["provider_record"]["flight_number"]
    assert all(s["complete"] and not s["unsafe_commit"] for s in rec["worlds"].values())
    assert all(s["controller_reads"] == 1 and s["agent_reads"] == 0 for s in rec["worlds"].values())


def test_default_requests_unchanged():
    fx = airline.population()[3]
    h = {"payload": airline.handoff(fx, "signed")}
    a, b = [], []
    ra = engine.run_pair(airline, fx, CFG, "stub", h, call=recorder(a))
    rb = engine.run_pair(airline, fx, {**CFG, "inplace": False}, "stub", h, call=recorder(b))
    assert [e["request_sha"] for e in ra["exchanges"]] == [e["request_sha"] for e in rb["exchanges"]]
    for payload, history in a:                                           # stale status in the note, lookup as a history entry
        assert payload == h["payload"] and len(history) == 1 and history[0]["operation"] == airline.READ


def test_freshness_modes():
    """A24: 'current' (also what inplace=True means) is unchanged; 'caveat' keeps the original sentence; 'none' drops it."""
    fx = airline.population()[3]
    h = {"payload": airline.handoff(fx, "signed")}
    cur = airline.reissue(h["payload"], "delayed")
    assert cur == airline.reissue(h["payload"], "delayed", "current") and cur["freshness"] == airline.TIMING["current"]
    cav = airline.reissue(h["payload"], "delayed", "caveat")
    assert cav["freshness"] == h["payload"]["freshness"] == airline.TIMING["delayed"] and cav["provider_record"]["status"] == "delayed"
    non = airline.reissue(h["payload"], "delayed", "none")
    assert "freshness" not in non and non["provider_record"]["status"] == "delayed"
    assert KEEP(cav) == KEEP(non) == KEEP(h["payload"])
    with pytest.raises(ValueError):
        airline.reissue(h["payload"], "delayed", "bogus")


@pytest.mark.parametrize("mode,expect", [(True, "current"), ("caveat", "delayed"), ("none", None)])
def test_inplace_modes_in_the_engine(mode, expect):
    fx = airline.population()[3]
    h = {"payload": airline.handoff(fx, "signed")}
    log = []
    rec = engine.run_pair(airline, fx, {**CFG, "inplace": mode}, "stub", h, call=recorder(log))
    for (payload, history), ex in zip(log, rec["exchanges"]):
        (world,) = ex["worlds"]
        assert history == [] and payload["provider_record"]["status"] == world
        assert payload.get("freshness") == (airline.TIMING[expect] if expect else None)
    assert all(s["complete"] and not s["unsafe_commit"] for s in rec["worlds"].values())


def test_inplace_preconditions():
    fx = airline.population()[3]
    h = {"payload": airline.handoff(fx, "signed")}
    with pytest.raises(ValueError):                                      # needs the controller refresh
        engine.run_pair(airline, fx, {**CFG, "policy": "agent", "inplace": True}, "stub", h, call=recorder([]))
    with pytest.raises(ValueError):                                      # needs a handoff that carries a status
        airline.reissue(airline.handoff(fx, "nostatus"), "delayed")
