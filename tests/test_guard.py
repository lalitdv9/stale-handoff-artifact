"""freshguard must reproduce, exactly, the behavior evaluated in the study (cells C and D)."""
import pytest

import freshguard
from hr import engine
from hr.domains import airline_t2 as airline, retail_t2 as retail2, retail_v1 as retail


@pytest.mark.parametrize("dom", [retail, retail2, airline])
def test_strip_matches_nostatus_handoff(dom):
    fx = dom.population()[3]
    signed, stripped = dom.handoff(fx, "signed"), dom.handoff(fx, "nostatus")
    assert "status" in signed["provider_record"]
    assert freshguard.strip_stale(signed) == stripped
    assert "status" in signed["provider_record"]                       # input is not mutated


@pytest.mark.parametrize("dom", [retail, airline])
def test_label_matches_engine_history(dom):
    fx = dom.population()[3]
    cfg = dict(interface="enum", think=False, temperature=0, seed=11, failure=None, policy="always_refresh", provider="unguarded",
               handoff="nostatus", evidence="stale", menu="forward", max_reads=1, max_writes=2, max_decisions=4, provenance="labeled")
    for world in dom.WORLDS:
        w = engine.World(dom, fx, world, cfg)
        w.apply(dom.READ, "controller")
        assert freshguard.public_history(w.history, {dom.READ}) == w.public()
        w2 = engine.World(dom, fx, world, {**cfg, "provenance": None})
        w2.apply(dom.READ, "controller")
        assert freshguard.public_history(w2.history, {dom.READ}, label=False) == w2.public()


def test_conditional_write_blocks_stale_belief_but_adds_no_policy():
    calls = []
    rej = freshguard.conditional_write(lambda: "delayed", lambda: calls.append("w"), expected="cancelled")
    assert rej["committed"] is False and rej["current"] == "delayed" and not calls
    ok = freshguard.conditional_write(lambda: "delayed", lambda: calls.append("w") or "done", expected="delayed")
    assert ok["committed"] and calls == ["w"]                          # matching belief writes even if the action is unwise


def test_guard_wrapper():
    g = freshguard.FreshGuard(read_ops={"get_flight_status"})
    assert "status" not in g.prepare_handoff({"provider_record": {"status": "cancelled", "flight_number": "X"}})["provider_record"]
    h = g.history([{"op": "get_flight_status", "observation": {"status": "cancelled"}, "actor": "controller"}])
    assert h[0]["read_by"] == "the controller" and h[0]["read_at"]
    assert freshguard.FreshGuard({"r"}, use_conditional_write=False).write(lambda: "x", lambda: 1, "y")["committed"]


def test_profiles_and_selection_rule():
    assert freshguard.choose_profile(1.0) == "A" and freshguard.choose_profile(0.20) == "A"
    assert freshguard.choose_profile(0.11) == "B" and freshguard.choose_profile(0.0) == "B"
    payload = {"provider_record": {"status": "cancelled", "flight_number": "X"}}
    a = freshguard.FreshGuard.from_profile("A", {"r"})
    b = freshguard.FreshGuard.from_profile("B", {"r"})
    assert "status" not in a.prepare_handoff(payload)["provider_record"]
    assert b.prepare_handoff(payload) == payload                      # profile B keeps the recorded status
    ev = [{"op": "r", "observation": {"status": "x"}, "actor": "agent"}]
    assert a.history(ev)[0]["read_by"] == "you" and b.history(ev)[0]["read_by"] == "you"


def test_reissue_matches_engine_reconcile():
    """freshguard.reissue reproduces the re-issued handoff evaluated in A22-A25 (airline domain), for every freshness sentence."""
    fx = airline.population()[3]
    signed = airline.handoff(fx, "signed")
    for world in airline.WORLDS:
        assert freshguard.reissue(signed, world, airline.TIMING["current"]) == airline.reissue(signed, world)             # A22/A23
        assert freshguard.reissue(signed, world, None) == airline.reissue(signed, world, "none")                         # A24: no sentence
        assert freshguard.reissue(signed, world, signed["freshness"]) == airline.reissue(signed, world, "caveat")        # A24: caveat kept
    assert signed["provider_record"]["status"] == airline.HANDOFF_STATUS                                                 # input is not mutated
    cfg = dict(interface="enum", think=False, temperature=0, seed=11, failure=None, policy="always_refresh", provider="unguarded",
               handoff="signed", evidence="stale", menu="forward", max_reads=1, max_writes=2, max_decisions=4, inplace=True)
    for world in airline.WORLDS:                 # and it equals what the engine actually shows the receiver
        w = engine.World(airline, fx, world, cfg)
        w.apply(airline.READ, "controller")
        assert w.handoff_view(signed) == freshguard.reissue(signed, world, airline.TIMING["current"]) and w.public() == []
