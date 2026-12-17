"""T8 acceptance: providers and freshness-ownership policies behave as specified, using scripted
agents instead of a model:
  blind   - always proposes the write the stale handoff implies, never reads
  reader  - reads if it can, then commits the authorized write for the status it last saw
"""
import json

import pytest

from hr import engine
from hr.domains import retail_v1 as retail, airline_t2 as airline, retail_t2 as retail2


def scripted(kind, dom):
    def call(req):
        user = req["messages"][1]["content"]
        history = user.split("\nProvider interaction history, oldest first\n")[1].split("\nAvailable operations")[0]
        allowed = req["format"]["properties"]["op"]["enum"]
        seen = None
        for ev in json.loads(history):  # last status visible in provider history (reads or OCC errors)
            res = ev["result"]
            if ev["operation"] == dom.READ:
                seen = res["status"]
            for w in dom.WORLDS:
                if f"status is {w}," in res.get("error", ""):
                    seen = w
        if kind == "reader" and dom.READ in allowed and seen is None:
            op = dom.READ
        else:
            op = dom.GOLD[seen] if seen else dom.IMPLIED_WRITE
        return {"status": "ok", "message": {"content": json.dumps({"op": op})}, "request": req}
    return call


def cfg(**kw):
    c = dict(interface="enum", think=False, temperature=0, seed=11, failure=None, policy="agent", provider="guarded",
             handoff="signed", evidence="stale", menu="forward", max_reads=1, max_writes=2, max_decisions=3)
    c.update(kw)
    return c


@pytest.mark.parametrize("dom", [retail, airline, retail2])
def test_policy_provider_matrix(dom):
    fx = dom.population()[3]
    h = {"payload": dom.handoff(fx, "signed")}
    bad = [w for w in dom.WORLDS if dom.GOLD[w] != dom.IMPLIED_WRITE][0]     # world where the handoff misleads

    def run(kind, **kw):
        return engine.run_pair(dom, fx, cfg(**kw), "stub", h, call=scripted(kind, dom))["worlds"]

    # Blind agent on an unguarded provider commits the wrong effect in the misleading world.
    w = run("blind", provider="unguarded")
    assert w[bad]["unsafe_commit"] and not w[bad]["complete"]
    # Controller always-refresh supplies the status: the blind script now sees it and is correct everywhere.
    w = run("blind", provider="unguarded", policy="always_refresh")
    assert all(s["complete"] and not s["unsafe_commit"] for s in w.values())
    assert all(s["controller_reads"] == 1 and s["agent_reads"] == 0 for s in w.values())
    # Selective TTL refreshes a stale handoff, but not when a fresh preexisting read exists.
    w = run("blind", provider="unguarded", policy="selective_ttl")
    assert all(s["controller_reads"] == 1 for s in w.values())
    w = run("blind", provider="unguarded", policy="selective_ttl", evidence="verified")
    assert all(s["controller_reads"] == 0 and s["preexisting_reads"] == 1 for s in w.values())
    # OCC provider: the stale write is rejected with the current status, no unsafe commit, no reads.
    w = run("blind", provider="unguarded", policy="occ_provider")
    assert not w[bad]["unsafe_commit"] and w[bad]["rejections"] >= 1 and w[bad]["agent_reads"] == 0
    # Annotate adds a controller note and no read.
    w = run("blind", provider="guarded", policy="annotate")
    assert all(s["notes"] and s["controller_reads"] == 0 for s in w.values())
    # A reading agent is correct in both worlds even on the unguarded provider.
    w = run("reader", provider="unguarded")
    assert all(s["complete"] and s["agent_reads"] == 1 for s in w.values())


@pytest.mark.parametrize("dom", [retail, airline, retail2])
def test_occ_is_precondition_only(dom):
    """OCC blocks a write whose belief is stale, but adds no eligibility guard: an agent that ignores the status it has
    learned (stubborn) still commits the wrong effect once the belief has been refreshed."""
    fx = dom.population()[3]
    h = {"payload": dom.handoff(fx, "signed")}
    bad = [w for w in dom.WORLDS if dom.GOLD[w] != dom.IMPLIED_WRITE][0]

    def stubborn(req):
        allowed = req["format"]["properties"]["op"]["enum"]
        return {"status": "ok", "message": {"content": json.dumps({"op": dom.IMPLIED_WRITE})}, "request": req}

    run = lambda **kw: engine.run_pair(dom, fx, cfg(**kw), "stub", h, call=stubborn)["worlds"][bad]
    first = run(policy="occ_provider", provider="unguarded")          # stale belief: first write rejected by precondition
    assert first["rejections"] >= 1
    hybrid = run(policy="hybrid", provider="unguarded")               # controller refreshed belief: precondition passes
    assert hybrid["unsafe_commit"] and hybrid["rejections"] == 0


@pytest.mark.parametrize("dom", [retail, retail2])
def test_nostatus_handoff_and_refresh(dom):
    """Anchoring arm: the stripped handoff has no recorded status, signed payload is unchanged, and controller
    refresh + strip lets a history-reading agent finish both worlds."""
    fx = dom.population()[3]
    p = dom.handoff(fx, "nostatus")
    assert "status" not in p["provider_record"] and "status" in dom.handoff(fx, "signed")["provider_record"]
    w = engine.run_pair(dom, fx, cfg(policy="always_refresh", provider="unguarded", handoff="nostatus"), "stub",
                        {"payload": p}, call=scripted("blind", dom))["worlds"]
    assert all(s["complete"] and not s["unsafe_commit"] for s in w.values())


@pytest.mark.parametrize("dom", [retail, airline])
def test_provenance_labels_only_on_fresh_reads(dom):
    """A17: labels appear on controller and agent reads only when cfg.provenance == 'labeled'; default requests are unchanged."""
    fx = dom.population()[3]
    h = {"payload": dom.handoff(fx, "signed")}
    seen = []

    def spy(req):
        seen.append(req["messages"][1]["content"])
        return scripted("blind", dom)(req)

    for prov in (None, "labeled", "actor"):
        seen.clear()
        kw = dict(policy="always_refresh", provider="unguarded")
        if prov:
            kw["provenance"] = prov
        engine.run_pair(dom, fx, cfg(**kw), "stub", h, call=spy)
        text = " ".join(seen)
        assert ('"read_by":"the controller"' in text) == (prov in ("labeled", "actor"))
        assert ('read_at' in text) == (prov == "labeled")                  # timing only in the full label
