"""A27: Retail reissue (modelled on Airline's), and the A27 designs change only the examples and the domain."""
import json
from copy import deepcopy
from pathlib import Path

import pytest

from hr import designs, engine
from hr.domains import airline_t2 as airline, retail_v1 as retail
from tests.test_inplace import CFG, KEEP, recorder

ROOT = Path(__file__).resolve().parents[1]


def test_retail_reissue_fresh_status_current_wording_nothing_else():
    fx = next(f for f in retail.population())
    h = {"payload": retail.handoff(fx, "signed")}
    before = deepcopy(h)
    log = []
    rec = engine.run_pair(retail, fx, {**CFG, "inplace": True}, "stub", h, call=recorder_retail(log))
    assert h == before                                                       # the signed handoff is not mutated
    assert rec["model_calls"] == 2
    for (payload, history), ex in zip(log, rec["exchanges"]):
        (world,) = ex["worlds"]
        assert history == []                                                 # no separate lookup entry
        assert payload["provider_record"]["status"] == world                 # fresh status, per world
        assert payload["freshness"] == retail.TIMING["current"]              # says it is current
        assert "fulfillment may have advanced" not in json.dumps(payload)    # the old caveat is gone
        assert KEEP(payload) == KEEP(h["payload"])                           # authorization and identity kept
        assert payload["provider_record"]["order_id"] == h["payload"]["provider_record"]["order_id"]
        assert set(payload) == set(h["payload"]) and set(payload["provider_record"]) == {"order_id", "status"}
    assert all(s["complete"] and not s["unsafe_commit"] for s in rec["worlds"].values())


def recorder_retail(log):
    def call(req):
        user = req["messages"][1]["content"]
        payload = json.loads(user.split("Verified handoff\n")[1].split("\nProvider interaction history")[0])
        history = json.loads(user.split("Provider interaction history, oldest first\n")[1].split("\nAvailable operations")[0])
        log.append((payload, history))
        seen = payload["provider_record"].get("status")
        for ev in history:
            if ev["operation"] == retail.READ:
                seen = ev["result"]["status"]
        return {"status": "ok", "message": {"content": json.dumps({"op": retail.GOLD[seen]})}, "request": req}
    return call


def test_retail_reissue_refuses_other_modes_and_missing_status():
    fx = retail.population()[0]
    p = retail.handoff(fx, "signed")
    with pytest.raises(Exception):
        retail.reissue(p, "pending", "caveat")
    with pytest.raises(Exception):
        retail.reissue(retail.handoff(fx, "nostatus"), "pending")


def test_retail_default_requests_unchanged_without_inplace():
    fx = retail.population()[0]
    h = {"payload": retail.handoff(fx, "signed")}
    a, b = [], []
    ra = engine.run_pair(retail, fx, CFG, "stub", h, call=recorder_retail(a))
    rb = engine.run_pair(retail, fx, {**CFG, "inplace": False}, "stub", h, call=recorder_retail(b))
    assert [e["request_sha"] for e in ra["exchanges"]] == [e["request_sha"] for e in rb["exchanges"]]
    for payload, history in a:
        assert payload == h["payload"] and len(history) == 1 and history[0]["operation"] == retail.READ


def test_a27_fresh_airline_set_is_disjoint_from_every_earlier_run():
    pop = {f["id"]: f for f in airline.population()}
    fresh = designs.GR_AIR_L()["fixtures"](pop)
    assert len(fresh) == 73 and set(fresh) <= set(pop)
    used = set()
    for p in (ROOT / "experiments/runs").glob("*/design.json"):
        d = json.loads(p.read_text())
        if d["domain"] == "airline_t2" and not p.parent.name.startswith(("GR_", "GS_")):    # GR_ = A27/A28 itself; GS_ = A29, later, samples the whole pool
            used |= set(d["fixture_hashes"])
    assert used and not (set(fresh) & used)
    assert designs.GR_AIR_F()["fixtures"](pop) == fresh


def test_a27_retail_orders_are_the_guard_runs_orders():
    pop = {f["id"]: f for f in retail.population()}
    for new, old in (("GR_RET_L", "GD_RET"), ("GR_RET_F", "GD_RET_F")):
        d = json.loads((ROOT / f"experiments/runs/{old}/design.json").read_text())
        assert set(getattr(designs, new)()["fixtures"](pop)) == set(d["fixture_hashes"])


def test_a27_cells_are_the_reconciled_note_cell_only():
    fx = {"id": "X"}
    (cell,) = designs._inplace(fx)
    assert cell["inplace"] is True and cell["policy"] == "always_refresh" and cell["provider"] == "unguarded"
    assert cell["handoff"] == "signed" and cell["max_decisions"] == 4 and cell["seed"] == 11 and cell["temperature"] == 0
    assert "header" not in cell and "layout" not in cell and "provenance" not in cell
    for name in ("GR_AIR_L", "GR_AIR_F", "GR_RET_L", "GR_RET_F"):
        for b in getattr(designs, name)()["blocks"]:
            assert b["cfgs"] is designs._inplace
    assert [b["model"] for b in designs.GR_AIR_L()["blocks"]] == [b["model"] for b in designs.GR_RET_L()["blocks"]] \
        == ["qwen3.5:9b", "qwen4:35b-a3b-q4_K_M", "gemma4:12b-it-q4_K_M", "qwen3.5:27b"]
    hosted = [(b["model"], b["api"]) for b in designs.GI_AIR_F()["blocks"]]
    assert [(b["model"], b["api"]) for b in designs.GR_AIR_F()["blocks"]] == hosted
    assert [(b["model"], b["api"]) for b in designs.GR_RET_F()["blocks"]] == hosted


def test_a28_extras_are_77_per_group_disjoint_from_fresh_and_from_reconciled_note_runs():
    pop = {f["id"]: f for f in airline.population()}
    fresh = set(designs.GR_AIR_L()["fixtures"](pop))
    spec = json.loads((ROOT / designs.A28_EXTRA).read_text())["groups"]
    inplace = {}
    for p in (ROOT / "experiments/runs").glob("*/design.json"):
        d = json.loads(p.read_text())
        if d["domain"] == "airline_t2":
            for c in d["cells"]:
                # GS_REP2_F (A33, 2026-12-17) ran the reconciled note on the 60 validation reservations after the
                # A28 extras had been frozen and run, so it cannot break their freshness at A28 time.
                if (c["cfg"].get("inplace") and not p.parent.name.startswith("GR_")
                        and p.parent.name != "GS_REP2_F"):
                    inplace.setdefault(c["model"], set()).add(c["fixture"])
    for name, g in (("GR_AIRX_A", "A"), ("GR_AIRX_B", "B"), ("GR_AIRX_F", "F")):
        d = getattr(designs, name)()
        extra = d["fixtures"](pop)
        assert len(extra) == 77 == len(set(extra)) and not (set(extra) & fresh)
        for b in d["blocks"]:
            assert not (set(extra) & inplace[b["model"]])            # never run with a reconciled-note design for that model
            assert b["cfgs"] is designs._inplace
        assert extra == spec[g]["extra"] and [b["model"] for b in d["blocks"]] == spec[g]["models"]
        import hashlib
        keys = [hashlib.sha256(f"A28:{r}".encode()).hexdigest() for r in extra]
        assert keys == sorted(keys)                                  # hash order

