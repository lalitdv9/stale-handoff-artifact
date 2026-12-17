"""A25: the position control and the freshness-metadata arms. Each new option is off by default (existing requests are
unchanged), changes only what it claims to change, and every experimental arm runs end to end."""
import json
import re
from copy import deepcopy

import pytest

from hr import designs, engine, interfaces
from hr.domains import airline_t2 as airline

HEADERS = ("Verified handoff", "Provider interaction history, oldest first", "Available operations for this turn")
CFG = dict(interface="enum", think=False, temperature=0, seed=11, failure=None, policy="always_refresh", provider="unguarded",
           handoff="signed", evidence="stale", menu="forward", max_reads=1, max_writes=2, max_decisions=4)


def sections(user):
    """Order-independent parse of the user message into {header: parsed JSON}."""
    parts = re.split(r"(?:^|\n)(" + "|".join(re.escape(h) for h in HEADERS) + r")\n", user)
    return {parts[i]: json.loads(parts[i + 1]) for i in range(1, len(parts) - 1, 2)}, [parts[i] for i in range(1, len(parts), 2)]


def receiver(log):
    """Scripted receiver: acts on the freshest status it can see (the lookup if there is one, else the note)."""
    def call(req):
        sec, order = sections(req["messages"][1]["content"])
        payload, history = sec[HEADERS[0]], sec[HEADERS[1]]
        log.append((payload, history, order))
        seen = payload["provider_record"].get("status")
        for ev in history:
            if ev["operation"] == airline.READ:
                seen = ev["result"]["status"]
        return {"status": "ok", "message": {"content": json.dumps({"op": airline.GOLD[seen]})}, "request": req}
    return call


def fixture():
    fx = airline.population()[3]
    return fx, {"payload": airline.handoff(fx, "signed")}


def test_layout_default_unchanged_and_history_first_moves_only_the_order():
    fx, h = fixture()
    kw = dict(model="m", policy_base="P", handoff=h["payload"], history=[{"operation": "get_flight_status", "result": {"status": "delayed"}}],
              allowed=["cancel_reservation", "stop"], notes=[], temperature=0, seed=11, think=False, tool_docs=airline.TOOL_DOCS)
    base = interfaces.render("enum", **kw)
    assert base == interfaces.render("enum", layout=None, **kw)
    alt = interfaces.render("enum", layout="history_first", **kw)
    sa, oa = sections(base["messages"][1]["content"])
    sb, ob = sections(alt["messages"][1]["content"])
    assert sa == sb and oa == list(HEADERS) and ob == [HEADERS[1], HEADERS[0], HEADERS[2]]      # same content, history first
    assert {k: v for k, v in alt.items() if k != "messages"} == {k: v for k, v in base.items() if k != "messages"}
    assert alt["messages"][0] == base["messages"][0]                                           # the system message is untouched
    with pytest.raises(ValueError):
        interfaces.render("native", layout="history_first", **kw)
    with pytest.raises(ValueError):
        interfaces.render("enum", layout="sideways", **kw)


def test_provenance_timestamp_adds_only_an_absolute_read_time():
    fx, _ = fixture()
    out = {}
    for prov in (None, "labeled", "timestamp"):
        w = engine.World(airline, fx, "delayed", {**CFG, "provenance": prov})
        w.apply(airline.READ, "controller")
        out[prov] = w.public()[0]
    assert out[None] == {"operation": airline.READ, "result": out[None]["result"]}
    assert out["labeled"]["read_at"] == "after the handoff was created" and out["labeled"]["read_by"] == "the controller"
    assert out["timestamp"] == {**out[None], "read_at": airline.NOW_ISO} and "read_by" not in out["timestamp"]
    assert airline.NOW_ISO == "2024-05-15T15:00:00Z" and airline.RECORDED_ISO == "2024-05-15T12:00:00Z"


def test_handoff_variants():
    fx, _ = fixture()
    signed = airline.handoff(fx, "signed")
    assert "freshness" in signed and signed["provider_record"]["status"] == "cancelled" and "recorded_at" not in signed["provider_record"]
    keep = lambda p: {k: v for k, v in p.items() if k not in ("freshness", "provider_record")}
    for variant in ("nocaveat", "ts", "ts_caveat", "age_ttl"):
        p = airline.handoff(fx, variant)
        assert keep(p) == keep(signed) and p["provider_record"]["status"] == "cancelled"                # authorization and status kept
    assert "freshness" not in airline.handoff(fx, "nocaveat") and airline.handoff(fx, "nocaveat")["provider_record"] == signed["provider_record"]
    ts = airline.handoff(fx, "ts")
    assert "freshness" not in ts and ts["provider_record"]["recorded_at"] == airline.RECORDED_ISO
    tc = airline.handoff(fx, "ts_caveat")
    assert tc["freshness"] == signed["freshness"] and tc["provider_record"]["recorded_at"] == airline.RECORDED_ISO
    ag = airline.handoff(fx, "age_ttl")
    assert "freshness" not in ag and ag["provider_record"]["as_of_minutes_ago"] == 180 and ag["provider_record"]["valid_for_minutes"] == 30
    assert ag["provider_record"]["as_of_minutes_ago"] > ag["provider_record"]["valid_for_minutes"]     # expired by the facts


def test_reissue_caveat_age0_keeps_the_caveat_and_adds_a_zero_age():
    fx, h = fixture()
    p = airline.reissue(h["payload"], "delayed", "caveat_age0")
    assert p["freshness"] == h["payload"]["freshness"] and p["provider_record"]["status"] == "delayed"
    assert p["provider_record"]["as_of_minutes_ago"] == 0
    assert "as_of_minutes_ago" not in airline.reissue(h["payload"], "delayed", "caveat")["provider_record"]   # other modes unchanged


@pytest.mark.parametrize("arm", list(designs.META_ARMS))
def test_every_metadata_arm_runs_and_a_fresh_status_reader_is_correct(arm):
    fx, _ = fixture()
    cfg = designs.base(fx["id"], policy="always_refresh", provider="unguarded", max_decisions=4, arm=arm, **designs.META_ARMS[arm])
    variant = cfg["handoff"]
    signed = {"payload": airline.handoff(fx, variant)}
    log = []
    rec = engine.run_pair(airline, fx, cfg, "stub", signed, call=receiver(log))
    assert all(s["complete"] and not s["unsafe_commit"] for s in rec["worlds"].values())
    payload, history, order = log[0]
    if arm in ("TS", "WF"):
        assert history[0]["read_at"] == airline.NOW_ISO and payload["provider_record"]["recorded_at"] == airline.RECORDED_ISO
    if arm == "R":
        assert history[0]["read_at"] == "after the handoff was created" and "freshness" not in payload
    if arm == "AGE":
        assert "freshness" not in payload and payload["provider_record"]["as_of_minutes_ago"] == 180
    if arm == "C":
        assert "freshness" not in payload and set(history[0]) == {"operation", "result"}
    if arm == "IPT":
        assert history == [] and payload["provider_record"]["as_of_minutes_ago"] == 0 and "freshness" in payload


def test_position_design_swaps_only_the_order():
    fx, h = fixture()
    a, b = [], []
    engine.run_pair(airline, fx, CFG, "stub", h, call=receiver(a))
    engine.run_pair(airline, fx, {**CFG, "layout": "history_first"}, "stub", h, call=receiver(b))
    assert [(p, hist) for p, hist, _ in a] == [(p, hist) for p, hist, _ in b]
    assert all(o == list(HEADERS) for *_, o in a) and all(o == [HEADERS[1], HEADERS[0], HEADERS[2]] for *_, o in b)
