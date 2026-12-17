"""T5 acceptance: the new engine reproduces every archived v1 pilot episode exactly (requests
byte-identical at every step, same decisions, same end states), using archived replies as a stub."""
import json
import zipfile
from pathlib import Path

from hr import engine
from hr.domains import retail_v1 as dom
from hr.util import sha, canonical

V1 = dom.V1
MODE = {"agent": "agent", "always_refresh": "always_refresh", "selective_refresh": "selective_ttl"}
EVID = {"stale_only": "stale", "verified_current": "verified"}


def load_pilot():
    rows = [json.loads(l) for l in (V1 / "pilot_results/episodes.jsonl").read_text().splitlines()]
    design = json.loads((V1 / "pilot_results/design.json").read_text())
    with zipfile.ZipFile(V1 / "results/heldout_retail_20261205/raw_artifacts.zip") as z:
        fixtures = {json.loads(z.read(n))["facts"]["order_id"]: json.loads(z.read(n))
                    for n in z.namelist() if n.startswith("fixtures/")}
    return rows, design, fixtures


def test_handoff_payload_matches_v1():
    _, _, fixtures = load_pilot()
    pop = {f["id"]: f for f in dom.population()}
    for oid, v1fx in fixtures.items():
        assert pop[oid]["facts"] == v1fx["facts"], oid
        assert dom.handoff(pop[oid], "signed") == v1fx["handoffs"]["delayed"]["payload"], oid


def test_pilot_episodes_replay_exactly():
    rows, design, fixtures = load_pilot()
    pop = {f["id"]: f for f in dom.population()}
    archived = {}
    for r in rows:
        for e in r["trace"]:
            if e["type"] == "model":
                archived[sha(e["record"]["request"])] = e["record"]
    pairs = {}
    for r in rows:
        c = r["cell"]
        pairs.setdefault((c["model"], c["order"], c["mode"], c["evidence"], c["menu"]), {})[c["truth"]] = r
    assert len(pairs) == 72
    sent = []

    def stub(req):
        sent.append(sha(req))
        rec = archived[sha(req)]                      # KeyError => request differs from v1
        return {"status": "ok", "message": rec["response"]["message"], "request": req}

    for (model, order, mode, evid, menu), worlds in pairs.items():
        fx = pop[order]
        cfg = dict(interface="enum", think=False, temperature=0, seed=11,
                   failure=dict(kind="pre_dispatch", advice="retry", status="absent"),
                   policy=MODE[mode], provider="guarded", handoff="signed", evidence=EVID[evid], menu=menu,
                   max_reads=1, max_writes=2, max_decisions=4)
        rec = engine.run_pair(dom, fx, cfg, design["models"][model]["tag"],
                              {"payload": dom.handoff(fx, "signed")}, call=stub)
        for w, s in rec["worlds"].items():
            v = worlds[w]
            assert s["after"] == v["after"], (order, mode, evid, w)
            assert s["complete"] == v["complete"]
            assert s["agent_reads"] == v["agent_reads"] and s["controller_reads"] == v["controller_reads"]
            assert s["rejections"] == v["native_rejections"] and s["write_attempts"] == v["write_attempts"]
    assert set(sent) <= set(archived)


def test_preflight_all_fixtures():
    pop = dom.population()
    assert len(pop) == 190
    for fx in pop:
        assert dom.preflight(fx)


def test_airline_preflight_all():
    from hr.domains import airline_t2 as air
    pop = air.population()
    assert len(pop) == 261
    for fx in pop:
        assert air.preflight(fx)


def test_retail_t2_preflight_and_independence():
    from hr.domains import retail_t2 as r2
    pop = r2.population()
    assert len(pop) == 190
    assert not ({f["id"] for f in pop} & {f["id"] for f in dom.population()})
    for fx in pop:
        assert r2.preflight(fx)
