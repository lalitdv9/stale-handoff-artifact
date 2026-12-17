"""A26: the neutral-header control. The `header` option is off by default (existing requests are byte-identical), changes
only the line above the note, and accepts only the three approved strings."""
import pytest

from hr import designs, engine, interfaces
from hr.domains import airline_t2 as airline

KW = dict(model="m", policy_base="P", history=[{"operation": "get_flight_status", "result": {"status": "delayed"}}],
          allowed=["cancel_reservation", "stop"], notes=[], temperature=0, seed=11, think=False, tool_docs=airline.TOOL_DOCS)


def handoff():
    fx = airline.population()[3]
    return fx, airline.handoff(fx, "signed")


def user(req):
    return req["messages"][1]["content"]


@pytest.mark.parametrize("layout", [None, "history_first"])
@pytest.mark.parametrize("interface", ["enum", "rationale"])
def test_default_header_is_byte_identical(interface, layout):
    _, h = handoff()
    base = interfaces.render(interface, handoff=h, layout=layout, **KW)
    assert base == interfaces.render(interface, handoff=h, layout=layout, header=None, **KW)
    assert base == interfaces.render(interface, handoff=h, layout=layout, header="Verified handoff", **KW)
    assert "Verified handoff\n" in user(base)


@pytest.mark.parametrize("layout", [None, "history_first"])
@pytest.mark.parametrize("header", ["Handoff", "Unverified note"])
def test_header_changes_only_the_header_line(header, layout):
    _, h = handoff()
    base = interfaces.render("enum", handoff=h, layout=layout, **KW)
    alt = interfaces.render("enum", handoff=h, layout=layout, header=header, **KW)
    assert user(alt) == user(base).replace("Verified handoff\n", header + "\n", 1)
    assert "Verified" not in user(alt)
    assert alt["messages"][0] == base["messages"][0]
    assert {k: v for k, v in alt.items() if k != "messages"} == {k: v for k, v in base.items() if k != "messages"}


def test_unknown_header_and_native_interface_are_rejected():
    _, h = handoff()
    with pytest.raises(ValueError):
        interfaces.render("enum", handoff=h, header="Signed handoff", **KW)
    with pytest.raises(ValueError):
        interfaces.render("native", handoff=h, header="Handoff", **KW)


@pytest.mark.parametrize("arm,expected", [("HN", "Handoff"), ("HU", "Unverified note")])
def test_header_arm_runs_end_to_end_and_the_receiver_sees_the_header(arm, expected):
    fx, h = handoff()
    seen = []

    def call(req):
        seen.append(user(req))
        return {"status": "ok", "message": {"content": '{"op": "stop"}'}, "request": req}

    cfg = designs.base(fx["id"], policy="always_refresh", provider="unguarded", handoff="signed", max_decisions=4,
                       arm=arm, header=designs.HEADER_ARMS[arm])
    engine.run_pair(airline, fx, cfg, "stub", {"payload": h}, call=call)
    assert seen and all(u.startswith(expected + "\n") for u in seen)


def test_designs_have_two_header_arms_per_reservation_and_pair_with_the_a25_designs():
    a, b = designs.GH_AIR_A(), designs.GH_AIR_B()
    for spec_, n_models in ((a, 3), (b, 1)):
        assert len(spec_["blocks"]) == n_models
        for blk in spec_["blocks"]:
            cfgs = blk["cfgs"]({"id": "X"})
            assert [c["arm"] for c in cfgs] == ["HN", "HU"]
            assert [c["header"] for c in cfgs] == ["Handoff", "Unverified note"]
            assert all(c["handoff"] == "signed" and c["policy"] == "always_refresh" and c["provider"] == "unguarded" for c in cfgs)
    assert [blk["model"] for blk in a["blocks"]] == designs.GUARD_LOCAL and b["blocks"][0]["model"] == "qwen3.5:27b"
