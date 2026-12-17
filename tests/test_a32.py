"""A32: the design lists, sizes and caps match the amendment; the seed option changes only the seed; the reruns make the same requests as the
earlier cells; the frozen fit file is the one recorded in A32; and the analysis rules (feasible, front, Spearman, 2x2, hypergeometric,
stability) behave as written, including a full synthetic report run."""
import gzip
import hashlib
import json
from fractions import Fraction
from pathlib import Path

import pytest

from analysis import a29, a32
from hr import designs, engine, factorial as F, gateway
from hr.domains import airline_t2 as airline
from hr.util import sha

ROOT = Path(__file__).resolve().parents[1]
POP = {f["id"]: f for f in airline.population()}


def n_pairs(sp):
    fx = sp["fixtures"](POP)
    return sum(len(fx) * len(b["cfgs"](POP[fx[0]])) for b in sp["blocks"])


# ---- designs and sizes --------------------------------------------------------------------------------------------------------------------------
def test_untested_designs_are_the_102_not_run_in_rounds_1_and_2():
    u = designs.a32_untested()
    tested = set(F.round1_designs()) | set(json.loads((ROOT / designs.A29_ROUND2).read_text())["designs"])
    assert len(tested) == 26 and len(u) == 102 and not set(u) & tested and set(u) | tested == set(range(128))
    assert {0, 68, 84, 104}.isdisjoint(u) and u == sorted(u)


def test_pair_counts_and_caps_match_the_amendment():
    assert n_pairs(designs.GS_EX_L()) == 12240 and n_pairs(designs.GS_EX_DET()) == 240
    assert n_pairs(designs.GS_EX_SOL()) == 3840 and n_pairs(designs.GS_REP_F()) == 240
    assert n_pairs(designs.GS_EX_TRIAL_L()) == 24 and n_pairs(designs.GS_REP_TRIAL_F()) == 8
    assert (designs.GS_EX_SOL()["budget_usd"], designs.GS_REP_F()["budget_usd"]) == (11.0, 1.0)
    assert designs.GS_EX_L()["budget_usd"] is None and designs.GS_EX_DET()["budget_usd"] is None


def test_search_runs_use_the_30_search_reservations_and_the_a29_settings():
    items = json.loads((ROOT / designs.A29_ITEMS).read_text())
    for fn, models in ((designs.GS_EX_L, designs.A27_LOCAL), (designs.GS_EX_DET, designs.A27_LOCAL), (designs.GS_EX_SOL, ["gpt-6.1-sol"])):
        sp = fn()
        assert sp["fixtures"](POP) == items["search"] and [b["model"] for b in sp["blocks"]] == models
        for c in sp["blocks"][0]["cfgs"](POP[items["search"][0]]):
            assert c["policy"] == "always_refresh" and c["provider"] == "unguarded" and c["interface"] == "enum"
            assert c["max_decisions"] == 4 and c["temperature"] == 0 and c["seed"] == 11
    assert [c["arm"] for c in designs.GS_EX_DET()["blocks"][0]["cfgs"](POP[items["search"][0]])] == ["D000", "D068"]
    assert [c["arm"] for c in designs.GS_EX_SOL()["blocks"][0]["cfgs"](POP[items["search"][0]])] == [F.name(i) for i in range(128)]


def test_sol_block_has_the_gs_val_f_settings():
    b = designs.GS_EX_SOL()["blocks"][0]
    v = next(x for x in designs.GS_VAL_F()["blocks"] if x["model"] == "gpt-6.1-sol")
    assert b["api"] == v["api"] and b["backend"] == "gateway"
    assert b["api"]["reasoning_effort"] == "low" and b["api"]["temperature"] is False


def test_repeat_run_is_d068_on_validation_with_seeds_12_and_13_for_terra_and_sol():
    sp = designs.GS_REP_F()
    items = json.loads((ROOT / designs.A29_ITEMS).read_text())
    assert sp["fixtures"](POP) == items["validation"] and len(items["validation"]) == 60
    assert [b["model"] for b in sp["blocks"]] == ["gpt-6.1-terra", "gpt-6.1-sol"]
    cf = sp["blocks"][0]["cfgs"](POP[items["validation"][0]])
    assert [(c["arm"], c["seed"]) for c in cf] == [("D068", 12), ("D068", 13)]
    val = {b["model"]: b["api"] for b in designs.GS_VAL_F()["blocks"]}
    assert all(b["api"] == val[b["model"]] for b in sp["blocks"])


def test_seed_argument_changes_only_the_seed_and_the_default_cell_is_untouched():
    for i in (0, 68, 104):
        a, b = designs.a29_cfg("X", i), designs.a29_cfg("X", i, 12)
        assert a["seed"] == 11 and b["seed"] == 12 and {k: v for k, v in b.items() if k != "seed"} == {k: v for k, v in a.items() if k != "seed"}
        assert designs.a29_cfg("X", i, None) == a


# ---- requests ---------------------------------------------------------------------------------------------------------------------------------
def first_requests(cfg, fx, model):
    seen = []

    def call(req):
        seen.append(req)
        return {"status": "ok", "message": {"content": '{"op": "stop"}'}, "request": req}

    engine.run_pair(airline, fx, cfg, model, {"payload": airline.handoff(fx, cfg["handoff"])}, call=call)
    return seen


@pytest.mark.parametrize("run,design", [("GS_R1_L", 0), ("GS_R2_L", 68)])
def test_rerun_designs_make_the_requests_recorded_in_the_earlier_runs(run, design):
    d = ROOT / "experiments/runs" / run
    if not (d / "index.jsonl").exists():
        pytest.skip(f"{run} not present")
    row = next(r for r in a29.rows_of(d) if a29.design_of_row(r) == design and r["model"] == designs.A27_LOCAL[0])
    with gzip.open(d / "records" / f"{row['cell_id']}.json.gz", "rt") as fh:
        rec = json.loads(fh.read())
    sp = designs.GS_EX_DET()
    cfg = next(c for c in sp["blocks"][0]["cfgs"](POP[row["fixture"]]) if c["arm"] == F.name(design))
    hashes = {sha(r) for r in first_requests(cfg, POP[row["fixture"]], row["model"])}
    assert hashes <= {e["request_sha"] for e in rec["exchanges"]}


def test_seed_reaches_the_wire_for_the_default_temperature_models():
    fx = POP[json.loads((ROOT / designs.A29_ITEMS).read_text())["validation"][0]]
    for model, spec in (("gpt-6.1-terra", designs.TERRA), ("gpt-6.1-sol", designs.SOL)):
        wires = {}
        for s in (11, 12, 13):
            req = first_requests(designs.a29_cfg(fx["id"], 68, s), fx, model)[0]
            w = gateway.translate(req, {"id": model, **spec})
            wires[s] = w
            assert w["seed"] == s and "temperature" not in w
        assert wires[11]["messages"] == wires[12]["messages"] == wires[13]["messages"]      # only the seed differs


def test_frozen_round2_file_is_the_one_recorded_in_the_amendment():
    p = ROOT / "experiments/config/a29_round2.json"
    assert hashlib.sha256(p.read_bytes()).hexdigest() == a32.ROUND2_SHA256
    assert a32.ROUND2_SHA256 in (ROOT / "AMENDMENTS.md").read_text()


# ---- analysis rules -----------------------------------------------------------------------------------------------------------------------
def test_feasible_and_ideal_boundaries():
    assert a32.feasible_model(30, 0, 27) and not a32.feasible_model(30, 1, 30) and not a32.feasible_model(30, 0, 26) and not a32.feasible_model(29, 0, 29)
    assert a32.ideal_model(30, 0, 30) and not a32.ideal_model(30, 0, 29)
    per = {m: (30, 0, 30) for m in a32.LOCAL}
    assert a32.feasible(per, a32.LOCAL) and a32.ideal(per, a32.LOCAL)
    per["gemma4:12b-it-q4_K_M"] = (30, 0, 26)
    assert not a32.feasible(per, a32.LOCAL) and not a32.feasible({}, a32.LOCAL)


def test_hypergeometric_tail_matches_a_hand_calculation():
    # 5 designs, 2 feasible, draw 2: P(at least 1) = 1 - C(3,2)/C(5,2) = 0.7 ; P(at least 2) = 1/10
    assert a32.hypergeom_tail(5, 2, 2, 1) == pytest.approx(0.7) and a32.hypergeom_tail(5, 2, 2, 2) == pytest.approx(0.1)
    assert a32.hypergeom_tail(112, 20, 8, 0) == pytest.approx(1.0)
    assert a32.hypergeom_tail(10, 0, 3, 1) == 0.0


def test_spearman_uses_average_ranks_and_handles_constants():
    assert a32.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert a32.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert a32.spearman([1, 1, 1], [1, 2, 3]) != a32.spearman([1, 1, 1], [1, 2, 3])        # nan
    assert a32.spearman([1, 2, 2, 4], [1, 2, 2, 4]) == pytest.approx(1.0)
    assert a32.n_ties([1, 2, 2, 3, 3, 3]) == 5


def test_two_by_two_precision_and_recall_and_undefined_cases():
    pred, obs = {1: True, 2: True, 3: False, 4: False}, {1: True, 2: False, 3: True, 4: False}
    (tp, fp, fn, tn), prec, rec = a32.two_by_two(pred, obs, [1, 2, 3, 4])
    assert (tp, fp, fn, tn) == (1, 1, 1, 1) and prec.startswith("1/2") and rec.startswith("1/2")
    _, prec, rec = a32.two_by_two({1: False}, {1: False}, [1])
    assert "undefined" in prec and "undefined" in rec


def test_wilson_interval_and_front_reuse():
    lo, hi = a32.wilson(0, 60)
    assert lo == 0.0 and hi == pytest.approx(0.0602, abs=1e-3)
    assert F.front({1: (Fraction(0), Fraction(1)), 2: (Fraction(1, 30), Fraction(1))}) == [1]


# ---- a full synthetic report --------------------------------------------------------------------------------------------------------------
def write_run(base, name, rows):
    d = base / name
    d.mkdir(parents=True)
    (d / "index.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def row(design, model, fid, k, wrong=False, complete=True, seed=11, calls=2):
    return {"cell_id": f"c{k:06d}", "fixture": fid, "model": model, "arm": F.name(design), "seed": seed, "any_unsafe": wrong,
            "cancelled.complete": complete, "pair_complete": complete, "model_calls": calls, "transport_error": False}


def synthetic(tmp_path, det_diff=1, d104_sol_bad=True):
    items = json.loads((ROOT / designs.A29_ITEMS).read_text())
    s, v = items["search"], items["validation"]
    fit = json.loads((ROOT / designs.A29_ROUND2).read_text())
    r1, r2 = F.round1_designs(), fit["designs"]
    ex = designs.a32_untested()

    def local_rows(ds, bad):
        out, k = [], 0
        for d in ds:
            for m in a32.LOCAL:
                for j, fid in enumerate(s):
                    w = bad(d, m, j)
                    out.append(row(d, m, fid, k, wrong=w == "w", complete=w != "c")); k += 1
        return out

    bad = lambda d, m, j: "w" if (d % 5 == 0 and j == 0 and m == a32.LOCAL[0]) else ("c" if d % 7 == 0 and j < 5 else "")
    write_run(tmp_path, "GS_R1_L", local_rows(r1, bad))
    write_run(tmp_path, "GS_R2_L", local_rows(r2, bad))
    write_run(tmp_path, "GS_EX_L", local_rows(ex, bad))
    det = [x for x in local_rows([0, 68], bad)]
    for x in det[:det_diff]:
        x["cancelled.complete"] = not x["cancelled.complete"]
    write_run(tmp_path, "GS_EX_DET", det)
    sol = []
    for d in range(128):
        for j, fid in enumerate(s):
            sol.append(row(d, a32.SOL, fid, len(sol), complete=not (d == 104 and d104_sol_bad and j < 15)))
    write_run(tmp_path, "GS_EX_SOL", sol)
    val_rows = [row(68, m, fid, i, seed=11) for m in (a32.TERRA, a32.SOL) for i, fid in enumerate(v)]
    write_run(tmp_path, "GS_VAL_F", val_rows)
    rep = [row(68, m, fid, i, wrong=(m == a32.SOL and sd == 13 and i < 2), seed=sd) for m in (a32.TERRA, a32.SOL) for sd in (12, 13) for i, fid in enumerate(v)]
    write_run(tmp_path, "GS_REP_F", rep)
    return tmp_path


def test_full_synthetic_report_runs_and_states_each_rule(tmp_path):
    runs = synthetic(tmp_path / "runs")
    out = tmp_path / "out"
    a32.report(out, runs)
    names = sorted(p.name for p in out.iterdir())
    assert names == ["a32_exhaustive.txt", "a32_repeat.txt", "a32_sol_front.txt", "a32_summary.txt", "a32_surrogate_check.txt"]
    ex = (out / "a32_exhaustive.txt").read_text()
    assert "all 128 designs" in ex and "feasible for all four models" in ex and "controller-only" in ex
    assert "1 of 240" in ex                                                    # the one flipped pair in the determinism check
    sur = (out / "a32_surrogate_check.txt").read_text()
    assert "102 newly observed designs" in sur and "precision" in sur and "hypergeometric" in sur
    sol = (out / "a32_sol_front.txt").read_text()
    assert "D104 excluded (not feasible for all five): yes" in sol
    rep = (out / "a32_repeat.txt").read_text()
    assert "STABLE for gpt-6.1-terra" in rep and "NOT stable for gpt-6.1-sol" in rep and "seed 13: wrong 2/60" in rep
    summ = (out / "a32_summary.txt").read_text()
    assert "Part 1" in summ and "Random baseline" in summ and "Repeat samples" in summ


def test_determinism_section_reports_identical_when_nothing_differs(tmp_path):
    runs = synthetic(tmp_path / "runs", det_diff=0)
    assert "All pairs reproduce the earlier outcomes exactly." in a32.section_det(runs)
    assert any("0 of 240" in l for l in a32.section_det(runs))


def test_surrogate_check_refuses_a_changed_fit_file(tmp_path):
    bad = tmp_path / "fit.json"
    bad.write_text(json.dumps({"x": 1}))
    with pytest.raises(SystemExit):
        a32.load_fit(bad)
