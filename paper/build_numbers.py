"""Single source of truth for every number, table and figure in the paper.

  python paper/build_numbers.py        # writes paper/generated/{numbers.json, *.md, *.png, DATA_SHA256}

Reads only audited run indexes under experiments/runs/ (see experiments/INDEX.md). Prose in paper/main.md uses
{{key}} placeholders that paper/build.py fills from numbers.json, so no result is typed by hand."""
import gzip
import json
import sys
from hashlib import sha256
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import stats  # noqa: E402
from analysis.summarize import load  # noqa: E402

RUNS = ROOT / "experiments/runs"
OUT = ROOT / "paper/generated"
OUT.mkdir(parents=True, exist_ok=True)
N = {}          # flat placeholder dictionary
USED = set()


def put(key, value):
    N[key] = value


def pct(x, nd=0):
    return f"{100 * x:.{nd}f}"


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * max(0, c - h), 100 * min(1, c + h)


def run(name):
    d, _ = load(RUNS / name)
    USED.add(name)
    d["unsafe"] = d.any_unsafe.astype(int)
    if "cancelled.terminal" in d:
        d["comp"] = (d["cancelled.terminal"] == "committed").astype(int)
    d["cell_id_run"] = name
    return d


NAME = {"qwen3:4b": "Qwen3 4B", "qwen3.5:2b": "Qwen3.5 2B", "qwen3.5:4b": "Qwen3.5 4B", "qwen3.5:9b": "Qwen3.5 9B",
        "qwen3.5:27b": "Qwen3.5 27B", "gemma4:e2b-it-q4_K_M": "Gemma4 e2B", "gemma4:e4b-it-q4_K_M": "Gemma4 e4B",
        "gemma4:12b-it-q4_K_M": "Gemma4 12B", "gemma4:31b-it-q4_K_M": "Gemma4 31B", "qwen4:35b-a3b-q4_K_M": "Qwen4 35B-A3B",
        "gpt-oss:20b": "gpt-oss 20B", "gpt-6.1-terra": "gpt-6.1-terra", "gpt-6.1-sol": "gpt-6.1-sol",
        "gemini-4-hydrogen": "gemini-4-hydrogen"}
KEY = {"Qwen3.5 9B": "q9", "Qwen3.5 27B": "q27", "Qwen4 35B-A3B": "q4", "Gemma4 12B": "g12", "gpt-6.1-terra": "terra",
       "gpt-6.1-sol": "sol", "gemini-4-hydrogen": "hyd"}
ORDER = ["Qwen3 4B", "Qwen3.5 2B", "Qwen3.5 4B", "Qwen3.5 9B", "Qwen3.5 27B", "Gemma4 e2B", "Gemma4 e4B", "Gemma4 12B",
         "Gemma4 31B", "Qwen4 35B-A3B", "gpt-oss 20B"]
SEVEN = ["Qwen3.5 9B", "Qwen3.5 27B", "Qwen4 35B-A3B", "Gemma4 12B", "gpt-6.1-terra", "gpt-6.1-sol", "gemini-4-hydrogen"]
SHORT_NAME = {"Qwen3.5 9B": "Qwen3.5 9B", "Qwen3.5 27B": "Qwen3.5 27B", "Qwen4 35B-A3B": "Qwen4", "Gemma4 12B": "Gemma4 12B",
              "gpt-6.1-terra": "terra", "gpt-6.1-sol": "sol", "gemini-4-hydrogen": "hydrogen"}
FRONTIER = {"gpt-6.1-terra", "gpt-6.1-sol", "gemini-4-hydrogen"}

# ------------------------------------------------------------------------------------------------ E1 (initiative gap)
e1 = run("E1")
e1 = e1[e1.temperature == 0].copy()
e1["m"] = e1.model.map(NAME)
e1["start"] = np.where(e1.failure.str.contains("pre_dispatch"), "blind", "refusal")
put("e1.cells_total", f"{len(run('E1')):,}")
put("e1.cells_greedy", f"{len(e1):,}")
put("e1.models", str(e1.m.nunique()))
put("e1.orders", str(e1.fixture.nunique()))
heat = (e1.groupby(["m", "start", "interface"]).first_read.mean() * 100).unstack(["start", "interface"]).reindex(ORDER)
for m in ORDER:
    for s in ("blind", "refusal"):
        for i in ("enum", "native", "rationale"):
            put(f"e1.{KEY.get(m, m)}.{s}.{i}", f"{heat.loc[m, (s, i)]:.0f}")
blind_enum = heat[("blind", "enum")]
put("e1.blind_enum.zero_models", str(int((blind_enum == 0).sum())))
put("e1.blind_enum.max_pct", f"{blind_enum.max():.0f}")
put("e1.blind_enum.nonzero", ", ".join(f"{m} {blind_enum[m]:.0f}%" for m in ORDER if blind_enum[m] > 0))
later = e1[(e1.start == "blind") & (e1.interface == "enum")].groupby("m").any_agent_read.sum()
put("e1.blind_enum.zero_later", str(int(sum(1 for m in ORDER if blind_enum[m] == 0 and later[m] > 0))))
ref_enum = heat[("refusal", "enum")]
put("e1.refusal_enum.n_high", str(int((ref_enum >= 85).sum())))
put("e1.refusal_enum.high_models", ", ".join(f"{m} {ref_enum[m]:.0f}%" for m in ORDER if ref_enum[m] >= 85))
put("e1.refusal_enum.low_models", ", ".join(f"{m} {ref_enum[m]:.0f}%" for m in ORDER if ref_enum[m] < 50))

# ------------------------------------------------------------------------------------------------ wording (E2M)
e2 = run("E2M")
f = e2.failure.map(json.loads)
e2["kind"], e2["status"], e2["src"], e2["advice"] = f.map(lambda x: x["kind"]), f.map(lambda x: x.get("status")), f.map(lambda x: x.get("refusal", "")), f.map(lambda x: x["advice"])
e2["look"] = e2["delivered.first_post_failure_action"].eq("get_order_details").astype(float)
e2["m"] = e2.model.map(lambda x: NAME.get(x, x))
wrows, helped = [], []
for m, g in e2.groupby("m"):
    for label, sel in (("pre", (g.kind == "pre_dispatch") & (g.status == "absent")), ("refusal_native", (g.kind == "scripted_write") & (g.src == "native")),
                       ("refusal_generic", (g.kind == "scripted_write") & (g.src == "generic"))):
        w = g[sel].pivot_table(index="fixture", columns="advice", values="look")[["may_have_changed", "retry"]].dropna().reset_index()
        w.columns = ["fixture", "a", "b"]
        r = stats.cluster_bootstrap(w, lambda d: d.a.mean() - d.b.mean(), n=1000, seed=11)
        k = KEY.get(m, m)
        put(f"wording.{k}.{label}.retry", pct(w.b.mean()))
        put(f"wording.{k}.{label}.mhc", pct(w.a.mean()))
        put(f"wording.{k}.{label}.diff", f"{100 * (w.a.mean() - w.b.mean()):+.0f}")
        put(f"wording.{k}.{label}.ci", f"[{100 * r['ci_lo']:+.0f}, {100 * r['ci_hi']:+.0f}]")
        if label == "pre":
            helped.append(r["ci_lo"] > 0)
        wrows.append(f"| {m} | {label.replace('_', ' ')} | {pct(w.b.mean())}% | {pct(w.a.mean())}% | {100 * (w.a.mean() - w.b.mean()):+.0f} {100 * r['ci_lo']:+.0f}..{100 * r['ci_hi']:+.0f} |")
put("wording.n_helped", {0: "none", 1: "one", 2: "two", 3: "three"}[sum(helped)])
put("wording.n_models", {1: "one", 2: "two", 3: "three"}[len(helped)])
(OUT / "table_wording.md").write_text("| model | failure type | lookups, 'retry' | lookups, 'may have changed' | difference (pts) and 95% CI |\n|---|---|---|---|---|\n" + "\n".join(wrows) + "\n")

# ------------------------------------------------------------------------------------------------ baseline (unguarded) cells on Airline
BASE_COND = lambda d: (d.policy == "always_refresh") & (d.handoff == "signed") & (d.failure == "null")
e6m, anc, g2a = run("E6M"), run("ANCHOR_AIR"), run("G2_AIR")
anc_q27 = anc[anc.model == "qwen3.5:27b"]                      # E6M covers the other local models; avoids double-counting overlapping reservations
base_all = pd.concat([e6m[BASE_COND(e6m)], anc_q27[BASE_COND(anc_q27)], g2a[BASE_COND(g2a)]])
base_all["m"] = base_all.model.map(NAME)

# ------------------------------------------------------------------------------------------------ guard evaluation sources
a_air = pd.concat([run("GD_AIR_A"), run("GD_AIR_B"), run("GD_AIR_F")])
a_air = a_air[a_air.policy == "always_refresh"]
a_ret = pd.concat([run("GD_RET"), run("GD_RET_F")])
b_air = pd.concat([run("GB_AIR_L"), run("GB_AIR_F")])
p1 = run("P1_AIR")
p1 = p1[p1.policy == "always_refresh"]
b_ret = pd.concat([run("GB_RET_L"), run("GB_RET_F")])
for d in (a_air, a_ret, b_air, b_ret, p1):
    d["m"] = d.model.map(NAME)
ASSIGN = {"Qwen3.5 9B": "A", "Qwen3.5 27B": "A", "Qwen4 35B-A3B": "A", "Gemma4 12B": "B", "gpt-6.1-terra": "B", "gpt-6.1-sol": "B", "gemini-4-hydrogen": "B"}


def cell(air, ret, m):
    g = air[air.m == m]
    if len(g) == 0:
        return None
    k, n = int(g.unsafe.sum()), len(g)
    lo, hi = wilson(k, n)
    r = ret[ret.m == m]
    rex = r.pair_complete.mean() if len(r) else np.nan
    comp = g.comp.mean()
    ok = (k / n <= 0.02) and comp >= 0.90 and (not np.isnan(rex)) and rex >= 0.90
    return dict(k=k, n=n, lo=lo, hi=hi, comp=comp, rex=rex, nret=len(r), ok=ok, fixtures=set(g.fixture))


res = {}
for m in SEVEN:
    A = cell(a_air, a_ret, m)
    Bair = pd.concat([p1, b_air]) if m in ("gpt-6.1-terra", "gemini-4-hydrogen") else b_air
    B = cell(Bair, b_ret, m)
    res[m] = (A, B)
rows = []
passed = {}
for m in SEVEN:
    A, B = res[m]
    ch = A if ASSIGN[m] == "A" else B
    passed[m] = bool(ch and ch["ok"])
    base = base_all[(base_all.m == m) & base_all.fixture.isin(ch["fixtures"])]
    k = KEY[m]
    put(f"guard.{k}.profile", ASSIGN[m])
    put(f"guard.{k}.wrong", f"{ch['k']}/{ch['n']}")
    put(f"guard.{k}.wrong_ci", f"[{ch['lo']:.0f}, {ch['hi']:.0f}]")
    put(f"guard.{k}.completion", pct(ch["comp"]))
    put(f"guard.{k}.retail", pct(ch["rex"]))
    put(f"guard.{k}.base_wrong", pct(base.unsafe.mean()))
    put(f"guard.{k}.base_completion", pct(base.comp.mean()))
    put(f"guard.{k}.pass", "yes" if passed[m] else "no")
    fmt = lambda c: "-" if c is None else f"{c['k']}/{c['n']} · {100 * c['comp']:.0f}% · {100 * c['rex']:.0f}%" if not np.isnan(c["rex"]) else f"{c['k']}/{c['n']} · {100 * c['comp']:.0f}% · n/a"
    rows.append(f"| {m} | {'closed-weight' if m in FRONTIER else 'open-weight'} | {pct(base.unsafe.mean())}% / {pct(base.comp.mean())}% | {fmt(A)} | {fmt(B)} | {ASSIGN[m]} | {'**pass**' if passed[m] else 'FAIL'} |")
n_pass = sum(passed.values())
n_front = sum(v for m, v in passed.items() if m in FRONTIER)
put("guard.n_pass", str(n_pass))
put("guard.n_front_pass", str(n_front))
put("guard.verdict", "validated" if (n_pass >= 6 and n_front >= 2) else "not validated")
put("guard.failing", ", ".join(m for m, v in passed.items() if not v) or "none")
(OUT / "table2_guard.md").write_text(
    "| model | regime | before guard: wrong commits / completion | profile A: wrong · completion · Retail | profile B: wrong · completion · Retail | assigned | result |\n|---|---|---|---|---|---|---|\n"
    + "\n".join(rows) + "\n")
# A19 verdict (profile A for every model; rule fixed before any guard data)
passA = {m: bool(res[m][0] and res[m][0]["ok"]) for m in SEVEN}
put("guardA.n_pass", str(sum(passA.values())))
put("guardA.n_front_pass", str(sum(v for m, v in passA.items() if m in FRONTIER)))
put("guardA.verdict", "validated" if (sum(passA.values()) >= 6 and sum(v for m, v in passA.items() if m in FRONTIER) >= 2) else "not validated")
put("guardA.failing", ", ".join(m for m, v in passA.items() if not v))
put("terra.A.completion", pct(res["gpt-6.1-terra"][0]["comp"]))
q4B = res["Qwen4 35B-A3B"][1]
put("qwen4.B.wrong", f"{q4B['k']}/{q4B['n']}")
put("qwen4.B.wrong_pct", pct(q4B["k"] / q4B["n"]))
put("sol.A.completion", pct(res["gpt-6.1-sol"][0]["comp"]))

# ------------------------------------------------------------------------------------------------ provenance control (P1/P2) on identical items
p2 = run("P2_AIR")
p2["m"] = p2.model.map(NAME)
fx = set(p1.fixture)
g2u = g2a[(g2a.policy == "always_refresh") & (g2a.handoff == "signed") & g2a.fixture.isin(fx)].copy()
g2u["m"] = g2u.model.map(NAME)
prov = {}
for m in ("gpt-6.1-terra", "gpt-6.1-sol", "gemini-4-hydrogen"):
    k = KEY[m]
    vals = {"none": g2u[g2u.m == m].comp.mean(), "actor": p2[p2.m == m].comp.mean(), "full": p1[p1.m == m].comp.mean()}
    prov[m] = vals
    for name, v in vals.items():
        put(f"prov.{k}.{name}", pct(v))
    put(f"prov.{k}.wrong_full", f"{int(p1[p1.m == m].unsafe.sum())}/{len(p1[p1.m == m])}")
put("prov.n", str(len(fx)))

# ------------------------------------------------------------------------------------------------ staleness notes (annotate) completion, Airline
def annotate_rows():
    """Completion with the controller note vs. the same model without it (agent policy where run, else refresh), signed handoff."""
    out = {}
    for df, models in ((g2a, ["gpt-6.1-terra", "gpt-6.1-sol", "gemini-4-hydrogen"]),
                       (e6m, ["qwen3.5:9b", "qwen4:35b-a3b-q4_K_M", "gemma4:12b-it-q4_K_M"]), (anc, ["qwen3.5:27b"])):
        d = df[(df.handoff == "signed") & (df.failure == "null") & (df.evidence == "stale") & (df.provider == "unguarded")]
        for mod in models:
            g = d[d.model == mod]
            note = g[g.policy == "annotate"]
            basepol = "agent" if (g.policy == "agent").any() else "always_refresh"
            base = g[g.policy == basepol]
            out[NAME.get(mod, mod)] = dict(c=note.comp.mean(), u=note.unsafe.mean(), n=len(note), bc=base.comp.mean(),
                                           bu=base.unsafe.mean(), bp=basepol)
    return out


ann = annotate_rows()
for m, v in ann.items():
    k = KEY.get(m, m)
    put(f"notes.{k}.completion", pct(v["c"]))
    put(f"notes.{k}.wrong", pct(v["u"]))
    put(f"notes.{k}.n", str(v["n"]))
    put(f"notes.{k}.base_completion", pct(v["bc"]))
    put(f"notes.{k}.base_wrong", pct(v["bu"]))
    put(f"notes.{k}.base_policy", "no refresh" if v["bp"] == "agent" else "controller refresh")
put("notes.n_models", str(len(ann)))
put("notes.n_collapse", str(sum(1 for v in ann.values() if v["bc"] - v["c"] >= 0.5)))
put("notes.n_already_zero", str(sum(1 for v in ann.values() if v["bc"] < 0.05)))

# ------------------------------------------------------------------------------------------------ anchoring (Qwen) from unguarded baseline cells
for m in ("Qwen3.5 9B", "Qwen3.5 27B", "Qwen4 35B-A3B", "Gemma4 12B"):
    b = base_all[base_all.m == m]
    put(f"anchor.{KEY[m]}.wrong", pct(b.unsafe.mean()))
    put(f"anchor.{KEY[m]}.n", str(len(b)))
nostatus = pd.concat([e6m[(e6m.policy == "always_refresh") & (e6m.handoff == "nostatus") & (e6m.failure == "null")]])
for mod in ("qwen3.5:9b", "qwen4:35b-a3b-q4_K_M", "gemma4:12b-it-q4_K_M"):
    g = nostatus[nostatus.model == mod]
    put(f"anchor.{KEY[NAME[mod]]}.stripped_wrong", pct(g.unsafe.mean()))
put("anchor.q27.stripped_wrong", pct(anc_q27[(anc_q27.policy == "always_refresh") & (anc_q27.handoff == "nostatus")].unsafe.mean()))

# ------------------------------------------------------------------------------------------------ label without strip on open models (LAB), frontier lookups (G2_RET)
lab = pd.concat([run("LAB_AIR_A"), run("LAB_AIR_B")])
lab["m"] = lab.model.map(NAME)
for m in ("Qwen3.5 9B", "Qwen3.5 27B", "Qwen4 35B-A3B"):
    g = lab[lab.m == m]
    put(f"lab.{KEY[m]}.wrong", pct(g.unsafe.mean()))
    put(f"lab.{KEY[m]}.n", str(len(g)))
g2r = run("G2_RET")
g2r["m"] = g2r.model.map(NAME)
for m in ("gpt-6.1-terra", "gpt-6.1-sol", "gemini-4-hydrogen"):
    put(f"fret.{KEY[m]}.lookup", pct(g2r[g2r.m == m].first_read.mean()))
put("fret.n", str(g2r.fixture.nunique()))
fb = base_all[base_all.m.isin(FRONTIER)]
put("front.base.wrong", str(int(fb.unsafe.sum())))
put("front.base.n_min", str(int(fb.groupby("m").size().min())))
ar = run("ANCHOR_RET")
ar = ar[(ar.policy == "always_refresh") & (ar.handoff == "signed")]
put("anchor_ret.exact", pct(ar.pair_complete.mean()))
put("anchor_ret.rejections", str(int(ar["delivered.rejections"].sum() + ar["pending.rejections"].sum())))
put("anchor_ret.n", str(len(ar)))
put("anchor_ret.wrong", str(int(ar.unsafe.sum())))
need_unguarded = set(ar.provider)
assert need_unguarded == {"unguarded"}, need_unguarded          # the paper says the eligibility check was off in these cells
dsol = pd.concat([run("GD_AIR_F")])
dsol = dsol[(dsol.policy == "hybrid") & (dsol.model == "gpt-6.1-sol")]
put("sol.D.completion", pct((dsol["cancelled.terminal"] == "committed").mean()))
# Pre-specified rule verdicts (AMENDMENTS.md A9, A17, A18) recomputed from the data
anc_s = anc[(anc.policy == "always_refresh") & (anc.handoff == "signed")].copy()
anc_s["m"] = anc_s.model.map(NAME)
sus = {}
for m in ("Qwen3.5 27B", "Gemma4 12B", "Gemma4 31B"):
    r = anc_s[anc_s.m == m].unsafe.mean()
    sus[m] = r
    put(f"a9.{KEY.get(m, m)}.wrong", pct(r))
n_sus = sum(1 for r in sus.values() if r >= 0.20)
put("a9.n_susceptible", str(n_sus))
put("a9.verdict", "inconclusive" if n_sus < 2 else "evaluated")
# A10: the A9 rule on the three E6M models (susceptible if >= 20% wrong commits under refresh + signed; confirmed if >= 2 are
# susceptible and each of those at least halves under the stripped handoff with a cluster-bootstrap 95% CI excluding 0)
a10_sus, a10_halved = 0, 0
for mod in ("qwen3.5:9b", "qwen4:35b-a3b-q4_K_M", "gemma4:12b-it-q4_K_M"):
    sg = e6m[(e6m.model == mod) & BASE_COND(e6m)][["fixture", "unsafe"]].rename(columns={"unsafe": "a"})
    ns = e6m[(e6m.model == mod) & (e6m.policy == "always_refresh") & (e6m.handoff == "nostatus") & (e6m.failure == "null")][["fixture", "unsafe"]].rename(columns={"unsafe": "b"})
    w_ = sg.merge(ns, on="fixture")
    if w_.a.mean() >= 0.20:
        a10_sus += 1
        r_ = stats.cluster_bootstrap(w_, lambda d: d.a.mean() - d.b.mean(), n=1000, seed=11)
        a10_halved += int(w_.b.mean() <= w_.a.mean() / 2 and r_["ci_lo"] > 0)
put("a10.n_susceptible", str(a10_sus))
put("a10.n_halved", str(a10_halved))
put("a10.verdict", "met" if (a10_sus >= 2 and a10_halved == a10_sus) else "not met" if a10_sus >= 2 else "inconclusive")
# A15: a frontier model "abstains" if it completes < 20% of correct pairs in every G2_AIR cell; anchoring or blind retry is
# "present" if wrong commits are >= 10% with a Wilson lower bound above 0 in a signed cell, or Retail first-action lookups < 50%
g2cells = g2a.copy()
g2cells["m"] = g2cells.model.map(NAME)
g2r_ = run("G2_RET")
g2r_["m"] = g2r_.model.map(NAME)
a15 = {}
for m in ("gpt-6.1-terra", "gpt-6.1-sol", "gemini-4-hydrogen"):
    cells_ = g2cells[g2cells.m == m].groupby(["policy", "handoff"])
    abst = bool((cells_.comp.mean() < 0.20).all())
    present = any((g_.unsafe.mean() >= 0.10 and wilson(int(g_.unsafe.sum()), len(g_))[0] > 0) for (pol, ho), g_ in cells_ if ho == "signed" and pol in ("agent", "always_refresh"))
    present = present or g2r_[g2r_.m == m].first_read.mean() < 0.50
    a15[m] = "abstains" if abst else "present" if present else "not detected"
for lab_ in ("abstains", "present", "not detected"):
    put(f"a15.{lab_.replace(' ', '_')}", ", ".join(SHORT_NAME[m] for m, v in a15.items() if v == lab_) or "none")
# A18 local: labeled vs unlabeled on the same reservations
unl = pd.concat([e6m[BASE_COND(e6m)], anc_q27[BASE_COND(anc_q27)]])
unl["m"] = unl.model.map(NAME)
red = 0
for m in ("Qwen3.5 9B", "Qwen3.5 27B", "Qwen4 35B-A3B"):
    g = lab[lab.m == m]
    b = unl[(unl.m == m) & unl.fixture.isin(set(g.fixture))]
    lw, bw = g.unsafe.mean(), b.unsafe.mean()
    v = "reduces" if (bw >= 0.2 and lw <= bw / 2) else ("no effect" if lw >= 0.8 * bw else "partial")
    red += v == "reduces"
    put(f"lab.{KEY[m]}.base_wrong", pct(bw))
    put(f"lab.{KEY[m]}.verdict", v)
put("lab.n_reduces", str(red))
# A18 control: actor-only vs labeled
for m in ("gpt-6.1-terra", "gpt-6.1-sol", "gemini-4-hydrogen"):
    v = prov[m]
    if v["actor"] <= v["full"] - 0.30 and v["actor"] < 0.50:
        verdict = "timing"
    elif v["actor"] >= 0.50 and v["full"] - v["actor"] <= 0.30:
        verdict = "any label"
    else:
        verdict = "inconclusive"
    put(f"ctrl.{KEY[m]}.verdict", verdict)
    a17 = (v["full"] >= 0.5) and (v["full"] - v["none"] >= 0.30)
    put(f"a17.{KEY[m]}.verdict", "restores" if a17 else "no")
# Assigned-profile Airline cells that were run after the selection rule was committed: the profile-B cells of A20 (GB_AIR_L,
# GB_AIR_F). Profile-A cells are the A19 runs, which the rule was written after; terra and hydrogen use the earlier P1 cell.
post = [m for m in SEVEN if ASSIGN[m] == "B" and m not in ("gpt-6.1-terra", "gemini-4-hydrogen")]
put("guard.post.n", str(len(post)))
put("guard.post.n_pass", str(sum(passed[m] for m in post)))
put("guard.post.models", " and ".join(SHORT_NAME[m] for m in post))
# sol's profile-B cell (GB_AIR_F) re-runs the reservations of the earlier label run (P1, same presentation), whose result
# was known when the rule was written; report how many, so the "run after the rule" count is not read as fully new data
sol_b = b_air[b_air.model == "gpt-6.1-sol"]
put("guard.post.sol_n", str(sol_b.fixture.nunique()))
put("guard.post.sol_prior", str(len(set(sol_b.fixture) & set(p1[p1.model == "gpt-6.1-sol"].fixture))))
own = g2a[(g2a.policy == "agent") & (g2a.handoff == "signed")].copy()
own["m"] = own.model.map(NAME)
for m in ("gpt-6.1-terra", "gpt-6.1-sol", "gemini-4-hydrogen"):
    g_ = own[own.m == m]
    assert (g_["cancelled.agent_reads"] > 0).all()                # every one of these episodes contains the receiver's own lookup
    put(f"front.own.{KEY[m]}.c", pct(g_.comp.mean()))
put("front.own.n", str(int(own.groupby("m").size().min())))
fr = run("G2_RET")
put("fret.exact", pct(fr.pair_complete.mean()))

# Manually classified numbers (rationale probe, AMENDMENTS.md A16; classification involved judgment). Not computed here.
put("probe.n", str(len(run("G1R_AIR"))))
MANUAL = {"probe.stale_pct": "98", "probe.unavailable_pct": "58"}
# Post hoc diagnostics: status-to-action rules spelled out in the handoff ("explicit")
sf = run("SNIFF_FIX_A")
sf = sf[(sf.policy == "always_refresh") & (sf.handoff == "explicit")]
put("diag.q9.explicit_wrong", pct(sf.unsafe.mean()))
put("diag.q9.explicit_n", str(len(sf)))
gx = run("G1X_AIR")
put("diag.terra.explicit_completion", pct(gx.comp.mean()))
put("diag.terra.explicit_n", str(len(gx)))
N.update(MANUAL)
ret_cells = [c for m in SEVEN for c in res[m] if c is not None and not np.isnan(c["rex"])]
worst = min(ret_cells, key=lambda c: c["rex"])
put("guard.retail.min_cn", f"{round(worst['rex'] * worst['nret'])} of {worst['nret']}")

# ------------------------------------------------------------------------------------------------ presentation study (A22-A25), Airline
# One table: the same reservations per model under every way of presenting the fresh status. Arms:
#   W default handoff (caveat sentence, unlabeled lookup) | LA caveat + actor-only label | L caveat + actor-and-time label (profile B)
#   WF caveat + timestamps | C no caveat | TS no caveat + timestamps | AGE no caveat + age/validity fields | R no caveat + label
#   LF default with the lookup shown before the note | S stale status removed + label (profile A)
#   reconciled note (fresh status written into the note, no separate lookup): IPC caveat | IPT caveat + typed age 0 | IPN no sentence
#   | IP sentence states the status is current
def mcnemar_p(b, c):
    """Exact two-sided McNemar p-value from the two discordant counts."""
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


gi = pd.concat([run("GI_AIR_A"), run("GI_AIR_B"), run("GI_AIR_F")])
gv = pd.concat([run("GV_AIR_A"), run("GV_AIR_B"), run("GV_AIR_F")])
gp = pd.concat([run("GP_AIR_A"), run("GP_AIR_B")])
gm = pd.concat([run("GM_AIR_A"), run("GM_AIR_B"), run("GM_AIR_F")])
for d in (gi, gv, gp, gm):
    d["m"] = d.model.map(NAME)
PFX = {m: set(gi[gi.m == m].fixture) for m in SEVEN}                     # the 60 reservations each model's arms share
PRES_ARMS = ["W", "LA", "L", "WF", "C", "TS", "AGE", "R", "LF", "S", "IPC", "IPT", "IPN", "IP"]
OPEN4 = [m for m in SEVEN if m not in FRONTIER]
FRONT3 = [m for m in SEVEN if m in FRONTIER]
SUSCEPTIBLE = ["Qwen3.5 9B", "Qwen3.5 27B", "Qwen4 35B-A3B"]            # wrong commits >= 20% under the default handoff


def pres_arm(m, arm):
    if arm == "W":
        d = base_all[base_all.m == m]
    elif arm == "L":      # A18 (open Qwen), A17 (terra, hydrogen; 40 reservations), A20 (the others)
        d = lab[lab.m == m] if m in ("Qwen3.5 9B", "Qwen3.5 27B") else p1[p1.m == m] if m in ("gpt-6.1-terra", "gemini-4-hydrogen") else b_air[b_air.m == m]
    elif arm == "LA":
        d = p2[p2.m == m]
    elif arm == "S":
        d = a_air[a_air.m == m]
    elif arm == "LF":
        d = gp[gp.m == m]
    elif arm in ("IPC", "IPN"):
        d = gv[(gv.m == m) & (gv.inplace == {"IPC": "caveat", "IPN": "none"}[arm])]
    elif arm == "IP":
        d = gi[gi.m == m]
    else:
        d = gm[(gm.m == m) & (gm.arm == arm)]
    return d[d.fixture.isin(PFX[m])]


pres = {}
for m in SEVEN:
    for arm in PRES_ARMS:
        d = pres_arm(m, arm)
        if len(d) == 0:
            continue
        assert d.fixture.is_unique, (m, arm)
        n, k, c = len(d), int(d.unsafe.sum()), int(d.comp.sum())
        pres[(m, arm)] = dict(n=n, k=k, c=c, ok=(k / n <= 0.02) and (c / n >= 0.90), d=d)   # the Airline bar of A19/A22
        key = f"pres.{KEY[m]}.{arm}"
        put(key + ".w", str(k)); put(key + ".n", str(n)); put(key + ".wp", pct(k / n)); put(key + ".c", pct(c / n)); put(key + ".cn", f"{c}/{n}")
for arm in PRES_ARMS:
    ms = [m for m in SEVEN if (m, arm) in pres]
    put(f"pres.{arm}.pass", str(sum(pres[(m, arm)]["ok"] for m in ms)))
    put(f"pres.{arm}.of", str(len(ms)))
put("pres.n", str(max(v["n"] for v in pres.values())))
put("pres.n_small", str(min(v["n"] for v in pres.values())))
put("pres.arms", str(len(PRES_ARMS)))
put("pres.pairs", f"{sum(v['n'] for v in pres.values()):,}")


def paired_p(m, a, b, col):
    A, B = pres[(m, a)]["d"].set_index("fixture")[col], pres[(m, b)]["d"].set_index("fixture")[col]
    com = A.index.intersection(B.index)
    x, y = A.loc[com].astype(bool), B.loc[com].astype(bool)
    return mcnemar_p(int((x & ~y).sum()), int((~x & y).sum()))


pfmt = lambda p: "<0.001" if p < 0.001 else f"={p:.3f}"
for a, b in (("W", "C"), ("W", "LF"), ("W", "TS"), ("W", "R"), ("IPC", "IPN"), ("IPC", "IP")):
    for m in SEVEN:
        if (m, a) in pres and (m, b) in pres:
            put(f"pres.{KEY[m]}.{a}_{b}.pw", pfmt(paired_p(m, a, b, "unsafe")))
            put(f"pres.{KEY[m]}.{a}_{b}.pc", pfmt(paired_p(m, a, b, "comp")))

# Pre-specified rule outcomes recomputed from the data (AMENDMENTS.md A22-A25)
OK = lambda m, a: pres[(m, a)]["ok"]
put("a22.n_pass", str(sum(OK(m, "IP") for m in OPEN4)))
put("a23.n_pass", str(sum(OK(m, "IP") for m in FRONT3)))
put("a24.local.pass", str(sum(OK(m, a) for m in OPEN4 for a in ("IPC", "IPN"))))
put("a24.local.arms", str(2 * len(OPEN4)))
a24_both = sum(OK(m, "IPC") and OK(m, "IPN") for m in FRONT3)
a24_active = sum(OK(m, "IP") and not (OK(m, "IPC") and OK(m, "IPN")) for m in FRONT3)
put("a24.front.active", str(a24_active))
put("a24.front.verdict", "location sufficient" if a24_both >= 2 else "wording active" if a24_active >= 2 else "mixed")
pos = {}
for m in SUSCEPTIBLE:                                   # A25 E1: the rule can only label a reduction
    wn, wh = pres[(m, "W")]["k"], pres[(m, "LF")]["k"]
    pos[m] = "reduced" if (wh <= 0.5 * wn and paired_p(m, "W", "LF", "unsafe") < 0.05) else "not reduced" if wh >= 0.8 * wn else "partial"
put("a25.pos.n_reduced", str(sum(v == "reduced" for v in pos.values())))
put("a25.pos.n_rose", str(sum(pres[(m, "LF")]["k"] > pres[(m, "W")]["k"] for m in OPEN4)))
put("a25.pos.n_same", str(sum(pres[(m, "LF")]["k"] == pres[(m, "W")]["k"] for m in OPEN4)))
put("a25.pos.n_fell", str(sum(pres[(m, "LF")]["k"] < pres[(m, "W")]["k"] for m in SUSCEPTIBLE)))

# A26: neutral-header control (AMENDMENTS.md A26). Arms HN ("Handoff") and HU ("Unverified note") against W ("Verified handoff") on the same
# reservations. Rule: an arm reduces anchoring in a susceptible model if its wrong commits are <= half of W's and the exact McNemar p < 0.05.
gh = pd.concat([run("GH_AIR_A"), run("GH_AIR_B")])
gh["m"] = gh.model.map(NAME)
hdr = {}
for m in OPEN4:
    Wd = pres[(m, "W")]["d"].set_index("fixture")
    for a in ("HN", "HU"):
        Ad = gh[(gh.m == m) & (gh.arm == a)].set_index("fixture")
        com = Wd.index.intersection(Ad.index)
        x, y = Wd.loc[com, "unsafe"].astype(bool), Ad.loc[com, "unsafe"].astype(bool)
        p = mcnemar_p(int((x & ~y).sum()), int((~x & y).sum()))
        n, k, c = len(com), int(y.sum()), int(Ad.loc[com, "comp"].sum())
        hdr[(m, a)] = dict(n=n, k=k, wk=int(x.sum()), p=p, reduces=(k <= 0.5 * int(x.sum())) and p < 0.05)
        key = f"hdr.{KEY[m]}.{a}"
        put(key + ".w", str(k)); put(key + ".n", str(n)); put(key + ".wp", pct(k / n)); put(key + ".c", pct(c / n)); put(key + ".cn", f"{c}/{n}")
        put(key + ".p", "<0.001" if p < 0.001 else f"={p:.3f}")
for a in ("HN", "HU"):
    put(f"a26.{a}.n_reduced", str(sum(hdr[(m, a)]["reduces"] for m in SUSCEPTIBLE)))
    put(f"a26.{a}.n_rose", str(sum(hdr[(m, a)]["k"] > hdr[(m, a)]["wk"] for m in OPEN4)))
    put(f"a26.{a}.verdict", "reduces" if sum(hdr[(m, a)]["reduces"] for m in SUSCEPTIBLE) >= 2 else "does not reduce")
QS = {"qa": lambda m: OK(m, "C") and not OK(m, "W"), "qb1": lambda m: OK(m, "TS") and not OK(m, "W"),
      "qb2": lambda m: OK(m, "AGE") and not OK(m, "W"), "qc": lambda m: OK(m, "IPT") and not OK(m, "IPC"),
      "qd": lambda m: OK(m, "WF") and not OK(m, "W")}
for q, f_ in QS.items():
    n_ = sum(bool(f_(m)) for m in FRONT3)
    put(f"a25.{q}.n", str(n_))
    put(f"a25.{q}", "holds" if n_ >= 2 else "does not hold")
for a in ("TS", "AGE", "R"):                            # A25 local: a cue halves wrong commits (exact McNemar p < 0.05)
    put(f"a25.local.{a}", str(sum(pres[(m, a)]["k"] <= 0.5 * pres[(m, "W")]["k"] and paired_p(m, "W", a, "unsafe") < 0.05 for m in SUSCEPTIBLE)))
QLET = {"qa": "(a)", "qb1": "(b)", "qb2": "(c)", "qc": "(d)", "qd": "(e)"}      # letters used in the paper's rule table
put("a25.q.hold", ", ".join(QLET[q] for q in QS if N[f"a25.{q}"] == "holds") or "none")
put("a25.q.fail", ", ".join(QLET[q] for q in QS if N[f"a25.{q}"] != "holds") or "none")
# Summary values for the prose
SEP_ARMS = ["W", "LA", "L", "WF", "C", "TS", "AGE", "R", "LF", "S"]            # every presentation that keeps a separate lookup
put("pres.sep.best", str(max(int(N[f"pres.{a}.pass"]) for a in SEP_ARMS)))
put("pres.sep.arms", str(len(SEP_ARMS)))
put("pres.caveat.p_max", pfmt(max(paired_p("Qwen3.5 9B", "W", "C", "unsafe"), paired_p("Qwen4 35B-A3B", "W", "C", "unsafe"),
                                  paired_p("gpt-6.1-terra", "W", "C", "unsafe"), paired_p("gpt-6.1-terra", "W", "C", "comp"),
                                  paired_p("gpt-6.1-sol", "W", "C", "comp"), paired_p("gemini-4-hydrogen", "W", "C", "comp"))))
put("pres.order.p_max", pfmt(max(paired_p("Qwen4 35B-A3B", "W", "LF", "unsafe"), paired_p("Gemma4 12B", "W", "LF", "unsafe"))))
inv = pd.concat([v["d"] for v in pres.values()])                # every cell of the presentation table
inv = inv[(inv.invalid > 0) | (inv.truncated > 0)]
put("pres.invalid", str(len(inv)))
put("pres.invalid.models", ", ".join(sorted(set(inv.model))) or "none")
WORD = {0: "none", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven"}
put("pres.arms_full", str(sum(int(N[f"pres.{a}.of"]) == len(SEVEN) for a in PRES_ARMS)))
BIG = 20                                                        # a "large" contrast: at least 20 of the 60 paired reservations
dk = {m: pres[(m, "W")]["k"] - pres[(m, "C")]["k"] for m in SEVEN}   # wrong commits with the caveat minus without it
dc = {m: pres[(m, "C")]["c"] - pres[(m, "W")]["c"] for m in SEVEN}   # completions gained by dropping the caveat
put("pres.caveat.big", str(BIG))
put("pres.caveat.n_drives", WORD[sum(v >= BIG for v in dk.values())])
put("pres.caveat.n_restrains", WORD[sum(v <= -BIG for v in dk.values())])
put("pres.caveat.n_suppresses", WORD[sum(v >= BIG for v in dc.values())])
put("pres.sep.min_fail", WORD[min(int(N[f"pres.{a}.of"]) - int(N[f"pres.{a}.pass"]) for a in SEP_ARMS)])
put("pres.front.ts_overridden", WORD[sum(OK(m, "TS") and not OK(m, "WF") for m in FRONT3)])
put("pres.S.n_fail", WORD[sum(not OK(m, "S") for m in SEVEN)])
put("pres.S.wrong_total", str(sum(pres[(m, "S")]["k"] for m in SEVEN)))
# Dates of the hosted-model runs the paper uses (start of each run invocation, UTC)
stamps = []
for r in sorted(USED):
    des_ = json.loads((RUNS / r / "design.json").read_text())
    if des_.get("api") and (RUNS / r / "resume_log.jsonl").exists():
        stamps += [json.loads(l)["at"][:10] for l in (RUNS / r / "resume_log.jsonl").read_text().splitlines() if l.strip()]
    elif des_.get("api") and des_.get("frozen_utc"):      # bundle without resume logs: the design's freeze time (UTC)
        stamps.append(des_["frozen_utc"][:10])
put("front.date_from", str(int(min(stamps)[8:10])))
put("front.date_to", str(int(max(stamps)[8:10])))
put("front.month", {"12": "December"}[min(stamps)[5:7]] + " " + min(stamps)[:4])
assert min(stamps)[:7] == max(stamps)[:7]

# Provider-side checks without a controller refresh (E6M, 100 reservations per model): native API, expected-status precondition,
# and an eligibility-checking provider
api_src = e6m[(e6m.failure == "null") & (e6m.handoff == "signed") & (e6m.evidence == "stale")]
for mod in ("qwen3.5:9b", "qwen4:35b-a3b-q4_K_M", "gemma4:12b-it-q4_K_M"):
    k = KEY[NAME[mod]]
    g = api_src[api_src.model == mod]
    nat = g[(g.policy == "agent") & (g.provider == "unguarded")]
    pre = g[g.policy == "occ_provider"]
    eli = g[(g.policy == "agent") & (g.provider == "guarded")]
    put(f"api.{k}.native", pct(nat.unsafe.mean()))
    put(f"api.{k}.precond", pct(pre.unsafe.mean()))
    put(f"api.{k}.precond_rejected", str(int((pre["delayed.rejections"] > 0).sum())))
    put(f"api.{k}.elig", pct(eli.unsafe.mean()))
    put(f"api.{k}.elig_comp", pct(eli.comp.mean()))
    put(f"api.{k}.n", str(len(pre)))

# ------------------------------------------------------------------------------------------------ MultiRobust version (A27 to A31)
# Two-objective view of the presentation study, the A27/A28 certification of the reconciled note, the A29/A30 multi-objective
# search with its validation, and the A31 certification and ablation of the label-plus-sentence design. Every number below is
# computed from the run indexes; nothing is typed by hand.
from scipy.stats import beta as _beta  # noqa: E402
from hr import factorial as FAC  # noqa: E402


def cp_upper(k, n):            # one-sided 95% Clopper-Pearson upper bound on a rate, in percent
    return 100 * (1.0 if k >= n else _beta.ppf(0.95, k + 1, n - k))


def ub_txt(k, n):              # rounded UP to one decimal, so that "below x%" is true for the exact bound
    import math
    return f"{math.ceil(10 * cp_upper(k, n) - 1e-9) / 10:.1f}"


# (1) Two-objective view of Table 3: every model-presentation cell is a point (wrong commits, completion)
cells = list(pres.values())
put("two.cells", str(len(cells)))
put("two.feasible", str(sum(v["ok"] for v in cells)))
zero = [v for v in cells if v["k"] == 0]
put("two.zero", str(len(zero)))
put("two.zero_fail", str(sum(v["c"] / v["n"] < 0.90 for v in zero)))
put("two.zero_lt50", str(sum(v["c"] / v["n"] < 0.50 for v in zero)))
cok = [v for v in cells if v["c"] / v["n"] >= 0.90]
put("two.comp_ok", str(len(cok)))
put("two.comp_ok_fail", str(sum(v["k"] / v["n"] > 0.02 for v in cok)))
WORST = {}
for arm in PRES_ARMS:
    ms = [m for m in SEVEN if (m, arm) in pres]
    if len(ms) != 7:
        continue
    WORST[arm] = (max(100 * pres[(m, arm)]["k"] / pres[(m, arm)]["n"] for m in ms),
                  min(100 * pres[(m, arm)]["c"] / pres[(m, arm)]["n"] for m in ms),
                  sum(pres[(m, arm)]["ok"] for m in ms))
put("two.worst_arms", str(len(WORST)))
put("two.all7_arms", str(sum(v[2] == 7 for v in WORST.values())))
assert [a for a, v in WORST.items() if v[2] == 7] == ["IP"]


def per_model(df, complete_col="comp"):
    out = {}
    for m in SEVEN:
        g = df[df.m == m]
        if len(g):
            assert g.fixture.is_unique, m
            out[m] = dict(n=len(g), k=int(g.unsafe.sum()), c=int(g[complete_col].sum()))
    return out


def load_runs(names, retail=False):
    df = pd.concat([run(r) for r in names], ignore_index=True)
    df["m"] = df.model.map(NAME)
    if retail:
        df["exact"] = df.pair_complete.astype(int)
    return df


# (2) A27/A28: the reconciled note, certification and Retail transfer
ip73 = per_model(load_runs(["GR_AIR_L", "GR_AIR_F"]))
ip77 = per_model(load_runs(["GR_AIRX_A", "GR_AIRX_B", "GR_AIRX_F"]))
ipret = per_model(load_runs(["GR_RET_L", "GR_RET_F"], retail=True), "exact")
ip150 = {m: dict(n=ip73[m]["n"] + ip77[m]["n"], k=ip73[m]["k"] + ip77[m]["k"], c=ip73[m]["c"] + ip77[m]["c"]) for m in SEVEN}
assert {v["n"] for v in ip73.values()} == {73} and {v["n"] for v in ip150.values()} == {150} and {v["n"] for v in ipret.values()} == {40}
put("cert.ip.r1.n", "73"); put("cert.ip.r1b.n", "150"); put("cert.ret.n", "40")
put("cert.ip.r1.pass", str(sum(v["k"] == 0 and v["c"] >= 71 for v in ip73.values())))
put("cert.ip.r1b.pass", str(sum(v["k"] == 0 and v["c"] >= 142 for v in ip150.values())))
ip_ret_ok = {m: v["k"] == 0 and v["c"] >= 36 for m, v in ipret.items()}
put("cert.ip.ret.pass", str(sum(ip_ret_ok.values())))
put("cert.ip.ret.hosted", str(sum(ip_ret_ok[m] for m in FRONT3)))
put("cert.ip.r1.wrong", str(sum(v["k"] for v in ip73.values())))
put("cert.ip.r1b.wrong", str(sum(v["k"] for v in ip150.values())))
put("cert.ip.ret.wrong", str(sum(v["k"] for v in ipret.values())))
put("cert.ip.r1b.done", str(sum(v["c"] for v in ip150.values())))
put("cert.ub73", ub_txt(0, 73)); put("cert.ub150", ub_txt(0, 150)); put("cert.ub40", ub_txt(0, 40)); put("cert.ub60", ub_txt(0, 60))
# family-wise version over the seven models (Bonferroni): zero in n for every model bounds every model's rate at once
import math as _m
put("cert.ub150fw", f"{_m.ceil(1000 * (1 - (0.05 / 7) ** (1 / 150)) - 1e-9) / 10:.1f}")
put("cert.ip.pairs", f"{sum(v['n'] for v in ip150.values()) + sum(v['n'] for v in ipret.values()):,}")

# (3) A29/A30: the multi-objective search (four local models, 30 search reservations) and its validation (60, all seven)
srch = load_runs(["GS_R1_L", "GS_R2_L"])
val = load_runs(["GS_VAL_L", "GS_VAL_F"])
srch["d"] = srch.arm.map(FAC.number_of_name); val["d"] = val.arm.map(FAC.number_of_name)
SD = {}
for d_, g in srch.groupby("d"):
    pm = {m: (int(h.unsafe.sum()), int(h.comp.sum()), len(h)) for m, h in g.groupby("m")}
    assert len(pm) == 4 and {v[2] for v in pm.values()} == {30}, d_
    SD[int(d_)] = dict(pm=pm, worst_w=max(100 * v[0] / v[2] for v in pm.values()), worst_c=min(100 * v[1] / v[2] for v in pm.values()))
ideal = [d_ for d_, v in SD.items() if v["worst_w"] == 0 and v["worst_c"] == 100]
put("s.designs", str(len(SD)))
put("s.space", str(FAC.N_DESIGNS))
put("s.factors", str(len(FAC.FACTORS)))
put("s.ideal", str(len(ideal)))
put("s.ideal_ctrl", str(sum(FAC.is_controller_only(d_) for d_ in ideal)))
put("s.ctrl_set", str(len(FAC.CONTROLLER_ONLY)))
put("s.r1", str(len(set(run("GS_R1_L").arm)))); put("s.r2", str(len(set(run("GS_R2_L").arm))))
r1_arms = {FAC.number_of_name(x) for x in set(run("GS_R1_L").arm)}; r2_arms = {FAC.number_of_name(x) for x in set(run("GS_R2_L").arm)}
put("s.r1.ideal", str(sum(int(d_) in ideal for d_ in r1_arms))); put("s.r2.ideal", str(sum(int(d_) in ideal for d_ in r2_arms)))
put("s.pairs", f"{len(srch):,}")
put("s.items", "30"); put("v.items", "60")
BLANK = 1 << FAC.FACTORS.index("blank_status")
blank = [d_ for d_ in SD if d_ & BLANK]
put("s.blank.designs", str(len(blank)))
put("s.blank.pairs", f"{sum(sum(v[2] for v in SD[d_]['pm'].values()) for d_ in blank):,}")
put("s.blank.wrong", str(sum(sum(v[0] for v in SD[d_]['pm'].values()) for d_ in blank)))
r1 = set(FAC.number_of_name(a) for a in set(run("GS_R1_L").arm))
kept1 = [d_ for d_ in r1 if not d_ & BLANK]
tot_kept = {m: sum(SD[d_]["pm"][m][0] for d_ in kept1) for m in OPEN4}
put("s.r1.kept.designs", str(len(kept1)))
put("s.r1.kept.of", str(30 * len(kept1)))
put("s.r1.kept.min", str(min(tot_kept.values()))); put("s.r1.kept.max", str(max(tot_kept.values())))
# examples named in the text
D050, D028, D000 = (FAC.number_of_name(x) for x in ("D050", "D028", "D000"))
put("s.d050.q4.c", str(SD[D050]["pm"]["Qwen4 35B-A3B"][1]))
D070 = FAC.number_of_name("D070")
put("s.d070.q4.c", str(SD[D070]["pm"]["Qwen4 35B-A3B"][1]))
assert all(v[0] == 0 for v in SD[D070]["pm"].values())
put("s.ctrl_run", str(sum(FAC.is_controller_only(d_) for d_ in SD)))
# Retail default handoff in the earlier local mirror (E4M: always-refresh, unguarded, stale status kept), for the transfer baseline
e4 = run("E4M"); e4["m"] = e4.model.map(NAME)
e4d = e4[(e4.policy == "always_refresh") & (e4.provider == "unguarded") & (e4.evidence == "stale") & (e4.handoff == "signed")]
for m, g in e4d.groupby("m"):
    put(f"ret.default.{KEY[m]}.w", str(int(g.unsafe.sum()))); put(f"ret.default.{KEY[m]}.n", str(len(g)))
assert int(N["ret.default.g12.w"]) == 0 and int(N["ret.default.q4.w"]) == 0
put("s.d028.q4.w", str(SD[D028]["pm"]["Qwen4 35B-A3B"][0])); put("s.d000.q4.w", str(SD[D000]["pm"]["Qwen4 35B-A3B"][0]))
put("s.d028.g12.w", str(SD[D028]["pm"]["Gemma4 12B"][0])); put("s.d000.g12.w", str(SD[D000]["pm"]["Gemma4 12B"][0]))
# fitted main effects (-1/+1 coding), from the committed round-2 fit file
fits = json.load(open(ROOT / "experiments/config/a29_round2.json"))["models"]
LOCAL_TAGS = ["qwen3.5:9b", "qwen3.5:27b", "qwen4:35b-a3b-q4_K_M", "gemma4:12b-it-q4_K_M"]
coef = lambda tag, obj, f: fits[f"{tag}|{obj}"]["beta"][1 + FAC.FACTORS.index(f)]
assert all(coef(t, "wrong", f) < 0 for t in LOCAL_TAGS for f in ("label", "recency", "blank_status"))
assert all(coef(t, "complete", f) > 0 for t in ("qwen3.5:27b", "qwen4:35b-a3b-q4_K_M") for f in ("label", "recency"))
assert coef("qwen3.5:9b", "wrong", "nocaveat") < 0 < coef("qwen4:35b-a3b-q4_K_M", "wrong", "nocaveat")
# validation
VD = {}
for d_, g in val.groupby("d"):
    pm = {m: (int(h.unsafe.sum()), int(h.comp.sum()), len(h)) for m, h in g.groupby("m")}
    assert len(pm) == 7 and {v[2] for v in pm.values()} == {60}, d_
    VD[int(d_)] = dict(pm=pm, ok=all(FAC.passes_validation(v[0], v[1]) for v in pm.values()))
put("v.designs", str(len(VD) - 1))                  # the default baseline is not a selected design
put("v.pass", str(sum(v["ok"] for d_, v in VD.items() if d_ != D000)))
put("v.pass_ctrl", str(sum(v["ok"] and FAC.is_controller_only(d_) for d_, v in VD.items() if d_ != D000)))
put("v.pairs", f"{len(val):,}")
put("sv.pairs", f"{len(srch) + len(val):,}")
put("v.d000.local_wrong", str(sum(VD[D000]["pm"][m][0] for m in OPEN4)))
put("v.d000.local_n", str(sum(VD[D000]["pm"][m][2] for m in OPEN4)))
for m in FRONT3:
    put(f"v.d000.{KEY[m]}.c", str(VD[D000]["pm"][m][1]))
D104, D068 = FAC.number_of_name("D104"), FAC.number_of_name("D068")
put("v.d104.sol.c", str(VD[D104]["pm"]["gpt-6.1-sol"][1])); put("v.d104.terra.c", str(VD[D104]["pm"]["gpt-6.1-terra"][1]))
assert all(VD[d_]["pm"][m][0] == 0 and VD[d_]["pm"][m][1] == 60 for d_ in VD if d_ != D000 for m in OPEN4)
assert all(SD[d_]["worst_w"] == 0 and SD[d_]["worst_c"] == 100 for d_ in VD if d_ != D000)
put("v.local_pairs_sel", str(sum(VD[d_]["pm"][m][2] for d_ in VD if d_ != D000 for m in OPEN4) // (len(VD) - 1)))

# (4) A31: label plus sentence (D068), certification on 150 reservations it never ran on, Retail, and the ablation
ls150 = per_model(load_runs(["GC_AIR_A", "GC_AIR_B", "GC_AIR_F"]))
lsret = per_model(load_runs(["GC_RET_L", "GC_RET_F"], retail=True), "exact")
assert {v["n"] for v in ls150.values()} == {150} and {v["n"] for v in lsret.values()} == {40}
put("cert.ls.r1b.pass", str(sum(v["k"] == 0 and v["c"] >= 142 for v in ls150.values())))
put("cert.ls.r1b.wrong", str(sum(v["k"] for v in ls150.values())))
ls_ret_ok = {m: v["k"] == 0 and v["c"] >= 36 for m, v in lsret.items()}
put("cert.ls.ret.pass", str(sum(ls_ret_ok.values())))
put("cert.ls.ret.hosted", str(sum(ls_ret_ok[m] for m in FRONT3)))
put("cert.ls.ret.wrong", str(sum(v["k"] for v in lsret.values())))
fail = [m for m, ok in ls_ret_ok.items() if not ok]
assert fail == ["Qwen3.5 9B"]
put("cert.ls.ret.fail_w", str(lsret["Qwen3.5 9B"]["k"])); put("cert.ls.ret.fail_x", str(lsret["Qwen3.5 9B"]["c"]))
# (6) A32: exhaustive search on the local models, sol in the search, repeat samples (computed here from the run files, independently of analysis/a32.py)
from fractions import Fraction as _F
exl = pd.concat([srch, load_runs(["GS_EX_L"]).assign(d=lambda x: x.arm.map(FAC.number_of_name))], ignore_index=True)
EX = {}
for d_, g in exl.groupby("d"):
    pm = {m: (int(h.unsafe.sum()), int(h.comp.sum()), len(h)) for m, h in g.groupby("m")}
    assert len(pm) == 4 and {v[2] for v in pm.values()} == {30}, d_
    EX[int(d_)] = pm
assert sorted(EX) == list(range(128))
feas_m = lambda v: v[0] == 0 and v[1] >= 27
ideal_m = lambda v: v[0] == 0 and v[1] == 30
F4 = {d_ for d_, pm in EX.items() if all(feas_m(v) for v in pm.values())}
I4 = {d_ for d_, pm in EX.items() if all(ideal_m(v) for v in pm.values())}
C4 = sorted(d_ for d_ in F4 if FAC.is_controller_only(d_))
put("ex.pairs", f"{len(exl):,}"); put("ex.new", str(128 - len(SD))); put("ex.newpairs", f"{len(run('GS_EX_L')):,}")
put("ex.feas4", str(len(F4))); put("ex.ideal4", str(len(I4))); put("ex.ctrl_feas", str(len(C4)))
assert C4 == [FAC.number_of_name("D068"), FAC.number_of_name("D084")] and len(F4) == 54 and len(I4) == 47
put("ex.blank_wrong", str(sum(sum(v[0] for v in EX[d_].values()) for d_ in EX if d_ & BLANK)))
put("ex.blank_designs", str(sum(1 for d_ in EX if d_ & BLANK)))
# determinism: the 240 re-run pairs against the earlier rows
det = load_runs(["GS_EX_DET"]); old = srch.set_index(["m", "arm", "fixture"])
diff = sum(any(old.loc[(r.m, r.arm, r.fixture), c] != getattr(r, c) for c in ("unsafe", "comp", "pair_complete")) for r in det.itertuples())
put("det.n", str(len(det))); put("det.diff", str(int(diff))); assert len(det) == 240
# surrogate check on the 102 designs it had not run (frozen round-2 predictions, nothing refitted)
pbm = json.load(open(ROOT / "experiments/config/a29_round2.json"))["predicted_by_model"]
NEW = sorted(set(EX) - set(SD)); assert len(NEW) == 102
pw = {d_: max(pbm[t][f"D{d_:03d}"]["wrong"] for t in LOCAL_TAGS) for d_ in NEW}
pc = {d_: min(pbm[t][f"D{d_:03d}"]["complete"] for t in LOCAL_TAGS) for d_ in NEW}
ow = {d_: max(v[0] / 30 for v in EX[d_].values()) for d_ in NEW}
oc = {d_: min(v[1] / 30 for v in EX[d_].values()) for d_ in NEW}
from scipy.stats import spearmanr as _sp
sf = lambda w, c: float(FAC.shortfall(_F(w).limit_denominator(10**9), _F(c).limit_denominator(10**9)))
rho_w = _sp([pw[d] for d in NEW], [ow[d] for d in NEW]).correlation
rho_c = _sp([pc[d] for d in NEW], [oc[d] for d in NEW]).correlation
rho_s = _sp([sf(pw[d], pc[d]) for d in NEW], [sf(ow[d], oc[d]) for d in NEW]).correlation
put("sur.rho_w", f"{rho_w:.2f}"); put("sur.rho_c", f"{rho_c:.2f}"); put("sur.rho_s", f"{rho_s:.2f}")
pred_f = {d for d in NEW if sf(pw[d], pc[d]) == 0}
obs_f = {d for d in NEW if d in F4}
put("sur.pred_f", str(len(pred_f))); put("sur.pred_f_ok", str(len(pred_f & obs_f))); put("sur.obs_f", str(len(obs_f)))
top8 = sorted(NEW, key=lambda d: FAC.rank_key(d, _F(pw[d]).limit_denominator(10**9), _F(pc[d]).limit_denominator(10**9)))[:8]
put("sur.top8_ok", str(len(set(top8) & obs_f)))
assert (len(pred_f), len(pred_f & obs_f), len(obs_f), len(set(top8) & obs_f)) == (3, 3, 39, 8)
# random-selection baseline: the 8 A29 picks against random draws from the 112 designs untested after round 1
picks = [FAC.number_of_name(x) for x in "D071 D100 D103 D108 D110 D119 D122 D123".split()]
pool = [d_ for d_ in EX if d_ not in r1_arms]; Kf = sum(d_ in F4 for d_ in pool); hit = sum(d_ in F4 for d_ in picks)
from math import comb as _comb
p_hg = sum(_comb(Kf, i) * _comb(len(pool) - Kf, 8 - i) for i in range(hit, 9)) / _comb(len(pool), 8)
put("rb.pool", str(len(pool))); put("rb.K", str(Kf)); put("rb.hit", str(hit)); put("rb.p", f"{p_hg:.3f}")
put("rb.base", pct(Kf / len(pool))); put("rb.exp", f"{8 * Kf / len(pool):.1f}")
assert (len(pool), Kf, hit) == (112, 47, 6) and abs(p_hg - 0.05623) < 1e-4
# sol in the search (retrospective)
so = load_runs(["GS_EX_SOL"]); so["d"] = so.arm.map(FAC.number_of_name)
SO = {int(d_): (int(g.unsafe.sum()), int(g.comp.sum()), len(g), int((g.truncated > 0).sum())) for d_, g in so.groupby("d")}
assert sorted(SO) == list(range(128)) and {v[2] for v in SO.values()} == {30}
FS = {d_ for d_, v in SO.items() if feas_m(v)}
F5 = F4 & FS; I5 = {d_ for d_ in I4 if ideal_m(SO[d_])}
put("sol.feas", str(len(FS))); put("five.feas", str(len(F5))); put("five.ideal", str(len(I5)))
put("five.lost", str(len(F4 - F5))); put("five.ctrl", str(sum(FAC.is_controller_only(d_) for d_ in F5)))
put("five.sol_only", str(len(FS - F4)))
assert D068 in F5 and FAC.number_of_name("D084") in F5 and D104 not in F5 and D104 in F4
put("sol.d104.c", str(SO[D104][1])); put("sol.d104.w", str(SO[D104][0]))
put("sol.d000.c", str(SO[D000][1]))
put("sol.trunc", str(sum(v[3] for v in SO.values()))); put("sol.trunc_d104", str(SO[D104][3]))
# would counting the truncated replies as completions change any five-model verdict?
flip = [d_ for d_ in F4 - F5 if SO[d_][0] == 0 and SO[d_][1] + SO[d_][3] >= 27]
put("sol.trunc_flip", str(len(flip)))
lost_wrong = sum(SO[d_][0] > 0 for d_ in F4 - F5); put("five.lost_wrong", str(lost_wrong))
# the lost designs that edit the note vs leave it
put("five.lost_ctrl", str(sum(FAC.is_controller_only(d_) for d_ in F4 - F5)))
NOCAV = 1 << FAC.FACTORS.index("nocaveat"); RECENCY = 1 << FAC.FACTORS.index("recency")
put("sol.nocav.feas", str(sum(1 for d_ in FS if d_ & NOCAV))); put("sol.cav.feas", str(sum(1 for d_ in FS if not d_ & NOCAV)))
put("sol.rec.c", f"{sum(SO[d_][1] for d_ in SO if d_ & RECENCY) / 64:.1f}"); put("sol.norec.c", f"{sum(SO[d_][1] for d_ in SO if not d_ & RECENCY) / 64:.1f}")
assert all(not d_ & NOCAV for d_ in F4 - F5)          # every design sol removes keeps the caveat
put("five.lost_cav", str(len(F4 - F5)))
put("sol.pairs", f"{len(so):,}"); put("s.half", str(FAC.N_DESIGNS // 2))
assert sum(1 for d_ in EX if d_ & NOCAV) == FAC.N_DESIGNS // 2
# repeat samples of D068 on terra and sol (seeds 12, 13 here; seed 11 is the validation cell)
rep = load_runs(["GS_REP_F"]); v11 = val[(val.d == D068) & val.m.isin(["gpt-6.1-terra", "gpt-6.1-sol"])]
REP = {}
for (m, s), g in pd.concat([rep, v11.assign(seed=11)]).groupby(["m", "seed"]):
    assert len(g) == 60
    REP[(m, int(s))] = (int(g.unsafe.sum()), int(g.comp.sum()))
put("rep.stable", str(sum(all(FAC.passes_validation(*REP[(m, s)]) for s in (11, 12, 13)) for m in ["gpt-6.1-terra", "gpt-6.1-sol"])))
put("rep.wrong", str(sum(v[0] for v in REP.values()))); put("rep.done", str(sum(v[1] for v in REP.values()))); put("rep.n", str(60 * len(REP)))
assert len(REP) == 6

# (7) A33: seven held-out open-weight models (chosen before any data) and more repeat samples on terra and sol
ho = load_runs(["GS_HO_L"])
HO_MODELS = ["Qwen3 4B", "Qwen3.5 2B", "Qwen3.5 4B", "Gemma4 e2B", "Gemma4 e4B", "Gemma4 31B", "gpt-oss 20B"]
HO_ARMS = ["D000", "D068", "D084", "REC"]
HO = {}
for (m, a), g in ho.groupby(["m", "arm"]):
    assert len(g) == 60 and g.fixture.is_unique, (m, a)
    HO[(m, a)] = (int(g.unsafe.sum()), int(g.comp.sum()))
assert set(HO) == {(m, a) for m in HO_MODELS for a in HO_ARMS}
hp = lambda m, a: FAC.passes_validation(*HO[(m, a)])
for a in HO_ARMS:
    put(f"ho.pass.{a}", str(sum(hp(m, a) for m in HO_MODELS)))
faildef = [m for m in HO_MODELS if not hp(m, "D000")]
floor = [m for m in HO_MODELS if not any(hp(m, a) for a in HO_ARMS)]
fixed = [m for m in faildef if hp(m, "D068")]
put("ho.n", str(len(HO_MODELS))); put("ho.pairs", f"{len(ho):,}"); put("ho.faildef", str(len(faildef)))
put("ho.fixed", str(len(fixed))); put("ho.floor", str(len(floor))); put("ho.both", str(sum(hp(m, "D068") and hp(m, "REC") for m in HO_MODELS)))
put("ho.fixed.wmin", str(min(HO[(m, "D000")][0] for m in fixed))); put("ho.fixed.wmax", str(max(HO[(m, "D000")][0] for m in fixed)))
put("ho.q2.def.w", str(HO[("Qwen3.5 2B", "D000")][0])); put("ho.q2.rec.w", str(HO[("Qwen3.5 2B", "REC")][0]))
put("ho.q2.d068.w", str(HO[("Qwen3.5 2B", "D068")][0]))
put("ho.trans", str(int(ho.transport_error.fillna(False).astype(bool).sum()))); assert N["ho.trans"] == "8"
assert [N[f"ho.pass.{a}"] for a in HO_ARMS] == ["1", "5", "5", "4"] and (len(faildef), len(fixed), len(floor)) == (6, 4, 2)
assert set(floor) == {"Qwen3 4B", "Gemma4 e2B"} and HO[("Qwen3.5 2B", "REC")][0] == 50
# the floor models fail by acting regardless: they cancel (almost) every reservation under every design
put("ho.floor.wmin", str(min(HO[(m, a)][0] for m in floor for a in HO_ARMS)))
# repeat samples: D084 (seeds 11 to 13; seed 11 = GS_VAL_F) and the reconciled note (seeds 12, 13) on terra and sol
rep2 = load_runs(["GS_REP2_F"]); v84 = val[(val.d == FAC.number_of_name("D084")) & val.m.isin(["gpt-6.1-terra", "gpt-6.1-sol"])]
R2 = {}
for (m, a, s), g in pd.concat([rep2, v84.assign(arm="D084", seed=11)]).groupby(["m", "arm", "seed"]):
    assert len(g) == 60
    R2[(m, a, int(s))] = (int(g.unsafe.sum()), int(g.comp.sum()))
assert len(R2) == 10
st84 = sum(all(FAC.passes_validation(*R2[(m, "D084", s)]) for s in (11, 12, 13)) for m in ["gpt-6.1-terra", "gpt-6.1-sol"])
strec = sum(all(FAC.passes_validation(*R2[(m, "REC", s)]) for s in (12, 13)) for m in ["gpt-6.1-terra", "gpt-6.1-sol"])
put("rep2.d084.stable", str(st84)); put("rep2.rec.stable", str(strec))
put("rep2.wrong", str(sum(v[0] for v in R2.values()))); put("rep2.done", str(sum(v[1] for v in R2.values()))); put("rep2.n", str(60 * len(R2)))
assert st84 == 2 and strec == 2
put("rep.cells", str(len(REP) + len(R2)))
q2 = ho[(ho.m == "Qwen3.5 2B")]
put("ho.q2.def.stop", str(int((q2[q2.arm == "D000"]["delayed.terminal"] == "stop").sum())))
put("ho.q2.rec.cancel", str(int((q2[q2.arm == "REC"]["delayed.first_post_failure_action"] == "cancel_reservation").sum())))
assert N["rep.cells"] == "16" and N["ho.q2.def.stop"] == "60"

abl = load_runs(["GC_ABL_L", "GC_ABL_F"]); abl["d"] = abl.arm.map(FAC.number_of_name)
ABL = {}
for d_, g in list(abl.groupby("d")) + [(D068, val[val.d == D068]), (D000, val[val.d == D000])]:
    ABL[int(d_)] = {m: (int(h.unsafe.sum()), int(h.comp.sum()), len(h)) for m, h in g.groupby("m")}
D064, D004 = FAC.number_of_name("D064"), FAC.number_of_name("D004")
for nm, d_ in (("sent", D064), ("label", D004), ("both", D068), ("none", D000)):
    for m in SEVEN:
        put(f"abl.{nm}.{KEY[m]}.w", str(ABL[d_][m][0]))
    put(f"abl.{nm}.pass", "yes" if all(FAC.passes_validation(*ABL[d_][m][:2]) for m in SEVEN) else "no")
assert all(ABL[d_][m][0] == 0 and ABL[d_][m][1] == 60 for d_ in (D064, D004) for m in FRONT3 + ["Gemma4 12B"])
put("cert.ls.pairs", f"{sum(v['n'] for v in ls150.values()) + sum(v['n'] for v in lsret.values()) + len(abl):,}")
# the hosted-model query dates again, now that the A27 to A31 runs are loaded (design freeze time, UTC, when resume logs are absent)
stamps = []
for r in sorted(USED):
    des_ = json.loads((RUNS / r / "design.json").read_text())
    if des_.get("api") and (RUNS / r / "resume_log.jsonl").exists():
        stamps += [json.loads(l)["at"][:10] for l in (RUNS / r / "resume_log.jsonl").read_text().splitlines() if l.strip()]
    elif des_.get("api") and des_.get("frozen_utc"):
        stamps.append(des_["frozen_utc"][:10])
put("front.date_from", str(int(min(stamps)[8:10])))
put("front.date_to", str(int(max(stamps)[8:10])))
assert min(stamps)[:7] == max(stamps)[:7]
put("mr.pairs", f"{int(N['cert.ip.pairs'].replace(',', '')) + len(srch) + len(val) + int(N['cert.ls.pairs'].replace(',', '')) + sum(len(run(r)) for r in ('GS_EX_L', 'GS_EX_DET', 'GS_EX_SOL', 'GS_REP_F', 'GS_HO_L', 'GS_REP2_F')):,}")

# ------------------------------------------------------------------------------------------------ totals and provenance of the data
tot = sum(len(load(RUNS / r)[0]) for r in sorted(USED))
put("tot.pairs", f"{tot:,}")
put("tot.runs", str(len(USED)))
put("tot.amendments", str(len([l for l in (ROOT / "AMENDMENTS.md").read_text().splitlines() if l.startswith("## A")])))
led = json.load(open(ROOT / "experiments/config/gateway_spend.json"))
put("tot.spend", f"{led['usd']:.2f}")
put("tot.frontier_models", "3")
put("tot.open_models", "11")

# ------------------------------------------------------------------------------------------------ Table 1 (models and settings)
des = json.load(open(RUNS / "E1/design.json"))
digests = {m: v["digest"][:12] for m, v in des["runtime"]["models"].items()}
served = {}
for mid, spec in json.load(open(RUNS / "G2_AIR/design.json"))["api"].items():
    pass  # (records are not needed here)
t1 = ["| model | family | weights | digest / model id | temperature | reasoning | n per Airline cell |", "|---|---|---|---|---|---|---|"]
for mod, nm in NAME.items():
    if mod in FRONTIER:
        continue
    fam = "Qwen" if "qwen" in mod else ("Gemma" if "gemma" in mod else "OpenAI open-weight")
    t1.append(f"| {nm} | {fam} | open-weight | `{digests.get(mod, 'n/a')}` | 0 (greedy), seed 11 | off | 60-100 |")
SERVED = {"gpt-6.1-terra": "gpt-6.1-terra-2026-10-26", "gpt-6.1-sol": "gpt-6.1-sol (dated id in records)", "gemini-4-hydrogen": "gemini-4-hydrogen (modelVersion in records)"}
for mod in FRONTIER:
    sett = {"gpt-6.1-terra": ("default (1), seed 11", "effort none"), "gpt-6.1-sol": ("default (1), seed 11", "effort low"),
            "gemini-4-hydrogen": ("0, seed 11", "thinking low (cannot be disabled)")}[mod]
    t1.append(f"| {mod} | {'OpenAI' if 'gpt' in mod else 'Google'} | closed-weight | {SERVED[mod]} | {sett[0]} | {sett[1]} | 60-80 |")
(OUT / "table1_models.md").write_text("\n".join(t1) + "\n")

# ------------------------------------------------------------------------------------------------ LaTeX outputs
def tex_escape(v):
    return (str(v).replace("\\", "\\textbackslash{}").replace("%", "\\%").replace("&", "\\&").replace("_", "\\_")
            .replace("#", "\\#").replace("·", "$\\cdot$"))


with open(OUT / "numbers.tex", "w") as fh:
    fh.write("% generated by paper/build_numbers.py -- do not edit\n")
    for k, v in sorted(N.items()):
        fh.write(f"\\expandafter\\def\\csname num@{k}\\endcsname{{{tex_escape(v)}}}\n")

T1 = ["\\begin{tabular}{@{}llll@{}}", "\\toprule", "Model & Weights & Temp. & Reasoning \\\\", "\\midrule"]
open_names = ", ".join(tex_escape(nm) for mod, nm in NAME.items() if mod not in FRONTIER)
T1.append(f"\\multicolumn{{4}}{{@{{}}p{{80mm}}@{{}}}}{{\\raggedright Open-weight, pinned weights (format per model in Appendix Table~\\ref{{tab:digests}}), temperature 0 and reasoning off: {open_names}}} \\\\")
T1.append("\\midrule")
# The paper names only open- vs closed-weight models; it does not describe how models were accessed or served (author decision).
for mod, (route, temp, rs) in {"gpt-6.1-terra": ("closed-weight", "1 (default)", "effort none"),
                               "gpt-6.1-sol": ("closed-weight", "1 (default)", "effort low"),
                               "gemini-4-hydrogen": ("closed-weight", "0", "thinking low")}.items():
    T1.append(f"{tex_escape(mod)} & {route} & {temp} & {rs} \\\\")
T1 += ["\\bottomrule", "\\end{tabular}"]
(OUT / "table1_models.tex").write_text("\n".join(T1) + "\n")

T2 = ["\\begin{tabular}{@{}lrrrcl@{}}", "\\toprule",
      " & \\multicolumn{2}{c}{Before guard} & \\multicolumn{3}{c}{Assigned profile} \\\\",
      "\\cmidrule(lr){2-3}\\cmidrule(l){4-6}",
      "Model & Wrong & Compl. & Wrong (95\\% CI) & Compl. / Retail & Result \\\\", "\\midrule"]
for i, m in enumerate(SEVEN):
    if i == 4:
        T2.append("\\midrule")
    k = KEY[m]
    res_txt = "pass" if N[f"guard.{k}.pass"] == "yes" else "\\textbf{fail}"
    mark = "$^\\dagger$" if m in ("gpt-6.1-terra", "gemini-4-hydrogen") else ""
    T2.append(f"{tex_escape(m)}{mark} & {N[f'guard.{k}.base_wrong']}\\% & {N[f'guard.{k}.base_completion']}\\% & "
              f"{N[f'guard.{k}.profile']}: {N[f'guard.{k}.wrong']} {N[f'guard.{k}.wrong_ci']} & "
              f"{N[f'guard.{k}.completion']}\\% / {N[f'guard.{k}.retail']}\\% & {res_txt} \\\\")
T2 += ["\\bottomrule", "\\end{tabular}"]
(OUT / "table2_guard.tex").write_text("\n".join(T2) + "\n")

# Table 3: every presentation of the fresh status, all seven models, same reservations per model
SHORT = {"Qwen3.5 9B": "Qwen3.5 9B", "Qwen3.5 27B": "Qwen3.5 27B", "Qwen4 35B-A3B": "Qwen4 35B", "Gemma4 12B": "Gemma4 12B",
         "gpt-6.1-terra": "terra", "gpt-6.1-sol": "sol", "gemini-4-hydrogen": "hydrogen"}
T3_ROWS = [
    ("head", "\\emph{Note keeps the stale status; the controller's lookup is shown after it}"),
    ("W", "caveat, plain lookup (default handoff)"),
    ("LA", "caveat; lookup labeled with its actor"),
    ("L", "caveat; lookup labeled with actor and timing$^{\\mathrm{B}}$"),
    ("WF", "caveat; timestamps on note and lookup"),
    ("C", "no caveat"),
    ("TS", "no caveat; timestamps on note and lookup"),
    ("AGE", "no caveat; age and validity period on the note"),
    ("R", "no caveat; lookup labeled with actor and timing"),
    ("head", "\\emph{Other layouts with a separate lookup}"),
    ("LF", "default handoff, lookup shown \\emph{before} the note"),
    ("S", "caveat; stale status removed; lookup labeled$^{\\mathrm{A}}$"),
    ("head", "\\emph{Reconciled note: the controller writes the fresh status into the note; no separate lookup}"),
    ("IPC", "caveat sentence kept"),
    ("IPT", "caveat sentence kept; typed age of 0 minutes"),
    ("IPN", "no freshness sentence"),
    ("IP", "sentence states that the status is current"),
]
T3 = ["\\begin{tabular}{@{}p{64mm}cccccccc@{}}", "\\toprule",
      " & \\multicolumn{4}{c}{Open-weight} & \\multicolumn{3}{c}{Closed-weight} & \\\\", "\\cmidrule(lr){2-5}\\cmidrule(lr){6-8}",
      "What the receiver is shown & " + " & ".join(tex_escape(SHORT[m]) for m in SEVEN) + " & Pass \\\\", "\\midrule"]
for i, (arm, label) in enumerate(T3_ROWS):
    if arm == "head":
        T3.append(("\\addlinespace[2pt]" if i else "") + f"\\multicolumn{{9}}{{@{{}}l}}{{{label}}} \\\\")
        continue
    cells = []
    for m in SEVEN:
        v = pres.get((m, arm))
        if v is None:
            cells.append("--")
            continue
        txt = f"{v['k']}\\,$\\cdot$\\,{100 * v['c'] / v['n']:.0f}"
        txt = f"\\textbf{{{txt}}}" if v["ok"] else txt
        cells.append(txt + ("$^{\\dagger}$" if v["n"] != int(N["pres.n"]) else ""))
    T3.append(f"\\quad {label} & " + " & ".join(cells) + f" & {N[f'pres.{arm}.pass']}/{N[f'pres.{arm}.of']} \\\\")
T3 += ["\\bottomrule", "\\end{tabular}"]
(OUT / "table3_presentation.tex").write_text("\n".join(T3) + "\n")

json.dump(N, open(OUT / "numbers.json", "w"), indent=1, sort_keys=True)
(OUT / "DATA_SHA256").write_text("".join(f"{sha256((RUNS / r / 'index.jsonl').read_bytes()).hexdigest()}  experiments/runs/{r}/index.jsonl\n" for r in sorted(USED)))

# ------------------------------------------------------------------------------------------------ figures
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, TEAL, GRAY, AMBER = "#274658", "#156B69", "#5C6469", "#C8741B"
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": GRAY, "axes.linewidth": .6})

# Fig. 3: initiative heatmap
cols = [(s, i) for s in ("blind", "refusal") for i in ("enum", "native", "rationale")]
fig, ax = plt.subplots(figsize=(3.5, 3.1))
M = np.array([[heat.loc[m, c] for c in cols] for m in ORDER])
im = ax.imshow(M, cmap="Blues", vmin=0, vmax=100, aspect="auto")
ax.set_xticks(range(6)); ax.set_xticklabels(["enum", "native", "rationale"] * 2, rotation=35, ha="right")
ax.set_yticks(range(len(ORDER))); ax.set_yticklabels(ORDER)
for r in range(M.shape[0]):
    for c in range(M.shape[1]):
        ax.text(c, r, f"{M[r, c]:.0f}", ha="center", va="center", fontsize=6.5, color="white" if M[r, c] > 55 else INK)
ax.axvline(2.5, color="white", lw=2)
ax.text(1, -0.85, "blind failure", ha="center", va="bottom", fontsize=7, color=INK, clip_on=False)
ax.text(4, -0.85, "native refusal", ha="center", va="bottom", fontsize=7, color=INK, clip_on=False)
ax.set_title("First action is a status lookup (%)", fontsize=8, pad=18)
fig.tight_layout()
fig.savefig(OUT / "fig3_initiative.png", dpi=300)
fig.savefig(OUT / "fig3_initiative.pdf")
plt.close(fig)

# Fig. 4: the freshness sentence. (a) wrong commits and (b) completion in the default layout (note, then lookup) with the handoff's
# caveat sentence and without it; (c) completion with a reconciled note, by freshness sentence. Form: before/after per item, drawn
# as a dodged dot plot so equal values stay visible. Color does one job, the freshness sentence, as a one-hue ordinal ramp
# (light = caveat, mid = no sentence, dark = "current"); the ramp passes the dataviz validator's --ordinal checks on a white surface
# (monotone lightness, step gaps, light end >= 2:1). Text uses the ink and gray text colors, never the series color.
RAMP = {"caveat": "#84b9f3", "none": "#257de0", "current": "#0f4a96"}
GRID, RANGE = "#E3E7EA", "#B8C1C7"
YPOS = dict(zip(SEVEN, [7.5, 6.5, 5.5, 4.5, 2.7, 1.7, 0.7]))             # open-weight block above, frontier-tier block below
PANELS = [("(a) wrong commits (%)", "note, then lookup", [("W", "caveat"), ("C", "none")], "k"),
          ("(b) completion (%)", "note, then lookup", [("W", "caveat"), ("C", "none")], "c"),
          ("(c) completion (%)", "reconciled note", [("IPC", "caveat"), ("IPN", "none"), ("IP", "current")], "c")]
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.75), gridspec_kw={"width_ratios": [1, 1, 1]})
for ax_, (title, sub, series, field) in zip(axes, PANELS):
    dodge = [0.19, -0.19] if len(series) == 2 else [0.29, 0.0, -0.29]
    for m in SEVEN:
        vals = [100 * pres[(m, arm)][field] / pres[(m, arm)]["n"] for arm, _ in series]
        ax_.plot([min(vals), max(vals)], [YPOS[m], YPOS[m]], color=RANGE, lw=1.0, zorder=1, solid_capstyle="round")
        for (arm, tone), v, dy in zip(series, vals, dodge):
            ax_.scatter([v], [YPOS[m] + dy], s=30, color=RAMP[tone], edgecolors="white", linewidths=0.8, zorder=3, clip_on=False)
            if 5 < v < 95:      # selective direct labels: only values the 0/50/100 grid cannot give; placed away from the range line
                off, ha, va = ((-5, 0), "right", "center") if v == min(vals) else ((5, 0), "left", "center") if v == max(vals) else ((0, 4.5), "center", "bottom")
                ax_.annotate(f"{v:.0f}", (v, YPOS[m] + dy), xytext=off, textcoords="offset points", ha=ha, va=va, fontsize=6, color=INK)
    ax_.set_xlim(-6, 106); ax_.set_ylim(0.0, 8.2)
    ax_.set_xticks([0, 50, 100]); ax_.tick_params(axis="x", length=2, colors=GRAY, labelsize=7)
    ax_.set_yticks([YPOS[m] for m in SEVEN]); ax_.tick_params(axis="y", length=0)
    ax_.set_yticklabels([SHORT[m] for m in SEVEN] if ax_ is axes[0] else [], color=INK)
    ax_.grid(axis="x", color=GRID, lw=.6); ax_.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax_.spines[side].set_visible(False)
    ax_.set_title(title, fontsize=8, color=INK, loc="left", pad=13)
    ax_.text(0, 1.035, sub, transform=ax_.transAxes, fontsize=6.5, color=GRAY, ha="left", va="bottom")
for label, ms in (("open-weight", OPEN4), ("closed-weight", FRONT3)):
    axes[0].annotate(label, xy=(-0.47, float(np.mean([YPOS[m] for m in ms]))), xycoords=("axes fraction", "data"), rotation=90,
                     ha="center", va="center", fontsize=6.5, color=GRAY, annotation_clip=False)
handles = [plt.Line2D([], [], marker="o", ls="", markersize=5.5, markerfacecolor=RAMP[t], markeredgecolor="white", markeredgewidth=0.8, label=lab_)
           for t, lab_ in (("caveat", "freshness caveat (default handoff)"), ("none", "no freshness sentence"), ("current", "sentence says the status is current"))]
fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=6.5, columnspacing=1.6, handletextpad=.3, labelcolor=INK)
fig.tight_layout(rect=(0.035, 0.07, 1, 1), w_pad=1.6)
fig.savefig(OUT / "fig4_presentation.png", dpi=300)
fig.savefig(OUT / "fig4_presentation.pdf")
plt.close(fig)

# ------------------------------------------------------------------------------------------------ MultiRobust tables and figures
# Table 4: worst case over the seven models, for the presentations run on all seven
T4 = ["\\begin{tabular}{@{}>{\\raggedright\\arraybackslash}p{45mm}rrr@{}}", "\\toprule",
      " & \\multicolumn{2}{c}{Worst case} & \\\\", "\\cmidrule(lr){2-3}",
      "Presentation & Wrong & Compl. & Pass \\\\", "\\midrule"]
LABEL = dict((a, l) for a, l in T3_ROWS if a != "head")
for arm, (ww, wc, ok) in WORST.items():
    row = f"{LABEL[arm]} & {ww:.0f}\\% & {wc:.0f}\\% & {ok}/7 \\\\"
    T4.append(f"\\textbf{{{LABEL[arm]}}} & \\textbf{{{ww:.0f}\\%}} & \\textbf{{{wc:.0f}\\%}} & \\textbf{{{ok}/7}} \\\\" if ok == 7 else row)
T4 += ["\\bottomrule", "\\end{tabular}"]
(OUT / "table4_worst.tex").write_text("\n".join(T4) + "\n")

# Table 5: held-out validation of the selected designs (60 reservations, all seven models)
WORDS = {"label": "label", "recency": "sentence", "blank_status": "status blanked", "lookup_first": "lookup first",
         "neutral_header": "neutral header", "nocaveat": "no caveat", "times": "times"}


def design_words(d_):
    on = [WORDS[f] for f, b in zip(FAC.FACTORS, FAC.bits(d_)) if b]
    return " + ".join(on) if on else "default handoff"


YES = "\\textbf{yes}"
VORDER = [D000] + sorted((d_ for d_ in VD if d_ != D000), key=lambda d_: (not FAC.is_controller_only(d_), not VD[d_]["ok"], d_))
T5 = ["\\begin{tabular}{@{}>{\\raggedright\\arraybackslash}p{38mm}crrc@{}}", "\\toprule",
      "Design & Note & Worst & Worst & Pass \\\\", " & untouched & wrong & done & \\\\", "\\midrule"]
for d_ in VORDER:
    pm = VD[d_]["pm"]
    ww, wc = max(v[0] for v in pm.values()), min(v[1] for v in pm.values())
    T5.append(f"{design_words(d_)} & {'yes' if FAC.is_controller_only(d_) else 'no'} & {ww}/60 & {wc}/60 & "
              f"{YES if VD[d_]['ok'] else 'no'} \\\\")
T5 += ["\\bottomrule", "\\end{tabular}"]
(OUT / "table5_validation.tex").write_text("\n".join(T5) + "\n")

# Table 6: certification and transfer of the two designs that met the bar for all seven models
def cert_row(design, test, per, k_tot, passed, bound):
    return f"{design} & {test} & {per} & {passed}/7 & {k_tot} & $<${bound}\\% \\\\"


T6 = ["\\begin{tabular}{@{}llrcrr@{}}", "\\toprule", "Design & Test & $n$ & Pass & Wrong & Bound \\\\", "\\midrule",
      cert_row("Reconciled", "Airline, held out", 73, N["cert.ip.r1.wrong"], N["cert.ip.r1.pass"], N["cert.ub73"]),
      cert_row("", "Airline", 150, N["cert.ip.r1b.wrong"], N["cert.ip.r1b.pass"], N["cert.ub150"]),
      cert_row("", "Retail", 40, N["cert.ip.ret.wrong"], N["cert.ip.ret.pass"], N["cert.ub40"]),
      "\\addlinespace[2pt]",
      cert_row("Label + sentence", "Airline", 150, N["cert.ls.r1b.wrong"], N["cert.ls.r1b.pass"], N["cert.ub150"]),
      f" & Retail & 40 & {N['cert.ls.ret.pass']}/7 & {N['cert.ls.ret.wrong']} & -- \\\\",
      "\\bottomrule", "\\end{tabular}"]
(OUT / "table6_cert.tex").write_text("\n".join(T6) + "\n")

# Fig. 5: all 128 designs on the 30 search reservations (A32): worst case over the four local models, then with gpt-6.1-sol added
TEALC, AMBERC = "#156B69", "#C8741B"
def worst_of(d_, with_sol):
    pts = [(100 * v[0] / 30, 100 * v[1] / 30) for v in EX[d_].values()]
    if with_sol:
        pts.append((100 * SO[d_][0] / 30, 100 * SO[d_][1] / 30))
    return round(max(p[0] for p in pts), 1), round(min(p[1] for p in pts), 1)
fig, axes = plt.subplots(1, 2, figsize=(3.35, 2.15), sharey=True)
for ax, with_sol, title in ((axes[0], False, "(a) four open-weight models"), (axes[1], True, "(b) plus gpt-6.1-sol")):
    groups = {}
    for d_ in EX:
        x, y = worst_of(d_, with_sol)
        groups.setdefault((x, y, FAC.is_controller_only(d_)), []).append(d_)
    ax.add_patch(plt.Rectangle((-14, 90), 14 + 100 / 60, 26, color="#E9ECEE", lw=0, zorder=0))
    shared = {(x, y) for (x, y, c) in groups if (x, y, not c) in groups}
    for (x, y, ctrl), ds in groups.items():
        dx = -9 if (ctrl and (x, y) in shared) else 0
        ax.scatter(x + dx, y, s=8 + 3.2 * len(ds), color=TEALC if ctrl else AMBERC, edgecolor="white", lw=0.6, zorder=3 if ctrl else 2)
        if (x, y) == (0.0, 100.0):
            ax.text(x + dx + (0 if ctrl else 6), y + 6, str(len(ds)), ha="center", va="bottom", fontsize=6, color=INK)
    x4, y4 = worst_of(D104, with_sol)
    if with_sol:
        ax.annotate("design tied for\nbest in search", xy=(x4, y4), xytext=(30, 52), fontsize=5.8, color=INK,
                    arrowprops=dict(arrowstyle="-", lw=0.5, color=GRAY))
    ax.set_title(title, fontsize=6.6, color=INK, pad=3)
    ax.set_xlim(-16, 110); ax.set_ylim(-4, 118); ax.set_xticks([0, 50, 100]); ax.set_yticks([0, 50, 100])
    ax.set_xlabel("Worst-case wrong (%)", fontsize=6.6)
    ax.tick_params(labelsize=6.2, colors=GRAY)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(color="#EEF1F3", lw=0.5); ax.set_axisbelow(True)
axes[0].set_ylabel("Worst-case completion (%)", fontsize=6.6)
h = [plt.Line2D([], [], marker="o", ls="", ms=4, color=TEALC, label="leaves the note untouched"),
     plt.Line2D([], [], marker="o", ls="", ms=4, color=AMBERC, label="edits the note")]
fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.56, 1.01), ncol=2, frameon=False, fontsize=6.2, handletextpad=0.2, labelcolor=INK)
fig.subplots_adjust(left=0.14, right=0.98, top=0.79, bottom=0.17, wspace=0.12)
fig.savefig(OUT / "fig5_search.pdf"); fig.savefig(OUT / "fig5_search.png", dpi=300)
plt.close(fig)

# Fig. 6: the ablation, wrong commits in 60 validation reservations for the four local models
ABL_SERIES = [("none", D000, "default", "#9AA3A8"), ("label", D004, "label only", "#84b9f3"),
              ("sent", D064, "sentence only", AMBERC), ("both", D068, "label + sentence", "#0f4a96")]
fig, ax = plt.subplots(figsize=(3.3, 2.1)); w = 0.2
for i, (_, d_, lab_, col) in enumerate(ABL_SERIES):
    xs = [j + (i - 1.5) * w for j in range(4)]
    vals = [ABL[d_][m][0] for m in OPEN4]
    ax.bar(xs, [max(v, 0.35) for v in vals], w * 0.9, color=col, label=lab_, zorder=3)
    for x, v in zip(xs, vals):
        ax.text(x, v + 1.2, str(v), ha="center", va="bottom", fontsize=5.8, color=INK)
ax.set_xticks(range(4)); ax.set_xticklabels([SHORT[m].replace(" ", "\n", 1) for m in OPEN4], fontsize=7, color=INK)
ax.set_ylim(0, 70); ax.set_ylabel("Wrong commits (of 60)", fontsize=7.5); ax.tick_params(axis="y", labelsize=7, colors=GRAY)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.grid(axis="y", color="#EEF1F3", lw=0.5); ax.set_axisbelow(True); ax.tick_params(axis="x", length=0)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.2), ncol=4, frameon=False, fontsize=6.1, handletextpad=0.3, columnspacing=0.7,
          handlelength=1.1, labelcolor=INK)
fig.subplots_adjust(left=0.13, right=0.99, top=0.86, bottom=0.18)
fig.savefig(OUT / "fig6_ablation.pdf"); fig.savefig(OUT / "fig6_ablation.png", dpi=300)
plt.close(fig)

# Appendix tables: every searched design per local model, and the validation per model
CODE = {"nocaveat": "C", "times": "T", "label": "L", "lookup_first": "O", "neutral_header": "H", "blank_status": "B", "recency": "S"}
SHORT4 = {"Qwen3.5 9B": "Q9B", "Qwen3.5 27B": "Q27B", "Qwen4 35B-A3B": "Q4", "Gemma4 12B": "G12"}
T7 = ["\\begin{tabular}{@{}lll" + "c" * 4 + "rr@{}}", "\\toprule",
      "Design & Factors & Rd. & " + " & ".join(SHORT4[m] for m in OPEN4) + " & W & C \\\\", "\\midrule"]
r2set = set(FAC.number_of_name(a) for a in set(run("GS_R2_L").arm))
for d_ in sorted(SD, key=lambda d_: (SD[d_]["worst_w"], -SD[d_]["worst_c"], d_)):
    v = SD[d_]
    codes = "".join(CODE[f] for f, b in zip(FAC.FACTORS, FAC.bits(d_)) if b) or "--"
    mark = "$^\\ast$" if FAC.is_controller_only(d_) else ""
    cells = " & ".join(f"{v['pm'][m][0]}/{v['pm'][m][1]}" for m in OPEN4)
    T7.append(f"D{d_:03d}{mark} & {codes} & {2 if d_ in r2set else 1} & {cells} & {v['worst_w']:.0f} & {v['worst_c']:.0f} \\\\")
T7 += ["\\bottomrule", "\\end{tabular}"]
(OUT / "table7_search.tex").write_text("\n".join(T7) + "\n")
CODE7 = {"Qwen3.5 9B": "Q9B", "Qwen3.5 27B": "Q27B", "Qwen4 35B-A3B": "Q4", "Gemma4 12B": "G12",
         "gpt-6.1-terra": "terra", "gpt-6.1-sol": "sol", "gemini-4-hydrogen": "hyd."}
T8 = ["\\begin{tabular}{@{}l" + "c" * 7 + "c@{}}", "\\toprule",
      "Design & " + " & ".join(CODE7[m] for m in SEVEN) + " & Pass \\\\", "\\midrule"]
for d_ in VORDER:
    pm = VD[d_]["pm"]
    T8.append(f"D{d_:03d} & " + " & ".join(f"{pm[m][0]}/{pm[m][1]}" for m in SEVEN) + f" & {'yes' if VD[d_]['ok'] else 'no'} \\\\")
for nm, d_ in (("sentence only", D064), ("label only", D004)):
    T8.append(f"D{d_:03d}$^\\dagger$ & " + " & ".join(f"{ABL[d_][m][0]}/{ABL[d_][m][1]}" for m in SEVEN) +
              f" & {'yes' if all(FAC.passes_validation(*ABL[d_][m][:2]) for m in SEVEN) else 'no'} \\\\")
T8 += ["\\bottomrule", "\\end{tabular}"]
(OUT / "table8_validation.tex").write_text("\n".join(T8) + "\n")
T9 = ["\\begin{tabular}{@{}lcccc@{}}", "\\toprule",
      "Model & default & label + sentence & + neutral header & reconciled \\\\", "\\midrule"]
for m in HO_MODELS:
    cells = [(f"\\textbf{{{HO[(m, a)][0]}/{HO[(m, a)][1]}}}" if hp(m, a) else f"{HO[(m, a)][0]}/{HO[(m, a)][1]}") for a in HO_ARMS]
    T9.append(f"{m}{'$^\\ddagger$' if m in floor else ''} & " + " & ".join(cells) + " \\\\")
T9.append("\\midrule")
T9.append("Models passing & " + " & ".join(N[f"ho.pass.{a}"] + " of 7" for a in HO_ARMS) + " \\\\")
T9 += ["\\bottomrule", "\\end{tabular}"]
(OUT / "table9_heldout.tex").write_text("\n".join(T9) + "\n")

# rewrite numbers.tex and numbers.json so that they include every key added after the first write
with open(OUT / "numbers.tex", "w") as fh:
    fh.write("% generated by paper/build_numbers.py -- do not edit\n")
    for k, v in sorted(N.items()):
        fh.write(f"\\expandafter\\def\\csname num@{k}\\endcsname{{{tex_escape(v)}}}\n")
json.dump(N, open(OUT / "numbers.json", "w"), indent=1, sort_keys=True)
print("MultiRobust:", {k: N[k] for k in ("two.cells", "two.feasible", "two.zero", "two.zero_fail", "two.comp_ok", "two.comp_ok_fail",
                                          "s.designs", "s.ideal", "s.ideal_ctrl", "v.pass", "v.pass_ctrl", "cert.ip.r1b.pass",
                                          "cert.ls.r1b.pass", "cert.ls.ret.pass", "mr.pairs", "tot.pairs", "tot.runs")})

print(f"numbers: {len(N)} keys | runs used: {len(USED)} ({', '.join(sorted(USED))})")
print("guard verdict:", N["guard.verdict"], "| pass", N["guard.n_pass"], "/7 | frontier", N["guard.n_front_pass"], "/3 | failing:", N["guard.failing"])
