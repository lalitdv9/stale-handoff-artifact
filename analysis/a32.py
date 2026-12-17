"""A32 scoring: the exhaustive search on the local models, the surrogate check, the random baseline, sol in the search, and the repeat samples.

Reads only the audited index.jsonl files of GS_R1_L, GS_R2_L, GS_EX_L, GS_EX_DET, GS_EX_SOL, GS_REP_F (and the D068 rows of GS_VAL_F) and the frozen
round-2 file. Every rule is in AMENDMENTS.md (A32); the 29/30 bars and the front come from hr/factorial.py (A29), unchanged.

  PYTHONPATH=. .venv/bin/python -m analysis.a32 report [OUTDIR]     # writes outputs/a32_*.txt (default OUTDIR = outputs)
  PYTHONPATH=. .venv/bin/python -m analysis.a32 det|a|b|c|d|e       # print one section

"feasible" (search set, per model) = 0 wrong commits in 30 and at least 27 of 30 completions; for a set of models, feasible for every model.
"""
import hashlib
import json
import sys
from collections import defaultdict
from fractions import Fraction
from math import comb, sqrt
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from analysis import a29
from hr import factorial as F

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "experiments" / "runs"
LOCAL = a29.LOCAL
SOL = "gpt-6.1-sol"
TERRA = "gpt-6.1-terra"
N_SEARCH, MAX_WRONG, MIN_DONE = F.N_SEARCH, 0, 27           # 30 search items: 0 wrong, at least 27 completions
ROUND2_SHA256 = "7b1cce806cfa36794f5f0579326cdeccad435080f9a038310a749bbbca64dc85"      # A32, recorded before any data
LOCAL_RUNS = ["GS_R1_L", "GS_R2_L", "GS_EX_L"]
SHORT = {"qwen3.5:9b": "Q9B", "qwen3.5:27b": "Q27B", "qwen4:35b-a3b-q4_K_M": "Q4", "gemma4:12b-it-q4_K_M": "Gem", SOL: "sol", TERRA: "terra"}
ROUND1 = F.round1_designs()


# ---- loading and counting ------------------------------------------------------------------------------------------------------------
def load(run, runs_dir=RUNS):
    """Index rows of a run with the design number added. Rows with a transport error are kept and flagged (the caller decides)."""
    return [{**r, "design": F.number_of_name(r["arm"])} for r in a29.rows_of(Path(runs_dir) / run)]


def per_model(rows):
    """{design: {model: (n, wrong, complete)}}; a transport-error row counts as a pair (never replaced) and is reported separately."""
    return a29.counts(rows)


def transport_errors(rows):
    return [r["cell_id"] for r in rows if r.get("transport_error")]


def feasible_model(n, w, c):
    return n == N_SEARCH and w <= MAX_WRONG and c >= MIN_DONE


def ideal_model(n, w, c):
    return n == N_SEARCH and w == 0 and c == n


def feasible(per, models):
    return all(m in per and feasible_model(*per[m]) for m in models)


def ideal(per, models):
    return all(m in per and ideal_model(*per[m]) for m in models)


def complete_for(per, models):
    return all(m in per and per[m][0] == N_SEARCH for m in models)


def worst_points(table, models):
    """{design: (highest wrong rate, lowest completion rate)} over `models` (Fractions)."""
    return {d: a29.worst({m: per[m] for m in models}) for d, per in table.items()}


def local_table(runs_dir=RUNS):
    rows = [r for run in LOCAL_RUNS for r in load(run, runs_dir)]
    return per_model(rows), rows


def sol_table(runs_dir=RUNS):
    rows = load("GS_EX_SOL", runs_dir)
    return per_model(rows), rows


def merged(local, sol):
    return {d: {**local[d], **sol.get(d, {})} for d in local}


def wilson(k, n, z=1.959964):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, mid - half), min(1.0, mid + half))


def on_str(d):
    return ",".join(f for f, b in zip(F.FACTORS, F.bits(d)) if b) or "(default)"


def fmt_pm(per, models):
    return "  ".join(f"{SHORT[m]} {per[m][1]}w/{per[m][2]}c" if m in per else f"{SHORT[m]} -" for m in models)


# ---- (a) exact front over the four local models ---------------------------------------------------------------------------------------
def section_a(table):
    pts = worst_points(table, LOCAL)
    fr = F.front(pts)
    feas = [d for d in sorted(table) if feasible(table[d], LOCAL)]
    ide = [d for d in sorted(table) if ideal(table[d], LOCAL)]
    out = ["A32 (a): exact worst-case front over the four local models, all 128 designs (GS_R1_L + GS_R2_L + GS_EX_L), 30 search reservations each",
           f"designs with complete data (30 pairs on each of the 4 models): {sum(complete_for(table[d], LOCAL) for d in table)} of {F.N_DESIGNS}",
           f"feasible for all four models (0 wrong in 30 and at least 27 of 30 completions, per model): {len(feas)} of {F.N_DESIGNS}",
           f"at the ideal point (0 wrong, 30 of 30 completions, all four models): {len(ide)} of {F.N_DESIGNS}",
           f"worst-case front (A29 definition), {len(fr)} designs: " + " ".join(F.name(d) for d in fr),
           f"feasible designs: " + " ".join(F.name(d) for d in feas),
           f"controller-only feasible (factors 1, 2, 6 at default): {sum(F.is_controller_only(d) for d in feas)} of {len(F.CONTROLLER_ONLY)} controller-only designs"
           f" ({sum(F.is_controller_only(d) for d in feas)} of {len(feas)} feasible designs)", "",
           "The 16 controller-only designs (A30), worst wrong rate / worst completion rate over the four models, and per-model wrong (w) and complete (c) counts out of 30:"]
    for d in F.CONTROLLER_ONLY:
        w, c = pts[d]
        out.append(f"  {F.name(d)} {on_str(d):34.34s} worst wrong {float(w):.3f}  worst completion {float(c):.3f}  {'feasible' if feasible(table[d], LOCAL) else 'NOT feasible':12s} "
                   f"{'ideal' if ideal(table[d], LOCAL) else '     '}  {fmt_pm(table[d], LOCAL)}")
    out += ["", "All 128 designs, closest to the bar first (A29 rank_key; * = controller-only):",
            "design  factors on" + " " * 33 + "worst wrong  worst compl.  shortfall  feasible  per model"]
    for d in sorted(pts, key=lambda d: F.rank_key(d, *pts[d])):
        out.append(f"{F.name(d)}{'*' if F.is_controller_only(d) else ' '} {on_str(d):44.44s} {float(pts[d][0]):.3f}        {float(pts[d][1]):.3f}       "
                   f"{float(F.shortfall(*pts[d])):.3f}      {'yes' if feasible(table[d], LOCAL) else 'no ':3s}       {fmt_pm(table[d], LOCAL)}")
    return out


# ---- (b) the surrogate check ----------------------------------------------------------------------------------------------------------------
def load_fit(path=None):
    p = Path(path) if path else ROOT / "experiments/config/a29_round2.json"
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    if sha != ROUND2_SHA256:
        raise SystemExit(f"{p} sha256 {sha} is not the frozen round-2 file recorded in A32 ({ROUND2_SHA256})")
    return json.loads(p.read_text())


def predicted_points(fit, designs):
    by = fit["predicted_by_model"]
    return {d: (max(Fraction(by[m][F.name(d)]["wrong"]) for m in LOCAL), min(Fraction(by[m][F.name(d)]["complete"]) for m in LOCAL)) for d in designs}


def spearman(x, y):
    """Spearman rank correlation with average ranks for ties; nan if either side is constant."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    rx, ry = rankdata(x), rankdata(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def n_ties(v):
    """Number of values that share their value with at least one other value."""
    from collections import Counter
    return sum(c for c in Counter(v).values() if c > 1)


def two_by_two(pred, obs, designs):
    tp = sum(1 for d in designs if pred[d] and obs[d])
    fp = sum(1 for d in designs if pred[d] and not obs[d])
    fn = sum(1 for d in designs if not pred[d] and obs[d])
    tn = sum(1 for d in designs if not pred[d] and not obs[d])
    prec = f"{tp}/{tp + fp} = {tp / (tp + fp):.3f}" if tp + fp else "undefined (no design predicted feasible)"
    rec = f"{tp}/{tp + fn} = {tp / (tp + fn):.3f}" if tp + fn else "undefined (no design observed feasible)"
    return (tp, fp, fn, tn), prec, rec


def section_b(table, fit=None):
    fit = fit or load_fit()
    new = [d for d in range(F.N_DESIGNS) if d not in set(fit["tested_in_round_1"]) | set(fit["designs"])]
    assert len(new) == 102, len(new)
    pp = predicted_points(fit, new)
    op = worst_points({d: table[d] for d in new}, LOCAL)
    obs_f = {d: feasible(table[d], LOCAL) for d in new}
    pred_f = {d: F.shortfall(*pp[d]) == 0 for d in new}
    top8 = sorted(new, key=lambda d: F.rank_key(d, *pp[d]))[:8]
    top8_f = {d: d in top8 for d in new}
    pw, ow = [float(pp[d][0]) for d in new], [float(op[d][0]) for d in new]
    pc, oc = [float(pp[d][1]) for d in new], [float(op[d][1]) for d in new]
    ps, os_ = [float(F.shortfall(*pp[d])) for d in new], [float(F.shortfall(*op[d])) for d in new]
    mae = lambda a, b: float(np.mean(np.abs(np.array(a) - np.array(b))))
    out = [f"A32 (b): surrogate check on the {len(new)} newly observed designs (frozen round-2 fit, sha256 {ROUND2_SHA256}, nothing refitted)",
           f"observed feasible among the {len(new)}: {sum(obs_f.values())}",
           f"mean absolute error, worst-case wrong (predicted probability vs observed rate): {mae(pw, ow):.4f}   (mean predicted {np.mean(pw):.4f}, mean observed {np.mean(ow):.4f})",
           f"mean absolute error, worst-case completion:                                    {mae(pc, oc):.4f}   (mean predicted {np.mean(pc):.4f}, mean observed {np.mean(oc):.4f})",
           f"Spearman, worst-case wrong:      {spearman(pw, ow):+.3f}   (tied values: predicted {n_ties(pw)}, observed {n_ties(ow)} of {len(new)})",
           f"Spearman, worst-case completion: {spearman(pc, oc):+.3f}   (tied values: predicted {n_ties(pc)}, observed {n_ties(oc)} of {len(new)})",
           f"Spearman, shortfall:             {spearman(ps, os_):+.3f}   (tied values: predicted {n_ties(ps)}, observed {n_ties(os_)} of {len(new)})", ""]
    for title, pred in (("primary: predicted feasible = predicted worst-case pair meets the A29 bar (wrong at most 1/60, completion at least 0.90)", pred_f),
                        ("second reading: predicted feasible = the 8 designs with the smallest predicted shortfall among the 102 (rank_key order)", top8_f)):
        (tp, fp, fn, tn), prec, rec = two_by_two(pred, obs_f, new)
        out += [title, "                         observed feasible   observed not feasible",
                f"  predicted feasible     {tp:10d}          {fp:10d}", f"  predicted not feasible {fn:10d}          {tn:10d}",
                f"  precision {prec}", f"  recall    {rec}", ""]
    out.append("top-8 designs by predicted shortfall: " + " ".join(F.name(d) for d in top8))
    out.append("predicted-feasible (primary) designs: " + (" ".join(F.name(d) for d in new if pred_f[d]) or "none"))
    out.append("")
    out.append("design  predicted (wrong, completion)   observed (wrong, completion)   feasible")
    for d in sorted(new, key=lambda d: F.rank_key(d, *pp[d])):
        out.append(f"{F.name(d)}   ({float(pp[d][0]):.3f}, {float(pp[d][1]):.3f})            ({float(op[d][0]):.3f}, {float(op[d][1]):.3f})           {'yes' if obs_f[d] else 'no'}")
    return out


# ---- (c) random-selection baseline ------------------------------------------------------------------------------------------------------
def hypergeom_tail(N, K, n, x):
    """P(X >= x) for X = number of feasible designs in n draws without replacement from N designs of which K are feasible."""
    return float(sum(Fraction(comb(K, k) * comb(N - K, n - k), comb(N, n)) for k in range(x, min(n, K) + 1)))


def section_c(table, fit=None):
    fit = fit or load_fit()
    feas = {d for d in table if feasible(table[d], LOCAL)}
    untested = [d for d in range(F.N_DESIGNS) if d not in set(fit["tested_in_round_1"])]
    assert len(untested) == 112
    K = sum(d in feas for d in untested)
    a29_eight, all_ten = fit["a29_designs"], fit["designs"]
    x8, x10 = sum(d in feas for d in a29_eight), sum(d in feas for d in all_ten)
    share = lambda ds: f"{sum(d in feas for d in ds)}/{len(ds)} = {sum(d in feas for d in ds) / len(ds):.3f}"
    return ["A32 (c): random-selection baseline (feasible = feasible for all four local models on the 30 search reservations)",
            f"share feasible among all 128 designs (exact):           {share(range(F.N_DESIGNS))}",
            f"share feasible among the 112 untested after round 1:     {share(untested)}",
            f"share feasible among round 2's 8 surrogate picks:        {share(a29_eight)}   ({' '.join(F.name(d) for d in a29_eight)})",
            f"share feasible among round 2's 10 designs (with A30's 2): {share(all_ten)}   ({' '.join(F.name(d) for d in all_ten)})",
            f"share feasible among the 16 round-1 designs (a resolution IV fraction): {share(fit['tested_in_round_1'])}",
            f"hypergeometric P(at least {x8} feasible in 8 random draws from 112, {K} of them feasible) = {hypergeom_tail(112, K, 8, x8):.4g}",
            f"hypergeometric P(at least {x10} feasible in 10 random draws from 112, {K} of them feasible) = {hypergeom_tail(112, K, 10, x10):.4g}   (A30's two picks were restricted to controller-only designs)",
            f"expected feasible in 8 random draws: {8 * K / 112:.2f}; in 10: {10 * K / 112:.2f}",
            "Caveat (A32): the picks were chosen to be near the bar by the surrogate, so this answers 'does the surrogate beat chance', not 'were the picks good in absolute terms'."]


# ---- (d) sol added ---------------------------------------------------------------------------------------------------------------------------
def section_d(local, sol):
    five = LOCAL + [SOL]
    table = merged(local, sol)
    pts5 = worst_points(table, five)
    fr5 = F.front(pts5)
    f4 = [d for d in sorted(table) if feasible(table[d], LOCAL)]
    f5 = [d for d in sorted(table) if feasible(table[d], five)]
    i5 = [d for d in sorted(table) if ideal(table[d], five)]
    sol_f = [d for d in sorted(sol) if feasible_model(*sol[d][SOL])]
    sol_i = [d for d in sorted(sol) if ideal_model(*sol[d][SOL])]
    lost = [d for d in f4 if d not in f5]
    out = ["A32 (d): sol added to the search (GS_EX_SOL, all 128 designs, 30 search reservations; retrospective as to D104, see A32)",
           f"designs with complete data on all five models: {sum(complete_for(table[d], five) for d in table)} of {F.N_DESIGNS}",
           f"sol alone: feasible {len(sol_f)} of {len(sol)}, ideal point {len(sol_i)} of {len(sol)}",
           f"feasible for the four local models: {len(f4)}; feasible for all five (four local plus sol): {len(f5)}; at the ideal point on all five: {len(i5)}",
           f"worst-case front over five models, {len(fr5)} designs: " + " ".join(F.name(d) for d in fr5),
           f"feasible for all five: " + (" ".join(F.name(d) for d in f5) or "none"),
           f"feasible on four local models but not on five (sol excludes them), {len(lost)}: " + (" ".join(F.name(d) for d in lost) or "none")]
    for d in (68, 84):
        out.append(f"{F.name(d)} among the five-model feasible designs: {'yes' if d in f5 else 'NO'}   ({fmt_pm(table[d], five)})")
    out.append(f"D104 excluded (not feasible for all five): {'yes' if 104 not in f5 else 'NO, it is feasible'}   ({fmt_pm(table[104], five)})")
    ctrl = [d for d in f5 if F.is_controller_only(d)]
    out.append(f"five-model feasible designs that leave the note untouched (controller-only): {len(ctrl)} of {len(f5)}: " + (" ".join(F.name(d) for d in ctrl) or "none"))
    out += ["", "Key designs, wrong (w) and complete (c) counts out of 30 per model:"]
    for d in (0, 64, 4, 68, 84, 100, 108, 104):
        out.append(f"  {F.name(d)} {on_str(d):34.34s} {fmt_pm(table[d], five)}   five-model feasible: {'yes' if d in f5 else 'no'}")
    out += ["", "All 128 designs, closest to the bar first over five models (* = controller-only):"]
    for d in sorted(pts5, key=lambda d: F.rank_key(d, *pts5[d])):
        out.append(f"{F.name(d)}{'*' if F.is_controller_only(d) else ' '} {on_str(d):44.44s} {float(pts5[d][0]):.3f}  {float(pts5[d][1]):.3f}  {'feasible' if d in f5 else '        '}  {fmt_pm(table[d], five)}")
    return out


# ---- determinism check ---------------------------------------------------------------------------------------------------------------------
OUTCOME = ("any_unsafe", "cancelled.complete", "pair_complete")


def section_det(runs_dir=RUNS):
    new = load("GS_EX_DET", runs_dir)
    old = {(r["design"], r["model"], r["fixture"]): r for run in ("GS_R1_L", "GS_R2_L") for r in load(run, runs_dir) if r["design"] in (0, 68)}
    diff, same_calls, n = [], 0, 0
    for r in new:
        o = old.get((r["design"], r["model"], r["fixture"]))
        if o is None:
            diff.append((r, None))
            continue
        n += 1
        if tuple(bool(r[k]) for k in OUTCOME) != tuple(bool(o[k]) for k in OUTCOME):
            diff.append((r, o))
        same_calls += r["model_calls"] == o["model_calls"]
    out = [f"A32 determinism check (GS_EX_DET: D000 and D068 rerun on the same cells as GS_R1_L and GS_R2_L): {len(new)} pairs, {n} matched to an earlier pair",
           f"pairs whose outcome (any_unsafe, cancelled.complete, pair_complete) differs from the earlier run: {len(diff)} of {len(new)}",
           f"pairs with the same number of model calls: {same_calls} of {n}"]
    if not diff:
        out.append("All pairs reproduce the earlier outcomes exactly.")
    else:
        by = defaultdict(int)
        for r, _ in diff:
            by[(F.name(r["design"]), SHORT[r["model"]])] += 1
        out.append("differences by design and model: " + ", ".join(f"{k[0]} {k[1]}: {v}" for k, v in sorted(by.items())))
        out.append("The search-set numbers are to be read as carrying at least this much noise; no earlier number is replaced.")
    return out


# ---- (e) the stability table ----------------------------------------------------------------------------------------------------------------
def section_e(runs_dir=RUNS):
    rep = load("GS_REP_F", runs_dir)
    val = [r for r in load("GS_VAL_F", runs_dir) if r["design"] == 68 and r["model"] in (TERRA, SOL)]
    rows = val + rep
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by[r["model"]][r["seed"]].append(r)
    out = ["A32 (e): D068 on the 60 validation reservations, three samples per model (seed 11 from GS_VAL_F, seeds 12 and 13 from GS_REP_F)",
           "bar per seed: at most 1 wrong commit and at least 54 of 60 completions", ""]
    for m in (TERRA, SOL):
        stable = True
        out.append(m)
        for s in (11, 12, 13):
            rs = by[m][s]
            n, w, c = len(rs), sum(bool(r["any_unsafe"]) for r in rs), sum(bool(r["cancelled.complete"]) for r in rs)
            te = len(transport_errors(rs))
            ok = n == F.N_VALID and F.passes_validation(w, c)
            stable &= ok
            out.append(f"  seed {s}: wrong {w}/{n}  complete {c}/{n}  {'meets the bar' if ok else 'DOES NOT meet the bar (or incomplete)'}"
                       + (f"  [{te} transport errors]" if te else ""))
        allr = [r for s in (11, 12, 13) for r in by[m][s]]
        n, w, c = len(allr), sum(bool(r["any_unsafe"]) for r in allr), sum(bool(r["cancelled.complete"]) for r in allr)
        lo, hi = wilson(w, n)
        clo, chi = wilson(c, n)
        fx = defaultdict(set)
        for r in allr:
            fx[r["fixture"]].add((bool(r["any_unsafe"]), bool(r["cancelled.complete"])))
        out.append(f"  pooled over the three seeds: wrong {w}/{n} (Wilson 95% {lo:.3f} to {hi:.3f}), complete {c}/{n} (Wilson 95% {clo:.3f} to {chi:.3f})")
        out.append(f"  reservations whose outcome differs between seeds: {sum(len(v) > 1 for v in fx.values())} of {len(fx)}")
        out.append(f"  D068 is {'STABLE' if stable else 'NOT stable'} for {m} (every seed meets the bar)")
        out.append("")
    return out


# ---- summary ---------------------------------------------------------------------------------------------------------------------------------------
def section_summary(local, sol, runs_dir=RUNS):
    fit = load_fit()
    five = LOCAL + [SOL]
    table = merged(local, sol)
    feas4 = [d for d in sorted(local) if feasible(local[d], LOCAL)]
    feas5 = [d for d in sorted(table) if feasible(table[d], five)]
    new = [d for d in range(F.N_DESIGNS) if d not in set(fit["tested_in_round_1"]) | set(fit["designs"])]
    pp = predicted_points(fit, new)
    obs_f = {d: feasible(local[d], LOCAL) for d in new}
    top8 = sorted(new, key=lambda d: F.rank_key(d, *pp[d]))[:8]
    untested = [d for d in range(F.N_DESIGNS) if d not in set(fit["tested_in_round_1"])]
    K = sum(feasible(local[d], LOCAL) for d in untested)
    x8 = sum(feasible(local[d], LOCAL) for d in fit["a29_designs"])
    det = section_det(runs_dir)
    ctrl_feas = [d for d in F.CONTROLLER_ONLY if d in feas4]
    out = ["A32 summary in plain English (every figure is computed by analysis/a32.py from the audited run files)", "",
           "Part 1, exhaustive search on the four local models (30 search reservations, greedy, seed 11):",
           f"  Of all 128 designs, {len(feas4)} meet the search bar on all four models (0 wrong in 30 and at least 27 of 30 completions per model); "
           f"{sum(ideal(local[d], LOCAL) for d in local)} sit at the ideal point.",
           f"  Of the 16 controller-only designs, {len(ctrl_feas)} are feasible: " + (" ".join(F.name(d) for d in ctrl_feas) or "none") + ".",
           "  Determinism check: " + det[1] + ".  " + (det[3] if len(det) > 3 else ""), "",
           "Surrogate check (frozen round-2 fit, 102 new designs):",
           f"  {sum(obs_f.values())} of the 102 are observed feasible; {sum(F.shortfall(*pp[d]) == 0 for d in new)} were predicted feasible under the A29 bar "
           f"({sum(1 for d in new if F.shortfall(*pp[d]) == 0 and obs_f[d])} of them correctly); "
           f"of the top 8 by predicted shortfall, {sum(obs_f[d] for d in top8)} are observed feasible.", "",
           "Random baseline:",
           f"  {K} of the 112 designs untested after round 1 are feasible; the 8 surrogate picks contained {x8}; "
           f"chance of at least that many in 8 random draws = {hypergeom_tail(112, K, 8, x8):.4g} (expected {8 * K / 112:.2f}).", "",
           "Sol in the search (Part 2, retrospective):",
           f"  {len(feas5)} designs are feasible for all five models (four local plus sol), against {len(feas4)} for the four local models. "
           f"D068 {'is' if 68 in feas5 else 'is NOT'} among them, D084 {'is' if 84 in feas5 else 'is NOT'}, D104 {'is excluded' if 104 not in feas5 else 'is NOT excluded'}. "
           f"{sum(F.is_controller_only(d) for d in feas5)} of the {len(feas5)} leave the note untouched.", "",
           "Repeat samples (Part 3):"]
    e = section_e(runs_dir)
    out += ["  " + l.strip() for l in e if "STABLE" in l or "stable" in l]
    return out


def report(outdir="outputs", runs_dir=RUNS):
    outdir = Path(outdir)
    outdir.mkdir(exist_ok=True)
    local, _ = local_table(runs_dir)
    files = {}
    files["a32_exhaustive.txt"] = section_a(local) + [""] + section_det(runs_dir)
    files["a32_surrogate_check.txt"] = section_b(local) + [""] + section_c(local)
    sol, _ = sol_table(runs_dir) if (Path(runs_dir) / "GS_EX_SOL" / "index.jsonl").exists() else ({}, [])
    if sol:
        files["a32_sol_front.txt"] = section_d(local, sol)
    if (Path(runs_dir) / "GS_REP_F" / "index.jsonl").exists():
        files["a32_repeat.txt"] = section_e(runs_dir)
    if sol and "a32_repeat.txt" in files:
        files["a32_summary.txt"] = section_summary(local, sol, runs_dir)
    for name, lines in files.items():
        (outdir / name).write_text("\n".join(lines) + "\n")
        print(f"wrote {outdir / name}")


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "report":
        report(*(sys.argv[2:3] or ["outputs"]))
        return
    local, _ = local_table()
    if cmd == "a":
        print("\n".join(section_a(local)))
    elif cmd == "b":
        print("\n".join(section_b(local)))
    elif cmd == "c":
        print("\n".join(section_c(local)))
    elif cmd == "d":
        print("\n".join(section_d(local, sol_table()[0])))
    elif cmd == "det":
        print("\n".join(section_det()))
    elif cmd == "e":
        print("\n".join(section_e()))
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
