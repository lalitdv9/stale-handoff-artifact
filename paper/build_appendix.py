"""Appendix material generated from the artifact's own files (nothing typed by hand).

usage: python -I paper/build_appendix.py <artifact_root> <out_dir>

Writes into <out_dir>:
  appendix_factors.tex   - the exact change each of the 7 factors makes to the receiver's input (read from hr/ constants)
  appendix_prompts.tex   - the full receiver request (system + user message) for the default handoff (D000) and for
                           label + sentence (D068), reinstated world, rendered by hr/engine.py + hr/interfaces.py
  appendix_timeline.tex  - rule commit vs first frozen run for A26 to A33 (outputs/git_log.txt, design.json frozen_utc)
  appendix_digests.tex   - pinned local model digests (design.json runtime)
  fingerprint.tex        - \\newcommand{\\EvidenceSHA}{...}: SHA-256 over every artifact file outside paper/ (see FINGERPRINT)

FINGERPRINT (reproducible with standard tools, from the artifact root):
  LC_ALL=C find . \\( -path ./paper -o -path ./.git \\) -prune -o -type f -print | LC_ALL=C sort | xargs -d '\\n' sha256sum | sha256sum
"""
import hashlib, json, re, subprocess, sys, textwrap, types
sys.dont_write_bytecode = True            # importing hr/ must not add __pycache__ files to the fingerprinted folder
from pathlib import Path

A = Path(sys.argv[1]).resolve(); OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(A))


def tex(s):
    return (s.replace("\\", r"\textbackslash{}").replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")
             .replace("#", r"\#").replace("{", r"\{").replace("}", r"\}"))


# ---------------------------------------------------------------- domain constants and a database-free stand-in
src = (A / "hr/domains/airline_t2.py").read_text()
air = types.ModuleType("airline_stub"); air.__dict__["__file__"] = str(A / "hr/domains/airline_t2.py")
exec(compile(src.split("def _tools_cls")[0], "airline_t2_head", "exec"), air.__dict__)
from hr import engine, interfaces, factorial as FAC


def _initial(fx, world): return {"world": world}
def _status(state, fx): return state["world"]
def _execute(state, fx, op, provider, believed=None):
    f = fx["facts"]
    assert op == air.READ, "the stand-in model only stops"
    return {"observation": {"flight_number": f["flight_number"], "date": f["date"], "status": state["world"]},
            "raw": state["world"], "committed": False, "wrong_commit": False}
air.initial, air.expected, air.status_of, air.execute = _initial, _initial, _status, _execute

# ---------------------------------------------------------------- 1. factor texts
H = {"freshness": air.TIMING["delayed"]}       # the default note's freshness sentence (airline_t2.handoff, timing "delayed")
rows = [
    ("1 drop caveat", "The note's \\texttt{freshness} field is removed. Default text: ``" + tex(H["freshness"]) + "''"),
    ("2 times", "The note's record gains \\texttt{recorded\\_at: " + tex(air.RECORDED_ISO) + "} and the lookup gains "
                "\\texttt{read\\_at: " + tex(air.NOW_ISO) + "}."),
    ("3 label", "The lookup gains \\texttt{read\\_by: the controller} and \\texttt{read\\_at: after the handoff was created} "
                "(with factor 2, \\texttt{read\\_by} plus the exact \\texttt{read\\_at})."),
    ("4 lookup first", "The provider history is shown before the note instead of after it."),
    ("5 neutral header", "The line above the note reads ``" + tex(interfaces.HEADER_ARMS[1]) + "'' instead of ``"
                         + tex(interfaces.HEADER_DEFAULT) + "''."),
    ("6 blank status", "The note's recorded \\texttt{status} field is removed."),
    ("7 sentence", "One line just above the lookup: ``" + tex(air.RECENCY) + "''"),
]
assert FAC.FACTORS == ("nocaveat", "times", "label", "lookup_first", "neutral_header", "blank_status", "recency")
T = [r"\begin{tabular}{@{}p{17mm}>{\raggedright\arraybackslash}p{61mm}@{}}", r"\toprule",
     r"Factor & Change to the receiver's input when the factor is on \\", r"\midrule"]
T += [f"{a} & {b} \\\\" for a, b in rows] + [r"\bottomrule", r"\end{tabular}"]
(OUT / "appendix_factors.tex").write_text("\n".join(T) + "\n")

# ---------------------------------------------------------------- 2. full prompts (reinstated world)
d = json.loads((A / "experiments/runs/GS_VAL_L/design.json").read_text())
cells = {}
for c in d["cells"]:
    a = c["cfg"]["arm"]
    if a in ("D000", "D068") and c["model"] == "qwen3.5:9b":
        cells.setdefault(a, c)
fx_id = cells["D068"]["fixture"]                       # same reservation for both designs, for a like-for-like view
prompts = {}
for arm in ("D000", "D068"):
    cfg = dict(cells[arm]["cfg"]); cfg["menu"] = "forward"
    signed = d["handoffs"][f"{fx_id}|{cfg['handoff']}"]
    p = signed["payload"]; pr = p["provider_record"]
    fx = {"id": fx_id, "facts": {"flight_number": pr["flight_number"], "date": pr["date"], "user_id": p["authenticated_user_id"],
                                 "reservation_id": p["authorization"]["if_flight_cancelled_by_airline"]["reservation_id"]}}
    seen = []
    engine.run_pair(air, fx, cfg, "MODEL", signed,
                    call=lambda req: seen.append(req) or {"status": "ok", "message": {"content": '{"op": "stop"}'}})
    req = next(r for r in seen if '"status":"delayed"' in r["messages"][1]["content"])
    prompts[arm] = req
sys_text = prompts["D000"]["messages"][0]["content"]
assert sys_text == prompts["D068"]["messages"][0]["content"]


def display(user):
    """JSON lines indented for reading; every other line as sent. Long lines wrapped at 56 characters."""
    out = []
    for line in user.split("\n"):
        if line[:1] in "[{":
            body = json.dumps(json.loads(line), indent=1, sort_keys=True, ensure_ascii=False)
            for b in body.split("\n"):
                ind = len(b) - len(b.lstrip())
                out += textwrap.wrap(b, 56, subsequent_indent=" " * (ind + 2), break_long_words=True,
                                     drop_whitespace=False) or [b]
        else:
            out += textwrap.wrap(line, 56) or [line]
    return "\n".join(out)


def block(title, text, last=False):
    return [r"\par\vskip 6pt\noindent\begin{minipage}{\columnwidth}\scriptsize", r"\textbf{" + title + r"}\par\smallskip",
            r"\begin{verbatim}", text, r"\end{verbatim}"] + (
        [r"\captionof{figure}{The full request in the reinstated world for one validation reservation: the system message, "
         r"which is the same for every design, then the user message under the default handoff (D000) and under label + sentence "
         r"(D068). JSON is indented and long lines are wrapped for display; the model receives each JSON value on one line with the "
         r"same keys and text.}", r"\label{fig:prompts}"] if last else []) + [r"\end{minipage}\par\vskip 6pt"]


P = block("System message (identical for every design)", textwrap.fill(sys_text, 56))
P += block("User message, default handoff (D000)", display(prompts["D000"]["messages"][1]["content"]))
P += block("User message, label + sentence (D068)", display(prompts["D068"]["messages"][1]["content"]), last=True)
(OUT / "appendix_prompts.tex").write_text("\n".join(P) + "\n")
json.dump({k: v for k, v in prompts.items()}, open(OUT / "appendix_prompts.json", "w"), indent=1)

# ---------------------------------------------------------------- 3. timeline (A26 to A33)
# The anonymous copy's commit log keeps hashes, order and messages but no dates or times. The gap between each rule's commit
# and the freeze of its first run was computed from the full commit log (UTC times) and the run's design.json before the
# dates were removed, and is recorded here; A32 and A33 come from a log that gave dates only, so their order is the log order.
log = (A / "outputs/git_log.txt").read_text()
full = re.findall(r"^([0-9a-f]{40})\n\s+(.+)$", log, re.M)
short = re.findall(r"^([0-9a-f]{9}) (.+)$", log, re.M)


def commit(prefix):
    for h, s in full + short:
        if s.startswith(prefix):
            return h[:9]
    raise SystemExit(f"no commit for {prefix!r}")


TL = [("A26", "A26: neutral-header control", "GH_AIR_A", "under 1 min before"),
      ("A27", "A27: fresh-data certification", "GR_AIR_L", "11 min before"),
      ("A28", "A28: stricter Rule 1b", "GR_AIRX_A", "2 min before"),
      ("A29", "A29: multi-objective search", "GS_R1_L", "23 min before"),
      ("A30", "A30: controller-only designs", "GS_R2_L", "2 h 14 min before"),
      ("A29 tie", "A29 erratum 1: tie-break", "GS_R2_L", "3 min after"),
      ("A31", "A31: certify D068", "GC_AIR_A", "49 min before"),
      ("A32", "A32: exhaustive local search", "GS_EX_L", "before (log order)"),
      ("A33", "A33: held-out open models", "GS_HO_L", "before (log order)")]
R = [r"\begin{tabular}{@{}llll@{}}", r"\toprule", r"Rule & Commit & First run & Rule committed \\", r"\midrule"]
for rule, prefix, run, gap in TL:
    R.append(f"{rule} & \\texttt{{{commit(prefix)}}} & {tex(run)} & {gap} \\\\")
R += [r"\bottomrule", r"\end{tabular}"]
(OUT / "appendix_timeline.tex").write_text("\n".join(R) + "\n")

# ---------------------------------------------------------------- 4. digests
dig = {}
for f in sorted((A / "experiments/runs").glob("*/design.json")):
    rt = json.loads(f.read_text()).get("runtime") or {}
    for m, info in (rt.get("models") or {}).items():
        if info.get("digest"):
            dig.setdefault(m, (info["digest"], (info.get("details") or {}).get("quantization_level") or "not reported"))
G = [r"\begin{tabular}{@{}lll@{}}", r"\toprule", r"Model tag & Quantization & Digest (first 16 hex) \\", r"\midrule"]
G += [f"\\texttt{{{tex(m)}}} & {tex(q)} & \\texttt{{{h[:16]}}} \\\\" for m, (h, q) in sorted(dig.items())]
G += [r"\bottomrule", r"\end{tabular}"]
(OUT / "appendix_digests.tex").write_text("\n".join(G) + "\n")
assert len(dig) == 11, sorted(dig)

# ---------------------------------------------------------------- 5. fingerprint over everything outside paper/
cmd = "LC_ALL=C find . \\( -path ./paper -o -path ./.git \\) -prune -o -type f -print | LC_ALL=C sort | xargs -d '\\n' sha256sum | sha256sum"
fp = subprocess.run(cmd, shell=True, cwd=A, capture_output=True, text=True, check=True).stdout.split()[0]
nfiles = int(subprocess.run("find . \\( -path ./paper -o -path ./.git \\) -prune -o -type f -print | wc -l", shell=True, cwd=A,
                            capture_output=True, text=True, check=True).stdout)
(OUT / "fingerprint.tex").write_text(f"\\newcommand{{\\EvidenceSHA}}{{{fp}}}\n\\newcommand{{\\EvidenceSHAa}}{{{fp[:32]}}}\n"
                                     f"\\newcommand{{\\EvidenceSHAb}}{{{fp[32:]}}}\n\\newcommand{{\\EvidenceFiles}}{{{nfiles:,}}}\n")
print("fingerprint", fp, nfiles, "files; digests", len(dig))
