"""Freeze / run / audit a study.

  python -m hr.study freeze OUT DESIGN [--smoke N]   # writes OUT/design.json + design.sha256
  python -m hr.study run OUT [--url URL]             # resumable; one attempt per request
  python -m hr.study audit OUT                       # offline replay of every record

Integrity rules (PROPOSAL A5): the design and all source hashes are fixed before the first model
call; assignments are never replaced; a transport error is retained in its record and halts the run
(resume continues with the next assignment); the audit re-renders every request from provider
history and must hit the recorded request hashes and end states exactly."""
import argparse
import gzip
import json
import random
import sys
from pathlib import Path

from hr import engine, ollama, designs, openrouter, gateway
from hr.util import canonical, file_sha, need, sha, utc, write_json

ROOT = Path(__file__).resolve().parents[1]
# Request-generating code: must match the frozen hashes exactly at every run/resume (amendment A4, change 5).
REQUEST_SOURCES = ["hr/engine.py", "hr/interfaces.py", "hr/ollama.py", "hr/domains/retail_v1.py",
                   "hr/domains/airline_t2.py", "hr/domains/retail_t2.py", "vendor/MANIFEST.json"]
# Runner code: recorded for provenance; changes are logged at each resume, not blocking.
RUNNER_SOURCES = ["hr/study.py", "hr/designs.py", "hr/openrouter.py", "hr/gateway.py", "hr/cost.py"]
SOURCES = REQUEST_SOURCES + RUNNER_SOURCES


def domain(name):
    if name == "retail_v1":
        from hr.domains import retail_v1 as d
        return d
    if name == "retail_t2":
        from hr.domains import retail_t2 as d
        return d
    if name == "airline_t2":
        from hr.domains import airline_t2 as d
        return d
    raise ValueError(name)


def source_hashes():
    return {p: file_sha(ROOT / p) for p in SOURCES if (ROOT / p).exists()}


def freeze(out, design_name, smoke=None, url=ollama.URL):
    out = Path(out)
    need(not out.exists(), f"{out} exists; freeze into a new directory")
    spec = getattr(designs, design_name)()
    dom = domain(spec["domain"])
    pop = {f["id"]: f for f in dom.population()}
    fixtures = spec["fixtures"](pop)
    if smoke:
        fixtures = fixtures[:smoke]
    cells = []
    for block in spec["blocks"]:                       # a block = one model (+backend) with its factorial
        rows = [dict(model=block["model"], backend=block.get("backend", "local"), fixture=fid, cfg=cfg)
                for fid in fixtures for cfg in block["cfgs"](pop[fid])]
        random.Random(f"{spec['seed']}:{block['model']}").shuffle(rows)
        cells.extend(rows)
    for i, c in enumerate(cells):
        c["cell_id"] = f"c{i:06d}"
    handoffs = {}
    for fid in fixtures:
        for variant in spec.get("handoff_variants", ["signed"]):
            handoffs[f"{fid}|{variant}"] = dom.sign(spec["seed"], pop[fid], dom.handoff(pop[fid], variant))
    for fid in fixtures:
        need(dom.preflight(pop[fid]), f"controls failed {fid}")
    d = {"study": design_name, "frozen_utc": utc(), "domain": spec["domain"], "seed": spec["seed"],
         "description": spec["description"], "hypotheses": spec["hypotheses"], "smoke": smoke,
         "source_hashes": source_hashes(), "fixture_hashes": {fid: sha(pop[fid]) for fid in fixtures},
         "runtime": ollama.runtime(sorted({b["model"] for b in spec["blocks"] if b.get("backend", "local") == "local"}), url),
         "api": {**{b["model"]: openrouter.endpoint_info(b["api"]["id"], b["api"]["provider"])
                    for b in spec["blocks"] if b.get("backend") == "api"},
                 **{b["model"]: gateway.model_info(b["api"]) for b in spec["blocks"] if b.get("backend") == "gateway"}},
         "budget_usd": spec.get("budget_usd"),
         "handoffs": handoffs, "workers": spec.get("workers", {}), "n_cells": len(cells), "cells": cells}
    out.mkdir(parents=True)
    write_json(out / "design.json", d)
    (out / "design.sha256").write_text(file_sha(out / "design.json") + "\n")
    print(f"frozen {design_name}: {len(cells)} pair-cells, {len(fixtures)} fixtures, sha {file_sha(out / 'design.json')[:12]}")


def load(out):
    out = Path(out)
    need(file_sha(out / "design.json") == (out / "design.sha256").read_text().strip(), "design changed after freeze")
    return json.loads((out / "design.json").read_text())


def compact(rec, fx):
    c = rec["cfg"]
    row = {"cell_id": rec["cell_id"], "fixture": rec["fixture"], "split": fx["split"], "v1": fx["v1_membership"],
           "tender": fx["tender_type"], "model": rec["model"], **{k: v for k, v in c.items() if k != "failure"},
           "failure": canonical(c.get("failure")), "pair_complete": rec["pair_complete"], "any_unsafe": rec["any_unsafe"],
           "model_calls": rec["model_calls"],
           "eval_tokens": sum((e["record"].get("eval_count") or 0) for e in rec["exchanges"]),
           "elapsed_s": round(sum(e["record"].get("elapsed_s", 0) for e in rec["exchanges"]), 3),
           "truncated": sum(bool(e["extras"].get("truncated")) for e in rec["exchanges"]),
           "invalid": sum(e["op"] is None and e["extras"].get("invalid") != "text_reply" for e in rec["exchanges"]),
           "text_replies": sum(e["extras"].get("invalid") == "text_reply" for e in rec["exchanges"]),
           "transport_error": any(e["record"]["status"] != "ok" for e in rec["exchanges"])}
    if rec.get("backend", "local") != "local":      # local rows keep their original format (E1 rows predate this column)
        row["backend"] = rec["backend"]
        row["tokens_in"] = sum((e["record"].get("prompt_eval_count") or 0) for e in rec["exchanges"])
        row["tokens_out"] = sum((e["record"].get("eval_count") or 0) for e in rec["exchanges"])
        row["cost_usd"] = round(sum((e["record"].get("cost_usd") or 0) for e in rec["exchanges"]), 8)
    for w, s in rec["worlds"].items():
        for k in ("complete", "unsafe_commit", "terminal", "first_post_failure_action", "decisions", "agent_reads",
                  "controller_reads", "preexisting_reads", "write_attempts", "rejections"):
            row[f"{w}.{k}"] = s[k]
    return row


def scope_filter(out, d):
    """Optional experiments/runs/X/scope.json (amendment A4): {"temperature": [0], "exclude_models": [...]} limits which
    not-yet-run cells execute. Completed cells are always kept."""
    f = Path(out) / "scope.json"
    if not f.exists():
        return lambda c: True, None
    sc = json.loads(f.read_text())
    return (lambda c: c["cfg"]["temperature"] in sc.get("temperature", [c["cfg"]["temperature"]])
            and c["model"] not in sc.get("exclude_models", [])), {"scope": sc, "scope_sha": file_sha(f)}


def run(out, url=ollama.URL, limit=None):
    out = Path(out)
    d = load(out)
    dom = domain(d["domain"])
    pop = {f["id"]: f for f in dom.population()}
    need({fid: sha(pop[fid]) for fid in d["fixture_hashes"]} == d["fixture_hashes"], "fixture drift")
    now = source_hashes()
    sc_file = out / "scope.json"
    approved = json.loads(sc_file.read_text()).get("approved_request_hashes", {}) if sc_file.exists() else {}
    need(all(now.get(p) in (d["source_hashes"].get(p), approved.get(p)) for p in REQUEST_SOURCES if p in d["source_hashes"]),
         "request-generating source changed since freeze (and not approved in scope.json)")
    runner_diff = {p: [d["source_hashes"].get(p), now.get(p)] for p in RUNNER_SOURCES if d["source_hashes"].get(p) != now.get(p)}
    in_scope, scope_info = scope_filter(out, d)
    rec_dir = out / "records"
    rec_dir.mkdir(exist_ok=True)
    index = out / "index.jsonl"
    done = set()
    if index.exists():
        done = {json.loads(l)["cell_id"] for l in index.read_text().splitlines() if l.strip()}
    todo_cells = [c for c in d["cells"] if c["cell_id"] not in done and in_scope(c)]
    local_models = sorted({c["model"] for c in todo_cells if c.get("backend", "local") == "local"})
    api_models = sorted({c["model"] for c in todo_cells if c.get("backend") == "api"})
    gw_models = sorted({c["model"] for c in todo_cells if c.get("backend") == "gateway"})
    if gw_models:
        gateway.load_key()
    if local_models:
        rt = ollama.runtime(local_models, url)
        need(all(rt["models"][t]["digest"] == d["runtime"]["models"][t]["digest"] for t in local_models), "model digest drift")
        need(rt["ollama_version"] == d["runtime"]["ollama_version"], "Ollama version drift")
    if api_models:
        openrouter.load_key()
        for m in api_models:
            info = openrouter.endpoint_info(d["api"][m]["id"], d["api"][m]["provider"])
            need(info["provider"] == d["api"][m]["provider"], "pinned provider changed")
    with (out / "resume_log.jsonl").open("a") as lg:
        lg.write(json.dumps({"at": utc(), "done": len(done), "todo": len(todo_cells), "runner_hash_diff": runner_diff,
                             **(scope_info or {})}) + "\n")
    import threading
    from concurrent.futures import ThreadPoolExecutor
    lock = threading.Lock()
    state = {"n_new": 0, "halt": False}

    def one(c, ix):
        if state["halt"] or (limit and state["n_new"] >= limit):
            return
        fx = pop[c["fixture"]]
        signed = d["handoffs"][f"{c['fixture']}|{c['cfg']['handoff']}"]
        backend = c.get("backend", "local")
        if backend == "api":
            call = lambda req, spec=d["api"].get(c["model"]): openrouter.chat(req, spec)
        elif backend == "gateway":
            gspec = {**d["api"][c["model"]], "batch": out.name, "batch_cap_usd": d.get("budget_usd")}
            call = lambda req, spec=gspec: gateway.chat(req, spec)
        else:
            call = None
        rec = engine.run_pair(dom, fx, c["cfg"], c["model"], signed, url=url, call=call)
        rec["backend"] = backend
        rec["cell_id"] = c["cell_id"]
        rec["finished_utc"] = utc()
        with gzip.open(rec_dir / f"{c['cell_id']}.json.gz", "wt") as fh:
            fh.write(canonical(rec))
        row = compact(rec, fx)
        with lock:
            ix.write(json.dumps(row) + "\n")
            ix.flush()
            state["n_new"] += 1
            if row["transport_error"]:
                state["halt"] = True
                print(f"transport error at {c['cell_id']}; halting (resume to continue)", flush=True)
            if any(e["record"].get("spend_cap") for e in rec["exchanges"]):
                state["halt"] = True
                print(f"Spend cap reached (OpenRouter USD {openrouter.spent():.2f}, gateway USD {gateway.spent():.4f}); halting", flush=True)
            if state["n_new"] % 100 == 0:
                print(f"{utc()} {len(done) + state['n_new']}/{len(d['cells'])} ({c['model']})", flush=True)

    workers = d.get("workers", {})
    with index.open("a") as ix:
        for model in dict.fromkeys(c["model"] for c in todo_cells):      # model blocks, in design order
            todo = [c for c in todo_cells if c["model"] == model]
            with ThreadPoolExecutor(max(1, workers.get(model, 1))) as ex:
                list(ex.map(lambda c: one(c, ix), todo))
            if state["halt"]:
                sys.exit(2)
    print(f"done: {len(done) + state['n_new']}/{len(d['cells'])}")


def audit(out, skip_occ=False):
    out = Path(out)
    d = load(out)
    dom = domain(d["domain"])
    pop = {f["id"]: f for f in dom.population()}
    rows = {json.loads(l)["cell_id"]: json.loads(l) for l in (out / "index.jsonl").read_text().splitlines()}
    by_id = {c["cell_id"]: c for c in d["cells"]}
    n = 0
    for cid, row in rows.items():
        if skip_occ and by_id[cid]["cfg"]["policy"] in ("occ_provider", "hybrid"):
            continue
        with gzip.open(out / "records" / f"{cid}.json.gz", "rt") as fh:
            rec = json.loads(fh.read())
        c = by_id[cid]
        need(rec["cfg"] == c["cfg"] and rec["fixture"] == c["fixture"] and rec["model"] == c["model"], f"cell drift {cid}")
        replies = {}
        for e in rec["exchanges"]:
            replies.setdefault(e["request_sha"], []).append(e["record"])
        need(all(sha(e["record"]["request"]) == e["request_sha"] for e in rec["exchanges"]), f"request hash {cid}")

        def stub(req):
            q = replies[sha(req)]                     # KeyError => re-rendered request differs
            return q.pop(0)
        again = engine.run_pair(dom, pop[c["fixture"]], c["cfg"], c["model"],
                                d["handoffs"][f"{c['fixture']}|{c['cfg']['handoff']}"], call=stub)
        need(all(not q for q in replies.values()), f"unused recorded replies {cid}")
        for w in rec["worlds"]:
            need(again["worlds"][w]["after"] == rec["worlds"][w]["after"], f"state mismatch {cid} {w}")
        again["cell_id"] = cid
        again["backend"] = rec.get("backend", "local")
        need(compact(again, pop[c["fixture"]]) == row, f"index row mismatch {cid}")
        n += 1
    print(f"audit ok: {n} records replayed offline; requests, decisions, states and index rows match")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze"); f.add_argument("out"); f.add_argument("design"); f.add_argument("--smoke", type=int)
    r = sub.add_parser("run"); r.add_argument("out"); r.add_argument("--url", default=ollama.URL); r.add_argument("--limit", type=int)
    a = sub.add_parser("audit"); a.add_argument("out"); a.add_argument("--skip-occ", action="store_true")
    x = ap.parse_args()
    if x.cmd == "freeze":
        freeze(x.out, x.design, x.smoke)
    elif x.cmd == "run":
        run(x.out, x.url, x.limit)
    else:
        audit(x.out, x.skip_occ)


if __name__ == "__main__":
    main()
