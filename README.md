> **Reviewers: start with `ARTIFACT_README.md`.** It maps each result in the paper to its run folders and lists what this anonymous copy leaves out. Folders named below that are not present (docs/, vendor/, status files) were left out on purpose.

# Who Refreshes State After an Agent Handoff?

Research code, experiments and tools for studying how LLM agents handle a handoff whose recorded state may have gone stale,
and the `freshguard` mitigation library.

```
hr/            experiment harness: paired hidden-world engine, domains (tau-bench Retail, tau2 Airline), backends, study runner
freshguard/    the guard library (strip stale status, label fresh reads, re-issue the note, conditional write) + README
analysis/      statistics (Wilson, cluster bootstrap, GEE, TOST), summaries, and the recount of the presentation study
tests/         60 tests (engine, policies, backends against mock servers, guard equivalence, presentation options)
experiments/   everything the experiments produced: runs/ (44), config/ (rates, design hashes, spend ledgers), INDEX.md (catalog)
paper/         the paper sources (AAAI format), build_numbers.py and the generated numbers, tables and figures
docs/          novelty scan, Phase 2 plan
vendor/        pinned benchmark sources (git-ignored; see vendor/MANIFEST.json): tau-bench, tau2-bench, v1 artifact
PROPOSAL.md TASKS.md AMENDMENTS.md   frozen proposal and the dated, append-only amendment log (A1-A25)
STATUS.md RESUME.md                  live status and how to resume
```

**Find an experiment:** `experiments/INDEX.md` lists every run with its amendment, models, size, audit status and key result.
**Audit a run offline:** `PYTHONPATH=. .venv/bin/python -m hr.study audit experiments/runs/E1` (replays every recorded request, decision and end state).
**Run the tests:** `.venv/bin/python -m pytest -q tests/`.
**Environment:** Python 3.13 in `.venv` (`requirements.lock`); local models via Ollama; frontier models via the optional gateway backend (key from the environment, never stored).
**Rules this repository follows:** designs and hashes are frozen before any model call; decision rules are written into `AMENDMENTS.md` before each run; no failed assignment is replaced; every run passes the offline replay audit.
