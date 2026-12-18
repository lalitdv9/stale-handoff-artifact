# Anonymous artifact for "Zero Wrong Actions Is Not Robustness: Multi-Objective Search for Stale-State Handoffs in LLM Agents"

Code, frozen designs and run results behind every number in the paper, anonymized for double-blind review.

```
hr/            experiment harness: paired hidden-world engine, domains (tau-bench Retail, tau2 Airline), model backends, study runner
freshguard/    the guard library (strip stale status, label fresh reads, re-issue the note, conditional write)
analysis/      statistics and scoring scripts
tests/         unit tests (most need the benchmark sources in vendor/, which are not included)
experiments/   runs/ (one folder per run used in the paper), config/ (item sets, design hashes, rates, spend ledger)
outputs/       plain-text reports of the search, validation, confirmation, exhaustive search and held-out models
paper/         paper sources (AAAI format), build_numbers.py, build_appendix.py and the generated numbers, tables and figures
```

## Rebuild every number in the paper

```
pip install -r requirements.lock          # the editable vendor/ lines will fail; they are not needed for this step
python -I paper/build_numbers.py          # reads only experiments/runs/*/index.jsonl and experiments/config/
```

This writes `paper/generated/` (numbers.tex, numbers.json, all tables and figures). The paper text (`paper/latex/main_aaai.tex`) uses only `\N{key}` macros
from `numbers.tex`, so no result is typed by hand, and a missing key stops the build. Compile with
`pdflatex main_aaai; bibtex main_aaai; pdflatex main_aaai; pdflatex main_aaai` inside `paper/latex/`.

## Where each result comes from

| Paper element | Run folders in `experiments/runs/` |
|---|---|
| Fig. 2 (first action after a failed lookup) | E1 |
| Table 2, Fig. 3, Table 3 (hand-picked presentations) | G1R_AIR, G1X_AIR, G2_AIR, G2_RET, ANCHOR_AIR, GB_*, GD_*, GI_*, GM_*, GP_*, GV_*, GH_*, LAB_*, P1_AIR, P2_AIR |
| Fig. 4 (all 128 designs; panel b adds gpt-6.1-sol) | GS_R1_L, GS_R2_L, GS_EX_L, GS_EX_SOL |
| Table 6 (search rounds 1 and 2) | GS_R1_L, GS_R2_L |
| Section 5: surrogate check, random baseline, five-model front | GS_EX_L, GS_EX_SOL, with the frozen predictions in `experiments/config/a29_round2.json` |
| Section 5: determinism check | GS_EX_DET |
| Section 5: repeat samples on terra and sol | GS_REP_F, GS_REP2_F, with GS_VAL_F (seed 11) |
| Table 4, Table 7 (validation, seven models) | GS_VAL_L, GS_VAL_F |
| Fig. 5 (ablation) | GC_ABL_L, GC_ABL_F |
| Table 5 (confirmation and Retail transfer) | GR_AIR_L, GR_AIR_F, GR_AIRX_A, GR_AIRX_B, GR_AIRX_F, GR_RET_L, GR_RET_F, GC_AIR_A, GC_AIR_B, GC_AIR_F, GC_RET_L, GC_RET_F |
| Section 6, Table 8 (held-out open-weight models) | GS_HO_L |
| Retail default baseline (Section 6) | E4M, ANCHOR_RET |

Each run folder has `design.json` (frozen with its hash before any model call), `design.sha256` and `index.jsonl` (one line per pair: item, cell, outcome, audit status).
`outputs/` holds the reports written by the scripts in `analysis/`. The closed-weight models are referred to by their model names (gpt-6.1-terra, gpt-6.1-sol, gemini-4-hydrogen); the paper calls them terra, sol and hydrogen.
In `hr/designs.py`, `FLAGSHIPS` means the two newest open-weight models, Qwen4 35B-A3B and gpt-oss 20B. Labels such as A29 in the code match the rule numbers in the paper's Appendix B.

## Not included

- `records/` folders (full request and response logs), which are large; they are needed only for the offline replay audit (`python -m hr.study audit`). Every run here passed that audit.
- `vendor/` (pinned tau-bench and tau2-bench sources). Most tests and any new model run need it; rebuilding the paper numbers does not.
- Project notes, logs and runs that the paper does not use.

## Anonymization

Names, paths, dates and other identifying details were removed or made neutral in text, comments and configuration. No design, run result or number changed.

## Fingerprint

The paper (Appendix C.4) prints a SHA-256 fingerprint of every file in this repository outside `paper/` and `.git`. Recompute it with standard tools:

```
LC_ALL=C find . \( -path ./paper -o -path ./.git \) -prune -o -type f -print | LC_ALL=C sort | xargs -d '\n' sha256sum | sha256sum
```

A mirror that anonymizes by replacing words inside files changes those files' bytes, so check the fingerprint and each run's `design.sha256` on an unmodified copy, such as a clone of the released repository. Rebuilding the numbers (`python -I paper/build_numbers.py`) does not depend on such replacements.

`python -I paper/build_appendix.py . paper/generated` regenerates the appendix's prompt texts, model digests and the fingerprint.
The prompts are rendered by `hr/engine.py` and `hr/interfaces.py` with a stand-in for the tau2 database call only (the controller's lookup returns the hidden world's flight status).
