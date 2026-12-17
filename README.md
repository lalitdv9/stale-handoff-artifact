# Anonymous artifact for "Zero Wrong Actions Is Not Robustness: Multi-Objective Search for Stale-State Handoffs in LLM Agents"

This repository holds the code, the frozen designs, the run indexes, the dated amendment log and the paper sources behind every number in the paper.
It has been anonymized for double-blind review (see "Anonymization" below).

```
hr/            experiment harness: paired hidden-world engine, domains (tau-bench Retail, tau2 Airline), model backends, study runner
freshguard/    the guard library (strip stale status, label fresh reads, re-issue the note, conditional write)
analysis/      statistics and the scoring scripts of A22 to A33
tests/         unit tests (most need the benchmark sources in vendor/, which are not included)
experiments/   runs/ (one folder per run), config/ (rates, item sets, design hashes, spend ledger), INDEX.md (run catalog)
outputs/       plain-text reports of the search, validation, certification, A32 and A33, and the commit log
paper/         paper sources (AAAI format), build_numbers.py, build_appendix.py and the generated numbers, tables and figures
AMENDMENTS.md  the numbered, append-only amendment log: every decision rule, written before the data it judges
ERRATA.md      corrections to AMENDMENTS.md
```

## Rebuild every number in the paper

```
pip install -r requirements.lock          # the editable vendor/ lines will fail; they are not needed for this step
python -I paper/build_numbers.py          # reads only experiments/runs/*/index.jsonl and experiments/config/
```

This writes `paper/generated/` (numbers.tex, numbers.json, all tables and figures). The paper text (`paper/latex/main_aaai.tex`) uses only `\N{key}` macros
from `numbers.tex`, so no result is typed by hand, and a missing key stops the build. `build_numbers.py` also checks its own results with assertions.
Compile with `pdflatex main_aaai; bibtex main_aaai; pdflatex main_aaai; pdflatex main_aaai` inside `paper/latex/`.

## Where each result comes from

| Paper element | Amendments | Run folders in `experiments/runs/` |
|---|---|---|
| Fig. 2 (first action after a failed lookup) | A1 to A4, A10 | E1 |
| Table 2, Fig. 3, Table 3 (hand-picked presentations, two-objective view) | A9 to A26 | G1R_AIR, G1X_AIR, G2_AIR, G2_RET, ANCHOR_AIR, GB_*, GD_*, GI_*, GM_*, GP_*, GV_*, GH_*, LAB_* |
| Fig. 4 (all 128 designs; panel b adds gpt-6.1-sol) | A29, A30, A32 | GS_R1_L, GS_R2_L, GS_EX_L (the other 102 designs), GS_EX_SOL |
| Table 6 (search rounds 1 and 2, four open-weight models, 30 reservations) | A29, A30 | GS_R1_L, GS_R2_L |
| Section 5, "All 128 designs, and one hard model" (surrogate check, random baseline, five-model front) | A32 | GS_EX_L, GS_EX_SOL; frozen predictions in `experiments/config/a29_round2.json` |
| Section 5, determinism check | A32 | GS_EX_DET |
| Section 5, repeat samples on terra and sol | A32, A33 | GS_REP_F (label + sentence, seeds 12, 13), GS_REP2_F (neutral-header variant and reconciled note, seeds 12, 13), with GS_VAL_F (seed 11) |
| Table 4, Table 7 (validation, all seven models, 60 reservations) | A29, A30 | GS_VAL_L, GS_VAL_F |
| Fig. 5 (ablation: label only, sentence only) | A31 (exploratory) | GC_ABL_L, GC_ABL_F |
| Table 5, reconciled note (confirmation and Retail transfer) | A27, A28 | GR_AIR_L, GR_AIR_F, GR_AIRX_A, GR_AIRX_B, GR_AIRX_F, GR_RET_L, GR_RET_F |
| Table 5, label + sentence (confirmation and Retail transfer) | A31 | GC_AIR_A, GC_AIR_B, GC_AIR_F, GC_RET_L, GC_RET_F |
| Section 6, "Seven more models", Table 8 (held-out open-weight models) | A33 | GS_HO_L |
| Retail default baseline (Section 6) | A8, A9, A10 | E4M, ANCHOR_RET |
| Tables 9 and 10 (pre-specified rules and outcomes) | A9 to A33 | `AMENDMENTS.md` |
| Table 12 (rule commits before data) | A26 to A33 | `outputs/git_log.txt` and each run's `design.json` |

`outputs/` holds the reports written by `analysis/a29.py`, `analysis/a27_certify.py`, `analysis/a31.py`, `analysis/a32.py` and `analysis/a33.py`.
Part 2 of A33, a test of two flagship closed-weight models, was cancelled before any scored pair. Its picks and rules stay in `AMENDMENTS.md` and `outputs/a33_part2_picks_NOT_RUN.txt` because they were committed in advance; no flagship model appears in any run or result. Elsewhere (A2 and `FLAGSHIPS` in `hr/designs.py`) "flagships" means the two newest open-weight models, Qwen4 35B-A3B and gpt-oss 20B.
`AMENDMENTS.md` is append-only, so early entries keep plans that later entries changed or dropped (for example a planned API arm for open-weight models and several designs marked "never run"); the latest entry on a topic is the one that holds, and `ERRATA.md` lists the corrections.
`outputs/git_log.txt` lists every commit from A26 onward (hashes, order and messages), so the order of rules and data can be checked.
Each run folder has `design.json` (frozen before any model call), `design.sha256` and `index.jsonl` (one line per pair: items, cell, outcome, audit status).
`experiments/INDEX.md` lists every run, including pilots and runs the paper does not use, so no run is hidden.

## Not included

- `records/` folders (full request and response logs). They are large and are needed only for the offline replay audit (`python -m hr.study audit`), which therefore cannot be re-run from this copy. Every run used in the paper passed that audit before this copy was made (see `experiments/INDEX.md`).
- `vendor/` (pinned tau-bench and tau2-bench sources and the archived pilot artifact). Most tests and any new model run need it; rebuilding the paper numbers does not.
- The project proposal, because it names an earlier version of this work. Its hypotheses and their outcomes are reported in the paper's Appendix B.
- The report of the E0 drift check (`experiments/runs/e0/`, listed in `experiments/INDEX.md`); it has no scored pairs and the paper does not use it.
- Secrets and API keys, virtual environments, status files and working notes.

## Anonymization

Changes made in this copy only. No rule, threshold, design, item set or result changed.
1. `AMENDMENTS.md`, A5 and A11: the name of the gateway platform, its base URL and the organization that runs it are removed.
2. `hr/gateway.py` and one comment in `hr/designs.py`: the platform's name is removed from comments. The gateway host is read from the environment and is not stored anywhere.
3. `requirements.lock`: a local absolute path is replaced by `./vendor/tau2-bench`.
4. The paper folder holds the anonymous submission's sources.
5. Tool and vendor names unrelated to the study's models were made generic: commit co-author trailers were removed from `outputs/git_log.txt`, a third vendor's model names in A11, A33 and `outputs/a33_part2_picks_NOT_RUN.txt` were replaced by "a third vendor's models", one sentence of A33 about the tool that drafted it was removed, and one test uses a placeholder model name for an unconfirmed rate.
6. `AMENDMENTS.md`: the completion note to A32 describing these edits was reworded; "my reading" became "the study's reading" (A13, A33); "the author's decision" became "the authors' decision" (seven places); a venue name in the plan of A11 and the word "company" before "gateway" in A5 were removed.
7. The pinned pilot artifact's folder name in `hr/domains/retail_v1.py` and `hr/domains/airline_t2.py` was made neutral (`vendor/v1_artifact`).
8. The project proposal and a stale top-level README were removed, and `experiments/INDEX.md` lost a column that referred to table numbers of an earlier draft.
9. Calendar dates and times were removed from `AMENDMENTS.md`, `outputs/`, `experiments/config/` and two code comments; the commit log keeps hashes, order and messages. Each run's `design.json` is unchanged, because its hash is checked.

The closed-weight models are referred to by their model names (gpt-6.1-terra, gpt-6.1-sol, gemini-4-hydrogen); the paper calls them terra, sol and hydrogen.

## Fingerprint

The paper (Appendix C.4) prints a SHA-256 fingerprint of every file in this repository outside `paper/` and `.git`. Recompute it with standard tools:

```
LC_ALL=C find . \( -path ./paper -o -path ./.git \) -prune -o -type f -print | LC_ALL=C sort | xargs -d '\n' sha256sum | sha256sum
```

`paper/` is excluded because it holds the paper itself, which prints the fingerprint; `.git` is excluded so that a clone gives the same value.
`python -I paper/build_appendix.py . paper/generated` regenerates the appendix's prompt texts, rule timeline, model digests and the fingerprint.
The prompts are rendered by `hr/engine.py` and `hr/interfaces.py` with a stand-in for the tau2 database call only (the controller's lookup returns the hidden world's flight status).
