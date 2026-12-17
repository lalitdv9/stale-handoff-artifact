# Anonymous artifact for "Zero Wrong Actions Is Not Robustness: Multi-Objective Search for Stale-State Handoffs in LLM Agents"

This folder holds the code, the frozen designs, the run indexes, the dated amendment log and the paper sources behind every number in the paper.
It has been anonymized for double-blind review (see "Anonymization" below).

## Rebuild every number in the paper

```
pip install -r requirements.lock          # the editable vendor/ lines will fail; they are not needed for this step
python -I paper/build_numbers.py          # reads only experiments/runs/*/index.jsonl and experiments/config/
```

This writes `paper/generated/` (numbers.tex, numbers.json, all tables and figures). The paper text (`paper/latex/main_aaai.tex`) uses only `\N{key}` macros
from `numbers.tex`, so no result is typed by hand. `build_numbers.py` also checks its own results with assertions (for example, the signs of the fitted factor effects).
Compile with `pdflatex main_aaai; bibtex main_aaai; pdflatex main_aaai; pdflatex main_aaai` inside `paper/latex/`.

## Where each result comes from

| Paper element | Amendments | Run folders in `experiments/runs/` |
|---|---|---|
| Fig. 2 (first action after a failed lookup) | A1 to A4, A10 | E1 (greedy cells) |
| Table 2, Fig. 3, Table 3 (hand-picked presentations, two-objective view) | A9 to A26 | G1R_AIR, G1X_AIR, G2_AIR, G2_RET, ANCHOR_AIR, GB_*, GD_*, GI_*, GM_*, GP_*, GV_*, GH_*, LAB_* |
| Fig. 4 (all 128 designs; panel b adds gpt-6.1-sol) | A29, A30, A32 | GS_R1_L, GS_R2_L, GS_EX_L (the other 102 designs), GS_EX_SOL |
| Table 6 (search rounds 1 and 2, 4 local models, 30 reservations) | A29, A30 | GS_R1_L (round 1), GS_R2_L (round 2 and controller-only designs) |
| Section 5, "All 128 designs, and one hard model" (surrogate check, random baseline, five-model front) | A32 | GS_EX_L, GS_EX_SOL; frozen predictions in `experiments/config/a29_round2.json` |
| Section 5, repeat samples of label + sentence on terra and sol | A32 | GS_REP_F (seeds 12, 13) with the D068 rows of GS_VAL_F (seed 11) |
| Section 5, determinism check | A32 | GS_EX_DET |
| Section 6, "Seven more models", Table 8 (held-out open models) | A33 | GS_HO_L |
| Section 5, repeat samples of the neutral-header variant and the reconciled note on terra and sol | A33 | GS_REP2_F (seeds 12, 13), with GS_VAL_F (seed 11, D084) |
| Table 4, Table 7 (validation, all 7 models, 60 reservations) | A29, A30 | GS_VAL_L, GS_VAL_F |
| Fig. 5 (ablation: label only, sentence only) | A31 (exploratory) | GC_ABL_L, GC_ABL_F |
| Table 5, reconciled note (certification and Retail transfer) | A27, A28 | GR_AIR_L, GR_AIR_F, GR_AIRX_A, GR_AIRX_B, GR_AIRX_F, GR_RET_L, GR_RET_F |
| Table 5, label + sentence (certification and Retail transfer) | A31 | GC_AIR_A, GC_AIR_B, GC_AIR_F, GC_RET_L, GC_RET_F |
| Retail default baseline (Section 6) | A8, A10, A9 | E4M, ANCHOR_RET |
| Table 8 (pre-specified rules and outcomes) | A9 to A31 | `AMENDMENTS.md` |

`outputs/` has plain-text copies of the search, validation and certification tables as produced by `analysis/a29.py`, `analysis/a27_certify.py` and `analysis/a31.py`, the A32 reports (`outputs/a32_*.txt`) produced by `analysis/a32.py`, and the A33 reports (`outputs/a33_*.txt`) produced by `analysis/a33.py`. The cancelled flagship part of A33 is recorded in `outputs/a33_part2_picks_NOT_RUN.txt`; no flagship pair was scored. `paper/build_numbers.py` recomputes every A32 number from the run files independently of `analysis/a32.py` and asserts that the headline counts agree.
`outputs/git_log.txt` lists every commit from A26 onward with its UTC time, so the order of rules and data can be checked.

Each run folder has `design.json` (frozen before any model call), `design.sha256` and `index.jsonl` (one line per pair: items, cell, outcome, audit status).
`experiments/INDEX.md` catalogs all runs. Its last column refers to table numbers of an earlier draft, not to this paper.

## Not included

- `records/` folders (full request and response logs). They are large and are needed only for the offline replay audit (`python -m hr.study audit`), which therefore cannot be re-run from this copy. Every run used in the paper passed that audit before this copy was made (see `experiments/INDEX.md`).
- `vendor/` (pinned tau-bench and tau2-bench sources). Some tests and new model runs need it; rebuilding the paper numbers does not.
- `.git`, virtual environments, secrets and API keys, working notes, and the folder of an earlier draft of the paper for a different venue.

## Anonymization

Changes made in this copy only:
1. `AMENDMENTS.md`, A5 and A11: the name of the gateway platform, its base URL and the organization that runs it are removed (see also item 5).
2. `hr/gateway.py` and one comment in `hr/designs.py`: the platform's name is removed from comments. The gateway host is read from the environment and is not stored anywhere.
3. `requirements.lock`: a local absolute path is replaced by `./vendor/tau2-bench`.
4. The paper folder was replaced by the anonymous submission's sources.
5. Tool and vendor names unrelated to the study's models were made generic: commit co-author trailers were removed from `outputs/git_log.txt`, a third vendor's model names in the gateway model lists of A11 and A33 (and `outputs/a33_part2_picks_NOT_RUN.txt`) were replaced by "a third vendor's models", one sentence of A33 about the tool that drafted it was removed, and one test uses a placeholder model name for an unconfirmed rate. No rule, outcome or number changed.

The hosted models are referred to by their API names (gpt-6.1-terra, gpt-6.1-sol, gemini-4-hydrogen); the paper calls them terra, sol and hydrogen.

## Fingerprint

The paper prints a SHA-256 fingerprint of every file in this folder outside `paper/` (code, frozen designs, run indexes,
the amendment log, outputs, this guide). Recompute it from this folder with standard tools:

```
LC_ALL=C find . \( -path ./paper -o -path ./.git \) -prune -o -type f -print | LC_ALL=C sort | xargs -d '\n' sha256sum | sha256sum
```

`paper/` is excluded because it holds the paper itself, which prints the fingerprint; `.git` is excluded so that a clone gives the same value.
`paper/build_appendix.py` regenerates the appendix's prompt texts, rule timeline, model digests and the fingerprint from this folder:
`python -I paper/build_appendix.py . paper/generated`. The prompts are rendered by `hr/engine.py` and `hr/interfaces.py`
with a stand-in for the tau2 database call only (the controller's lookup returns the hidden world's flight status).

## Errata

See `ERRATA.md`.
