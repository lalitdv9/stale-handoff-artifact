# PROPOSAL (frozen at T0, 2026-12-09T00:34:23Z)

Title: Signed but Stale: Who Refreshes State After an Agent Handoff?

Changes only via dated, user-approved entries in AMENDMENTS.md.

## Context
I reviewed v1 (`~/Downloads/PAPER.pdf` / `PAPER.tex`) and its artifact (`~/Downloads/AGENTARCH_ARTIFACT.zip`). Checksums pass and all audits reproduce byte for byte. It is too thin for a main track:
- 2 small models
- 31 orders, all in one domain
- output limited to a single enum field
- failure wording examined only post hoc
- no costly writes
- no comparison with published mechanisms

A literature survey (17 arXiv queries, Dec 2026) confirmed that no paper repeats the design, and that all 14 cited references exist.

**Decisions so far:**
- Venue: ASE 2027 research track (10+2 pages, double-blind); fallback ACL ARR. **You confirm the deadline**, since web search is blocked here.
- Local models first. Paid APIs only after the local results pass the gate, with your approval per batch.
- Everything runs on this Mac (M3 Max, 64 GB, Ollama 0.40.21).
- Paper source: `~/Downloads/PAPER.tex`, compiled with `tectonic`.


# PART A: Research proposal (frozen at T0)

### A1. Problem
After a handoff, a receiver agent inherits state that may have changed silently at the provider. A cryptographic signature proves the handoff was not altered; it says nothing about whether the facts are still current. Who should re-establish freshness: the receiving LLM, the controller, or the provider?

### A2. Gap
- **Handoff benchmarks use static worlds:** HSC-Bench 2610.36523, Chen 2611.07483 and 2612.04274, LaunderBench 2611.38579.
- **Freshness mechanisms assume someone refreshes:** Planfence 2609.03340, Concord 2610.05281, ATR 2609.08015, Authority-at-Commit 2609.31490.
- **The closest freshness study** (2612.05236) is single-agent and scores stated decisions, not effects.
- **The framing** is the "operational ambiguity" of Safe Continuation (2612.02524).
- **Nobody measures** whether LLM receivers take the initiative to refresh silently-changed live state, scored on real provider effects and on who obtained the evidence.

### A3. Contributions
1. Paired-world evaluation with evidence provenance, across 3 τ²-bench domains plus the v1 τ-bench bridge.
2. A large behavioral study of receivers' initiative to refresh: scale, family, reasoning, interface, wording, typed freshness fields.
3. Head-to-head comparison of where freshness is owned (agent, controller always/selective/annotate, provider OCC/idempotency) on effects, unsafe commits and cost.
4. Design guidance for architects, from a map of staleness rate × cost.

### A4. Research questions and preregistered hypotheses
The unit is the **source order/task (cluster)**. Every test is order-clustered, with Holm correction within each RQ.

| RQ | Hypothesis | Endpoint | Test |
|---|---|---|---|
| RQ1 | **H1** Voluntary lookup after a status-blind failure increases with model size within each family | P(first post-failure action = lookup) | Mixed-effects logistic model, log-size slope > 0 |
| RQ1 | **H2** Reasoning (rationale field or thinking) and native tool calling raise the lookup rate relative to `enum` | same | Mixed-effects contrasts |
| RQ1 | **H3** Wording: "state may have changed" > none > "temporary, retry" on lookup rate; a revealing refusal raises the correct-switch rate relative to a non-revealing one | lookup rate; exact next effect | Mixed-effects factorial |
| RQ1 | **H4** A typed `as_of/version/verified_by` field raises the lookup rate relative to a plain signed handoff | lookup rate | Mixed-effects contrast |
| RQ2 | **H5** Given supplied fresh status, models ≥ 8B commit the correct effect ≥ 95% of the time | exact paired effect | TOST equivalence, margin 5 pp |
| RQ3 | **H6** With an unguarded provider, `agent` causes more unsafe commits than `always`, `selective_ttl` or `occ`; `occ` reaches 0 unsafe commits with fewer reads than `always` | unsafe commits; reads | Cluster bootstrap CIs |
| RQ3 | **H7** `selective_ttl` beats `always` on cost when p(stale) ≤ 0.3; `occ` dominates when a rejected write is cheap | expected cost | Analytic sweep plus validation runs |
| RQ4 | **H8** The directions of H1, H3 and H6 replicate in Airline and Telecom | as above | Sign agreement plus I² |
| RQ4 | **H9** LLM-written handoffs often drop the freshness caveat, and dropping it lowers the lookup rate | caveat retention; lookup rate | Proportion CI; mixed-effects model |

Null results are reported with equivalence bounds and are not hidden. Any exploratory analysis is labeled as such.

### A5. Design
- **Domains:**
  - `retail_v1`: τ-bench pinned at `59a200c6`. The 31 v1 orders plus every eligible test/train cancel/return order (expected 120–200; fixed at freeze).
  - `retail_t2`, `airline_t2`, `telecom_t2`: τ²-bench, pinned commit.
  - Each domain has paired worlds, two authorized alternatives and a full-state oracle.
- **Local models** (Ollama, Q4_K_M, digests recorded):
  - Qwen3 4/8/14/32B
  - Qwen2.5 3/7/14/32B
  - Gemma4 8B plus a larger variant if available
- **Factors:**
  - interface {enum (v1), rationale→op, native_tools}
  - thinking {off, on} (Qwen3)
  - decoding {T=0; T=0.7 × 3 seeds}
  - error status {absent, revealed} × advice {retry, none, may-have-changed} × dispatch {pre-dispatch, non-revealing refusal, revealing refusal}
  - handoff {signed, signed+typed fields, Concord annotation, LLM free text}
  - provider {guarded, unguarded, occ, idempotent}
  - policy {agent, always, selective_ttl (metadata only, never the hidden label), annotate, occ_provider, hybrid}
- **Metrics:**
  - exact paired effect
  - unsafe commits
  - voluntary vs supplied reads
  - rejected writes
  - calls, tokens, latency
  - counterevidence visible before first reliance
  - agreement between stated decision and actual tool call
  - proposal, runtime decision and committed effect, logged separately
- **Integrity rules:**
  - design hash before the first model call
  - no failed assignment is replaced
  - controls run before every run
  - offline replay audit
  - an audit for measurement artifacts (same items across interfaces)

### A6. Gate to the paid phase
All four must hold:
1. H3 is significant in at least 2 models.
2. H1/H2 trends are consistent within each family and are not a measurement artifact.
3. H6 separates the policies.
4. The H8 direction holds in at least 1 more domain.

If the gate fails, I write a memo on what is supported and propose design amendments. No spend.

### A7. Risks and mitigations
| Risk | Mitigation |
|---|---|
| τ²-bench domains don't project cleanly into paired worlds | Fall back to `retail_v1` plus the v1 Warehouse domain (`code/`) |
| 32B runs too slow | Cut seeds before cutting models |
| Ollama drift breaks the v1 bridge | E0 quantifies the drift |
| Floor/ceiling effects (0% or 100% lookups everywhere) | The E2 factorial is designed to move the rate; a floor result is itself H1/H2 evidence |


