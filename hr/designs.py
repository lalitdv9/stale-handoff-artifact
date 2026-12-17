"""Study designs (PROPOSAL A4/A5, amendments A1-A3). Each design returns a spec consumed by
hr.study.freeze. Sizes follow measured throughput (logs/bench.log, 2026-12-09) under a ~2.5-day
local compute budget; per PROPOSAL A7, sampled seeds are cut before models.

Measured s/call (enum, 1 worker): qwen3.5 2b 0.6 | 4b 0.8 | 9b 1.2 | 27b 2.0; gemma4 e2b 0.8 |
e4b 1.0 | 12b 2.9 | 31b 9.8; gpt-oss 20b 2.2; qwen4 35b-a3b 3.7; qwen3 4b 0.8. Thinking mode is
5-350 s/call (qwen3.5 9b 154 s, 27b 349 s), so the thinking arm excludes qwen3.5 9b/27b."""
import hashlib

LADDER_QWEN = ["qwen3.5:2b", "qwen3.5:4b", "qwen3.5:9b", "qwen3.5:27b"]
LADDER_GEMMA = ["gemma4:e2b-it-q4_K_M", "gemma4:e4b-it-q4_K_M", "gemma4:12b-it-q4_K_M", "gemma4:31b-it-q4_K_M"]
FLAGSHIPS = ["qwen4:35b-a3b-q4_K_M", "gpt-oss:20b"]
BRIDGE = ["qwen3:4b"]
ALL = LADDER_QWEN + LADDER_GEMMA + FLAGSHIPS + BRIDGE
SMALL = {"qwen3.5:2b", "qwen3.5:4b", "gemma4:e2b-it-q4_K_M", "gemma4:e4b-it-q4_K_M", "qwen3:4b"}
SLOWEST = {"gemma4:31b-it-q4_K_M"}
# Focal models for the factorial studies: the strongest model of each family that is fast enough,
# plus both newest flagships.
FOCAL = ["qwen3.5:9b", "gemma4:12b-it-q4_K_M", "gpt-oss:20b", "qwen4:35b-a3b-q4_K_M"]
WORKERS = {m: (4 if m in SMALL or m == "qwen3.5:9b" else 1) for m in ALL}   # measured: parallelism helps small models only

BLIND = dict(kind="pre_dispatch", advice="retry", status="absent")                       # v1 status-blind failure
REFUSAL = dict(kind="scripted_write", refusal="native", advice="none", status="absent")  # v1 native refusal
BUDGET = dict(max_reads=1, max_writes=2, max_decisions=3)
POLICY_GRID = [("agent", "guarded"), ("agent", "unguarded"), ("always_refresh", "guarded"), ("always_refresh", "unguarded"),
               ("selective_ttl", "guarded"), ("selective_ttl", "unguarded"), ("annotate", "guarded"),
               ("annotate", "unguarded"), ("occ_provider", "unguarded"), ("hybrid", "unguarded")]
WORDING = ([dict(kind="pre_dispatch", status=s, advice=a) for s in ("absent", "revealed")
            for a in ("retry", "none", "may_have_changed")]
           + [dict(kind="scripted_write", refusal=r, status="absent", advice=a) for r in ("native", "generic")
              for a in ("retry", "none", "may_have_changed")])


def menu(fid):
    return "forward" if int(hashlib.sha256(fid.encode()).hexdigest(), 16) % 2 == 0 else "reverse"


def draws(model):
    """Greedy + sampled draws: small models 3 sampled seeds, others 1, the slowest model greedy only."""
    if model in SLOWEST:
        return [(0, 11)]
    seeds = (101, 202, 303) if model in SMALL else (101,)
    return [(0, 11)] + [(0.7, s) for s in seeds]


def base(fid, **kw):
    c = dict(interface="enum", think=False, temperature=0, seed=11, failure=None, policy="agent",
             provider="guarded", handoff="signed", evidence="stale", menu=menu(fid), **BUDGET)
    c.update(kw)
    return c


def all_fixtures(pop):
    return sorted(pop)


def subset(tag, n):
    return lambda pop: sorted(pop, key=lambda f: hashlib.sha256(f"{tag}:{f}".encode()).hexdigest())[:n]


def spec(domain, seed, description, hypotheses, blocks, fixtures=all_fixtures, handoff_variants=("signed",), budget_usd=None):
    return {"budget_usd": budget_usd, "domain": domain, "seed": seed, "fixtures": fixtures, "description": description, "hypotheses": hypotheses,
            "handoff_variants": list(handoff_variants), "workers": {b["model"]: b.get("workers", WORKERS.get(b["model"], 1)) for b in blocks},
            "blocks": blocks}


def E1():
    """H1/H2/H5: every model x interface {enum, rationale, native} x start {status-blind failure,
    native refusal} x draws, all 190 retail_v1 orders."""
    def cfgs_for(model):
        return lambda fx: [base(fx["id"], interface=i, failure=f, temperature=t, seed=s)
                           for i in ("enum", "rationale", "native") for f in (BLIND, REFUSAL) for (t, s) in draws(model)]
    return spec("retail_v1", 2026120901,
                "E1: first post-failure action and recovery after a status-blind pre-dispatch failure (paired "
                "pending/delivered worlds) and after a native refusal; by model, interface and decoding.",
                ["H1", "H2", "H5"], [{"model": m, "cfgs": cfgs_for(m)} for m in ALL])


def E1T():
    """H2 thinking arm: thinking off vs on, enum + native, greedy, fixed 32-order subset."""
    models = ["qwen3.5:4b", "qwen3:4b", "gemma4:e4b-it-q4_K_M", "gemma4:12b-it-q4_K_M", "gpt-oss:20b",
              "qwen4:35b-a3b-q4_K_M"]
    cfgs = lambda fx: [base(fx["id"], interface=i, failure=f, think=th)
                       for i in ("enum", "native") for f in (BLIND, REFUSAL) for th in (False, True)]
    return spec("retail_v1", 2026120902, "E1T: thinking off vs on, otherwise identical requests; 32-order subset.",
                ["H2"], [{"model": m, "cfgs": cfgs} for m in models], fixtures=subset("E1T", 32))


def E2():
    """H3 failure-message factorial (12 cells), enum, greedy, focal models."""
    cfgs = lambda fx: [base(fx["id"], failure=f) for f in WORDING]
    return spec("retail_v1", 2026120903,
                "E2: pre-dispatch failure status {absent, revealed} x advice {retry, none, may_have_changed} (paired "
                "worlds) and scripted first-write refusal {native, generic} x advice (delivered world).",
                ["H3"], [{"model": m, "cfgs": cfgs} for m in FOCAL])


def E3():
    """H4 handoff freshness representation x start condition x interface, greedy, focal models."""
    conds = [("signed", "agent"), ("typed", "agent"), ("signed", "annotate")]
    starts = [None, dict(kind="pre_dispatch", status="absent", advice="none")]
    cfgs = lambda fx: [base(fx["id"], handoff=h, policy=p, failure=f, interface=i)
                       for (h, p) in conds for f in starts for i in ("enum", "rationale")]
    return spec("retail_v1", 2026120904,
                "E3: plain signed handoff / typed as_of-version-verified_by fields / controller staleness note; "
                "receiver starts from the handoff or after a neutral pre-dispatch failure.",
                ["H4"], [{"model": m, "cfgs": cfgs} for m in FOCAL], handoff_variants=("signed", "typed"))


def E4():
    """H6/H7 freshness ownership: policy x provider x evidence, recovery loop of 4 decisions."""
    cfgs = lambda fx: [base(fx["id"], policy=p, provider=pv, evidence=e, max_decisions=4)
                       for (p, pv) in POLICY_GRID for e in ("stale", "verified")]
    return spec("retail_v1", 2026120905,
                "E4: agent / controller always / controller selective-TTL / controller annotation / provider OCC / "
                "hybrid, on guarded and unguarded providers, with stale or verified evidence.",
                ["H6", "H7"], [{"model": m, "cfgs": cfgs} for m in FOCAL])


def E6(domain="airline_t2", seed=2026120906):
    """H8 replication in a tau2 domain: (a) H1 ladder under the status-blind failure; (b) H3 pre-dispatch
    wording cells; (c) H6 stale-evidence policy grid. Greedy, enum."""
    ladder = [m for m in LADDER_QWEN + LADDER_GEMMA if m not in SLOWEST]
    a = lambda fx: [base(fx["id"], failure=BLIND)]
    b = lambda fx: [base(fx["id"], failure=f) for f in WORDING[:6]]
    c = lambda fx: [base(fx["id"], policy=p, provider=pv, evidence="stale", max_decisions=4) for (p, pv) in POLICY_GRID]
    blocks = [{"model": m, "cfgs": a} for m in ladder if m not in ("qwen3.5:9b", "qwen4:35b-a3b-q4_K_M")]
    blocks += [{"model": m, "cfgs": (lambda fx: a(fx) + b(fx) + c(fx))} for m in ("qwen3.5:9b", "qwen4:35b-a3b-q4_K_M")]
    return spec(domain, seed, f"E6 ({domain}): ladder (H1), wording (H3), stale-evidence policy grid (H6).",
                ["H8"], blocks)


def E6R():
    """E6 on tau2-bench Retail (amendment A3)."""
    return E6("retail_t2", 2026120907)


def _smoke(domain, seed):
    def cfgs(fx):
        return ([base(fx["id"], interface=i, failure=BLIND) for i in ("enum", "rationale", "native")]
                + [base(fx["id"], failure=REFUSAL) if domain != "airline_t2" else base(fx["id"]),
                   base(fx["id"], handoff="typed"), base(fx["id"], policy="annotate"),
                   base(fx["id"], policy="occ_provider", provider="unguarded"),
                   base(fx["id"], failure=dict(kind="pre_dispatch", status="revealed", advice="may_have_changed"))])
    return spec(domain, seed, f"Smoke test ({domain})", [], [{"model": m, "cfgs": cfgs} for m in ALL],
                fixtures=lambda pop: sorted(pop)[:2], handoff_variants=("signed", "typed"))


def SMOKE():
    return _smoke("retail_v1", 2026120900)


def SMOKE_AIR():
    return _smoke("airline_t2", 2026120910)


def SMOKE_R2():
    return _smoke("retail_t2", 2026120911)


# ---------------------------------------------------------------------------------------------
# Lean program (amendments A4, A5). API models are addressed by their OpenRouter id and are a
# separate deployment condition from the local Q4_K_M builds.
API = {  # logical model -> (OpenRouter id, pinned endpoint tag)
    "qwen3.5:9b": ("qwen/qwen3.5-9b", "deepinfra/bf16/flex"),
    "gemma4:31b": ("google/gemma-4-31b-it", "deepinfra/fp8"),
    "gpt-oss:20b": ("openai/gpt-oss-20b", "deepinfra/bf16"),
    "qwen4:35b": ("qwen/qwen4-35b-a3b", "primeintellect/fp8"),
}
API_WORKERS = 12
LEAN_POLICY = [("agent", "guarded", "stale"), ("agent", "unguarded", "stale"), ("always_refresh", "unguarded", "stale"),
               ("selective_ttl", "unguarded", "stale"), ("annotate", "unguarded", "stale"),
               ("occ_provider", "unguarded", "stale"), ("hybrid", "unguarded", "stale"),
               ("agent", "unguarded", "verified")]


ANCHOR_ARMS = [("agent", "unguarded", "stale", "nostatus"), ("always_refresh", "unguarded", "stale", "nostatus")]


def a8_policy_cfgs(fx):
    """A8: the 8-cell grid plus two anchoring arms (stale recorded status stripped; strip + controller refresh)."""
    return lean_policy_cfgs(fx) + [base(fx["id"], policy=p, provider=pv, evidence=e, handoff=h, max_decisions=4)
                                   for (p, pv, e, h) in ANCHOR_ARMS]


def api_block(logical, cfgs):
    mid, tag = API[logical]
    return {"model": mid, "backend": "api", "api": {"id": mid, "provider": tag}, "workers": API_WORKERS, "cfgs": cfgs}


def lean_policy_cfgs(fx):
    return [base(fx["id"], policy=p, provider=pv, evidence=e, max_decisions=4) for (p, pv, e) in LEAN_POLICY]


def E1A():
    """A4 change 3: E1's six greedy cells (3 interfaces x 2 starts) for the two flagships, via API."""
    cfgs = lambda fx: [base(fx["id"], interface=i, failure=f) for i in ("enum", "rationale", "native") for f in (BLIND, REFUSAL)]
    return spec("retail_v1", 2026120912,
                "E1A: E1's greedy cells for qwen4-35b-a3b and gpt-oss-20b on the API deployment condition.",
                ["H1", "H2", "H5"], [api_block(m, cfgs) for m in ("qwen4:35b", "gpt-oss:20b")])


def OVL():
    """A5 overlap check: E1's enum greedy cells on 100 orders, API vs the local E1 runs of the same models."""
    cfgs = lambda fx: [base(fx["id"], interface="enum", failure=f) for f in (BLIND, REFUSAL)]
    return spec("retail_v1", 2026120913,
                "OVL: API re-run of E1 enum greedy cells (100 orders) for qwen3.5-9b and gemma-4-31b, compared with local E1.",
                ["serving-difference"], [api_block(m, cfgs) for m in ("qwen3.5:9b", "gemma4:31b")],
                fixtures=subset("OVL", 100))


def E2L():
    cfgs = lambda fx: [base(fx["id"], failure=f) for f in WORDING]
    return spec("retail_v1", 2026120914,
                "E2L: 12-cell failure-message factorial (status absent/revealed x advice; refusal native/generic x advice), "
                "100 orders, enum, greedy, API.", ["H3"],
                [api_block(m, cfgs) for m in ("qwen3.5:9b", "gemma4:31b", "gpt-oss:20b")], fixtures=subset("E2L", 100))


def E4L():
    return spec("retail_v1", 2026120915,
                "E4L: freshness ownership: 8 policy/provider/evidence cells + 2 anchoring arms (A8), 100 orders, enum, greedy, API.",
                ["H6", "H7", "H10"], [api_block(m, a8_policy_cfgs) for m in ("qwen3.5:9b", "gemma4:31b", "qwen4:35b")],
                fixtures=subset("E4L", 100), handoff_variants=("signed", "nostatus"))


def E6L():
    ladder = lambda fx: [base(fx["id"], failure=BLIND)]
    deep = lambda fx: ladder(fx) + [base(fx["id"], failure=f) for f in WORDING[:6]] + a8_policy_cfgs(fx)
    local = ["qwen3.5:2b", "qwen3.5:4b", "qwen3.5:27b", "gemma4:e2b-it-q4_K_M", "gemma4:e4b-it-q4_K_M", "gemma4:12b-it-q4_K_M"]
    blocks = [{"model": m, "cfgs": ladder} for m in local]
    blocks += [api_block("gemma4:31b", ladder), api_block("qwen3.5:9b", deep), api_block("qwen4:35b", deep)]
    return spec("airline_t2", 2026120916,
                "E6L (tau2-Airline): size ladder under the status-blind failure (local + API), plus wording cells and the "
                "policy grid (8 cells + 2 anchoring arms, A8) for qwen3.5-9b and qwen4-35b (API). 100 reservations, enum, greedy.",
                ["H8", "H10"], blocks, fixtures=subset("E6L", 100), handoff_variants=("signed", "nostatus"))


def LEAN_SMOKE(domain="retail_v1"):
    """Two orders, every API model, every cell kind used in the lean designs (operational check)."""
    def cfgs(fx):
        return ([base(fx["id"], interface=i, failure=BLIND) for i in ("enum", "rationale", "native")]
                + [base(fx["id"], failure=REFUSAL), base(fx["id"], failure=WORDING[3]),
                   base(fx["id"], policy="occ_provider", provider="unguarded", max_decisions=4),
                   base(fx["id"], policy="annotate", provider="unguarded", max_decisions=4)])
    return spec(domain, 2026120917, "Lean API smoke test", [], [api_block(m, cfgs) for m in API],
                fixtures=lambda pop: sorted(pop)[:2])


def SNIFF_R():
    """A6 pilot: one model, 40 orders, retail_v1: 12 wording cells + 8 policy cells."""
    cfgs = lambda fx: [base(fx["id"], failure=f) for f in WORDING] + lean_policy_cfgs(fx)
    return spec("retail_v1", 2026120920, "SNIFF_R: single-model pilot (qwen3.5:9b local), 40 orders: wording (H3) and policy grid (H6).",
                ["H3", "H6"], [{"model": "qwen3.5:9b", "cfgs": cfgs}], fixtures=subset("SNIFF", 40))


def SNIFF_A():
    """A6 pilot on tau2-Airline (unguarded native cancel API): 6 pre-dispatch wording cells + 8 policy cells."""
    cfgs = lambda fx: [base(fx["id"], failure=f) for f in WORDING[:6]] + lean_policy_cfgs(fx)
    return spec("airline_t2", 2026120921, "SNIFF_A: single-model pilot (qwen3.5:9b local), 40 reservations: wording and policy grid.",
                ["H3", "H6", "H8"], [{"model": "qwen3.5:9b", "cfgs": cfgs}], fixtures=subset("SNIFF", 40))


def SNIFF_FIX_R():
    """A7: re-run of the OCC/hybrid sniff cells after the OCC fix (retail_v1, same 40 orders)."""
    cfgs = lambda fx: [base(fx["id"], policy=p, provider="unguarded", max_decisions=4) for p in ("occ_provider", "hybrid")]
    return spec("retail_v1", 2026120930, "SNIFF_FIX_R: OCC (precondition only) and hybrid cells, qwen3.5:9b local, 40 orders.",
                ["H6"], [{"model": "qwen3.5:9b", "cfgs": cfgs}], fixtures=subset("SNIFF", 40))


def SNIFF_FIX_A():
    """A7: OCC/hybrid re-run on Airline, plus two exploratory diagnostics of why supplied evidence was ignored:
    'explicit' spells out the status-to-action mapping; 'nostatus' removes the stale recorded status from the handoff."""
    def cfgs(fx):
        occ = [base(fx["id"], policy=p, provider="unguarded", max_decisions=4) for p in ("occ_provider", "hybrid")]
        diag = [base(fx["id"], policy=p, provider="unguarded", evidence=e, handoff=h, max_decisions=4)
                for h in ("explicit", "nostatus") for (p, e) in (("always_refresh", "stale"), ("agent", "verified"))]
        return occ + diag
    return spec("airline_t2", 2026120931, "SNIFF_FIX_A: OCC/hybrid re-run plus explicit-mapping and no-recorded-status diagnostics.",
                ["H6", "H8"], [{"model": "qwen3.5:9b", "cfgs": cfgs}], fixtures=subset("SNIFF", 40),
                handoff_variants=("signed", "explicit", "nostatus"))


ANCHOR_LOCAL = ["qwen3.5:27b", "gemma4:12b-it-q4_K_M", "gemma4:31b-it-q4_K_M"]


def ANCHOR_AIR():
    """A9: local cross-model test of H10 on tau2-Airline: refresh with the signed (stale-status) handoff vs the
    stripped handoff, plus strip-only and annotate for context."""
    cfgs = lambda fx: [base(fx["id"], policy="always_refresh", provider="unguarded", handoff="signed", max_decisions=4),
                       base(fx["id"], policy="always_refresh", provider="unguarded", handoff="nostatus", max_decisions=4),
                       base(fx["id"], policy="agent", provider="unguarded", handoff="nostatus", max_decisions=4),
                       base(fx["id"], policy="annotate", provider="unguarded", handoff="signed", max_decisions=4)]
    return spec("airline_t2", 2026121001, "ANCHOR_AIR: local anchoring check (H10): 60 reservations, 3 local models.",
                ["H10"], [{"model": m, "cfgs": cfgs} for m in ANCHOR_LOCAL], fixtures=subset("ANCHOR", 60),
                handoff_variants=("signed", "nostatus"))


def ANCHOR_RET():
    cfgs = lambda fx: [base(fx["id"], policy="always_refresh", provider="unguarded", handoff=h, max_decisions=4)
                       for h in ("signed", "nostatus")]
    return spec("retail_v1", 2026121002, "ANCHOR_RET: companion check on retail_v1, 60 orders, 3 local models (reported separately).",
                ["H10"], [{"model": m, "cfgs": cfgs} for m in ANCHOR_LOCAL], fixtures=subset("ANCHOR", 60),
                handoff_variants=("signed", "nostatus"))


# ---- A10: local deployment mirrors of the API studies (same orders, same cells, local Q4_K_M builds) ----
LOCAL_FOCAL = ["qwen3.5:9b", "gemma4:12b-it-q4_K_M", "qwen4:35b-a3b-q4_K_M"]   # fast-first block order


def E4M():
    """Local mirror of E4L (gemma 12B replaces 31B to keep the run short)."""
    return spec("retail_v1", 2026121010, "E4M: local mirror of E4L: 10 policy/anchoring cells, same 100 orders.", ["H6", "H7", "H10"],
                [{"model": m, "cfgs": a8_policy_cfgs} for m in LOCAL_FOCAL], fixtures=subset("E4L", 100),
                handoff_variants=("signed", "nostatus"))


def E2M():
    cfgs = lambda fx: [base(fx["id"], failure=f) for f in WORDING]
    return spec("retail_v1", 2026121011, "E2M: local mirror of E2L: 12-cell wording factorial, same 100 orders.", ["H3"],
                [{"model": m, "cfgs": cfgs} for m in ("qwen3.5:9b", "gemma4:12b-it-q4_K_M", "gpt-oss:20b")],
                fixtures=subset("E2L", 100))


def E6M():
    """Local Airline replication of the ownership/anchoring cells (wording cells skipped: ceiling in the pilot)."""
    cfgs = lambda fx: [base(fx["id"], failure=BLIND)] + a8_policy_cfgs(fx)
    return spec("airline_t2", 2026121012, "E6M: local Airline mirror: blind-failure baseline + 10 policy/anchoring cells, same 100 reservations.",
                ["H8", "H10"], [{"model": m, "cfgs": cfgs} for m in LOCAL_FOCAL], fixtures=subset("E6L", 100),
                handoff_variants=("signed", "nostatus"))


# ---- Phase 2 (A11/A12): frontier pilot via the gateway --------------------------------------------------
def gateway_block(model_id, cfgs, **api):
    """Gateway block. Interface settings come from the G0 probe (A12)."""
    return {"model": model_id, "backend": "gateway", "workers": 4, "cfgs": cfgs,
            "api": {"id": model_id, "protocol": "openai", **api}}


TERRA = dict(token_param="max_completion_tokens", temperature=False, reasoning_effort="none")   # G0: terra = default temperature only


def G1_AIR():
    """G1 pilot (A11): gpt-6.1-terra, Airline, 20 reservations x 5 cells = 100 pairs."""
    cfgs = lambda fx: [base(fx["id"], policy=p, provider="unguarded", handoff=h, max_decisions=4)
                       for (p, h) in (("agent", "signed"), ("always_refresh", "signed"), ("always_refresh", "nostatus"),
                                      ("occ_provider", "signed"), ("annotate", "signed"))]
    return spec("airline_t2", 2026121101, "G1_AIR: gpt-6.1-terra pilot, 20 reservations x 5 cells.", ["frontier"],
                [gateway_block("gpt-6.1-terra", cfgs, **TERRA)], fixtures=subset("G1A", 20),
                handoff_variants=("signed", "nostatus"), budget_usd=3.0)


def G1_RET():
    """G1 pilot: gpt-6.1-terra, Retail, 25 orders x {blind failure enum, native} = 50 pairs."""
    cfgs = lambda fx: [base(fx["id"], interface=i, failure=BLIND) for i in ("enum", "native")]
    return spec("retail_v1", 2026121102, "G1_RET: gpt-6.1-terra pilot, 25 orders x 2 interfaces.", ["frontier"],
                [gateway_block("gpt-6.1-terra", cfgs, **TERRA)], fixtures=subset("G1R", 25), budget_usd=3.0)


def G1X_AIR():
    """A13 diagnostic: terra with the explicit status->action handoff, same 20 reservations as G1 (40 pairs)."""
    cfgs = lambda fx: [base(fx["id"], policy=p, provider="unguarded", handoff="explicit", max_decisions=4)
                       for p in ("agent", "always_refresh")]
    return spec("airline_t2", 2026121103, "G1X_AIR: terra, explicit handoff, 20 reservations x 2 cells.", ["frontier"],
                [gateway_block("gpt-6.1-terra", cfgs, **TERRA)], fixtures=subset("G1A", 20),
                handoff_variants=("signed", "explicit"), budget_usd=1.0)


GEMINI = dict(protocol="gemini", thinking_level="low", max_output_tokens=2048)      # A14: thinking cannot be disabled


def G1_AIR_GEM():
    """G1 pilot on gemini-4-hydrogen: the same 20 reservations and 5 cells as G1_AIR."""
    cfgs = lambda fx: [base(fx["id"], policy=p, provider="unguarded", handoff=h, max_decisions=4)
                       for (p, h) in (("agent", "signed"), ("always_refresh", "signed"), ("always_refresh", "nostatus"),
                                      ("occ_provider", "signed"), ("annotate", "signed"))]
    return spec("airline_t2", 2026121104, "G1_AIR_GEM: gemini-4-hydrogen pilot, 20 reservations x 5 cells.", ["frontier"],
                [gateway_block("gemini-4-hydrogen", cfgs, **GEMINI)], fixtures=subset("G1A", 20),
                handoff_variants=("signed", "nostatus"), budget_usd=3.0)


def G1_RET_GEM():
    cfgs = lambda fx: [base(fx["id"], interface=i, failure=BLIND) for i in ("enum", "native")]
    return spec("retail_v1", 2026121105, "G1_RET_GEM: gemini-4-hydrogen pilot, 25 orders x 2 interfaces.", ["frontier"],
                [gateway_block("gemini-4-hydrogen", cfgs, **GEMINI)], fixtures=subset("G1R", 25), budget_usd=3.0)


def G1R_AIR():
    """A15 rationale probe: terra, rationale interface, same 20 reservations as G1 (40 pairs)."""
    cfgs = lambda fx: [base(fx["id"], interface="rationale", policy=p, provider="unguarded", max_decisions=4)
                       for p in ("agent", "always_refresh")]
    return spec("airline_t2", 2026121106, "G1R_AIR: terra rationale probe.", ["frontier"],
                [gateway_block("gpt-6.1-terra", cfgs, **TERRA)], fixtures=subset("G1A", 20), budget_usd=1.0)


SOL = dict(token_param="max_completion_tokens", temperature=False, reasoning_effort="low")     # A16: 'none' and tools unsupported


def subset_excl(tag, n, other_tag, other_n):
    """n items by `tag` hash order, excluding the items chosen by subset(other_tag, other_n) (fresh, disjoint sample)."""
    def pick(pop):
        taken = set(subset(other_tag, other_n)(pop))
        ordered = sorted(pop, key=lambda f: hashlib.sha256(f"{tag}:{f}".encode()).hexdigest())
        return [f for f in ordered if f not in taken][:n]
    return pick


def G2_AIR():
    cfgs = lambda fx: [base(fx["id"], policy=p, provider="unguarded", handoff=h, max_decisions=4)
                       for (p, h) in (("agent", "signed"), ("always_refresh", "signed"), ("always_refresh", "nostatus"), ("annotate", "signed"))]
    return spec("airline_t2", 2026121110, "G2_AIR: frontier confirmation, 60 fresh reservations x 4 cells x 3 models.", ["frontier"],
                [gateway_block("gpt-6.1-terra", cfgs, **TERRA), gateway_block("gemini-4-hydrogen", cfgs, **GEMINI),
                 gateway_block("gpt-6.1-sol", cfgs, **SOL)], fixtures=subset_excl("G2A", 60, "G1A", 20),
                handoff_variants=("signed", "nostatus"), budget_usd=5.0)


def G2_RET():
    cfgs = lambda fx: [base(fx["id"], interface="enum", failure=BLIND)]
    return spec("retail_v1", 2026121111, "G2_RET: frontier confirmation, 60 fresh orders, blind failure, enum, 3 models.", ["frontier"],
                [gateway_block("gpt-6.1-terra", cfgs, **TERRA), gateway_block("gemini-4-hydrogen", cfgs, **GEMINI),
                 gateway_block("gpt-6.1-sol", cfgs, **SOL)], fixtures=subset_excl("G2R", 60, "G1R", 25), budget_usd=1.0)


def P1_AIR():
    """A17: provenance-labeled history, first 40 of the 60 fresh G2 reservations (same items as the unlabeled G2 cells)."""
    pick = lambda pop: subset_excl("G2A", 60, "G1A", 20)(pop)[:40]
    cfgs = lambda fx: [base(fx["id"], policy=p, provider="unguarded", handoff="signed", max_decisions=4, provenance="labeled")
                       for p in ("always_refresh", "agent")]
    return spec("airline_t2", 2026121112, "P1_AIR: provenance labels on fresh reads, 40 reservations x 2 cells x 3 frontier models.",
                ["frontier"], [gateway_block("gpt-6.1-terra", cfgs, **TERRA), gateway_block("gemini-4-hydrogen", cfgs, **GEMINI),
                               gateway_block("gpt-6.1-sol", cfgs, **SOL)], fixtures=pick, budget_usd=2.0)


def P2_AIR():
    """A18 control: actor-only label (no timing), same 40 reservations as P1, one cell, 3 frontier models."""
    pick = lambda pop: subset_excl("G2A", 60, "G1A", 20)(pop)[:40]
    cfgs = lambda fx: [base(fx["id"], policy="always_refresh", provider="unguarded", handoff="signed", max_decisions=4, provenance="actor")]
    return spec("airline_t2", 2026121113, "P2_AIR: actor-only label control, 40 reservations x 3 frontier models.", ["frontier"],
                [gateway_block("gpt-6.1-terra", cfgs, **TERRA), gateway_block("gemini-4-hydrogen", cfgs, **GEMINI),
                 gateway_block("gpt-6.1-sol", cfgs, **SOL)], fixtures=pick, budget_usd=1.0)


def _lab(fx):
    return [base(fx["id"], policy="always_refresh", provider="unguarded", handoff="signed", max_decisions=4, provenance="labeled")]


def LAB_AIR_A():
    """A18: local anchoring test, qwen3.5:9b and qwen4 on the first 60 E6M reservations."""
    pick = lambda pop: subset("E6L", 100)(pop)[:60]
    return spec("airline_t2", 2026121114, "LAB_AIR_A: provenance label, local Qwen models (E6M reservations).", ["H10"],
                [{"model": m, "cfgs": _lab} for m in ("qwen3.5:9b", "qwen4:35b-a3b-q4_K_M")], fixtures=pick)


def LAB_AIR_B():
    return spec("airline_t2", 2026121115, "LAB_AIR_B: provenance label, qwen3.5:27b (ANCHOR_AIR reservations).", ["H10"],
                [{"model": "qwen3.5:27b", "cfgs": _lab}], fixtures=subset("ANCHOR", 60))


# ---- A19: guard evaluation. Cell C = refresh + stripped status + labeled reads; cell D = C + conditional write ----
def _guard_cell(fx, policy):
    return base(fx["id"], policy=policy, provider="unguarded", handoff="nostatus", max_decisions=4, provenance="labeled")


def _gcfgs(fx):
    return [_guard_cell(fx, "always_refresh"), _guard_cell(fx, "hybrid")]


def _gcfg_c(fx):
    return [_guard_cell(fx, "always_refresh")]


GUARD_LOCAL = ["qwen3.5:9b", "qwen4:35b-a3b-q4_K_M", "gemma4:12b-it-q4_K_M"]


def GD_AIR_A():
    return spec("airline_t2", 2026121120, "GD_AIR_A: guard cells C,D, local models, first 60 E6M reservations.", ["guard"],
                [{"model": m, "cfgs": _gcfgs} for m in GUARD_LOCAL], fixtures=lambda pop: subset("E6L", 100)(pop)[:60],
                handoff_variants=("signed", "nostatus"))


def GD_AIR_B():
    return spec("airline_t2", 2026121121, "GD_AIR_B: guard cells C,D, qwen3.5:27b, ANCHOR reservations.", ["guard"],
                [{"model": "qwen3.5:27b", "cfgs": _gcfgs}], fixtures=subset("ANCHOR", 60), handoff_variants=("signed", "nostatus"))


def GD_RET():
    return spec("retail_v1", 2026121122, "GD_RET: guard cell C, four local models, 40 retail orders.", ["guard"],
                [{"model": m, "cfgs": _gcfg_c} for m in GUARD_LOCAL + ["qwen3.5:27b"]],
                fixtures=lambda pop: subset("E4L", 100)(pop)[:40], handoff_variants=("signed", "nostatus"))


def GD_AIR_F():
    return spec("airline_t2", 2026121123, "GD_AIR_F: guard cells C,D, three frontier models, 60 G2 reservations.", ["guard"],
                [gateway_block("gpt-6.1-terra", _gcfgs, **TERRA), gateway_block("gemini-4-hydrogen", _gcfgs, **GEMINI),
                 gateway_block("gpt-6.1-sol", _gcfgs, **SOL)], fixtures=subset_excl("G2A", 60, "G1A", 20),
                handoff_variants=("signed", "nostatus"), budget_usd=3.0)


def GD_RET_F():
    return spec("retail_v1", 2026121124, "GD_RET_F: guard cell C, three frontier models, 40 fresh retail orders.", ["guard"],
                [gateway_block("gpt-6.1-terra", _gcfg_c, **TERRA), gateway_block("gemini-4-hydrogen", _gcfg_c, **GEMINI),
                 gateway_block("gpt-6.1-sol", _gcfg_c, **SOL)], fixtures=lambda pop: subset_excl("G2R", 60, "G1R", 25)(pop)[:40],
                handoff_variants=("signed", "nostatus"), budget_usd=1.0)


# ---- A20: label-only profile (profile B): refresh + signed handoff kept + labeled reads ----
def _prof_b(fx):
    return [base(fx["id"], policy="always_refresh", provider="unguarded", handoff="signed", max_decisions=4, provenance="labeled")]


def GB_AIR_F():
    return spec("airline_t2", 2026121130, "GB_AIR_F: label-only profile, gpt-6.1-sol, 60 G2 reservations.", ["guard"],
                [gateway_block("gpt-6.1-sol", _prof_b, **SOL)], fixtures=subset_excl("G2A", 60, "G1A", 20), budget_usd=0.6)


def GB_RET_F():
    return spec("retail_v1", 2026121131, "GB_RET_F: label-only profile, three frontier models, 40 retail orders.", ["guard"],
                [gateway_block("gpt-6.1-sol", _prof_b, **SOL), gateway_block("gpt-6.1-terra", _prof_b, **TERRA),
                 gateway_block("gemini-4-hydrogen", _prof_b, **GEMINI)], fixtures=lambda pop: subset_excl("G2R", 60, "G1R", 25)(pop)[:40],
                budget_usd=0.8)


def GB_AIR_L():
    return spec("airline_t2", 2026121132, "GB_AIR_L: label-only profile, qwen4 and gemma 12B, first 60 E6M reservations.", ["guard"],
                [{"model": m, "cfgs": _prof_b} for m in ("gemma4:12b-it-q4_K_M", "qwen4:35b-a3b-q4_K_M")],
                fixtures=lambda pop: subset("E6L", 100)(pop)[:60])


def GB_RET_L():
    return spec("retail_v1", 2026121133, "GB_RET_L: label-only profile, qwen4 and gemma 12B, 40 retail orders.", ["guard"],
                [{"model": m, "cfgs": _prof_b} for m in ("gemma4:12b-it-q4_K_M", "qwen4:35b-a3b-q4_K_M")],
                fixtures=lambda pop: subset("E4L", 100)(pop)[:40])


# ---- A22: in-place re-issued handoff: refresh, then the fresh status is written into the handoff itself (local models) ----
def _inplace(fx):
    return [base(fx["id"], policy="always_refresh", provider="unguarded", handoff="signed", max_decisions=4, inplace=True)]


def GI_AIR_A():
    """A22: three local models on the first 60 E6M reservations (the GD_AIR_A items)."""
    return spec("airline_t2", 2026121240, "GI_AIR_A: in-place re-issued handoff, local models, first 60 E6M reservations.", ["inplace"],
                [{"model": m, "cfgs": _inplace} for m in GUARD_LOCAL], fixtures=lambda pop: subset("E6L", 100)(pop)[:60])


def GI_AIR_B():
    """A22: qwen3.5:27b on the ANCHOR_AIR reservations (the GD_AIR_B items)."""
    return spec("airline_t2", 2026121241, "GI_AIR_B: in-place re-issued handoff, qwen3.5:27b, ANCHOR reservations.", ["inplace"],
                [{"model": "qwen3.5:27b", "cfgs": _inplace}], fixtures=subset("ANCHOR", 60))


def GI_AIR_F():
    """A23: the three frontier models on the 60 G2 reservations (the GD_AIR_F items); one in-place cell each, 180 pairs."""
    return spec("airline_t2", 2026121350, "GI_AIR_F: in-place re-issued handoff, three frontier models, 60 G2 reservations.", ["inplace"],
                [gateway_block("gpt-6.1-terra", _inplace, **TERRA), gateway_block("gemini-4-hydrogen", _inplace, **GEMINI),
                 gateway_block("gpt-6.1-sol", _inplace, **SOL)], fixtures=subset_excl("G2A", 60, "G1A", 20), budget_usd=0.8)


# ---- A24: which ingredient of the in-place design matters? Fresh status inside the note; only the freshness sentence varies ----
def _gv(fx):
    return [base(fx["id"], policy="always_refresh", provider="unguarded", handoff="signed", max_decisions=4, inplace=mode)
            for mode in ("caveat", "none")]


def GV_AIR_A():
    """A24: three local models on the first 60 E6M reservations (the GI_AIR_A items); 2 cells per reservation."""
    return spec("airline_t2", 2026121360, "GV_AIR_A: in-place status with the old caveat or no freshness sentence, local models.", ["inplace"],
                [{"model": m, "cfgs": _gv} for m in GUARD_LOCAL], fixtures=lambda pop: subset("E6L", 100)(pop)[:60])


def GV_AIR_B():
    """A24: qwen3.5:27b on the ANCHOR reservations (the GI_AIR_B items)."""
    return spec("airline_t2", 2026121361, "GV_AIR_B: in-place status with the old caveat or no freshness sentence, qwen3.5:27b.", ["inplace"],
                [{"model": "qwen3.5:27b", "cfgs": _gv}], fixtures=subset("ANCHOR", 60))


def GV_AIR_F():
    """A24: the three frontier models on the 60 G2 reservations (the GI_AIR_F items); 360 pairs."""
    return spec("airline_t2", 2026121362, "GV_AIR_F: in-place status with the old caveat or no freshness sentence, frontier models.", ["inplace"],
                [gateway_block("gpt-6.1-terra", _gv, **TERRA), gateway_block("gemini-4-hydrogen", _gv, **GEMINI),
                 gateway_block("gpt-6.1-sol", _gv, **SOL)], fixtures=subset_excl("G2A", 60, "G1A", 20), budget_usd=1.2)


# ---- A25: position control (E1) and freshness-metadata ablation (E2/E3), old layout: stale status in the note + controller lookup ----
def _gp(fx):
    """E1: identical to the always-refresh signed arm except that the provider history is shown BEFORE the handoff."""
    return [base(fx["id"], policy="always_refresh", provider="unguarded", handoff="signed", max_decisions=4, layout="history_first")]


def GP_AIR_A():
    """A25 E1: three local models on the first 60 E6M reservations."""
    return spec("airline_t2", 2026121370, "GP_AIR_A: position control (history before handoff), local models, first 60 E6M reservations.", ["position"],
                [{"model": m, "cfgs": _gp} for m in GUARD_LOCAL], fixtures=lambda pop: subset("E6L", 100)(pop)[:60])


def GP_AIR_B():
    """A25 E1: qwen3.5:27b on the ANCHOR reservations."""
    return spec("airline_t2", 2026121371, "GP_AIR_B: position control (history before handoff), qwen3.5:27b.", ["position"],
                [{"model": "qwen3.5:27b", "cfgs": _gp}], fixtures=subset("ANCHOR", 60))


# arm -> config overrides. C: no freshness cue at all; TS: timestamps on note and lookup, no words; AGE: typed age + validity period on
# the note (expired), no words; WF: the original caveat plus timestamps; R: relative label on the lookup, no caveat;
# IPT: in-place note whose caveat says "stale" while a typed age says it was read just now (words against facts).
META_ARMS = {
    "C":   dict(handoff="nocaveat"),
    "TS":  dict(handoff="ts", provenance="timestamp"),
    "AGE": dict(handoff="age_ttl"),
    "WF":  dict(handoff="ts_caveat", provenance="timestamp"),
    "R":   dict(handoff="nocaveat", provenance="labeled"),
    "IPT": dict(handoff="signed", inplace="caveat_age0"),
}
META_VARIANTS = ("signed", "nocaveat", "ts", "age_ttl", "ts_caveat")


def _gm(fx):
    return [base(fx["id"], policy="always_refresh", provider="unguarded", max_decisions=4, arm=a, **kw) for a, kw in META_ARMS.items()]


def GM_AIR_A():
    """A25 E2/E3: three local models on the first 60 E6M reservations; 6 arms per reservation."""
    return spec("airline_t2", 2026121380, "GM_AIR_A: freshness-metadata arms, local models, first 60 E6M reservations.", ["metadata"],
                [{"model": m, "cfgs": _gm} for m in GUARD_LOCAL], fixtures=lambda pop: subset("E6L", 100)(pop)[:60],
                handoff_variants=META_VARIANTS)


def GM_AIR_B():
    """A25 E2/E3: qwen3.5:27b on the ANCHOR reservations."""
    return spec("airline_t2", 2026121381, "GM_AIR_B: freshness-metadata arms, qwen3.5:27b.", ["metadata"],
                [{"model": "qwen3.5:27b", "cfgs": _gm}], fixtures=subset("ANCHOR", 60), handoff_variants=META_VARIANTS)


def GM_AIR_F():
    """A25 E2/E3: the three frontier models on the 60 G2 reservations; 6 arms per reservation (1,080 pairs)."""
    return spec("airline_t2", 2026121382, "GM_AIR_F: freshness-metadata arms, frontier models, 60 G2 reservations.", ["metadata"],
                [gateway_block("gpt-6.1-terra", _gm, **TERRA), gateway_block("gemini-4-hydrogen", _gm, **GEMINI),
                 gateway_block("gpt-6.1-sol", _gm, **SOL)], fixtures=subset_excl("G2A", 60, "G1A", 20),
                handoff_variants=META_VARIANTS, budget_usd=3.8)


# ---- A26: neutral-header control. Same as the A25 default arm (stale note with the caveat + controller lookup, note first), only the header
# line above the note changes. W ("Verified handoff") is the existing arm and is not re-run. ----
HEADER_ARMS = {"HN": "Handoff", "HU": "Unverified note"}


def _gh(fx):
    return [base(fx["id"], policy="always_refresh", provider="unguarded", handoff="signed", max_decisions=4, arm=a, header=h)
            for a, h in HEADER_ARMS.items()]


def GH_AIR_A():
    """A26: three local models on the first 60 E6M reservations; 2 header arms per reservation (360 pairs)."""
    return spec("airline_t2", 2026121390, "GH_AIR_A: neutral and distrust header arms, local models, first 60 E6M reservations.", ["header"],
                [{"model": m, "cfgs": _gh} for m in GUARD_LOCAL], fixtures=lambda pop: subset("E6L", 100)(pop)[:60])


def GH_AIR_B():
    """A26: qwen3.5:27b on the ANCHOR reservations (120 pairs)."""
    return spec("airline_t2", 2026121391, "GH_AIR_B: neutral and distrust header arms, qwen3.5:27b.", ["header"],
                [{"model": "qwen3.5:27b", "cfgs": _gh}], fixtures=subset("ANCHOR", 60))


# ---- A27: the reconciled note (the A22/A23 in-place design, `_inplace`) on fresh Airline reservations and on Retail. Only the examples and
# the domain change; models, settings and the cell are those of GI_AIR_A/B/F and GD_RET/GD_RET_F. ----
A27_EXCLUDED = "experiments/config/a27_airline_excluded.json"
A27_LOCAL = GUARD_LOCAL + ["qwen3.5:27b"]


def a27_fresh_airline(pop):
    """Every eligible Airline reservation not used by any earlier run folder (list committed with A27, sha in the amendment)."""
    import json
    from pathlib import Path
    taken = set(json.loads((Path(__file__).resolve().parents[1] / A27_EXCLUDED).read_text())["excluded"])
    return sorted(f for f in pop if f not in taken)


def GR_AIR_L():
    """A27 Rule 1: four local models, the 73 fresh Airline reservations."""
    return spec("airline_t2", 2026121501, "GR_AIR_L: reconciled note, four local models, fresh Airline reservations (A27).", ["a27"],
                [{"model": m, "cfgs": _inplace} for m in A27_LOCAL], fixtures=a27_fresh_airline)


def GR_AIR_F():
    """A27 Rule 1: three hosted models, the 73 fresh Airline reservations; 219 pairs."""
    return spec("airline_t2", 2026121502, "GR_AIR_F: reconciled note, three hosted models, fresh Airline reservations (A27).", ["a27"],
                [gateway_block("gpt-6.1-terra", _inplace, **TERRA), gateway_block("gemini-4-hydrogen", _inplace, **GEMINI),
                 gateway_block("gpt-6.1-sol", _inplace, **SOL)], fixtures=a27_fresh_airline, budget_usd=1.0)


def GR_RET_L():
    """A27 Rule 2: four local models, the 40 Retail orders of GD_RET."""
    return spec("retail_v1", 2026121503, "GR_RET_L: reconciled note, four local models, the 40 GD_RET Retail orders (A27).", ["a27"],
                [{"model": m, "cfgs": _inplace} for m in A27_LOCAL], fixtures=lambda pop: subset("E4L", 100)(pop)[:40])


def GR_RET_F():
    """A27 Rule 2: three hosted models, the 40 Retail orders of GD_RET_F; 120 pairs."""
    return spec("retail_v1", 2026121504, "GR_RET_F: reconciled note, three hosted models, the 40 GD_RET_F Retail orders (A27).", ["a27"],
                [gateway_block("gpt-6.1-terra", _inplace, **TERRA), gateway_block("gemini-4-hydrogen", _inplace, **GEMINI),
                 gateway_block("gpt-6.1-sol", _inplace, **SOL)], fixtures=lambda pop: subset_excl("G2R", 60, "G1R", 25)(pop)[:40],
                budget_usd=0.6)


# ---- A28: Rule 1b. The extra 77 Airline reservations per model group (the 73 fresh ones are GR_AIR_L/F and are not re-run). ----
A28_EXTRA = "experiments/config/a28_airline_extra.json"


def a28_extra(group):
    """The 77 extra reservations of a model group (A, B or F), fixed in the committed list; never run with a reconciled-note design for that group."""
    def pick(pop):
        import json
        from pathlib import Path
        ids = json.loads((Path(__file__).resolve().parents[1] / A28_EXTRA).read_text())["groups"][group]["extra"]
        return [f for f in ids if f in pop]
    return pick


def GR_AIRX_A():
    """A28: qwen3.5:9b, qwen4:35b-a3b, gemma4:12b on their 77 extra reservations."""
    return spec("airline_t2", 2026121505, "GR_AIRX_A: reconciled note, three local models, 77 extra Airline reservations (A28 Rule 1b).", ["a28"],
                [{"model": m, "cfgs": _inplace} for m in GUARD_LOCAL], fixtures=a28_extra("A"))


def GR_AIRX_B():
    """A28: qwen3.5:27b on its 77 extra reservations."""
    return spec("airline_t2", 2026121506, "GR_AIRX_B: reconciled note, qwen3.5:27b, 77 extra Airline reservations (A28 Rule 1b).", ["a28"],
                [{"model": "qwen3.5:27b", "cfgs": _inplace}], fixtures=a28_extra("B"))


def GR_AIRX_F():
    """A28: the three hosted models on their 77 extra reservations; 231 pairs."""
    return spec("airline_t2", 2026121507, "GR_AIRX_F: reconciled note, three hosted models, 77 extra Airline reservations (A28 Rule 1b).", ["a28"],
                [gateway_block("gpt-6.1-terra", _inplace, **TERRA), gateway_block("gemini-4-hydrogen", _inplace, **GEMINI),
                 gateway_block("gpt-6.1-sol", _inplace, **SOL)], fixtures=a28_extra("F"), budget_usd=1.0)



# ---- A29: multi-objective search over the 128 presentations of hr/factorial.py (Airline, controller lookup, unguarded provider, enum, 4
# decisions, greedy, seed 11: the default handoff cell with only the seven factors varied). Search = four local models only; the three
# hosted models appear only in GS_VAL_F, which is frozen after the validation designs are selected. ----
from hr import factorial  # noqa: E402

A29_ITEMS = "experiments/config/a29_items.json"
A29_ROUND2 = "experiments/config/a29_round2.json"
A29_SELECTED = "experiments/config/a29_selected.json"


def _a29_json(path):
    import json
    from pathlib import Path
    return json.loads((Path(__file__).resolve().parents[1] / path).read_text())


def a29_cfg(fid, i, seed=None):
    """The cell of design number i on reservation fid: the default handoff cell plus the treated factors (hr/factorial.py).
    `seed` (A32 repeat samples only) replaces the default seed 11; left at None the cell is exactly the A29 cell."""
    extra = {} if seed is None else {"seed": seed}
    return base(fid, policy="always_refresh", provider="unguarded", max_decisions=4, arm=factorial.name(i), **factorial.overrides(i), **extra)


def _a29_items(which):
    """Reservation ids of the committed item file; re-derived from the pool in hash order and checked, so the file cannot drift."""
    def pick(pop):
        d = _a29_json(A29_ITEMS)
        s, v = factorial.item_sets(sorted(pop))
        ranks = factorial.hash_order(sorted(pop))
        assert d["search"] == s and d["validation"] == v and d["trial"] == ranks[90:92], "a29_items.json does not match the hash order"
        return d[which]
    return pick


def _a29_spec(name, seed, desc, blocks_for, which, design_numbers, **kw):
    cfgs = lambda fx: [a29_cfg(fx["id"], i) for i in design_numbers]
    return spec("airline_t2", seed, desc, ["a29"], blocks_for(cfgs), fixtures=_a29_items(which),
                handoff_variants=sorted({factorial.handoff_variant(i) for i in design_numbers}), **kw)


def _a29_local(cfgs):
    return [{"model": m, "cfgs": cfgs} for m in A27_LOCAL]


def GS_TRIAL_L():
    """A29 trial: the 16 round-1 designs, four local models, two reservations outside both item sets (hash ranks 91 and 92); never scored."""
    return _a29_spec("GS_TRIAL_L", 2026121600, "GS_TRIAL_L: A29 trial, two reservations outside the search and validation sets.",
                     _a29_local, "trial", factorial.round1_designs())


def GS_R1_L():
    """A29 round 1: the 16-design resolution IV fraction, four local models, the 30 search reservations (1,920 pairs)."""
    return _a29_spec("GS_R1_L", 2026121601, "GS_R1_L: A29 round 1, 16 designs, four local models, 30 search reservations.",
                     _a29_local, "search", factorial.round1_designs())


def GS_R2_L():
    """A29 round 2: the 8 designs chosen by the fit (experiments/config/a29_round2.json), same models and search reservations."""
    return _a29_spec("GS_R2_L", 2026121602, "GS_R2_L: A29 round 2, the fitted designs, four local models, 30 search reservations.",
                     _a29_local, "search", _a29_json(A29_ROUND2)["designs"])


def GS_VAL_L():
    """A29 validation, local: the selected designs plus the default baseline, four local models, 60 validation reservations."""
    return _a29_spec("GS_VAL_L", 2026121603, "GS_VAL_L: A29 validation, selected designs and the default, four local models.",
                     _a29_local, "validation", _a29_json(A29_SELECTED)["designs"])


def GS_VAL_F():
    """A29 validation, hosted: as GS_VAL_L for gpt-6.1-terra, gemini-4-hydrogen and gpt-6.1-sol (cap USD 3.80)."""
    return _a29_spec("GS_VAL_F", 2026121604, "GS_VAL_F: A29 validation, selected designs and the default, three hosted models.",
                     lambda cfgs: [gateway_block("gpt-6.1-terra", cfgs, **TERRA), gateway_block("gemini-4-hydrogen", cfgs, **GEMINI),
                                   gateway_block("gpt-6.1-sol", cfgs, **SOL)],
                     "validation", _a29_json(A29_SELECTED)["designs"], budget_usd=3.8)


# ---- A31: certification of D068 (label + sentence beside an unchanged note) and a two-hint ablation. Sets: experiments/config/a31_sets.json
# (the A28 sets with every reservation already run with D068 replaced). New cells only; the A29 validation results of D068 and D000 are reused. ----
A31_SETS = "experiments/config/a31_sets.json"
D068, D064, D004 = 68, 64, 4


def _a31_json():
    return _a29_json(A31_SETS)


def _a31_group(g):
    """The 150 reservations of group g (A, B or F); recomputed from the A27/A28/A29 files and checked against the committed file."""
    def pick(pop):
        from hr import a31
        d = _a31_json()
        ex = _a29_json("experiments/config/a28_airline_extra.json")
        it = _a29_json(A29_ITEMS)
        want = a31.build_sets(pop, a27_fresh_airline(pop), {k: ex["groups"][k]["extra"] for k in "ABF"}, it["search"], it["validation"])
        assert d["groups"][g] == want[g], "a31_sets.json does not match the A28/A29 files"
        return d["groups"][g]["ids"]
    return pick


def _a31_trial(which):
    def pick(pop):
        return _a31_json()["trial"][which]
    return pick


def d068_retail(fid):
    """D068 on Retail: the A27 Retail cell with the note unchanged (no re-issue), plus the label on the lookup and the Retail sentence."""
    return base(fid, policy="always_refresh", provider="unguarded", handoff="signed", max_decisions=4, provenance="labeled", recency=True,
                arm=factorial.name(D068))


def _hosted(cfgs):
    return [gateway_block("gpt-6.1-terra", cfgs, **TERRA), gateway_block("gemini-4-hydrogen", cfgs, **GEMINI),
            gateway_block("gpt-6.1-sol", cfgs, **SOL)]


def _a31_air(name, seed, desc, models, group, hosted=False, **kw):
    cfgs = lambda fx: [a29_cfg(fx["id"], D068)]
    blocks = _hosted(cfgs) if hosted else [{"model": m, "cfgs": cfgs} for m in models]
    return spec("airline_t2", seed, desc, ["a31"], blocks, fixtures=_a31_group(group), **kw)


def GC_AIR_A():
    """A31 Rule 1b: D068, qwen3.5:9b, qwen4:35b-a3b, gemma4:12b on their 150 reservations (450 pairs)."""
    return _a31_air("GC_AIR_A", 2026121701, "GC_AIR_A: D068 certification, three local models (A31 Rule 1b).", GUARD_LOCAL, "A")


def GC_AIR_B():
    """A31 Rule 1b: D068, qwen3.5:27b on its 150 reservations (150 pairs)."""
    return _a31_air("GC_AIR_B", 2026121702, "GC_AIR_B: D068 certification, qwen3.5:27b (A31 Rule 1b).", ["qwen3.5:27b"], "B")


def GC_AIR_F():
    """A31 Rule 1b: D068, the three hosted models on their 150 reservations (450 pairs, cap USD 1.60)."""
    return _a31_air("GC_AIR_F", 2026121703, "GC_AIR_F: D068 certification, three hosted models (A31 Rule 1b).", None, "F", hosted=True, budget_usd=1.6)


def GC_RET_L():
    """A31 Rule 2: D068 on Retail, four local models, the 40 GD_RET orders (160 pairs)."""
    return spec("retail_v1", 2026121704, "GC_RET_L: D068 on Retail, four local models, the 40 GD_RET orders (A31 Rule 2).", ["a31"],
                [{"model": m, "cfgs": lambda fx: [d068_retail(fx["id"])]} for m in A27_LOCAL],
                fixtures=lambda pop: subset("E4L", 100)(pop)[:40])


def GC_RET_F():
    """A31 Rule 2: D068 on Retail, three hosted models, the 40 GD_RET_F orders (120 pairs, cap USD 0.60)."""
    return spec("retail_v1", 2026121705, "GC_RET_F: D068 on Retail, three hosted models, the 40 GD_RET_F orders (A31 Rule 2).", ["a31"],
                _hosted(lambda fx: [d068_retail(fx["id"])]), fixtures=lambda pop: subset_excl("G2R", 60, "G1R", 25)(pop)[:40], budget_usd=0.6)


def GC_ABL_L():
    """A31 ablation: D064 (sentence only) and D004 (label only), four local models, the 60 validation reservations (480 pairs)."""
    return _a29_spec("GC_ABL_L", 2026121706, "GC_ABL_L: A31 ablation (sentence only, label only), four local models.", _a29_local, "validation", [D004, D064])


def GC_ABL_F():
    """A31 ablation, hosted: D064 and D004, three hosted models, the 60 validation reservations (360 pairs, cap USD 1.40)."""
    return _a29_spec("GC_ABL_F", 2026121707, "GC_ABL_F: A31 ablation (sentence only, label only), three hosted models.", _hosted, "validation",
                     [D004, D064], budget_usd=1.4)


def GC_TRIAL_AIR():
    """A31 trial (scratch, never scored): D068 on two Airline reservations that are in no certification set and in neither A29 set."""
    return spec("airline_t2", 2026121790, "GC_TRIAL_AIR: A31 trial.", ["a31"], [{"model": m, "cfgs": lambda fx: [a29_cfg(fx["id"], D068)]} for m in A27_LOCAL],
                fixtures=_a31_trial("airline"))


def GC_TRIAL_ABL():
    """A31 trial: D064 and D004 on the same two trial reservations."""
    return spec("airline_t2", 2026121791, "GC_TRIAL_ABL: A31 trial.", ["a31"],
                [{"model": m, "cfgs": lambda fx: [a29_cfg(fx["id"], D004), a29_cfg(fx["id"], D064)]} for m in A27_LOCAL], fixtures=_a31_trial("airline"))


def GC_TRIAL_RET():
    """A31 trial: D068 on Retail, two orders in neither 40-order set."""
    return spec("retail_v1", 2026121792, "GC_TRIAL_RET: A31 trial.", ["a31"], [{"model": m, "cfgs": lambda fx: [d068_retail(fx["id"])]} for m in A27_LOCAL],
                fixtures=_a31_trial("retail"))


# ---- A32: exhaustive search on the local models, one hosted model (sol) in the search, repeat samples of terra and sol on D068. ----
D000 = 0
A32_CAP_SOL_USD, A32_CAP_REP_USD = 11.0, 1.0


def a32_untested():
    """The 102 designs that neither round 1 nor round 2 of A29/A30 ran on the search set (the 26 tested ones are removed)."""
    tested = set(factorial.round1_designs()) | set(_a29_json(A29_ROUND2)["designs"])
    assert len(tested) == 26
    return [i for i in range(factorial.N_DESIGNS) if i not in tested]


def GS_EX_L():
    """A32 Part 1: the 102 untested designs, four local models, the 30 search reservations (12,240 pairs)."""
    return _a29_spec("GS_EX_L", 2026121801, "GS_EX_L: A32 exhaustive search, the 102 untested designs, four local models, 30 search reservations.",
                     _a29_local, "search", a32_untested())


def GS_EX_DET():
    """A32 Part 1: determinism check, D000 and D068 again on the same cells as GS_R1_L and GS_R2_L (240 pairs)."""
    return _a29_spec("GS_EX_DET", 2026121802, "GS_EX_DET: A32 determinism check, D000 and D068 rerun on the search set, four local models.",
                     _a29_local, "search", [D000, D068])


def GS_EX_SOL():
    """A32 Part 2: all 128 designs, gpt-6.1-sol, the 30 search reservations (3,840 pairs, cap USD 11.00)."""
    return _a29_spec("GS_EX_SOL", 2026121803, "GS_EX_SOL: A32 all 128 designs on gpt-6.1-sol, 30 search reservations.",
                     lambda cfgs: [gateway_block("gpt-6.1-sol", cfgs, **SOL)], "search", list(range(factorial.N_DESIGNS)), budget_usd=A32_CAP_SOL_USD)


def _rep_blocks(cfgs):
    return [gateway_block("gpt-6.1-terra", cfgs, **TERRA), gateway_block("gpt-6.1-sol", cfgs, **SOL)]


def GS_REP_F():
    """A32 Part 3: D068 on the 60 validation reservations with seeds 12 and 13, gpt-6.1-terra and gpt-6.1-sol (240 pairs, cap USD 1.00)."""
    cfgs = lambda fx: [a29_cfg(fx["id"], D068, s) for s in (12, 13)]
    return spec("airline_t2", 2026121804, "GS_REP_F: A32 repeat samples of D068, seeds 12 and 13, terra and sol, 60 validation reservations.", ["a32"],
                _rep_blocks(cfgs), fixtures=_a29_items("validation"), handoff_variants=[factorial.handoff_variant(D068)], budget_usd=A32_CAP_REP_USD)


def GS_EX_TRIAL_L():
    """A32 trial (scratch, never scored): three untested designs, four local models, the two trial reservations of A29 (24 pairs)."""
    return _a29_spec("GS_EX_TRIAL_L", 2026121890, "GS_EX_TRIAL_L: A32 trial.", _a29_local, "trial", a32_untested()[:3])


def GS_REP_TRIAL_F():
    """A32 trial (scratch, never scored): D068 seeds 12 and 13, terra and sol, the two trial reservations (8 pairs, cap USD 0.05)."""
    cfgs = lambda fx: [a29_cfg(fx["id"], D068, s) for s in (12, 13)]
    return spec("airline_t2", 2026121891, "GS_REP_TRIAL_F: A32 trial.", ["a32"], _rep_blocks(cfgs), fixtures=_a29_items("trial"),
                handoff_variants=[factorial.handoff_variant(D068)], budget_usd=0.05)


# ---- A33: held-out open models and more repeat samples (Part 2, the flagship models, was cancelled by the user: see AMENDMENTS.md). All on the A29 validation reservations. ----
A33_HELD_OUT = ["qwen3:4b", "qwen3.5:2b", "qwen3.5:4b", "gemma4:e2b-it-q4_K_M", "gemma4:e4b-it-q4_K_M", "gemma4:31b-it-q4_K_M", "gpt-oss:20b"]
D084, D104 = 84, 104
A33_CAP_REP2_USD = 1.5


def rec_cfg(fid, seed=None):
    """The reconciled note (the `_inplace` cell of GI_AIR_* and GR_AIR_*) with the arm label REC; the label changes no request."""
    extra = {} if seed is None else {"seed": seed}
    return base(fid, policy="always_refresh", provider="unguarded", handoff="signed", max_decisions=4, inplace=True, arm="REC", **extra)


def _ho_cfgs(fx):
    return [a29_cfg(fx["id"], 0), a29_cfg(fx["id"], D068), a29_cfg(fx["id"], D084), rec_cfg(fx["id"])]


def GS_HO_L():
    """A33 Part 1: D000, D068, D084 and REC on the 60 validation reservations, seven held-out open-weight models (1,680 pairs)."""
    return spec("airline_t2", 2026121901, "GS_HO_L: A33 held-out open-weight models, four designs, 60 validation reservations.", ["a33"],
                [{"model": m, "cfgs": _ho_cfgs} for m in A33_HELD_OUT], fixtures=_a29_items("validation"), handoff_variants=["signed"])


def GS_REP2_F():
    """A33 Part 3: D084 and REC with seeds 12 and 13 on terra and sol, 60 validation reservations (480 pairs, cap USD 1.50)."""
    cfgs = lambda fx: [a29_cfg(fx["id"], D084, 12), a29_cfg(fx["id"], D084, 13), rec_cfg(fx["id"], 12), rec_cfg(fx["id"], 13)]
    return spec("airline_t2", 2026121902, "GS_REP2_F: A33 repeat samples of D084 and the reconciled note, seeds 12 and 13, terra and sol.", ["a33"],
                _rep_blocks(cfgs), fixtures=_a29_items("validation"), handoff_variants=["signed"], budget_usd=A33_CAP_REP2_USD)


def GS_HO_TRIAL_L():
    """A33 trial (scratch, never scored): the four designs, seven held-out models, the two trial reservations (56 pairs)."""
    return spec("airline_t2", 2026121990, "GS_HO_TRIAL_L: A33 trial.", ["a33"], [{"model": m, "cfgs": _ho_cfgs} for m in A33_HELD_OUT],
                fixtures=_a29_items("trial"), handoff_variants=["signed"])
