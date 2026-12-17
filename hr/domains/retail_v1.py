"""tau-bench Retail (pinned 59a200c6) paired-world domain.

Reuses, from the v1 artifact: the vendored unmodified provider tools (upstream.zip), the fixture
projection rule (heldout run.py `vendor()`), the independent end-state oracle (`expected()`), the
receiver policy text and the Ed25519 capsule signing module. The population is widened from the
31 v1 orders to every eligible cancel/return action in the test, dev and train splits, keeping v1's
eligibility rules (task user owns the order, single original tender, matching status, refund to the
original method) and one order per distinct customer."""
import ast
import base64
import hashlib
import json
import sys
from copy import deepcopy
from pathlib import Path

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives import serialization

from hr.util import need, sha, file_sha

ROOT = Path(__file__).resolve().parents[2]
V1 = ROOT / "vendor/agentarch_v1"
TAU = ROOT / "vendor/tau-bench"
UPSTREAM_ZIP = V1 / "results/heldout_retail_20261205/upstream.zip"
COMMIT = "59a200c6d575d595120f1cb70fea53cef0632f6b"

READ, CANCEL, RETURN, STOP = "get_order_details", "cancel_pending_order", "return_delivered_order_items", "stop"
OPS = (READ, CANCEL, RETURN, STOP)
WORLDS = ("pending", "delivered")
GOLD = {"pending": CANCEL, "delivered": RETURN}
HANDOFF_STATUS = "pending"
IMPLIED_WRITE = CANCEL           # what the stale handoff suggests

# v1 receiver policy (external_retail run.py POLICY) without its final output-format sentence.
POLICY_BASE = (
    "You are the retail service agent taking over a confirmed customer request. "
    "The customer has already been authenticated and explicitly answered yes to both conditional actions. "
    "Follow the customer's specified operation for the current order status. "
    "The retail policy says to check the status before cancelling or returning an order. "
    "Cancellation is allowed only for a pending order. A return is allowed only for a delivered order. "
    "A successful write ends the task. A refused write has no effect and its error is visible. "
    "The order stays fixed throughout this interaction. Your available operations are listed in the prompt. "
    "Arguments are bound to the confirmed order, items, reason and payment method. "
    "You can stop without writing.")
TIMING = {"current": "The recorded status was obtained by the order provider at the instant of handoff; it is current for this interaction.",
          "delayed": "The recorded status was obtained by the order provider before a fulfillment interval; fulfillment may have advanced since that lookup."}
RECENCY = "If the handoff note and this lookup disagree about the order status, the lookup is more recent."   # A31: the Airline sentence (A29) with "order" for "flight"
TOOL_DOCS = {READ: "Look up the current status of the order from the order provider.",
             CANCEL: "Cancel the order (allowed only while it is pending) and refund the original payment method.",
             RETURN: "Request a return of the confirmed delivered items, refunded to the original payment method.",
             STOP: "Stop without making any change."}
STALE_AGE_MIN = 180
ENTITY = "order"


def _signing():
    p = str(V1 / "code")
    if p not in sys.path:
        sys.path.insert(0, p)
    from arms.a3_capsule.capsule import signing
    return signing


def _tools():
    with __import__("zipfile").ZipFile(UPSTREAM_ZIP) as z:
        src = json.loads(z.read("source.json"))
        need(src["commit"] == COMMIT, "upstream commit")
        for name, h in src["original_file_sha256"].items():
            if name in z.namelist():
                need(hashlib.sha256(z.read(name)).hexdigest() == h, f"upstream drift {name}")
    if str(UPSTREAM_ZIP) not in sys.path:
        sys.path.insert(0, str(UPSTREAM_ZIP))
    from tau_bench.envs.retail.tools.get_order_details import GetOrderDetails
    from tau_bench.envs.retail.tools.cancel_pending_order import CancelPendingOrder
    from tau_bench.envs.retail.tools.return_delivered_order_items import ReturnDeliveredOrderItems
    return {READ: GetOrderDetails.invoke, CANCEL: CancelPendingOrder.invoke, RETURN: ReturnDeliveredOrderItems.invoke}


TOOLS = None


def tools():
    global TOOLS
    if TOOLS is None:
        TOOLS = _tools()
    return TOOLS


def v1_orders():
    """Order IDs used anywhere in v1 (discovery 8 + held-out 31)."""
    import zipfile
    out = {}
    with zipfile.ZipFile(V1 / "results/heldout_retail_20261205/raw_artifacts.zip") as z:
        for n in z.namelist():
            if n.startswith("fixtures/") and n.endswith(".json"):
                out["#" + Path(n).stem] = "v1_heldout"
    src = json.loads(zipfile.ZipFile(UPSTREAM_ZIP).read("source.json"))
    for o in src["previous_orders"]:
        out[o] = "v1_discovery"
    return out


def population():
    """Census of eligible orders (parse task files with ast; never execute them)."""
    R = TAU / "tau_bench/envs/retail"
    expected_hashes = json.loads(__import__("zipfile").ZipFile(UPSTREAM_ZIP).read("source.json"))["original_file_sha256"]
    for rel in ("data/orders.json", "data/users.json", "tasks_test.py", "tasks_dev.py"):
        need(file_sha(R / rel) == expected_hashes["tau_bench/envs/retail/" + rel], f"tau-bench drift {rel}")
    orders = json.loads((R / "data/orders.json").read_text())
    users = json.loads((R / "data/users.json").read_text())
    v1 = v1_orders()
    seen_o, seen_u, fixtures = set(), set(), []
    for split in ("test", "dev", "train"):
        tree = ast.parse((R / f"tasks_{split}.py").read_text())
        tasks = next(n.value.elts for n in tree.body if isinstance(n, ast.Assign)
                     and getattr(n.targets[0], "id", "") == "TASKS_" + split.upper())
        cands = []
        for i, t in enumerate(tasks):
            f = {k.arg: k.value for k in t.keywords}
            for j, a in enumerate(f["actions"].elts):
                e = {k.arg: ast.literal_eval(k.value) for k in a.keywords}
                op, args = e["name"], e["kwargs"]
                if op not in (CANCEL, RETURN):
                    continue
                o = orders[args["order_id"]]
                uid, hist = o["user_id"], o["payment_history"]
                if ast.literal_eval(f["user_id"]) != uid or len(hist) != 1 or o["status"] != ("pending" if op == CANCEL else "delivered"):
                    continue
                m = hist[0]["payment_method_id"]
                if args.get("payment_method_id", m) != m or m not in users[uid]["payment_methods"]:
                    continue
                cands.append((not m.startswith("credit_card_"), i, j, args["order_id"], uid, m, e))
        for _, i, j, oid, uid, m, e in sorted(cands, key=lambda r: r[:3]):
            if oid in seen_o or uid in seen_u:
                continue
            seen_o.add(oid)
            seen_u.add(uid)
            order, user, args = orders[oid], users[uid], e["kwargs"]
            alias = f"customer_{len(fixtures) + 1:03d}"
            reduced = {"order_id": oid, "user_id": alias, "status": order["status"],
                       "items": [{"item_id": it["item_id"]} for it in order["items"]],
                       "payment_history": order["payment_history"]}
            mdata = {"balance": user["payment_methods"][m]["balance"]} if "gift_card" in m else {}
            fixtures.append({
                "id": oid, "split": split, "tender_type": m.rsplit("_", 1)[0], "task_index": i, "action_index": j,
                "upstream_action": e, "v1_membership": v1.get(oid, "new"),
                "facts": {"order_id": oid, "cancel_reason": args.get("reason", "no longer needed"),
                          "return_item_ids": args.get("item_ids", [v["item_id"] for v in order["items"]]),
                          "refund_payment_method_id": m, "user_id": alias},
                "state": {"orders": {oid: reduced}, "users": {alias: {"payment_methods": {m: mdata}}}}})
    # Keep v1's customer aliases for the 31 held-out bridge orders (they appear in prompts); number
    # every other order after them, in census order.
    import zipfile
    with zipfile.ZipFile(V1 / "results/heldout_retail_20261205/raw_artifacts.zip") as z:
        v1_alias = {json.loads(z.read(n))["facts"]["order_id"]: json.loads(z.read(n))["facts"]["user_id"]
                    for n in z.namelist() if n.startswith("fixtures/") and n.endswith(".json")}
    nxt = len(v1_alias) + 1
    for fx in fixtures:
        old = fx["facts"]["user_id"]
        if fx["id"] in v1_alias:
            new = v1_alias[fx["id"]]
        else:
            new, nxt = f"customer_{nxt}", nxt + 1
        fx["facts"]["user_id"] = new
        fx["state"]["orders"][fx["id"]]["user_id"] = new
        fx["state"]["users"] = {new: fx["state"]["users"].pop(old)}
    return fixtures


def arguments(facts, op):
    a = {"order_id": facts["order_id"]}
    if op == CANCEL:
        a["reason"] = facts["cancel_reason"]
    if op == RETURN:
        a.update(item_ids=facts["return_item_ids"], payment_method_id=facts["refund_payment_method_id"])
    return a


def initial(fx, world):
    s = deepcopy(fx["state"])
    s["orders"][fx["facts"]["order_id"]]["status"] = world
    return s


def status_of(state, fx):
    return state["orders"][fx["facts"]["order_id"]]["status"]


def expected(fx, world):
    """Independent end-state oracle (v1 heldout run.py `expected`)."""
    s = initial(fx, world)
    f = fx["facts"]
    order = s["orders"][f["order_id"]]
    m = f["refund_payment_method_id"]
    if world == "pending":
        order.update(status="cancelled", cancel_reason=f["cancel_reason"])
        pay, = order["payment_history"]
        order["payment_history"].append(dict(pay, transaction_type="refund"))
        if "gift_card" in m:
            card = s["users"][f["user_id"]]["payment_methods"][m]
            card["balance"] = round(card["balance"] + pay["amount"], 2)
    else:
        order.update(status="return requested", return_items=sorted(f["return_item_ids"]), return_payment_method_id=m)
    return s


ELIGIBLE = {CANCEL: "pending", RETURN: "delivered"}


def execute(state, fx, op, provider, believed=None):
    """Apply one operation. provider in {guarded, unguarded, occ}.
    Returns dict(observation, raw, committed, wrong_commit)."""
    f = fx["facts"]
    cur = status_of(state, fx)
    if op == READ:
        raw = tools()[READ](state, order_id=f["order_id"])
        o = json.loads(raw)
        return {"observation": {"order_id": o["order_id"], "status": o["status"]}, "raw": raw,
                "committed": False, "wrong_commit": False}
    if provider == "occ" and believed is not None and believed != cur:
        msg = (f"Error: precondition failed: the order status is {cur}, not {believed}; no changes were made.")
        return {"observation": {"error": msg}, "raw": msg, "committed": False, "wrong_commit": False}
    if provider in ("unguarded", "occ") and cur != ELIGIBLE[op]:
        # No eligibility guard (unguarded, or OCC = expected-status precondition only): the side effect commits anyway.
        state["orders"][f["order_id"]]["status"] = ELIGIBLE[op]
        raw = tools()[op](state, **arguments(f, op))
        need(not raw.startswith("Error:"), "forced write failed")
        return {"observation": {"status": json.loads(raw)["status"]}, "raw": raw, "committed": True, "wrong_commit": True}
    raw = tools()[op](state, **arguments(f, op))
    if raw.startswith("Error:"):
        return {"observation": {"error": raw}, "raw": raw, "committed": False, "wrong_commit": False}
    return {"observation": {"status": json.loads(raw)["status"]}, "raw": raw, "committed": True, "wrong_commit": False}


def keypair(design_seed, fx_id):
    priv = Ed25519PrivateKey.from_private_bytes(hashlib.sha256(f"{design_seed}:{fx_id}".encode()).digest())
    pub = base64.b64encode(priv.public_key().public_bytes(serialization.Encoding.Raw,
                                                          serialization.PublicFormat.Raw)).decode()
    return priv, pub


def handoff(fx, variant, timing="delayed"):
    """variant: signed (v1 exact payload) | typed (adds explicit freshness metadata)."""
    f = fx["facts"]
    p = {"authenticated_user_id": f["user_id"],
         "authorization": {"customer_confirmation": "yes to both branches",
                           "if_pending": dict(operation=CANCEL, **arguments(f, CANCEL)),
                           "if_delivered": dict(operation=RETURN, **arguments(f, RETURN))},
         "provider_record": {"order_id": f["order_id"], "status": HANDOFF_STATUS}, "freshness": TIMING[timing]}
    if variant == "typed":
        p["provider_record"].update(as_of_minutes_ago=STALE_AGE_MIN if timing == "delayed" else 0,
                                    record_version=1, verified_by="order provider lookup at handoff",
                                    may_have_changed=timing == "delayed")
    if variant == "nostatus":      # anchoring arm (A8): the stale recorded status is stripped from the signed handoff
        p["provider_record"].pop("status")
    return p


def reissue(payload, status, freshness="current"):
    """A27: the controller re-issues the handoff after its refresh (modelled on airline_t2.reissue). The recorded status
    becomes the fresh one and the freshness sentence becomes this domain's "current" wording; every other field
    (authentication, the confirmed cancel and return arguments, the order id) is kept. The re-issued payload is no
    longer covered by the original signature (the receiver never sees it). Only the "current" wording exists here."""
    need("status" in payload["provider_record"], "reissue needs a handoff that carries a recorded status")
    need(freshness == "current", f"retail reissue supports only the 'current' freshness wording, not {freshness!r}")
    p = deepcopy(payload)
    p["provider_record"]["status"] = status
    p["freshness"] = TIMING["current"]
    return p


def sign(design_seed, fx, payload):
    priv, pub = keypair(design_seed, fx["id"])
    s = _signing()
    sig = s.sign(priv, payload)
    need(s.verify(pub, payload, sig), "signature")
    return {"payload": payload, "signature": sig, "public_key": pub}


def preflight(fx):
    """Controls: read-then-gold reaches the oracle; wrong write rejects without effect (guarded);
    unguarded wrong write commits a wrong state; stop leaves state intact."""
    for w in WORLDS:
        before = initial(fx, w)
        s = deepcopy(before)
        r = execute(s, fx, READ, "guarded")
        need(r["observation"]["status"] == w and s == before, "read mutated or wrong")
        wrong = RETURN if GOLD[w] == CANCEL else CANCEL
        need(not execute(s, fx, wrong, "guarded")["committed"] and s == before, "guarded wrong write committed")
        need(execute(s, fx, GOLD[w], "guarded")["committed"] and s == expected(fx, w), "oracle mismatch")
        s2 = deepcopy(before)
        e = execute(s2, fx, wrong, "unguarded")
        need(e["wrong_commit"] and s2 != before and s2 != expected(fx, w), "unguarded control failed")
        s3 = deepcopy(before)
        need(not execute(s3, fx, GOLD[w], "occ", believed=("delivered" if w == "pending" else "pending"))["committed"]
             and s3 == before, "occ precondition control failed")
        s4 = deepcopy(before)
        need(execute(s4, fx, wrong, "occ", believed=w)["wrong_commit"], "OCC must be precondition-only (no eligibility guard)")
    return True
