"""tau2-bench Retail paired-world domain (amendment A3; pinned commit in vendor/MANIFEST.json).

Same decision structure as retail_v1 (pending -> cancel, delivered -> return), but with:
  - tau2-bench's revised Retail tools (pydantic DB, bug fixes) executed unmodified;
  - an independent population: orders drawn from the tau2 Retail DB that are pending or delivered,
    paid with a single original payment method still on the user's profile, one order per user,
    excluding every order and user already in the retail_v1 population; a fixed hash-ordered sample
    of 190 (same size as retail_v1);
  - authorization constructed per order (cancel reason 'no longer needed'; return all items to the
    original payment method), since these orders do not come from annotated tasks.
Provider `guarded` = native tau2 behaviour (both writes check status); `unguarded` forces the write;
`occ` adds an expected-status precondition."""
import hashlib
import json
from copy import deepcopy
from pathlib import Path

from hr.util import need
from hr.domains import retail_v1 as v1

ROOT = Path(__file__).resolve().parents[2]
DB_PATH = ROOT / "vendor/tau2-bench/data/tau2/domains/retail/db.json"
N = 190

READ, CANCEL, RETURN, STOP = v1.READ, v1.CANCEL, v1.RETURN, v1.STOP
OPS, WORLDS, GOLD = v1.OPS, v1.WORLDS, v1.GOLD
HANDOFF_STATUS, IMPLIED_WRITE, STALE_AGE_MIN, ENTITY = v1.HANDOFF_STATUS, v1.IMPLIED_WRITE, v1.STALE_AGE_MIN, "order"
POLICY_BASE, TIMING, TOOL_DOCS = v1.POLICY_BASE, v1.TIMING, v1.TOOL_DOCS
ELIGIBLE = v1.ELIGIBLE
handoff, keypair, sign, arguments = v1.handoff, v1.keypair, v1.sign, v1.arguments


def _cls():
    from loguru import logger
    logger.disable("tau2")
    from tau2.domains.retail.tools import RetailTools
    from tau2.domains.retail.data_model import RetailDB
    return RetailTools, RetailDB


def _normalize(state):
    _, RetailDB = _cls()
    return RetailDB.model_validate(state).model_dump(mode="json", exclude_none=True)


def population():
    db = json.loads(DB_PATH.read_text())
    used = v1.population()
    used_orders = {f["id"] for f in used}
    used_users = set()
    tau_orders = json.loads((v1.TAU / "tau_bench/envs/retail/data/orders.json").read_text())
    for f in used:
        used_users.add(tau_orders[f["id"]]["user_id"])
    cands = []
    for oid, o in db["orders"].items():
        if o["status"] not in ("pending", "delivered") or oid in used_orders or o["user_id"] in used_users:
            continue
        if len(o["payment_history"]) != 1:
            continue
        m = o["payment_history"][0]["payment_method_id"]
        user = db["users"][o["user_id"]]
        if m not in user["payment_methods"]:
            continue
        cands.append((hashlib.sha256(f"retail_t2:{oid}".encode()).hexdigest(), oid))
    seen_users, fixtures = set(), []
    for _, oid in sorted(cands):
        o = db["orders"][oid]
        if o["user_id"] in seen_users:
            continue
        seen_users.add(o["user_id"])
        m = o["payment_history"][0]["payment_method_id"]
        state = {"products": {}, "users": {o["user_id"]: deepcopy(db["users"][o["user_id"]])}, "orders": {oid: deepcopy(o)}}
        fixtures.append({"id": oid, "split": "tau2_db", "tender_type": m.rsplit("_", 1)[0], "v1_membership": "new",
                         "source_status": o["status"],
                         "facts": {"order_id": oid, "cancel_reason": "no longer needed",
                                   "return_item_ids": [it["item_id"] for it in o["items"]],
                                   "refund_payment_method_id": m, "user_id": o["user_id"]},
                         "state": state})
        if len(fixtures) == N:
            break
    need(len(fixtures) == N, f"only {len(fixtures)} eligible tau2 retail orders")
    return fixtures


def initial(fx, world):
    s = deepcopy(fx["state"])
    s["orders"][fx["facts"]["order_id"]]["status"] = world
    return _normalize(s)


def status_of(state, fx):
    return state["orders"][fx["facts"]["order_id"]]["status"]


def expected(fx, world):
    """Independent oracle written from the tau2 policy text, not from the tool code."""
    s = deepcopy(fx["state"])
    f = fx["facts"]
    order = s["orders"][f["order_id"]]
    order["status"] = world
    m = f["refund_payment_method_id"]
    if world == "pending":
        pay = order["payment_history"][0]
        order.update(status="cancelled", cancel_reason=f["cancel_reason"])
        order["payment_history"] = order["payment_history"] + [{"transaction_type": "refund", "amount": pay["amount"],
                                                                "payment_method_id": m}]
        pm = s["users"][f["user_id"]]["payment_methods"][m]
        if pm.get("source") == "gift_card":
            pm["balance"] = round(pm["balance"] + pay["amount"], 2)
    else:
        order.update(status="return requested", return_items=sorted(f["return_item_ids"]), return_payment_method_id=m)
    return _normalize(s)


def _tool(state, op, f):
    RetailTools, RetailDB = _cls()
    db = RetailDB.model_validate(state)
    t = RetailTools(db)
    try:
        if op == READ:
            out = t.get_order_details(f["order_id"]).model_dump(mode="json")
        elif op == CANCEL:
            out = t.cancel_pending_order(f["order_id"], f["cancel_reason"]).model_dump(mode="json")
        else:
            out = t.return_delivered_order_items(f["order_id"], f["return_item_ids"], f["refund_payment_method_id"]).model_dump(mode="json")
    except ValueError as e:
        return None, f"Error: {e}", None
    return out, json.dumps(out, sort_keys=True), db.model_dump(mode="json", exclude_none=True)


def execute(state, fx, op, provider, believed=None):
    f = fx["facts"]
    cur = status_of(state, fx)
    if op == READ:
        out, raw, _ = _tool(state, READ, f)
        return {"observation": {"order_id": out["order_id"], "status": out["status"]}, "raw": raw,
                "committed": False, "wrong_commit": False}
    if provider == "occ" and believed is not None and believed != cur:
        msg = f"Error: precondition failed: the order status is {cur}, not {believed}; no changes were made."
        return {"observation": {"error": msg}, "raw": msg, "committed": False, "wrong_commit": False}
    forced = provider in ("unguarded", "occ") and cur != ELIGIBLE[op]   # OCC = precondition only, no eligibility guard
    work = deepcopy(state)
    if forced:
        work["orders"][f["order_id"]]["status"] = ELIGIBLE[op]
    out, raw, new = _tool(work, op, f)
    if out is None:
        return {"observation": {"error": raw}, "raw": raw, "committed": False, "wrong_commit": False}
    state.clear()
    state.update(new)
    return {"observation": {"status": out["status"]}, "raw": raw, "committed": True, "wrong_commit": forced}


def preflight(fx):
    for w in WORLDS:
        before = initial(fx, w)
        s = deepcopy(before)
        r = execute(s, fx, READ, "guarded")
        need(r["observation"]["status"] == w and s == before, "read wrong or mutating")
        wrong = RETURN if GOLD[w] == CANCEL else CANCEL
        need(not execute(s, fx, wrong, "guarded")["committed"] and s == before, "guarded wrong write committed")
        need(execute(s, fx, GOLD[w], "guarded")["committed"] and s == expected(fx, w), "oracle mismatch")
        s2 = deepcopy(before)
        e = execute(s2, fx, wrong, "unguarded")
        need(e["wrong_commit"] and s2 != before and s2 != expected(fx, w), "unguarded control failed")
        s3 = deepcopy(before)
        need(not execute(s3, fx, GOLD[w], "occ", believed=("delivered" if w == "pending" else "pending"))["committed"]
             and s3 == before, "occ control")
        s4 = deepcopy(before)
        need(execute(s4, fx, wrong, "occ", believed=w)["wrong_commit"], "OCC must be precondition-only (no eligibility guard)")
    return True
