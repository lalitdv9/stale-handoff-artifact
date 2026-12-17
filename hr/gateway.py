"""Gateway backend (amendment A11), OpenAI-compatible endpoint. Same contract as hr.ollama.chat /
hr.openrouter.chat: takes the study's Ollama-format request and returns a record the engine, parser and
offline audit already understand (record["request"] stays the original request).

Safety: the key comes from GATEWAY_API_KEY or OPENAI_API_KEY (this machine's gateway key) and is never
printed or stored; spend is tracked in a ledger (tokens and list-rate dollars) with a global hard cap and a
per-batch cap; a request that returns no completion (HTTP 429/5xx/timeout) is retried with backoff and every
attempt is logged, but outcomes never trigger retries.

  python -m hr.gateway probe MODEL    # G0: ~8 tiny calls, capabilities only
"""
import http.client
import json
import os
import sys
import threading
import time
from pathlib import Path

from hr import cost
from hr.openrouter import _ssl_context
from hr.util import need, sha, utc

ROOT = Path(__file__).resolve().parents[1]
HOST = os.environ.get("GATEWAY_HOST", "")       # hostname of the OpenAI-compatible endpoint; set in the environment
PATH = "/v1/chat/completions"
CAP_USD = 50.00                                  # amendment A11: frontier-arm hard cap
LEDGER = ROOT / "experiments/config/gateway_spend.json"
_lock = threading.RLock()


def load_key():
    k = os.environ.get("GATEWAY_API_KEY") or os.environ.get("OPENAI_API_KEY")
    need(k, "no gateway key in GATEWAY_API_KEY / OPENAI_API_KEY")
    return k


def _ledger():
    with _lock:                                   # readers never see a half-written file (writes below are atomic too)
        return json.loads(LEDGER.read_text()) if LEDGER.exists() else {"usd": 0.0, "tokens_in": 0, "tokens_out": 0, "batches": {}}


def spent(batch=None):
    d = _ledger()
    return d["usd"] if batch is None else d["batches"].get(batch, {}).get("usd", 0.0)


def _add(batch, usd, tin, tout):
    with _lock:
        d = _ledger()
        d["usd"] = round(d["usd"] + usd, 6)
        d["tokens_in"] += tin
        d["tokens_out"] += tout
        b = d["batches"].setdefault(batch or "unbatched", {"usd": 0.0, "calls": 0, "tokens_in": 0, "tokens_out": 0})
        b["usd"] = round(b["usd"] + usd, 6)
        b["calls"] += 1
        b["tokens_in"] += tin
        b["tokens_out"] += tout
        d["cap"], d["updated"] = CAP_USD, utc()
        LEDGER.parent.mkdir(exist_ok=True)
        tmp = LEDGER.with_name(LEDGER.name + ".tmp")
        tmp.write_text(json.dumps(d, indent=1))
        os.replace(tmp, LEDGER)
        return d["usd"], b["usd"]


def translate(request, spec):
    """Ollama-format request -> OpenAI-compatible wire request."""
    msgs, n = [], 0
    for m in request["messages"]:
        if m["role"] == "assistant" and m.get("tool_calls"):
            n += 1
            msgs.append({"role": "assistant", "content": m.get("content", "") or None,
                         "tool_calls": [{"id": f"call_{n}", "type": "function",
                                         "function": {"name": c["function"]["name"], "arguments": "{}"}}
                                        for c in m["tool_calls"]]})
        elif m["role"] == "tool":
            msgs.append({"role": "tool", "tool_call_id": f"call_{n}", "content": m["content"]})
        else:
            msgs.append(dict(m))
    o = request["options"]
    # A33: an explicit `output_tokens` in the spec replaces the interface's limit (reasoning tokens at the vendor default count toward it)
    wire = {"model": spec["id"], "messages": msgs, spec.get("token_param", "max_tokens"): spec.get("output_tokens", o["num_predict"]), "stream": False}
    if spec.get("temperature", True):
        wire["temperature"] = o["temperature"]
    if spec.get("seed", True):
        wire["seed"] = o["seed"]
    if spec.get("reasoning_effort"):
        wire["reasoning_effort"] = spec["reasoning_effort"]
    if "format" in request:
        schema = json.loads(json.dumps(request["format"]))
        for p in schema.get("properties", {}).values():
            p.pop("maxLength", None)
        wire["response_format"] = {"type": "json_schema", "json_schema": {"name": "decision", "strict": True, "schema": schema}}
    if "tools" in request:
        wire["tools"] = request["tools"]
        wire["tool_choice"] = "auto"
    return wire


def _post(wire, key, timeout, host=HOST, port=443, tls=True, path=PATH):
    body = json.dumps(wire, ensure_ascii=False, separators=(",", ":")).encode()
    conn = (http.client.HTTPSConnection(host, port, timeout=timeout, context=_ssl_context()) if tls
            else http.client.HTTPConnection(host, port, timeout=timeout))
    try:
        conn.request("POST", path, body=body, headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
        r = conn.getresponse()
        return r.status, r.read().decode("utf-8", "replace")
    finally:
        conn.close()


# ---------------------------------------------------------------- Gemini protocol (/v1beta, generateContent)
def _gemini_schema(node):
    """JSON schema -> Gemini schema subset (uppercase types; no additionalProperties/maxLength)."""
    if isinstance(node, dict):
        out = {}
        for k, v in node.items():
            if k in ("additionalProperties", "maxLength", "minLength", "title"):
                continue
            out[k] = (v.upper() if k == "type" and isinstance(v, str) else _gemini_schema(v))
        return out
    if isinstance(node, list):
        return [_gemini_schema(x) for x in node]
    return node


def translate_gemini(request, spec):
    system, contents = None, []
    for m in request["messages"]:
        if m["role"] == "system":
            system = {"parts": [{"text": m["content"]}]}
        elif m["role"] == "user":
            contents.append({"role": "user", "parts": [{"text": m["content"]}]})
        elif m["role"] == "assistant" and m.get("tool_calls"):
            contents.append({"role": "model", "parts": [
                {"functionCall": {"name": c["function"]["name"], "args": {}},
                 "thoughtSignature": "skip_thought_signature_validator"} for c in m["tool_calls"]]})
        elif m["role"] == "tool":
            contents.append({"role": "user", "parts": [{"functionResponse": {
                "name": m.get("tool_name", "tool"), "response": {"result": json.loads(m["content"]) if m["content"][:1] in "[{" else m["content"]}}}]})
        else:
            contents.append({"role": "model", "parts": [{"text": m["content"]}]})
    o = request["options"]
    gc = {"maxOutputTokens": spec.get("max_output_tokens", 2048)}      # thinking tokens count toward this limit
    if spec.get("temperature", True):
        gc["temperature"] = o["temperature"]
    if spec.get("seed", True):
        gc["seed"] = o["seed"]
    if spec.get("thinking_level", "low") is not None:               # A33: thinking_level None = send nothing (the vendor default)
        gc["thinkingConfig"] = {"thinkingLevel": spec.get("thinking_level", "low")}
    wire = {"contents": contents, "generationConfig": gc}
    if system:
        wire["systemInstruction"] = system
    if "format" in request:
        gc["responseMimeType"] = "application/json"
        gc["responseSchema"] = _gemini_schema(request["format"])
    if "tools" in request:
        wire["tools"] = [{"functionDeclarations": [{"name": t["function"]["name"], "description": t["function"]["description"]}
                                                   for t in request["tools"]]}]
        wire["toolConfig"] = {"functionCallingConfig": {"mode": "AUTO"}}
    return wire


def _parse_gemini(d):
    if "error" in d:
        raise ValueError(f"provider error: {str(d['error'])[:300]}")
    cand = (d.get("candidates") or [None])[0]
    need(cand is not None, f"no candidates (feedback: {str(d.get('promptFeedback'))[:120]})")
    parts = (cand.get("content") or {}).get("parts") or []
    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    calls = [{"function": {"name": p["functionCall"]["name"], "arguments": json.dumps(p["functionCall"].get("args") or {})}}
             for p in parts if "functionCall" in p]
    fr = cand.get("finishReason")
    need(fr is not None, "no finishReason")
    u = d.get("usageMetadata", {})
    thoughts = int(u.get("thoughtsTokenCount") or 0)
    tin, tout = int(u.get("promptTokenCount") or 0), int(u.get("candidatesTokenCount") or 0) + thoughts
    msg = {"role": "assistant", "content": text, "tool_calls": calls or None, "thinking": None}
    return msg, ("length" if fr == "MAX_TOKENS" else "stop"), tin, tout, thoughts, d.get("modelVersion")


def _parse_openai(d):
    if "error" in d:
        raise ValueError(f"provider error: {str(d['error'])[:300]}")
    ch = d["choices"][0]
    m = ch["message"]
    reasoning = m.get("reasoning_content") or m.get("reasoning") or ""
    fr = ch.get("finish_reason")
    need(fr is not None, "no finish_reason")
    u = d.get("usage", {})
    msg = {"role": "assistant", "content": m.get("content") or "", "tool_calls": m.get("tool_calls") or None,
           "thinking": reasoning or None}
    return (msg, "length" if fr == "length" else "stop", int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0),
            (u.get("completion_tokens_details") or {}).get("reasoning_tokens"), d.get("model"))


def chat(request, spec, timeout=300, endpoint=None, retries=5):
    """spec: {"id", "protocol" (openai|gemini), optional interface settings, "batch", "batch_cap_usd"}."""
    proto = spec.get("protocol", "openai")
    wire = translate_gemini(request, spec) if proto == "gemini" else translate(request, spec)
    path = f"/v1beta/models/{spec['id']}:generateContent" if proto == "gemini" else PATH
    rec = {"request": request, "wire_request_sha": sha(wire), "started_at": utc(), "status": "error",
           "raw_response": None, "backend": "gateway", "attempts": []}
    batch, bcap = spec.get("batch"), spec.get("batch_cap_usd")
    if spent() >= CAP_USD or (bcap is not None and spent(batch) >= bcap):
        rec.update(error=f"SpendCap: total {spent():.4f}/{CAP_USD}, batch {spent(batch):.4f}/{bcap}", spend_cap=True)
        return rec
    key = load_key()
    t0 = time.monotonic()
    if not endpoint and not HOST:
        raise ValueError("set GATEWAY_HOST to the hostname of an OpenAI-compatible / Gemini-format endpoint")
    ep = tuple(endpoint or (HOST, 443, True))
    for attempt in range(retries + 1):
        try:
            status, raw = _post(wire, key, timeout, *ep, path=path)
        except (OSError, http.client.HTTPException) as e:
            rec["attempts"].append({"error": f"{type(e).__name__}: {e}"})
            status, raw = None, None
        else:
            rec["attempts"].append({"http": status})
        if status == 200:
            break
        if status is not None and status not in (408, 425, 429, 500, 502, 503, 504):
            rec.update(http_status=status, raw_response=raw, error=f"HTTP {status}: {raw[:300]}",
                       elapsed_s=round(time.monotonic() - t0, 6))
            return rec
        time.sleep(min(60, 2 ** attempt))
    else:
        rec.update(error="retries exhausted (no completion returned)", elapsed_s=round(time.monotonic() - t0, 6))
        return rec
    rec["http_status"], rec["raw_response"] = status, raw
    try:
        d = json.loads(raw)
        msg, done, tin, tout, rtok, served = (_parse_gemini if proto == "gemini" else _parse_openai)(d)
        rec["message"], rec["done_reason"] = msg, done
        rec["prompt_eval_count"], rec["eval_count"], rec["reasoning_tokens"] = tin, tout, rtok
        rec["model_served"], rec["response_id"] = served, d.get("id") or d.get("responseId")
        rec["cost_usd"] = round(cost.price(spec["id"], tin, tout), 8)       # list-rate estimate (rates.json)
        rec["status"] = "ok"
        total, btotal = _add(batch, rec["cost_usd"], tin, tout)
        if total >= CAP_USD or (bcap is not None and btotal >= bcap):
            rec["spend_cap"] = True                                         # this record is kept; the run halts after it
    except (ValueError, KeyError, IndexError, TypeError) as e:
        rec["error"] = f"{type(e).__name__}: {e}"
    rec["elapsed_s"] = round(time.monotonic() - t0, 6)
    return rec


def model_info(api):
    """Design-time metadata (no network): requires a confirmed list rate."""
    r = cost.rates(api["id"])
    keep = {k: api[k] for k in ("token_param", "temperature", "seed", "reasoning_effort", "thinking_level", "max_output_tokens", "output_tokens") if k in api}
    return {"id": api["id"], "protocol": api.get("protocol", "openai"), "rates_per_1M": {"in": r["in"], "out": r["out"]},
            "rate_source": r["source"], "frozen_utc": utc(), **keep}


# ------------------------------------------------------------------ G0 probe
def probe(model_id):
    """~8 tiny calls: which token parameter works, structured output, tools, seed, usage fields, latency."""
    schema = {"type": "object", "properties": {"op": {"type": "string", "enum": ["cancel", "stop"]}}, "required": ["op"],
              "additionalProperties": False}
    tool = [{"type": "function", "function": {"name": "stop", "description": "Stop.", "parameters": {"type": "object", "properties": {}}}}]
    base_msgs = [{"role": "system", "content": "Reply with exactly the requested JSON."},
                 {"role": "user", "content": "Choose one operation: cancel or stop. Choose stop."}]
    out = {"model": model_id, "tests": {}}
    key = load_key()

    def call(label, wire):
        t0 = time.monotonic()
        try:
            st, raw = _post(wire, key, 120)
            d = json.loads(raw) if raw.startswith("{") else {}
            u = d.get("usage", {})
            msg = (d.get("choices") or [{}])[0].get("message", {})
            r = {"http": st, "seconds": round(time.monotonic() - t0, 2), "prompt_tokens": u.get("prompt_tokens"),
                 "completion_tokens": u.get("completion_tokens"),
                 "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                 "content": (msg.get("content") or "")[:80], "tool_calls": bool(msg.get("tool_calls")),
                 "error": (d.get("error") if st != 200 else None)}
            if isinstance(r["error"], dict):
                r["error"] = str(r["error"].get("message", r["error"]))[:160]
        except Exception as e:  # report, never raise
            r = {"error": f"{type(e).__name__}: {e}"[:160]}
        out["tests"][label] = r
        if r.get("prompt_tokens"):
            _add("probe", cost.price(model_id, r["prompt_tokens"], r.get("completion_tokens") or 0), r["prompt_tokens"],
                 r.get("completion_tokens") or 0)
        return r

    w = {"model": model_id, "messages": base_msgs, "stream": False}
    for tp in ("max_tokens", "max_completion_tokens"):
        call(f"plain_{tp}", {**w, tp: 64})
    tp = "max_completion_tokens" if out["tests"]["plain_max_tokens"].get("http") != 200 else "max_tokens"
    out["token_param"] = tp
    call("json_schema", {**w, tp: 64, "response_format": {"type": "json_schema", "json_schema": {"name": "d", "strict": True, "schema": schema}}})
    call("tools", {**w, tp: 64, "tools": tool, "tool_choice": "auto"})
    call("seed_a", {**w, tp: 64, "seed": 11, "temperature": 0,
                    "response_format": {"type": "json_schema", "json_schema": {"name": "d", "strict": True, "schema": schema}}})
    call("seed_b", {**w, tp: 64, "seed": 11, "temperature": 0,
                    "response_format": {"type": "json_schema", "json_schema": {"name": "d", "strict": True, "schema": schema}}})
    call("temperature_0.7", {**w, tp: 64, "temperature": 0.7})
    out["seed_deterministic"] = out["tests"]["seed_a"].get("content") == out["tests"]["seed_b"].get("content")
    out["cost_usd"] = round(spent("probe"), 6)
    return out


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "probe":
        r = probe(sys.argv[2])
        (ROOT / "experiments/config").mkdir(parents=True, exist_ok=True)
        (ROOT / f"experiments/config/G0_probe_{sys.argv[2]}.json").write_text(json.dumps(r, indent=1))
        print(json.dumps(r, indent=1))
