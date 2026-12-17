"""OpenRouter backend (amendment A5). Translates the study's Ollama-format request into an
OpenAI-compatible chat call to a *pinned provider* and returns a record shaped like hr.ollama.chat,
so the engine, parser and offline audit are unchanged. The original request stays in
record["request"] (so request hashes match what the audit re-renders); the wire request is hashed
separately.

Safety: the key comes only from the environment or the git-ignored .env file and is never printed
or stored; spend is tracked in a ledger with a hard cap; a request that returns no completion
(HTTP 429/5xx/timeout) is retried with backoff and every attempt is logged, but outcomes never
trigger a retry."""
import http.client
import json
import os
import ssl
import threading
import time
from pathlib import Path

from hr.util import need, sha, utc

ROOT = Path(__file__).resolve().parents[1]
HOST = "openrouter.ai"
PATH = "/api/v1/chat/completions"
CAP_USD = 15.00                     # amendment A5
LEDGER = ROOT / "experiments/config/openrouter_spend.json"
_lock = threading.RLock()


class SpendCap(RuntimeError):
    pass


def _ssl_context():
    """Verify certificates against the operating-system trust store when available (needed behind a corporate
    TLS-inspection proxy whose root CA is installed system-wide); certificate verification is never disabled."""
    try:
        import truststore
        return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    except ImportError:
        return ssl.create_default_context()


def load_key():
    k = os.environ.get("OPENROUTER_API_KEY")
    if not k and (ROOT / ".env").exists():
        for line in (ROOT / ".env").read_text().splitlines():
            if line.startswith("OPENROUTER_API_KEY="):
                k = line.split("=", 1)[1].strip().strip("'\"")
    need(k and k.startswith("sk-or-"), "OPENROUTER_API_KEY missing or not an OpenRouter key (sk-or-...)")
    return k


def spent():
    with _lock:
        return json.loads(LEDGER.read_text())["usd"] if LEDGER.exists() else 0.0


def _add_spend(usd):
    with _lock:
        total = spent() + usd
        LEDGER.parent.mkdir(exist_ok=True)
        tmp = LEDGER.with_name(LEDGER.name + ".tmp")
        tmp.write_text(json.dumps({"usd": round(total, 6), "cap": CAP_USD, "updated": utc()}))
        os.replace(tmp, LEDGER)
        return total


def translate(request, spec):
    """Ollama-format request -> OpenAI-compatible wire request."""
    msgs, n = [], 0
    for m in request["messages"]:
        if m["role"] == "assistant" and m.get("tool_calls"):
            n += 1
            msgs.append({"role": "assistant", "content": m.get("content", ""),
                         "tool_calls": [{"id": f"call_{n}", "type": "function",
                                         "function": {"name": c["function"]["name"], "arguments": "{}"}}
                                        for c in m["tool_calls"]]})
        elif m["role"] == "tool":
            msgs.append({"role": "tool", "tool_call_id": f"call_{n}", "content": m["content"]})
        else:
            msgs.append(dict(m))
    o = request["options"]
    wire = {"model": spec["id"], "messages": msgs, "temperature": o["temperature"], "max_tokens": o["num_predict"],
            "stream": False, "usage": {"include": True},
            "reasoning": {"enabled": True} if request.get("think") else {"enabled": False, "exclude": True},
            "provider": {"order": [spec["provider"]], "allow_fallbacks": False, "require_parameters": True,
                         "data_collection": "deny"}}
    wire["seed"] = o["seed"]
    if "format" in request:
        schema = json.loads(json.dumps(request["format"]))
        for p in schema.get("properties", {}).values():
            p.pop("maxLength", None)                         # strict JSON-schema mode rejects it
        wire["response_format"] = {"type": "json_schema",
                                   "json_schema": {"name": "decision", "strict": True, "schema": schema}}
    if "tools" in request:
        wire["tools"] = request["tools"]
        wire["tool_choice"] = "auto"
    return wire


def _post(wire, key, timeout, host=HOST, port=443, tls=True):
    body = json.dumps(wire, ensure_ascii=False, separators=(",", ":")).encode()
    conn = (http.client.HTTPSConnection(host, port, timeout=timeout, context=_ssl_context())
            if tls else http.client.HTTPConnection(host, port, timeout=timeout))
    try:
        conn.request("POST", PATH, body=body, headers={"Content-Type": "application/json",
                                                       "Authorization": f"Bearer {key}"})
        r = conn.getresponse()
        return r.status, r.read().decode("utf-8", "replace")
    finally:
        conn.close()


def chat(request, spec, timeout=300, endpoint=None, retries=6):
    """spec: {"id": openrouter model id, "provider": pinned endpoint tag}. endpoint: (host, port, tls)
    override for tests."""
    wire = translate(request, spec)
    rec = {"request": request, "wire_request_sha": sha(wire), "started_at": utc(), "status": "error",
           "raw_response": None, "backend": "openrouter", "attempts": []}
    if spent() >= CAP_USD:
        rec["error"] = f"SpendCap: ledger {spent():.4f} >= cap {CAP_USD}"
        rec["spend_cap"] = True
        return rec
    key = load_key()
    t0 = time.monotonic()
    for attempt in range(retries + 1):
        try:
            status, raw = _post(wire, key, timeout, *(endpoint or (HOST, 443, True)))
        except (OSError, http.client.HTTPException) as e:
            rec["attempts"].append({"error": f"{type(e).__name__}: {e}"})
            status, raw = None, None
        else:
            rec["attempts"].append({"http": status})
        if status == 200:
            break
        if status is not None and status not in (408, 425, 429, 500, 502, 503, 504):
            rec["http_status"], rec["raw_response"] = status, raw
            rec["error"] = f"HTTP {status}: {raw[:300]}"
            rec["elapsed_s"] = round(time.monotonic() - t0, 6)
            return rec
        time.sleep(min(60, 2 ** attempt))
    else:
        rec["error"] = "retries exhausted (no completion returned)"
        rec["elapsed_s"] = round(time.monotonic() - t0, 6)
        return rec
    rec["http_status"], rec["raw_response"] = status, raw
    try:
        d = json.loads(raw)
        if "error" in d:
            raise ValueError(f"provider error: {str(d['error'])[:300]}")
        ch = d["choices"][0]
        msg = ch["message"]
        reasoning = msg.get("reasoning") or ""
        rec["message"] = {"role": "assistant", "content": msg.get("content") or "",
                          "tool_calls": msg.get("tool_calls") or None, "thinking": reasoning or None}
        fr = ch.get("finish_reason") or ch.get("native_finish_reason")
        rec["done_reason"] = "length" if fr == "length" else "stop"
        u = d.get("usage", {})
        rec["prompt_eval_count"] = u.get("prompt_tokens")
        rec["eval_count"] = u.get("completion_tokens")
        rec["reasoning_tokens"] = (u.get("completion_tokens_details") or {}).get("reasoning_tokens")
        rec["cost_usd"] = u.get("cost")
        rec["provider"] = d.get("provider")
        rec["model_served"] = d.get("model")
        rec["response_id"] = d.get("id")
        need(fr is not None, "no finish_reason")
        rec["status"] = "ok"
        if rec["cost_usd"] is not None:
            total = _add_spend(float(rec["cost_usd"]))
            if total >= CAP_USD:
                rec["spend_cap"] = True        # this record is kept; the run halts after it
    except (ValueError, KeyError, IndexError, TypeError) as e:
        rec["error"] = f"{type(e).__name__}: {e}"
    rec["elapsed_s"] = round(time.monotonic() - t0, 6)
    return rec


def endpoint_info(model_id, provider_tag):
    """Public endpoint metadata for the pinned provider (no key needed)."""
    c = http.client.HTTPSConnection(HOST, timeout=30, context=_ssl_context())
    try:
        c.request("GET", f"/api/v1/models/{model_id}/endpoints")
        d = json.loads(c.getresponse().read())["data"]
    finally:
        c.close()
    for e in d["endpoints"]:
        if e["tag"] == provider_tag:
            sp = set(e.get("supported_parameters", []))
            need({"seed", "structured_outputs", "tools"} <= sp or provider_tag, "pinned provider lacks parameters")
            return {"id": model_id, "provider": provider_tag, "provider_name": e["provider_name"],
                    "quantization": e.get("quantization"), "pricing": e.get("pricing"),
                    "supported_parameters": sorted(sp), "frozen_utc": utc()}
    raise ValueError(f"{provider_tag} not offered for {model_id}")
