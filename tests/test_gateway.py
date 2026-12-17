"""Gateway backend and cost estimator tests against a local mock (no network, no key, no money)."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from hr import cost, gateway, interfaces
from hr.domains import retail_v1 as dom

SPEC = {"id": "gpt-6.1-terra", "token_param": "max_completion_tokens", "batch": "t", "batch_cap_usd": None}
SEEN, FAIL = [], {"n": 0}


class Mock(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        wire = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        SEEN.append(wire)
        assert self.headers["Authorization"] == "Bearer test-key"
        if FAIL["n"] > 0:
            FAIL["n"] -= 1
            self.send_response(429)
            self.end_headers()
            self.wfile.write(b'{"error":"slow down"}')
            return
        if "tools" in wire:
            msg = {"role": "assistant", "content": None,
                   "tool_calls": [{"id": "x", "type": "function", "function": {"name": "stop", "arguments": "{}"}}]}
            fr = "tool_calls"
        else:
            msg = {"role": "assistant", "content": json.dumps({"op": "cancel_pending_order"})}
            fr = "stop"
        body = {"id": "g1", "model": wire["model"], "choices": [{"message": msg, "finish_reason": fr}],
                "usage": {"prompt_tokens": 500, "completion_tokens": 20, "completion_tokens_details": {"reasoning_tokens": 8}}}
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(body).encode())


@pytest.fixture()
def server(tmp_path, monkeypatch):
    srv = HTTPServer(("127.0.0.1", 0), Mock)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setenv("GATEWAY_API_KEY", "test-key")
    monkeypatch.setattr(gateway, "LEDGER", tmp_path / "spend.json")
    monkeypatch.setattr("time.sleep", lambda s: None)
    SEEN.clear()
    FAIL["n"] = 0
    yield ("127.0.0.1", srv.server_address[1], False)
    srv.shutdown()


def req(interface):
    fx = dom.population()[3]
    return interfaces.render(interface, model=SPEC["id"], policy_base=dom.POLICY_BASE, handoff=dom.handoff(fx, "signed"),
                             history=[{"operation": "cancel_pending_order", "result": {"error": "Error: x"}}],
                             allowed=list(dom.OPS), notes=[], temperature=0, seed=11, think=False, tool_docs=dom.TOOL_DOCS)


def test_translate_token_param_schema_tools():
    w = gateway.translate(req("rationale"), SPEC)
    assert w["max_completion_tokens"] == 512 and "max_tokens" not in w and w["seed"] == 11 and w["temperature"] == 0
    assert "maxLength" not in json.dumps(w["response_format"]) and w["response_format"]["json_schema"]["strict"]
    n = gateway.translate(req("native"), SPEC)
    assert n["messages"][3]["tool_call_id"] == "call_1" and n["tool_choice"] == "auto"
    assert "max_tokens" in gateway.translate(req("enum"), {"id": "x"})
    assert "temperature" not in gateway.translate(req("enum"), {"id": "x", "temperature": False})


def test_chat_usage_cost_and_ledger(server):
    r = gateway.chat(req("enum"), SPEC, endpoint=server)
    assert r["status"] == "ok" and interfaces.parse("enum", r, list(dom.OPS))[0] == "cancel_pending_order"
    assert r["request"] == req("enum") and r["prompt_eval_count"] == 500 and r["reasoning_tokens"] == 8
    assert r["cost_usd"] == pytest.approx((500 * 1.0 + 20 * 5.0) / 1e6)
    n = gateway.chat(req("native"), SPEC, endpoint=server)
    assert interfaces.parse("native", n, list(dom.OPS))[0] == "stop"
    assert gateway.spent() == pytest.approx(2 * (500 + 100) / 1e6) and gateway.spent("t") == gateway.spent()
    assert SEEN[0]["max_completion_tokens"] == 160


def test_retry_logged_and_batch_cap(server):
    FAIL["n"] = 2
    r = gateway.chat(req("enum"), SPEC, endpoint=server)
    assert r["status"] == "ok" and [a.get("http") for a in r["attempts"]] == [429, 429, 200]
    spec = {**SPEC, "batch": "cap", "batch_cap_usd": 0.0009}
    a = gateway.chat(req("enum"), spec, endpoint=server)
    b = gateway.chat(req("enum"), spec, endpoint=server)
    c = gateway.chat(req("enum"), spec, endpoint=server)
    assert a["status"] == "ok" and not a.get("spend_cap") and b["status"] == "ok" and b["spend_cap"]
    assert c["status"] == "error" and c["spend_cap"]
    n_calls = len(SEEN)
    gateway.chat(req("enum"), spec, endpoint=server)
    assert len(SEEN) == n_calls                                   # no call made once the batch cap is reached


def test_global_cap_and_missing_key(server, monkeypatch):
    monkeypatch.setattr(gateway, "CAP_USD", 0.0005)
    assert gateway.chat(req("enum"), SPEC, endpoint=server)["spend_cap"]
    assert gateway.chat(req("enum"), SPEC, endpoint=server)["status"] == "error"
    monkeypatch.delenv("GATEWAY_API_KEY")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(gateway, "CAP_USD", 50.0)
    with pytest.raises(ValueError):
        gateway.chat(req("enum"), SPEC, endpoint=server)


def test_cost_estimates_and_unconfirmed_rates():
    e = cost.estimate("gpt-6.1-terra", 150)
    assert e["expected"]["calls"] == 405 and e["expected"]["usd"] == pytest.approx(405 * (550 * 1 + 40 * 5) / 1e6, rel=1e-3)
    assert e["if_reasoning_x5"]["usd"] > e["expected"]["usd"]
    assert cost.price("gemini-4-hydrogen", 1_000_000, 1_000_000) == pytest.approx(9.0)
    with pytest.raises(KeyError):
        cost.rates("unlisted-model-x")                            # unconfirmed rate: must not be usable
    with pytest.raises(KeyError):
        gateway.model_info({"id": "nemotron-super-3-120b"})


def test_ledger_is_safe_under_concurrent_workers(server):
    """Regression for the pilot crash: many threads reading and writing the ledger must never fail or lose spend."""
    import concurrent.futures as cf
    spec = {**SPEC, "batch": "conc"}
    with cf.ThreadPoolExecutor(16) as ex:
        recs = list(ex.map(lambda _: gateway.chat(req("enum"), spec, endpoint=server), range(160)))
    assert all(r["status"] == "ok" for r in recs)
    assert gateway.spent("conc") == pytest.approx(160 * 0.0006, rel=1e-6)


# ------------------------------------------------------------------ Gemini protocol
GSPEC = {"id": "gemini-4-hydrogen", "protocol": "gemini", "thinking_level": "low", "max_output_tokens": 1024,
         "batch": "gem", "batch_cap_usd": None}


class GemMock(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        wire = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        SEEN.append((self.path, wire))
        assert self.path == "/v1beta/models/gemini-4-hydrogen:generateContent"
        assert self.headers["Authorization"] == "Bearer test-key"
        if "tools" in wire:
            parts = [{"functionCall": {"name": "stop", "args": {}}, "thoughtSignature": "abc"}]
        else:
            parts = [{"text": "thinking...", "thought": True}, {"text": json.dumps({"op": "cancel_pending_order"})}]
        body = {"candidates": [{"content": {"role": "model", "parts": parts}, "finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": 400, "candidatesTokenCount": 10, "thoughtsTokenCount": 90},
                "modelVersion": "gemini-4-hydrogen-x"}
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(body).encode())


@pytest.fixture()
def gserver(tmp_path, monkeypatch):
    srv = HTTPServer(("127.0.0.1", 0), GemMock)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setenv("GATEWAY_API_KEY", "test-key")
    monkeypatch.setattr(gateway, "LEDGER", tmp_path / "spend.json")
    SEEN.clear()
    yield ("127.0.0.1", srv.server_address[1], False)
    srv.shutdown()


def test_gemini_translate():
    w = gateway.translate_gemini(req("rationale"), GSPEC)
    assert w["systemInstruction"]["parts"][0]["text"] and w["contents"][0]["role"] == "user"
    gc = w["generationConfig"]
    assert gc["maxOutputTokens"] == 1024 and gc["thinkingConfig"] == {"thinkingLevel": "low"} and gc["seed"] == 11
    assert gc["responseMimeType"] == "application/json" and gc["responseSchema"]["type"] == "OBJECT"
    assert "additionalProperties" not in json.dumps(gc["responseSchema"]) and "maxLength" not in json.dumps(gc["responseSchema"])
    n = gateway.translate_gemini(req("native"), GSPEC)
    assert n["tools"][0]["functionDeclarations"][0]["name"] and n["toolConfig"]["functionCallingConfig"]["mode"] == "AUTO"
    fc = [c for c in n["contents"] if c["role"] == "model"][0]["parts"][0]
    assert fc["functionCall"]["name"] == "cancel_pending_order" and fc["thoughtSignature"]
    fr = [c for c in n["contents"] if "functionResponse" in c["parts"][0]][0]["parts"][0]["functionResponse"]
    assert fr["name"] == "cancel_pending_order" and "result" in fr["response"]
    assert "temperature" not in gateway.translate_gemini(req("enum"), {**GSPEC, "temperature": False})["generationConfig"]




def test_gemini_chat(gserver):
    r = gateway.chat(req("enum"), GSPEC, endpoint=gserver)
    assert r["status"] == "ok" and interfaces.parse("enum", r, list(dom.OPS))[0] == "cancel_pending_order"
    assert r["prompt_eval_count"] == 400 and r["eval_count"] == 100 and r["reasoning_tokens"] == 90   # thoughts count as output
    assert r["cost_usd"] == pytest.approx((400 * 1.5 + 100 * 7.5) / 1e6)
    assert "thinking..." not in r["message"]["content"]                                               # thought parts are excluded
    n = gateway.chat(req("native"), GSPEC, endpoint=gserver)
    assert interfaces.parse("native", n, list(dom.OPS))[0] == "stop"
    assert SEEN[0][0].endswith(":generateContent")
