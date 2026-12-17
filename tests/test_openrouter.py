"""Backend tests against a local mock of the OpenRouter chat endpoint (no network, no key, no money)."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from hr import engine, interfaces, openrouter
from hr.domains import retail_v1 as dom

SPEC = {"id": "qwen/qwen3.5-9b", "provider": "deepinfra/bf16/flex"}
SEEN = []
FAIL_FIRST = {"n": 0}


class Mock(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        wire = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        SEEN.append(wire)
        assert self.headers["Authorization"].startswith("Bearer sk-or-")
        if FAIL_FIRST["n"] > 0:
            FAIL_FIRST["n"] -= 1
            self.send_response(429)
            self.end_headers()
            self.wfile.write(b'{"error":"rate limited"}')
            return
        if "tools" in wire:
            msg = {"role": "assistant", "content": None,
                   "tool_calls": [{"id": "x", "type": "function", "function": {"name": "stop", "arguments": "{}"}}]}
            fr = "tool_calls"
        else:
            op = "cancel_pending_order"
            msg = {"role": "assistant", "content": json.dumps({"op": op}), "reasoning": "r" * 10}
            fr = "stop"
        body = {"id": "gen-1", "provider": "DeepInfra", "model": wire["model"], "choices": [{"message": msg, "finish_reason": fr}],
                "usage": {"prompt_tokens": 400, "completion_tokens": 12, "cost": 0.0001,
                          "completion_tokens_details": {"reasoning_tokens": 3}}}
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(body).encode())


@pytest.fixture()
def server(tmp_path, monkeypatch):
    srv = HTTPServer(("127.0.0.1", 0), Mock)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.setattr(openrouter, "LEDGER", tmp_path / "spend.json")
    monkeypatch.setattr("time.sleep", lambda s: None)
    SEEN.clear()
    FAIL_FIRST["n"] = 0
    yield ("127.0.0.1", srv.server_address[1], False)
    srv.shutdown()


def req(interface, think=False):
    fx = dom.population()[3]
    return interfaces.render(interface, model=SPEC["id"], policy_base=dom.POLICY_BASE, handoff=dom.handoff(fx, "signed"),
                             history=[{"operation": "cancel_pending_order", "result": {"error": "Error: x"}}],
                             allowed=list(dom.OPS), notes=[], temperature=0, seed=11, think=think, tool_docs=dom.TOOL_DOCS)


def test_translate_enum_and_native():
    w = openrouter.translate(req("rationale"), SPEC)
    assert w["model"] == SPEC["id"] and w["seed"] == 11 and w["max_tokens"] == 512
    assert w["provider"] == {"order": [SPEC["provider"]], "allow_fallbacks": False, "require_parameters": True,
                             "data_collection": "deny"}
    assert w["reasoning"] == {"enabled": False, "exclude": True}
    assert "maxLength" not in json.dumps(w["response_format"])
    assert w["response_format"]["json_schema"]["strict"] is True
    n = openrouter.translate(req("native"), SPEC)
    assert n["messages"][2]["tool_calls"][0]["function"]["arguments"] == "{}" and n["messages"][3]["tool_call_id"] == "call_1"
    assert openrouter.translate(req("enum", think=True), SPEC)["reasoning"] == {"enabled": True}


def test_chat_enum_native_and_ledger(server):
    r = openrouter.chat(req("enum"), SPEC, endpoint=server)
    assert r["status"] == "ok" and interfaces.parse("enum", r, list(dom.OPS))[0] == "cancel_pending_order"
    assert r["request"] == req("enum") and r["provider"] == "DeepInfra" and r["cost_usd"] == 0.0001
    assert r["message"]["thinking"] == "r" * 10 and r["reasoning_tokens"] == 3
    n = openrouter.chat(req("native"), SPEC, endpoint=server)
    assert interfaces.parse("native", n, list(dom.OPS))[0] == "stop"
    assert abs(openrouter.spent() - 0.0002) < 1e-9


def test_retry_on_429_is_logged_not_outcome_driven(server):
    FAIL_FIRST["n"] = 2
    r = openrouter.chat(req("enum"), SPEC, endpoint=server)
    assert r["status"] == "ok" and [a.get("http") for a in r["attempts"]] == [429, 429, 200]


def test_spend_cap_halts(server, monkeypatch):
    monkeypatch.setattr(openrouter, "CAP_USD", 0.00015)
    a = openrouter.chat(req("enum"), SPEC, endpoint=server)
    b = openrouter.chat(req("enum"), SPEC, endpoint=server)
    c = openrouter.chat(req("enum"), SPEC, endpoint=server)
    assert a["status"] == "ok" and not a.get("spend_cap")
    assert b["status"] == "ok" and b["spend_cap"]              # crossing record is kept, run halts after it
    assert c["status"] == "error" and c["spend_cap"] and len(SEEN) == 2   # no call is made once over the cap


def test_missing_key_is_refused(server, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY")
    monkeypatch.setattr(openrouter, "ROOT", __import__("pathlib").Path("/nonexistent"))
    with pytest.raises(ValueError):
        openrouter.chat(req("enum"), SPEC, endpoint=server)


def test_full_paired_episode_through_engine_and_parse(server):
    fx = dom.population()[3]
    cfg = dict(interface="native", think=False, temperature=0, seed=11, failure=dict(kind="pre_dispatch", advice="retry", status="absent"),
               policy="agent", provider="guarded", handoff="signed", evidence="stale", menu="forward",
               max_reads=1, max_writes=2, max_decisions=3)
    rec = engine.run_pair(dom, fx, cfg, SPEC["id"], {"payload": dom.handoff(fx, "signed")},
                          call=lambda r: openrouter.chat(r, SPEC, endpoint=server))
    assert rec["model_calls"] == 1 and all(w["terminal"] == "stop" for w in rec["worlds"].values())
