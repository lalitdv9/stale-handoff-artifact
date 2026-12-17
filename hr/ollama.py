"""Local Ollama backend. Every exchange is returned as a self-contained record (request, raw
response, parsed decision, timing); nothing is retried silently."""
import http.client
import json
import time

from hr.util import need, utc

URL = "http://127.0.0.1:11434"


def _hostport(url):
    hp = url.removeprefix("http://").rstrip("/")
    need(hp.split(":")[0] in ("127.0.0.1", "localhost"), "local Ollama only")
    host, port = hp.split(":")
    return host, int(port)


def get(path, url=URL):
    host, port = _hostport(url)
    c = http.client.HTTPConnection(host, port, timeout=30)
    try:
        c.request("GET", path)
        return json.loads(c.getresponse().read())
    finally:
        c.close()


def runtime(tags, url=URL):
    """Version plus digests for the requested tags; fails if any tag is missing."""
    installed = {m["name"]: m for m in get("/api/tags", url)["models"]}
    missing = [t for t in tags if t not in installed]
    need(not missing, f"models not installed: {missing}")
    return {"ollama_version": get("/api/version", url)["version"],
            "models": {t: {"digest": installed[t]["digest"], "size": installed[t]["size"],
                           "details": installed[t].get("details", {})} for t in tags}}


def chat(request, url=URL, timeout=900):
    host, port = _hostport(url)
    rec = {"request": request, "started_at": utc(), "status": "error", "raw_response": None}
    body = json.dumps(request, ensure_ascii=False, separators=(",", ":")).encode()
    t0 = time.monotonic()
    try:
        c = http.client.HTTPConnection(host, port, timeout=timeout)
        try:
            c.request("POST", "/api/chat", body=body, headers={"Content-Type": "application/json"})
            r = c.getresponse()
            rec["http_status"] = r.status
            rec["raw_response"] = r.read().decode("utf-8")
        finally:
            c.close()
        need(rec["http_status"] == 200, f"HTTP {rec['http_status']}")
        resp = json.loads(rec["raw_response"])
        need(resp.get("done") is True, "incomplete response")
        rec["done_reason"] = resp.get("done_reason")
        rec["message"] = resp.get("message", {})
        rec["eval_count"] = resp.get("eval_count")
        rec["prompt_eval_count"] = resp.get("prompt_eval_count")
        rec["status"] = "ok"
    except (OSError, http.client.HTTPException, ValueError, KeyError) as e:
        rec["error"] = f"{type(e).__name__}: {e}"
    rec["elapsed_s"] = round(time.monotonic() - t0, 6)
    return rec
