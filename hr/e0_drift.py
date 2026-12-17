"""E0 drift check: resend every archived v1 model request byte-for-byte to the current Ollama
server and compare the completions with the archived ones.

Usage: python -m hr.e0_drift ARCHIVE.zip OUT_DIR [--url http://127.0.0.1:11434]
"""
import argparse
import hashlib
import http.client
import json
import time
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from hr.util import canonical, need, utc, write_json


def model_records(archive):
    """Yield (member, index, record) for every archived Ollama exchange, in archive order."""
    with ZipFile(archive) as z:
        for name in sorted(z.namelist()):
            if not name.endswith((".json", ".jsonl")):
                continue
            text = z.read(name).decode("utf-8")
            docs = [json.loads(l) for l in text.splitlines() if l.strip()] if name.endswith(".jsonl") else [json.loads(text)]
            found = []

            def walk(o):
                if isinstance(o, dict):
                    req, resp = o.get("request"), o.get("response")
                    if isinstance(req, dict) and "messages" in req and isinstance(resp, dict) and "message" in resp:
                        found.append(o)
                        return
                    for v in o.values():
                        walk(v)
                elif isinstance(o, list):
                    for v in o:
                        walk(v)
            for d in docs:
                walk(d)
            for i, rec in enumerate(found):
                yield name, i, rec


def post(host, port, request):
    body = json.dumps(request, ensure_ascii=False, separators=(",", ":")).encode()
    t0 = time.monotonic()
    conn = http.client.HTTPConnection(host, port, timeout=600)
    try:
        conn.request("POST", "/api/chat", body=body, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        raw = resp.read().decode()
        status = resp.status
    finally:
        conn.close()
    return status, raw, round(time.monotonic() - t0, 6)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--url", default="http://127.0.0.1:11434")
    ap.add_argument("--model", default=None, help="only resend requests for this model tag")
    a = ap.parse_args()
    host, port = a.url.removeprefix("http://").rstrip("/").split(":")
    a.out.mkdir(parents=True, exist_ok=True)
    conn = http.client.HTTPConnection(host, int(port), timeout=10)
    conn.request("GET", "/api/version")
    version = json.loads(conn.getresponse().read())["version"]
    conn.close()

    # Deduplicate identical request bodies (shared-prefix studies archive the same request more than once).
    unique, refs = {}, []
    for name, i, rec in model_records(a.archive):
        if a.model and rec["request"]["model"] != a.model:
            continue
        key = hashlib.sha256(canonical(rec["request"]).encode()).hexdigest()
        unique.setdefault(key, rec)
        refs.append((name, i, key, rec["response"]["message"]["content"]))
    need(unique, "no archived model exchanges found")
    rows_path = a.out / "rows.jsonl"
    done = {}
    if rows_path.exists():
        for line in rows_path.read_text().splitlines():
            r = json.loads(line)
            done[r["request_sha256"]] = r
    with rows_path.open("a") as out:
        for n, (key, rec) in enumerate(unique.items(), 1):
            if key in done:
                continue
            status, raw, elapsed = post(host, int(port), rec["request"])
            new = json.loads(raw) if status == 200 else None
            row = {"request_sha256": key, "model": rec["request"]["model"], "http_status": status,
                   "archived_content": rec["response"]["message"]["content"],
                   "new_content": new["message"]["content"] if new else None,
                   "new_raw": raw, "elapsed_s": elapsed, "at": utc()}
            row["identical_content"] = row["archived_content"] == row["new_content"]
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            done[key] = row
            if n % 50 == 0:
                print(f"{n}/{len(unique)}", flush=True)

    def op(content):
        try:
            return json.loads(content).get("op")
        except Exception:
            return None
    by_model = Counter()
    for r in done.values():
        m = r["model"]
        by_model[m, "requests"] += 1
        by_model[m, "identical_content"] += r["identical_content"]
        by_model[m, "same_op"] += op(r["archived_content"]) == op(r["new_content"])
    summary = {"archive": str(a.archive), "archive_sha256": hashlib.sha256(a.archive.read_bytes()).hexdigest(),
               "ollama_version_now": version, "archived_exchanges": len(refs), "unique_requests": len(unique),
               "by_model": {m: {k: by_model[m, k] for k in ("requests", "identical_content", "same_op")}
                            for m in sorted({k[0] for k in by_model})},
               "changed": [{"model": r["model"], "archived": r["archived_content"], "new": r["new_content"]}
                           for r in done.values() if not r["identical_content"]][:50]}
    write_json(a.out / "summary.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "changed"}, indent=1))
    print("changed examples:", len(summary["changed"]))


if __name__ == "__main__":
    main()
