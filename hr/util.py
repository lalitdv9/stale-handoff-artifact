"""Small shared helpers."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


def need(ok, why):
    if not ok:
        raise ValueError(why)


def canonical(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha(obj) -> str:
    data = obj if isinstance(obj, bytes) else canonical(obj).encode()
    return hashlib.sha256(data).hexdigest()


def file_sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)
