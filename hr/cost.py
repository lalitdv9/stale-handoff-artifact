"""Cost estimation at standard list rates (experiments/config/rates.json). Every estimate shows tokens and dollars, plus a
scenario where hidden reasoning inflates output tokens.

  python -m hr.cost estimate MODEL --pairs N [--calls-per-pair 2.7 --in-tokens 550 --out-tokens 40 --reasoning-mult 5]
  python -m hr.cost design RUN_DIR --model-id MODEL            # estimate a frozen design from measured/default tokens
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RATES = ROOT / "experiments/config/rates.json"
DEFAULTS = {"calls_per_pair": 2.7, "in_tokens": 550, "out_tokens": 40}      # measured on the local runs (enum interface)


def rates(model):
    table = json.loads(RATES.read_text())["models"]
    if model not in table:
        raise KeyError(f"no confirmed list rate for {model}; add it to experiments/config/rates.json with its source first")
    return table[model]


def price(model, in_tokens, out_tokens):
    r = rates(model)
    return (in_tokens * r["in"] + out_tokens * r["out"]) / 1e6


def estimate(model, pairs, calls_per_pair=None, in_tokens=None, out_tokens=None, reasoning_mult=5.0):
    d = DEFAULTS
    cpp = calls_per_pair or d["calls_per_pair"]
    tin = in_tokens or d["in_tokens"]
    tout = out_tokens or d["out_tokens"]
    calls = pairs * cpp
    base = {"calls": round(calls), "in_tokens": round(calls * tin), "out_tokens": round(calls * tout),
            "usd": round(calls * price(model, tin, tout), 4)}
    heavy = {"calls": round(calls), "in_tokens": round(calls * tin), "out_tokens": round(calls * tout * reasoning_mult),
             "usd": round(calls * price(model, tin, tout * reasoning_mult), 4)}
    return {"model": model, "pairs": pairs, "rate_per_1M": {"in": rates(model)["in"], "out": rates(model)["out"]},
            "expected": base, f"if_reasoning_x{reasoning_mult:g}": heavy}


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("estimate"); e.add_argument("model"); e.add_argument("--pairs", type=int, required=True)
    e.add_argument("--calls-per-pair", type=float); e.add_argument("--in-tokens", type=int)
    e.add_argument("--out-tokens", type=int); e.add_argument("--reasoning-mult", type=float, default=5.0)
    d = sub.add_parser("design"); d.add_argument("run"); d.add_argument("--model-id", required=True)
    d.add_argument("--reasoning-mult", type=float, default=5.0)
    x = ap.parse_args()
    if x.cmd == "estimate":
        out = estimate(x.model, x.pairs, x.calls_per_pair, x.in_tokens, x.out_tokens, x.reasoning_mult)
    else:
        des = json.loads((Path(x.run) / "design.json").read_text())
        n = sum(1 for c in des["cells"] if c["model"] == x.model_id)
        out = estimate(x.model_id, n, reasoning_mult=x.reasoning_mult)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
