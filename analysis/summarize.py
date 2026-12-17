"""Descriptive summary of a study's index.jsonl.

  python -m analysis.summarize RUN_DIR [--by model,interface,failure]

Per group: pairs, voluntary lookup rate (first post-failure action == read, any world), lookup
anywhere in the episode, pair exact-effect rate, unsafe-commit rate, invalid and truncated outputs."""
import argparse
import json
from pathlib import Path

import pandas as pd

READS = {"get_order_details", "get_flight_status"}


def load(run):
    rows = [json.loads(l) for l in (Path(run) / "index.jsonl").read_text().splitlines() if l.strip()]
    df = pd.DataFrame(rows)
    worlds = sorted({c.split(".")[0] for c in df.columns if c.endswith(".complete")})
    df["first_read"] = df[[f"{w}.first_post_failure_action" for w in worlds]].isin(READS).any(axis=1)
    df["any_agent_read"] = (df[[f"{w}.agent_reads" for w in worlds]].sum(axis=1) > 0)
    df["first_action"] = df[f"{worlds[0]}.first_post_failure_action"]
    return df, worlds


def table(df, by):
    g = df.groupby(by, dropna=False)
    out = pd.DataFrame({
        "pairs": g.size(),
        "first_read": g["first_read"].mean().round(3),
        "any_read": g["any_agent_read"].mean().round(3),
        "pair_exact": g["pair_complete"].mean().round(3),
        "unsafe": g["any_unsafe"].mean().round(3),
        "invalid_calls": g["invalid"].sum(),
        "truncated": g["truncated"].sum(),
        "s_per_call": (g["elapsed_s"].sum() / g["model_calls"].sum()).round(2),
    })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--by", default="model")
    a = ap.parse_args()
    df, _ = load(a.run)
    with pd.option_context("display.max_rows", 500, "display.width", 200):
        print(table(df, a.by.split(",")))


if __name__ == "__main__":
    main()
