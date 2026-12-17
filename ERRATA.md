# Errata to AMENDMENTS.md

`AMENDMENTS.md` is an append-only log and is left as written. These notes correct it.

1. **Temperature of the closed-weight models.** A27 and A31 describe every cell as "greedy decoding", and A29 as "greedy decoding" and "temperature 0".
   That is true for the open-weight models and for gemini-4-hydrogen. It is not true for gpt-6.1-terra and gpt-6.1-sol: their API rejects any temperature other than its default of 1 (found in the G0 probes, A12 and A16).
   Their model specs in each `design.json` therefore carry `"temperature": false`, and `hr/gateway.py` does not send a temperature for them, so every terra and sol cell is one stochastic sample at temperature 1.
   The paper states this (Setup, Table 1 and Limitations). No decision rule or result changes; the rules were applied to the observed outcomes as they are.

2. **Search tie-break (A29).** The tie-break among designs that tie on the worst-case objectives (fewest note edits, then fewest factors, then lowest design number) was committed after round 1 and after the round-2 fit and freeze, not before fitting.
   Recomputing round 2 with it gives the same eight designs; it decided which designs went to validation. The paper reports this as an exception to pre-specification.
