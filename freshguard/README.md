# freshguard

Small, framework-neutral helpers for agent handoffs whose recorded state may have gone stale. A signature proves the
handoff was not altered; it does not prove it is still true.

```python
import freshguard
guard = freshguard.FreshGuard.from_profile(freshguard.choose_profile(rate), read_ops={"get_order_details"})
payload = guard.prepare_handoff(handoff)     # profile A strips the recorded status; profile B keeps it
history = guard.history(events)              # fresh reads labeled with who read them and that it was after the handoff
guard.write(read_status, do_write, expected) # optional expected-status precondition (blocks a stale belief only)
```

**Profiles (tested in this repository, see AMENDMENTS.md A19-A20).** A = controller refresh + strip the stale recorded
status + label fresh reads: for models that follow a stale record (Qwen3.5 9B/27B). B = refresh + label only: for models that
fail safe by not acting (gpt-6.1-terra/sol, gemini-4-hydrogen) or that are not susceptible (gemma4:12b). Choose with
`choose_profile(rate)`, where `rate` is the model's wrong-commit rate on your own API with a refreshed but unlabeled handoff.

**Reconcile (tested later, see AMENDMENTS.md A22-A25).** After the controller has read the live status, re-issue the handoff
with that status and a sentence saying it is current, and show the receiver no separate lookup:

```python
note = freshguard.reissue(handoff, fresh_status, "The recorded status was read just now; it is current for this interaction.")
```

On the Airline tasks this design met the bar for all seven models (0 wrong commits, completion 100%) and needs no
per-model profile; the later search also found a design that leaves the note untouched (label the fresh read and say it is newer). Keeping the original staleness sentence in the re-issued note made the frontier
models stop (0% completion); dropping the sentence left two of them below the bar. Only state that the status is current
if the controller has just read it, and re-sign the note if handoffs are signed.

**Evidence and limits.** Simulated tau-bench Retail and tau2 Airline scenarios; 60 Airline reservations and 40 Retail orders
per model; one sample per cell for the frontier models; settings differ across models. 6 of 7 models pass under their assigned
profile (0 wrong commits, completion >= 90%); Qwen4 35B passes under neither profile. The selection rule was formulated after
seeing the first results, and so was the reconcile design (its pass rule was fixed before its data; it was run on Airline
only). Outcomes depended on how freshness was worded and ordered, so test your own handoff format on your own model. Do not
add "this may be stale" notes: they made capable models stop acting. The conditional write blocks a stale belief but adds no
policy check.
