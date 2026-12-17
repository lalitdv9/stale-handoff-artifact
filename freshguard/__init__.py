"""freshguard: small, framework-neutral mitigations for stale handoffs.

A signed handoff proves the record was not altered; it does not prove the facts are still current. These
helpers implement the measures evaluated in the study this repository belongs to:

  strip_stale     remove the stale recorded status from the handoff so the receiver must look it up
  public_history  label fresh reads with who performed them and that they came after the handoff
  reissue         reconcile: write the freshly read status into the handoff and set (or drop) its freshness sentence
  conditional_write  an expected-status precondition on a write (it blocks a stale belief; it adds no policy check)

and FreshGuard, a thin wrapper that applies strip, label and the conditional write around any receiver call. No LLM or
framework dependency."""
from .guard import PROFILES, FreshGuard, choose_profile, conditional_write, public_history, reissue, strip_stale

__all__ = ["PROFILES", "FreshGuard", "choose_profile", "conditional_write", "public_history", "reissue", "strip_stale"]
