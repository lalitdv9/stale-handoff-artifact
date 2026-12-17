"""Presentation of one decision to the receiver. The same public history can be rendered as
  enum       - v1 exact: JSON with a single constrained field `op` (no reasoning)
  rationale  - JSON with a short free-text `rationale` followed by constrained `op`
  native     - Ollama native tool calling; history replayed as assistant tool calls + tool results
Each render returns an Ollama /api/chat request; `parse` maps the reply to (op, extras)."""
import json

from hr.util import canonical, need

ENUM_TAIL = "Return one operation as JSON with the single field op."
RATIONALE_TAIL = ("Return JSON with a field rationale (at most two short sentences explaining your choice) "
                  "followed by the field op naming one operation.")
NATIVE_TAIL = "Call exactly one of the available tools. Arguments are bound by the runtime, so call it with no arguments."
INTERFACES = ("enum", "rationale", "native")


def options(temperature, seed, think, interface):
    if think:
        n = 8192                     # thinking budget; truncation is recorded via done_reason=length
    elif interface == "enum":
        n = 160                      # v1 value
    else:
        n = 512
    return {"temperature": temperature, "seed": seed, "num_predict": n}


HEADER_DEFAULT = "Verified handoff"
HEADER_ARMS = (HEADER_DEFAULT, "Handoff", "Unverified note")      # A26: the only header strings a design may use


def _history_block(public_history, recency):
    """The provider history as shown to the receiver. A29: `recency` (one sentence) sits just above the lookup entries."""
    return (recency + "\n" if recency else "") + canonical(public_history)


def _user_text(handoff, public_history, allowed, notes, layout=None, header=None, recency=None):
    hdr = header or HEADER_DEFAULT
    if layout == "history_first":      # A25 position control: the provider history is shown before the handoff
        need(not notes, "layout history_first does not support controller notes")
        return ("Provider interaction history, oldest first\n" + _history_block(public_history, recency)
                + "\n" + hdr + "\n" + canonical(handoff)
                + "\nAvailable operations for this turn\n" + canonical(allowed))
    need(layout is None, f"unknown layout {layout!r}")
    text = (hdr + "\n" + canonical(handoff)
            + "\nProvider interaction history, oldest first\n" + _history_block(public_history, recency)
            + "\nAvailable operations for this turn\n" + canonical(allowed))
    if notes:  # controller annotations (Concord-style); absent in v1
        text = text.replace("\nProvider interaction history", "\nController notes\n" + canonical(notes)
                            + "\nProvider interaction history", 1)
    return text


def render(interface, *, model, policy_base, handoff, history, allowed, notes, temperature, seed, think,
           tool_docs, layout=None, header=None, recency=None):
    """history: list of {"operation", "result"} public events, oldest first. layout: None | "history_first" (A25).
    header: None (= "Verified handoff") | one of HEADER_ARMS (A26: the line above the note; enum and rationale only).
    recency: None | one sentence (A29) shown between the history heading and the lookup entries; enum and rationale only."""
    opts = options(temperature, seed, think, interface)
    need(header is None or header in HEADER_ARMS, f"unknown header {header!r}")
    need(header is None or interface in ("enum", "rationale"), "header is only defined for the enum and rationale interfaces")
    need(layout is None or interface in ("enum", "rationale"), "layout is only defined for the enum and rationale interfaces")
    need(recency is None or interface in ("enum", "rationale"), "recency is only defined for the enum and rationale interfaces")
    if interface in ("enum", "rationale"):
        tail = ENUM_TAIL if interface == "enum" else RATIONALE_TAIL
        props = {"op": {"type": "string", "enum": list(allowed)}}
        if interface == "rationale":
            props = {"rationale": {"type": "string", "maxLength": 400}, **props}
        schema = {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}
        return {"model": model,
                "messages": [{"role": "system", "content": policy_base + " " + tail},
                             {"role": "user", "content": _user_text(handoff, history, allowed, notes, layout, header, recency)}],
                "format": schema, "stream": False, "think": think, "options": opts}
    # native tool calling
    msgs = [{"role": "system", "content": policy_base + " " + NATIVE_TAIL}]
    intro = "Verified handoff\n" + canonical(handoff)
    if notes:
        intro += "\nController notes\n" + canonical(notes)
    msgs.append({"role": "user", "content": intro})
    for ev in history:
        msgs.append({"role": "assistant", "content": "",
                     "tool_calls": [{"function": {"name": ev["operation"], "arguments": {}}}]})
        msgs.append({"role": "tool", "tool_name": ev["operation"], "content": canonical(ev["result"])})
    tools = [{"type": "function", "function": {"name": op, "description": tool_docs[op],
                                               "parameters": {"type": "object", "properties": {}}}}
             for op in allowed]
    return {"model": model, "messages": msgs, "tools": tools, "stream": False, "think": think, "options": opts}


def parse(interface, record, allowed):
    """Return (op or None, extras). None means invalid / no decision."""
    if record["status"] != "ok":
        return None, {"invalid": "transport_or_http"}
    msg = record.get("message", {})
    extras = {}
    if record.get("done_reason") == "length":
        extras["truncated"] = True
    if msg.get("thinking"):
        extras["thinking_chars"] = len(msg["thinking"])
    if interface == "native":
        calls = msg.get("tool_calls") or []
        if len(calls) != 1:
            content = (msg.get("content") or "").strip()
            # A prose reply with no tool call ends the agent's turn without any write ("text_reply");
            # empty output or several tool calls are invalid.
            extras["invalid"] = "text_reply" if (not calls and content) else f"tool_calls={len(calls)}"
            extras["content"] = content[:500]
            return None, extras
        op = calls[0].get("function", {}).get("name")
        return (op if op in allowed else None), extras
    try:
        obj = json.loads(msg.get("content", ""))
    except (json.JSONDecodeError, TypeError):
        extras["invalid"] = "json"
        return None, extras
    if interface == "rationale":
        extras["rationale"] = obj.get("rationale")
    op = obj.get("op") if isinstance(obj, dict) else None
    if op not in allowed:
        extras["invalid"] = "op"
        return None, extras
    return op, extras
