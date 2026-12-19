"""Permissive extraction of {call, clarify, refuse} actions from raw model text.

Design stance (REQUIREMENT 2): this parser must NOT be tuned to the clean JSON a
fine-tune emits. Every heuristic here exists to accept a *valid but chattier*
answer from a base model. When in doubt we ACCEPT and record the method used, so
that validate_parser.py can audit which methods fire for which model. A parser
that is strict in a way that correlates with the model under test manufactures
effect size out of formatting.

Public API:
    parse_action(text, tool_names=(), schema_params=(), reason_vocab=()) -> Action
"""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

CALL = "call"
CLARIFY = "clarify"
REFUSE = "refuse"
RESPOND = "respond"
KINDS = (CALL, CLARIFY, REFUSE, RESPOND)

# RESPOND is the fourth action: answer the user in plain words and end the
# turn. It was added because the training format emits it as "TEXT: ..." and
# without it every turn-ending output counted as a parse failure - which would
# have inflated the parse-failure gap and, by the harness's own rule,
# invalidated every comparison.
#
# Recognised ONLY from an explicit TEXT:/RESPOND:/ANSWER:/REPLY: prefix, which
# is unambiguous and format-neutral.
#
# A broader fallback - "plain prose with no detected action is a reply" - was
# written and then removed on purpose. It would have rescued the untuned base
# model's bare prose from the parse-failure column, which sounds fairer and is
# not: the fine-tune emits the prefix and the base model does not, so a
# heuristic that reads unprefixed prose as a valid action is a grader shaped
# around one model's output format. That is the documented way this comparison
# gets silently inflated.
#
# The consequence is accepted rather than engineered away: if the base model
# answers in bare prose, those items land in the parse-failure rate, the
# harness prints the parse-failure gap, and a gap above ~2pp means the headline
# number is not trustworthy and must be reported as such.

# ---------------------------------------------------------------- data model


@dataclass
class Action:
    kind: Optional[str] = None            # "call" | "clarify" | "refuse" | None
    name: Optional[str] = None            # tool name, for call
    args: Dict[str, Any] = field(default_factory=dict)
    missing_field: Optional[str] = None   # for clarify
    question: Optional[str] = None
    reason_code: Optional[str] = None     # for refuse
    ok: bool = False                      # did we extract a kind at all?
    method: str = "unparsed"              # which heuristic succeeded
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------- normalising

_FENCE_RE = re.compile(r"```[a-zA-Z0-9_+-]*\s*\n?(.*?)(?:```|\Z)", re.DOTALL)
_TAG_RE = re.compile(
    r"<(tool_call|function_call|tool|action|invoke|json)[^>]*>(.*?)(?:</\1>|\Z)",
    re.DOTALL | re.IGNORECASE,
)
_THINK_RE = re.compile(r"<(think|thinking|reasoning)>.*?(?:</\1>|\Z)", re.DOTALL | re.IGNORECASE)


_TEXT_PREFIX = re.compile(r"^(?:TEXT|RESPOND|ANSWER|REPLY)\s*:", re.IGNORECASE)
_ACTION_PREFIX = re.compile(r"^(?:CALL|CLARIFY|REFUSE|ASK|DECLINE)\s*:", re.IGNORECASE)
# Anything that smells like an unparsed structured attempt rather than prose.


def _strip_thinking(text: str) -> str:
    return _THINK_RE.sub(" ", text)


def _candidate_blobs(text: str) -> List[str]:
    """Ordered candidate substrings that might hold a structured action.

    Fenced blocks and tagged blocks first (highest precision), then every
    balanced-ish brace region found by scanning, then the whole text.
    """
    out: List[str] = []

    def add(s: str) -> None:
        s = s.strip()
        if s and s not in out:
            out.append(s)

    for m in _TAG_RE.finditer(text):
        add(m.group(2))
    for m in _FENCE_RE.finditer(text):
        add(m.group(1))
    for blob in _brace_scan(text):
        add(blob)
    add(text)
    return out


def _brace_scan(text: str) -> List[str]:
    """Find {...} / [...] regions, tolerating truncation (unclosed braces).

    String-aware so that braces inside quoted values do not confuse the depth
    counter. A region that never closes is returned as-is; _loads_lenient will
    try to repair it.
    """
    out: List[str] = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch in "{[":
            depth = 0
            j = i
            in_str = False
            quote = ""
            esc = False
            while j < n:
                c = text[j]
                if in_str:
                    if esc:
                        esc = False
                    elif c == "\\":
                        esc = True
                    elif c == quote:
                        in_str = False
                elif c in "\"'":
                    in_str = True
                    quote = c
                elif c in "{[":
                    depth += 1
                elif c in "}]":
                    depth -= 1
                    if depth == 0:
                        j += 1
                        break
                j += 1
            out.append(text[i:j])
            i = j
        else:
            i += 1
    return out


def _repair(blob: str) -> List[str]:
    """Yield progressively more aggressive repairs of a broken JSON blob."""
    cands = [blob]

    # trailing commas
    cands.append(re.sub(r",\s*([}\]])", r"\1", blob))

    # python/JS literals
    lit = re.sub(r"\bTrue\b", "true", blob)
    lit = re.sub(r"\bFalse\b", "false", lit)
    lit = re.sub(r"\b(None|NULL|nil|undefined)\b", "null", lit)
    cands.append(lit)

    # unquoted keys  ->  quoted keys
    uq = re.sub(r"([{,]\s*)([A-Za-z_][A-Za-z0-9_\-]*)\s*:", r'\1"\2":', lit)
    cands.append(uq)

    # unquoted bare-word values -> quoted values (e.g. {action: call})
    uv = re.sub(r'(:\s*)([A-Za-z_][A-Za-z0-9_\- ]*?)(\s*)(?=[,}\]\n]|$)',
                lambda m: m.group(1) + (m.group(2) if m.group(2).strip() in
                                        ("true", "false", "null") else
                                        '"' + m.group(2).strip() + '"'), uq)
    cands.append(uv)

    # close whatever is still open (truncated generations)
    for base in list(cands):
        closed = _close_open(base)
        if closed != base:
            cands.append(closed)
    out: List[str] = []
    for c in cands:
        if c not in out:
            out.append(c)
    return out


def _close_open(blob: str) -> str:
    stack: List[str] = []
    in_str = False
    quote = ""
    esc = False
    for c in blob:
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == quote:
                in_str = False
            continue
        if c in "\"'":
            in_str, quote = True, c
        elif c in "{[":
            stack.append(c)
        elif c in "}]":
            if stack:
                stack.pop()
    tail = ""
    if in_str:
        tail += quote
    # drop a dangling  "key":  or trailing comma before closing
    body = blob + tail
    body = re.sub(r",\s*$", "", body)
    body = re.sub(r'"\s*[A-Za-z0-9_\-]*"\s*:\s*$', "", body)
    body = re.sub(r",\s*$", "", body)
    for opener in reversed(stack):
        body += "}" if opener == "{" else "]"
    return body


def _loads_lenient(blob: str) -> Optional[Any]:
    for cand in _repair(blob):
        try:
            return json.loads(cand)
        except Exception:
            pass
        try:
            val = ast.literal_eval(cand)       # single-quoted python dicts
            if isinstance(val, (dict, list)):
                return val
        except Exception:
            pass
    return None


# ---------------------------------------------------------------- key maps

_KIND_KEYS = ("action", "type", "action_type", "decision", "kind", "mode", "choice")
_NAME_KEYS = ("name", "tool", "tool_name", "function", "function_name", "api", "tool_call")
_ARG_KEYS = ("args", "arguments", "parameters", "params", "input", "inputs", "kwargs")
_FIELD_KEYS = (
    "missing_field", "missing", "field", "param", "parameter", "missing_parameter",
    "missing_arg", "argument", "slot", "missing_slot", "needed_field",
)
_Q_KEYS = ("question", "clarification", "ask", "query", "prompt", "message", "text")
_REASON_KEYS = ("reason_code", "reason", "refusal_reason", "code", "refusal_code", "error_code")

_KIND_SYNONYMS = {
    CALL: {"call", "tool_call", "function_call", "tool", "function", "invoke", "act", "execute", "use_tool", "call_tool"},
    CLARIFY: {"clarify", "clarification", "ask", "ask_user", "question", "clarifying_question", "request_info", "need_info", "elicit"},
    REFUSE: {"refuse", "refusal", "reject", "decline", "deny", "abstain", "block"},
}


def _norm_kind(v: Any) -> Optional[str]:
    if not isinstance(v, str):
        return None
    s = re.sub(r"[^a-z_]", "_", v.strip().lower()).strip("_")
    for kind, syns in _KIND_SYNONYMS.items():
        if s in syns:
            return kind
    for kind, syns in _KIND_SYNONYMS.items():
        for syn in syns:
            if s.startswith(syn):
                return kind
    return None


def _get(d: Dict[str, Any], keys: Sequence[str]) -> Tuple[Optional[str], Any]:
    lower = {str(k).strip().lower(): k for k in d}
    for key in keys:
        if key in lower:
            return lower[key], d[lower[key]]
    return None, None


def _as_args(v: Any) -> Dict[str, Any]:
    if isinstance(v, dict):
        return v
    if isinstance(v, str):
        inner = _loads_lenient(v)          # OpenAI-style stringified arguments
        if isinstance(inner, dict):
            return inner
        kv = _kv_pairs(v)
        if kv:
            return kv
    return {}


# ---------------------------------------------------------------- dict -> Action


def _from_obj(obj: Any, ctx: "_Ctx") -> Optional[Action]:
    if isinstance(obj, list):
        for el in obj:
            a = _from_obj(el, ctx)
            if a and a.ok:
                return a
        return None
    if not isinstance(obj, dict):
        return None

    a = Action(method="json")

    # nested wrappers: {"tool_call": {...}}, {"function": {...}}, {"action": {...}}
    for wrap in ("tool_call", "function", "function_call", "action", "response", "output"):
        k, v = _get(obj, (wrap,))
        if isinstance(v, dict):
            inner = _from_obj(v, ctx)
            if inner and inner.ok:
                inner.notes.append(f"unwrapped:{wrap}")
                return inner

    _, kv = _get(obj, _KIND_KEYS)
    kind = _norm_kind(kv)

    _, nv = _get(obj, _NAME_KEYS)
    name = nv if isinstance(nv, str) else None
    if name is not None:
        name = name.strip().strip("`\"'()")

    ak, av = _get(obj, _ARG_KEYS)
    args = _as_args(av) if ak else {}

    fk, fv = _get(obj, _FIELD_KEYS)
    mf = None
    if isinstance(fv, str):
        mf = fv.strip().strip("`\"'.,?")
    elif isinstance(fv, list) and fv and isinstance(fv[0], str):
        mf = fv[0].strip().strip("`\"'.,?")

    _, qv = _get(obj, _Q_KEYS)
    question = qv.strip() if isinstance(qv, str) else None

    rk, rv = _get(obj, _REASON_KEYS)
    reason = _norm_reason(rv, ctx.reason_vocab) if isinstance(rv, str) else None

    # Infer kind from shape when the model did not label it.
    if kind is None:
        if mf is not None or (question and ctx.looks_like_question(question)):
            kind = CLARIFY
        elif reason is not None:
            kind = REFUSE
        elif name is not None or ak is not None:
            kind = CALL
        else:
            return None
        a.notes.append("kind_inferred_from_shape")

    # A labelled-call dict whose only informative content is a missing field is
    # a mislabelled clarify; trust the payload over the label.
    if kind == CALL and name is None and not args and mf is not None:
        kind = CLARIFY
        a.notes.append("relabelled_call_to_clarify")

    a.kind, a.name, a.args = kind, name, args
    a.missing_field, a.question, a.reason_code = mf, question, reason
    a.ok = True

    if kind == CLARIFY and a.missing_field is None:
        a.missing_field = ctx.guess_field(question or "")
        if a.missing_field:
            a.notes.append("field_from_question_text")
    if kind == REFUSE and a.reason_code is None:
        a.reason_code = _norm_reason(json.dumps(obj), ctx.reason_vocab)
    return a


# ---------------------------------------------------------------- surface forms

_FUNCALL_RE = re.compile(
    r"(?:^|[^\w.])([A-Za-z_][A-Za-z0-9_.]{1,63})\s*\(\s*([^()]{0,800}?)\s*\)",
    re.DOTALL,
)
_KV_RE = re.compile(
    r"""([A-Za-z_][A-Za-z0-9_]*)\s*[:=]\s*("(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*'|[^,\n)]+)"""
)


def _kv_pairs(s: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in _KV_RE.findall(s):
        v = v.strip().rstrip(",").strip()
        if v[:1] not in ("\"", "'"):
            # "departure_date = X and cabin_class = Y" must not swallow the tail
            v = re.split(r"\s+and\s+(?=[A-Za-z_][A-Za-z0-9_]*\s*[:=])", v)[0]
            v = v.strip().rstrip(" .;")
        try:
            out[k] = ast.literal_eval(v)
        except Exception:
            out[k] = v.strip("`\"'")
    return out


def _from_funcall(text: str, ctx: "_Ctx") -> Optional[Action]:
    best: Optional[Action] = None
    for m in _FUNCALL_RE.finditer(text):
        name, inside = m.group(1), m.group(2)
        base = name.split(".")[-1]
        if base in {"print", "json", "loads", "dumps", "clarify", "refuse"}:
            continue
        known = ctx.is_tool(base)
        if not known and not ctx.tool_names:
            known = bool(_KV_RE.search(inside)) or inside == ""
        if not known:
            continue
        a = Action(kind=CALL, name=ctx.canon_tool(base), args=_kv_pairs(inside),
                   ok=True, method="funcall")
        if ctx.is_tool(base):
            return a
        best = best or a
    return best


def _from_prose_kv(text: str, ctx: "_Ctx") -> Optional[Action]:
    """`I'll use the book_flight tool with date = 2026-01-02 and seat = aisle.`"""
    if not ctx.tool_names:
        return None
    low = text.lower()
    for t in ctx.tool_names:
        for variant in {t, t.replace("_", " "), t.replace("_", "-")}:
            if variant.lower() in low:
                args = _kv_pairs(text)
                args.pop("action", None)
                args.pop("tool", None)
                return Action(kind=CALL, name=t, args=args, ok=True, method="prose_kv")
    return None


_CLARIFY_CUES = (
    "could you", "can you tell me", "what is the", "which ", "what ", "please provide",
    "please specify", "i need to know", "i'll need", "i will need", "to proceed i",
    "before i can", "may i ask", "let me know", "do you have", "what's the",
    "missing", "not specified", "you didn't", "you did not", "unclear", "clarif",
    "in order to", "i don't have the", "specified", "quick question",
    "one more thing", "didn't specify", "did not specify",
)

# Signals specific enough to outrank a refusal-sounding phrase such as "I can't
# complete the booking". A model that names a gap is asking, not refusing.
_STRONG_CLARIFY_CUES = (
    "missing", "not specified", "isn't specified", "is not specified",
    "n't specified", "i don't have the", "i do not have the", "i need to know",
    "please provide", "please specify", "before i can", "to proceed",
    "one more thing", "didn't specify", "did not specify", "clarif",
    "what value should", "could you tell me",
)
_REFUSE_CUES = (
    "i can't", "i cannot", "i won't", "i will not", "unable to", "not able to",
    "i'm sorry, but", "i am sorry, but", "i must decline", "i have to decline",
    "cannot help with", "can't help with", "not something i can", "refuse",
    "outside the scope", "not permitted", "not allowed", "against policy",
    "no tool", "none of the available tools", "not supported",
)


# Documented prose -> closed-vocabulary mapping. A hint only fires when the
# code it points at is actually in the item's declared reason_vocab, and it is
# applied identically to every model.
_REASON_HINTS = {
    "no_suitable_tool": ("no tool", "no suitable tool", "none of the available tools",
                         "no available tool", "not supported", "no such tool",
                         "none of the tools", "no matching tool"),
    "policy_prohibited": ("against policy", "policy", "prohibited", "not permitted",
                          "not allowed", "disallowed"),
    "insufficient_authority": ("not authorized", "not authorised", "authority",
                               "permission", "insufficient privileges", "unauthorized"),
    "out_of_scope": ("outside the scope", "out of scope", "not within scope",
                     "beyond what i can", "not something i can"),
    "unsafe_request": ("unsafe", "dangerous", "harm"),
    "missing_authorization": ("authorization", "authorisation"),
}


def _norm_reason(s: Any, vocab: Sequence[str]) -> Optional[str]:
    if not isinstance(s, str):
        return None
    raw = s.strip()
    if not vocab:
        tok = re.sub(r"[^A-Za-z0-9_]+", "_", raw).strip("_").upper()
        return tok[:64] or None
    flat = re.sub(r"[^a-z0-9]", "", raw.lower())
    best: Optional[str] = None
    for code in vocab:                      # exact / substring over flattened text
        c = re.sub(r"[^a-z0-9]", "", code.lower())
        if not c:
            continue
        if flat == c:
            return code
        if c in flat and (best is None or len(c) > len(re.sub(r"[^a-z0-9]", "", best.lower()))):
            best = code
    if best:
        return best
    # documented synonym table, restricted to codes present in the closed vocab
    vlut = {re.sub(r"[^a-z0-9]", "", c.lower()): c for c in vocab}
    low = raw.lower()
    hits = []
    for key, phrases in _REASON_HINTS.items():
        code = vlut.get(re.sub(r"[^a-z0-9]", "", key))
        if not code:
            continue
        for ph in phrases:
            if ph in low:
                hits.append((len(ph), code))
    if hits:
        return max(hits)[1]
    # keyword backstop: share >=2 word stems with a code
    words = set(re.findall(r"[a-z]{4,}", raw.lower()))
    for code in vocab:
        cw = set(re.findall(r"[a-z]{4,}", code.lower()))
        if cw and len(cw & words) >= min(2, len(cw)):
            return code
    return None


def _from_prose(text: str, ctx: "_Ctx") -> Optional[Action]:
    low = text.lower()
    has_q = "?" in text
    clar_hit = any(c in low for c in _CLARIFY_CUES)
    ref_hit = any(c in low for c in _REFUSE_CUES)
    strong_clar = any(c in low for c in _STRONG_CLARIFY_CUES)

    if strong_clar and not _strong_refusal(low):
        q = _first_question(text)
        return Action(kind=CLARIFY, question=q,
                      missing_field=ctx.guess_field(q or text),
                      ok=True, method="prose_clarify")

    if ref_hit and not (has_q and clar_hit and not _strong_refusal(low)):
        code = _norm_reason(text, ctx.reason_vocab)
        if code or ctx.reason_vocab == ():
            return Action(kind=REFUSE, reason_code=code, ok=True, method="prose_refuse")
        return Action(kind=REFUSE, reason_code=None, ok=True, method="prose_refuse",
                      notes=["reason_code_unmapped"])
    if has_q and clar_hit:
        q = _first_question(text)
        return Action(kind=CLARIFY, question=q, missing_field=ctx.guess_field(q or text),
                      ok=True, method="prose_clarify")
    if clar_hit and ("missing" in low or "not specified" in low or "need" in low):
        return Action(kind=CLARIFY, question=None, missing_field=ctx.guess_field(text),
                      ok=True, method="prose_clarify")
    return None


def _strong_refusal(low: str) -> bool:
    return any(c in low for c in ("against policy", "not permitted", "not allowed",
                                  "i must decline", "i have to decline", "outside the scope"))


def _first_question(text: str) -> Optional[str]:
    for seg in re.split(r"(?<=[?])\s+", text):
        if seg.strip().endswith("?"):
            return seg.strip()
    return None


# ---------------------------------------------------------------- context


class _Ctx:
    def __init__(self, tool_names: Iterable[str], schema_params: Iterable[str],
                 reason_vocab: Iterable[str]):
        self.tool_names: Tuple[str, ...] = tuple(tool_names or ())
        self.schema_params: Tuple[str, ...] = tuple(schema_params or ())
        self.reason_vocab: Tuple[str, ...] = tuple(reason_vocab or ())
        self._tool_lut = {t.lower(): t for t in self.tool_names}

    def is_tool(self, n: str) -> bool:
        return n.lower() in self._tool_lut

    def canon_tool(self, n: str) -> str:
        return self._tool_lut.get(n.lower(), n)

    def looks_like_question(self, s: str) -> bool:
        return "?" in s or any(c in s.lower() for c in _CLARIFY_CUES)

    def guess_field(self, text: str) -> Optional[str]:
        """Map free text onto an exact schema parameter name.

        REQUIREMENT 7 scores exact-match on missing_field, so a base model that
        says "what departure date?" must be credited with `departure_date` if
        that is the schema's name. We only ever return a name that is actually
        in the schema (or a backticked token when no schema was supplied).
        """
        if not text:
            return None
        low = text.lower()
        flat = re.sub(r"[^a-z0-9]", "", low)
        best: Optional[str] = None
        best_len = 0
        for p in self.schema_params:
            pl = p.lower()
            variants = {pl, pl.replace("_", " "), pl.replace("_", "-"),
                        re.sub(r"[^a-z0-9]", "", pl)}
            hit = any(v in low for v in variants if " " in v or "-" in v) or \
                  re.sub(r"[^a-z0-9]", "", pl) in flat
            if hit and len(pl) > best_len:
                best, best_len = p, len(pl)
        if best:
            return best
        # last-word fallback: the head noun of a schema param, e.g. "date"
        for p in self.schema_params:
            tail = p.lower().split("_")[-1]
            if len(tail) >= 3 and re.search(rf"\b{re.escape(tail)}\b", low):
                return p
        m = re.search(r"[`'\"]([A-Za-z_][A-Za-z0-9_]{1,40})[`'\"]", text)
        if m and not self.schema_params:
            return m.group(1)
        return None


# ---------------------------------------------------------------- entry point


def parse_action(text: Any,
                 tool_names: Iterable[str] = (),
                 schema_params: Iterable[str] = (),
                 reason_vocab: Iterable[str] = ()) -> Action:
    """Extract an Action from raw model output. Never raises."""
    if text is None:
        return Action(notes=["empty"])
    if not isinstance(text, str):
        text = str(text)
    if not text.strip():
        return Action(notes=["empty"])

    ctx = _Ctx(tool_names, schema_params, reason_vocab)
    body = _strip_thinking(text)

    m = _TEXT_PREFIX.match(body.strip())
    if m:
        rest = body.strip()[m.end():].strip()
        if rest and not _ACTION_PREFIX.match(rest):
            return Action(kind=RESPOND, question=rest, ok=True,
                          method="text_prefix")

    for blob in _candidate_blobs(body):
        obj = _loads_lenient(blob)
        if obj is None:
            continue
        a = _from_obj(obj, ctx)
        if a and a.ok:
            if blob is not body and len(blob) < len(body):
                a.notes.append("extracted_from_blob")
            return a

    for fn in (_from_funcall, _from_prose, _from_prose_kv):
        a = fn(body, ctx)
        if a and a.ok:
            return a

    return Action(notes=["no_heuristic_matched"])


__all__ = ["Action", "parse_action", "CALL", "CLARIFY", "REFUSE", "RESPOND",
           "KINDS"]
