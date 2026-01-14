import os
import json
import time
import re
import difflib
from typing import Any, Dict, List, Optional, Tuple

from openai import OpenAI


# -----------------------------
# Dimensions / config
# -----------------------------

DIM_ORDER = [
    "business_problem",
    "business_impact",
    "target_audience",
    "performance_gaps",
    "root_causes",
    "constraints",
    "learning_suitability",
    "non_learning_contributors",  # optional
]

REQUIRED_DIMS = [
    "business_problem",
    "business_impact",
    "target_audience",
    "performance_gaps",
    "root_causes",
    "constraints",
    "non_learning_contributors",
]

OPTIONAL_DIMS = ["non_learning_contributors"]

DIM_LABELS = {
    "business_problem": "Business Problem",
    "business_impact": "Business Impact",
    "target_audience": "Target Audience",
    "performance_gaps": "Performance Gaps",
    "root_causes": "Root Causes",
    "constraints": "Constraints",
    "learning_suitability": "Learning Suitability",
    "non_learning_contributors": "Non-learning contributors",
}

# Confidence thresholds used for progress / done
DONE_CONF = 80  # >=80 = done
INPROGRESS_CONF = 30

DEFAULT_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")


# -----------------------------
# State helpers
# -----------------------------

def init_state(session_id: str) -> Dict[str, Any]:
    state: Dict[str, Any] = {
        "session_id": session_id,
        "created_at": int(time.time()),
        "turns": [],  # list of {role: "user"/"assistant", text: "...", meta?: {...}}
        "facts": {d: [] for d in DIM_ORDER},  # list[str] per dim
        "confidence": {d: 0 for d in DIM_ORDER},  # 0..100
        "status": {d: "in_progress" for d in DIM_ORDER},  # in_progress/done/unclear
        "focus_dimension": "business_problem",
        "last_question": {"text": "", "dimension": ""},
        "asked_questions": [],  # list[str] (normalized)
        "errors": 0,
        "used_fallback": False,
        "llm_ok": True,
        "last_error": "",
        "question_source": "llm",  # llm / fallback / error_fallback
        # Closure flow: diagnosing -> awaiting_corrections -> confirmed
        "closure_stage": "diagnosing",
        "final_json": None,
        "closure_corrections": [],
    }
    # Learning suitability is a consultant-derived view in Summary & Alignment.
    # We mark it complete up-front so the diagnostic does not ask solution-mode questions.
    state["status"]["learning_suitability"] = "done"
    state["confidence"]["learning_suitability"] = 100
    state["facts"]["learning_suitability"] = []
    return state


WELCOME_TEXT = """Welcome.

This tool helps you clarify the real business challenge behind a learning request — before any training is designed.

Over a short conversation, we will:
• Understand the business problem you’re trying to solve
• Identify what’s happening in day‑to‑day performance
• Separate learning needs from non‑learning contributors (process, incentives, tools, leadership, etc.)

I’ll ask focused follow‑up questions based on your responses. There are no “right” answers — accuracy matters more than polish.

At the end, I’ll summarise my understanding and ask one final question:
Anything I’ve missed?

Only after you confirm the summary will the requirements output be generated.
"""



def ensure_opening_message(state: Dict[str, Any]) -> Dict[str, Any]:
    if not state["turns"]:
        _append_turn(state, "assistant", WELCOME_TEXT, meta={"source": "system"})
    return state


def _all_dimensions_done(state: Dict[str, Any]) -> bool:
    """Diagnostic completion gate.

    We treat REQUIRED_DIMS as the set that must be complete before we move to closure.
    Other dimensions (e.g., learning_suitability) may be derived by the consultant view.
    """
    return all(state.get("status", {}).get(d) == "done" for d in REQUIRED_DIMS)


_NO_MORE_PAT = re.compile(
    r"\b(no|nope|nothing|none|all good|all covered|that's it|that is it|done|covered everything|nothing else)\b",
    re.IGNORECASE,
)


def _user_says_no_more(user_text: str) -> bool:
    return bool(_NO_MORE_PAT.search(user_text.strip()))


def _top_facts_for_closure(state: Dict[str, Any], dim: str, n: int = 3) -> List[str]:
    """Pick a small set of the most useful facts for synthesis."""
    facts = list(state.get("facts", {}).get(dim, []) or [])
    if not facts:
        return []
    # Prefer facts with numbers, then longer/more specific ones.
    def score(s: str) -> tuple:
        s = s or ""
        has_num = bool(re.search(r"\d", s))
        return (1 if has_num else 0, len(s))
    # De-duplicate aggressively by normalized form
    seen = set()
    uniq_facts = []
    for f in facts[::-1]:  # newest first
        nf = re.sub(r"\s+", " ", str(f).strip().lower())
        nf = re.sub(r"[^a-z0-9\s%+\-]", "", nf)
        if nf and nf not in seen:
            seen.add(nf)
            uniq_facts.append(str(f).strip())
    uniq_facts.sort(key=score, reverse=True)
    return uniq_facts[:n]


def _closure_synthesis_llm(state: Dict[str, Any]) -> str:
    """LLM-based consultant synopsis for closure (preferred)."""
    payload = {
        "business_problem": _top_facts_for_closure(state, "business_problem", 3),
        "business_impact": _top_facts_for_closure(state, "business_impact", 3),
        "performance_gaps": _top_facts_for_closure(state, "performance_gaps", 3),
        "root_causes": _top_facts_for_closure(state, "root_causes", 3),
        "constraints": _top_facts_for_closure(state, "constraints", 3),
        "target_audience": _top_facts_for_closure(state, "target_audience", 2),
        "non_learning_contributors": _top_facts_for_closure(state, "non_learning_contributors", 3),
    }

    system = """You are a senior learning consultant.

Write a concise synopsis of the diagnosed challenge in plain English.

SYNTHESISE:
- Do not list quotes or repeat the user's words verbatim.
- Do not include any '[From message]' text.
- Do not propose solutions, modules, or interventions.

Your goal is to confirm shared understanding.

Return a JSON object with exactly these keys:
- understanding: 3–5 sentences summarising what is happening and what 'good' looks like.
- why_matters: 1–2 sentences on business impact.
- context: 1–2 sentences on constraints / context.
- question: Must be exactly: 'Anything I’ve missed?'
"""

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": "DIAGNOSTIC_FACTS:\n" + json.dumps(payload, ensure_ascii=False)},
    ]

    obj = _call_llm_json(messages)
    understanding = str(obj.get("understanding", "")).strip()
    why_matters = str(obj.get("why_matters", "")).strip()
    context = str(obj.get("context", "")).strip()
    question = str(obj.get("question", "Anything I’ve missed?")).strip() or "Anything I’ve missed?"

    # Format for chat (short, consultant-style)
    parts = []
    if understanding:
        parts.append("**My understanding**")
        parts.append(understanding)
    if why_matters:
        parts.append("")
        parts.append("**Why it matters**")
        parts.append(why_matters)
    if context:
        parts.append("")
        parts.append("**Constraints & context**")
        parts.append(context)
    parts.append("")
    parts.append(question)
    parts.append("(If you’d like to review everything in detail, click **Summary & Alignment** in the left menu.)")
    return "\n".join(parts).strip()


def _closure_synthesis_fallback(state: Dict[str, Any]) -> str:
    """Deterministic fallback synopsis if LLM is unavailable."""
    bp = _top_facts_for_closure(state, "business_problem", 2)
    pg = _top_facts_for_closure(state, "performance_gaps", 2)
    imp = _top_facts_for_closure(state, "business_impact", 2)
    cons = _top_facts_for_closure(state, "constraints", 2)
    aud = _top_facts_for_closure(state, "target_audience", 1)

    def pick(lst):
        return lst[0] if lst else ""

    understanding = " ".join([s for s in [pick(bp), pick(pg)] if s]).strip()
    why = pick(imp)
    ctx = " ".join([s for s in [pick(aud), pick(cons)] if s]).strip()

    # Make it readable, not a dump
    lines = []
    lines.append("**My understanding**")
    lines.append(understanding or "You’ve described a business performance problem that is impacting outcomes.")
    if why:
        lines.append("")
        lines.append("**Why it matters**")
        lines.append(why)
    if ctx:
        lines.append("")
        lines.append("**Constraints & context**")
        lines.append(ctx)
    lines.append("")
    lines.append("Anything I’ve missed?")
    lines.append("(If you’d like to review everything in detail, click **Summary & Alignment** in the left menu.)")
    return "\n".join(lines).strip()


def _format_closure_message(state: Dict[str, Any]) -> str:
    """Consultant-style closure synopsis + single confirmation question."""
    try:
        # Only attempt if an API key is present.
        if os.getenv("OPENAI_API_KEY"):
            return _closure_synthesis_llm(state)
    except Exception as e:
        # Fall back deterministically; record error but do not break closure
        state["errors"] = int(state.get("errors", 0)) + 1
        state["used_fallback"] = True
        state["last_error"] = f"closure_synthesis_failed: {e}"
        state["question_source"] = "error_fallback"
    return _closure_synthesis_fallback(state)


def _append_turn(state: Dict[str, Any], role: str, text: str, meta: Optional[Dict[str, Any]] = None) -> None:
    t = {"role": role, "text": text}
    if meta:
        t["meta"] = meta
    state["turns"].append(t)


def _norm_q(s: str) -> str:
    """Normalize question text for repeat detection.

    The LLM often produces near-duplicates with tiny variations like:
    - adding "(Please answer in 1–2 sentences.)"
    - small punctuation changes
    - minor reordering

    We strip common parentheticals and punctuation so the anti-loop
    safeguard catches these.
    """

    s = (s or "").strip().lower()
    # Drop common trailing parentheticals like "(please answer...)"
    s = re.sub(r"\(\s*please[^\)]*\)\s*$", "", s).strip()
    # Remove punctuation (keep spaces/alphanumerics)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = " ".join(s.split())
    return s


def _dedupe_add(lst: List[str], item: str) -> None:
    item = (item or "").strip()
    if not item:
        return
    norm = _norm_q(item)
    existing = {_norm_q(x) for x in lst}
    if norm not in existing:
        lst.append(item)





def _heuristic_cross_capture(state: Dict[str, Any], user_text: str) -> None:
    """Lightweight multi-dimension capture.
    This supplements the LLM by bumping confidence / storing a short fact for any dimensions
    whose keywords appear in the user's message, even if they were not the current focus.
    It never downgrades 'done' dimensions and never decreases confidence.
    """
    txt = (user_text or "").strip()
    if not txt:
        return

    # Normalize for matching
    low = txt.lower()

    # Simple keyword cues (kept intentionally conservative)
    cues = {
        "business_problem": [r"problem", r"issue", r"challenge", r"not working", r"struggle"],
        "business_impact": [r"revenue", r"cost", r"risk", r"time", r"delay", r"customer", r"complaint", r"lost", r"churn", r"profit"],
        "target_audience": [r"team", r"role", r"roles", r"people", r"staff", r"reports", r"headcount", r"managers", r"sales", r"engineers"],
        "performance_gaps": [r"miss", r"missed", r"target", r"quota", r"conversion", r"close rate", r"pipeline", r"pitch", r"calls", r"meetings"],
        "root_causes": [r"because", r"due to", r"root cause", r"reason", r"lack of", r"unclear", r"confusing", r"incentive", r"process"],
        "constraints": [r"no time", r"time", r"budget", r"tools", r"systems", r"approval", r"compliance", r"capacity", r"workload", r"shift"],
        "learning_suitability": [r"training", r"learn", r"coaching", r"skills", r"knowledge", r"capability"],
        "non_learning_contributors": [
            r"system", r"process", r"tools", r"policy", r"pricing", r"product", r"staffing", r"resourcing",
            r"capacity", r"bandwidth", r"headcount", r"no time", r"time", r"coaching", r"manager support",
        ],
    }

    def add_fact(dim: str, fact: str):
        if dim not in state.get("facts", {}):
            return
        _dedupe_add(state["facts"][dim], fact)

    for dim, patterns in cues.items():
        if _dimension_done(state, dim):
            continue
        if any(re.search(p, low) for p in patterns):
            # Store a short snippet as a fact so it's visible in alignment.
            snippet = txt if len(txt) <= 240 else (txt[:237] + "...")
            add_fact(dim, f"[From message] {snippet}")
            # Bump confidence modestly
            if dim in state.get("confidence", {}):
                state["confidence"][dim] = max(state["confidence"][dim], min(100, int(state["confidence"].get(dim, 0)) + 10))
            if dim in state.get("status", {}) and state["status"].get(dim) == "not_started":
                state["status"][dim] = "in_progress"


def _capture_focus_dimension_response(state: Dict[str, Any], user_text: str) -> None:
    """Always record the user's answer against the dimension we asked about.

    This prevents a very common failure mode where:
    - the assistant asks a question about dimension X
    - the user answers it
    - but the answer only gets attributed to other dimensions via cross-capture or LLM

    That leads to the assistant asking the same X question again.
    """

    txt = (user_text or "").strip()
    if not txt:
        return

    dim = (state.get("last_question") or {}).get("dimension") or state.get("focus_dimension")
    if dim not in DIM_ORDER:
        return
    if _dimension_done(state, dim):
        return

    snippet = txt if len(txt) <= 240 else (txt[:237] + "...")
    _dedupe_add(state["facts"][dim], f"[From message] {snippet}")

    # Give the focus dimension a stronger bump than the cross-capture.
    state["confidence"][dim] = max(state["confidence"].get(dim, 0), min(100, int(state["confidence"].get(dim, 0)) + 15))
    if state["status"].get(dim) == "not_started":
        state["status"][dim] = "in_progress"


def _target_audience_slots_met(state: Dict[str, Any]) -> bool:
    """Heuristic slot check: role/title + count + tenure mix.

    The LLM sometimes keeps re-asking target-audience questions even when we've
    already captured the key slots.
    """

    facts = " ".join(state.get("facts", {}).get("target_audience", []) or []).lower()
    has_count = bool(re.search(r"\b\d+\b", facts)) or any(w in facts for w in ["roughly", "about", "around", "headcount", "people", "staff"])
    has_roles = any(w in facts for w in ["sales", "rep", "reps", "manager", "team", "advisor", "agent", "engineer"])
    has_tenure = any(w in facts for w in ["month", "months", "year", "years", "new", "tenured", "mixed", "experience"])
    return has_count and has_roles and has_tenure


def _maybe_autocomplete_dims(state: Dict[str, Any]) -> None:
    """Promote dimensions to done when we have enough evidence.

    This reduces redundant questioning when confidence lags behind the evidence
    captured in facts.
    """

    # Target Audience: if slots met, don't keep looping even if confidence is ~70.
    if state.get("status", {}).get("target_audience") != "done" and _target_audience_slots_met(state):
        state["confidence"]["target_audience"] = max(state["confidence"].get("target_audience", 0), DONE_CONF)
        state["status"]["target_audience"] = "done"

    # Non-learning contributors: if at least one credible contributor captured, treat as sufficient.
    nlc = state.get("facts", {}).get("non_learning_contributors", []) or []
    if state.get("status", {}).get("non_learning_contributors") != "done" and len(nlc) >= 1:
        state["confidence"]["non_learning_contributors"] = max(state["confidence"].get("non_learning_contributors", 0), DONE_CONF)
        state["status"]["non_learning_contributors"] = "done"


def _calc_progress(conf: int) -> int:
    # displayed progress percentage is just confidence
    return max(0, min(100, int(conf)))


def _dimension_done(state: Dict[str, Any], dim: str) -> bool:
    return state["confidence"].get(dim, 0) >= DONE_CONF or state["status"].get(dim) == "done"


def _pick_focus_dimension(state: Dict[str, Any]) -> str:
    # Choose lowest confidence among required dims not done.
    candidates = []
    for d in REQUIRED_DIMS:
        if not _dimension_done(state, d):
            candidates.append((state["confidence"].get(d, 0), d))

    if candidates:
        candidates.sort(key=lambda x: x[0])
        return candidates[0][1]

    # Optional dim: only if something emerged; otherwise stop asking for it.
    # If nothing else, keep current.
    return state.get("focus_dimension") or "business_problem"


# -----------------------------
# LLM contract
# -----------------------------

def _llm_client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set")
    return OpenAI(api_key=api_key)


def _build_system_prompt() -> str:
    # IMPORTANT: no solution-mode questions. Keep it consultative but diagnostic only.
    # Single closure invitation: “Anything I’ve missed?” should be used ONLY at closure.
    return (
        "You are a senior business performance consultant. Your job is to diagnose the real business problem behind a learning request.\n"
        "You must NOT propose solutions, training, modules, curricula, or interventions. You must NOT ask solution-mode questions.\n"
        "Stay in diagnostic mode: clarify outcomes, observable performance, context, constraints, causes, and what is learnable vs not.\n\n"
        "You will be given:\n"
        "- Conversation history\n"
        "- Current state: facts captured per dimension, confidence per dimension, and current focus dimension.\n\n"
        "Goal each turn:\n"
        "1) Update facts + confidence for any dimensions supported by the user's most recent message.\n"
        "2) Choose ONE focus dimension to ask about next (usually the least-complete required dimension).\n"
        "3) Ask ONE high-quality question that is responsive to what the user said and does not repeat a prior question.\n\n"
        "Dimension definitions:\n"
        "- business_problem: what is going wrong (observable) and what should be happening instead.\n"
        "- business_impact: what gets worse if it continues; quantified if possible.\n"
        "- target_audience: who is in scope; role/title; size; tenure mix.\n"
        "- performance_gaps: where work goes off track; observable behaviors; moments in workflow.\n"
        "- root_causes: likely causes; distinguish learning-related vs non-learning-related; avoid blaming.\n"
        "- constraints: constraints on change (time, geography, tools, compliance, workload).\n"
        "- learning_suitability: your inference about what is plausibly learnable vs not based on evidence so far. Do NOT ask user what skills to teach.\n"
        "- non_learning_contributors (optional): systemic contributors not addressed by a learning programme.\n\n"
        "Anti-loop rules:\n"
        "- Never repeat the same question.\n"
        "- If a dimension is 'done' (confidence>=80), do not ask about it again unless you are clarifying a missing critical detail.\n"
        "- If user seems unsure, accept uncertainty and mark confidence as unclear rather than probing endlessly.\n\n"
        "Output MUST be valid JSON (no markdown) with this shape:\n"
        "{\n"
        '  "assistant_message": string,\n'
        '  "focus_dimension": one of the dimension keys,\n'
        '  "question_id": short_string,\n'
        '  "facts_to_add": { dim: [strings...] },\n'
        '  "confidence_updates": { dim: 0-100 ints },\n'
        '  "status_updates": { dim: "in_progress"|"done"|"unclear" },\n'
        '  "question_source": "llm"\n'
        "}\n"
        "Only include dims you want to update in facts_to_add / confidence_updates / status_updates.\n"
    )


def _build_state_context(state: Dict[str, Any]) -> Dict[str, Any]:
    # Keep it small but sufficient.
    return {
        "focus_dimension": state.get("focus_dimension"),
        "last_question": state.get("last_question"),
        "asked_questions_count": len(state.get("asked_questions", [])),
        "confidence": state.get("confidence", {}),
        "status": state.get("status", {}),
        "facts_recent": {d: (state["facts"].get(d, [])[-3:]) for d in DIM_ORDER},
    }


def _call_llm_json(messages: List[Dict[str, str]]) -> Dict[str, Any]:
    client = _llm_client()
    resp = client.chat.completions.create(
        model=DEFAULT_MODEL,
        messages=messages,
        temperature=0.35,
        response_format={"type": "json_object"},
    )
    content = (resp.choices[0].message.content or "").strip()
    if not content:
        raise ValueError("Empty model response")
    return json.loads(content)


def _llm_step(state: Dict[str, Any]) -> Dict[str, Any]:
    # Build messages
    convo = []
    for t in state["turns"][-24:]:
        role = "assistant" if t["role"] == "assistant" else "user"
        convo.append({"role": role, "content": t["text"]})

    ctx = _build_state_context(state)

    messages = [
        {"role": "system", "content": _build_system_prompt()},
        {"role": "user", "content": "STATE_CONTEXT:\n" + json.dumps(ctx, ensure_ascii=False)},
        {"role": "user", "content": "CONVERSATION:\n" + json.dumps(convo, ensure_ascii=False)},
        {"role": "user", "content": "Return the next-turn JSON now."},
    ]

    return _call_llm_json(messages)


# -----------------------------
# Fallbacks (used only if LLM fails)
# -----------------------------

FALLBACK_QUESTIONS = {
    "business_problem": "In plain language, what is the problem you want to solve (what’s going wrong)?",
    "business_impact": "What gets worse if this continues (numbers if you have them: revenue, cost, risk, time, customer impact)?",
    "target_audience": "Who is in scope (role/title), roughly how many people, and are they mostly new, tenured, or mixed?",
    "performance_gaps": "In a typical interaction, what’s the moment things go off track — what does the stakeholder/customer say, and what does the person do next?",
    "root_causes": "From what you see, what are the main reasons this is happening (process/tools/clarity/skills/volume/incentives)?",
    "constraints": "What constraints might limit change (time, geography, workload, tools, approvals, compliance)?",
    "learning_suitability": "Based on what you've shared, what parts feel like skill/behaviour gaps vs non-learning issues (process/tools/targets)? If unsure, say 'not sure'.",
    "non_learning_contributors": "Are there any non-learning contributors (process, tooling, incentives, staffing) that would not be addressed by a learning programme?",
}


def _fallback(dim: str) -> str:
    """Return a deterministic fallback question for a given dimension."""
    return FALLBACK_QUESTIONS.get(dim) or "Can you say a bit more about what’s going wrong day-to-day?"


def _fallback_next(state: Dict[str, Any], reason: str) -> Dict[str, Any]:
    state["errors"] += 1
    state["llm_ok"] = False
    state["used_fallback"] = True
    state["last_error"] = reason
    dim = _pick_focus_dimension(state)
    q = FALLBACK_QUESTIONS.get(dim) or "Can you say a bit more about what’s going wrong day-to-day?"
    return {
        "assistant_message": q,
        "focus_dimension": dim,
        "question_id": f"fallback_{dim}",
        "facts_to_add": {},
        "confidence_updates": {},
        "status_updates": {},
        "question_source": "error_fallback",
    }


# -----------------------------
# Anti-loop safeguards
# -----------------------------

def _question_is_repeat(state: Dict[str, Any], q_text: str) -> bool:
    """Return True if this question appears to repeat a prior question.

    We use both strict normalization matching and a fuzzy similarity check
    so that "near duplicates" are caught (e.g., the same question with a
    short parenthetical appended).
    """

    nq = _norm_q(q_text)
    if not nq:
        return True

    last = _norm_q(state.get("last_question", {}).get("text", ""))
    if nq and last and nq == last:
        return True

    asked = list(state.get("asked_questions", []) or [])
    if nq in set(asked):
        return True

    # Fuzzy near-duplicate detection
    for prev in asked[-25:]:
        if not prev:
            continue
        ratio = difflib.SequenceMatcher(a=nq, b=prev).ratio()
        if ratio >= 0.92:
            return True

    return False


def _force_nonrepeat_question(state: Dict[str, Any], proposed: str, dim: str) -> str:
    # If repeated, switch to a different fallback question for the same dim (or move dim).
    if not _question_is_repeat(state, proposed):
        return proposed

    alt_pool = [
        FALLBACK_QUESTIONS.get(dim, ""),
        "Can you give one concrete example from the last week where this showed up?",
        "What would you expect to see happening instead, if things were working well?",
    ]
    for alt in alt_pool:
        if alt and not _question_is_repeat(state, alt):
            return alt

    # If still repeating, move dimension
    dim2 = _pick_focus_dimension(state)
    alt2 = FALLBACK_QUESTIONS.get(dim2, "Can you share one recent example?")
    if not _question_is_repeat(state, alt2):
        state["focus_dimension"] = dim2
        return alt2

    # Last resort: slightly rephrase
    return proposed + " (Please answer in 1–2 sentences.)"


# -----------------------------
# Public API used by app.py
# -----------------------------

def handle_user_turn(state: Dict[str, Any], user_text: str) -> Dict[str, Any]:
    _append_turn(state, "user", user_text)

    # --- Closure handling (once we have enough, stop asking diagnostic questions) ---
    stage = state.get("closure_stage", "diagnosing")
    if stage == "awaiting_corrections":
        # Treat the user's message as a correction or confirmation.
        if _user_says_no_more(user_text):
            state["closure_stage"] = "confirmed"
            msg = (
                "Thanks — understood. I’ll treat the diagnostic as confirmed.\n\n"
                "Next step: click **Summary & Alignment** to review the full overview and make any final edits, "
                "then click **Generate output** when you’re happy."
            )
        else:
            state = record_closure_response(state, user_text)
            msg = (
                "Got it — I’ve noted that correction.\n\n"
                "Anything I’ve missed?\n"
                "(You can also click **Summary & Alignment** to review the full overview.)"
            )

        _append_turn(state, "assistant", msg, meta={"source": "system", "focus_dimension": "closure"})
        state["last_question"] = {"text": msg, "dimension": "closure", "id": "closure"}
        return state

    if stage == "confirmed":
        msg = (
            "The diagnostic is already complete.\n\n"
            "Use **Summary & Alignment** to review, or **Output** to view the final JSON."
        )
        _append_turn(state, "assistant", msg, meta={"source": "system", "focus_dimension": "closure"})
        return state

    # Always attribute the answer to the dimension we just asked about,
    # then supplement with multi-dimension cross-capture.
    _capture_focus_dimension_response(state, user_text)
    _heuristic_cross_capture(state, user_text)
    _maybe_autocomplete_dims(state)

    # If cross-capture completed the remaining gaps, move immediately to closure.
    if _all_dimensions_done(state):
        state["closure_stage"] = "awaiting_corrections"
        msg = _format_closure_message(state)
        _append_turn(state, "assistant", msg, meta={"source": "system", "focus_dimension": "closure"})
        state["focus_dimension"] = "closure"
        state["last_question"] = {"text": msg, "dimension": "closure", "id": "closure_summary"}
        state["question_source"] = "system"
        return state

    # Always attempt LLM each turn; fallback does NOT lock-in.
    state["llm_ok"] = True
    state["question_source"] = "llm"
    state["last_error"] = ""

    # Update focus before asking next question
    state["focus_dimension"] = _pick_focus_dimension(state)

    try:
        llm = _llm_step(state)
        # Basic validation
        assistant_message = (llm.get("assistant_message") or "").strip()
        focus_dim = (llm.get("focus_dimension") or "").strip()
        if focus_dim not in DIM_ORDER:
            focus_dim = state["focus_dimension"]

        # Never ask solution-mode dimensions. Learning suitability is consultant-derived.
        if focus_dim == "learning_suitability":
            focus_dim = _pick_focus_dimension(state)

        # Hard-lock completed dimensions: if model tries to revisit, override.
        if state.get("status", {}).get(focus_dim) == "done":
            focus_dim = _pick_focus_dimension(state)

        if not assistant_message:
            raise ValueError("Model returned empty assistant_message")

        # Apply updates
        facts_to_add = llm.get("facts_to_add") or {}
        conf_updates = llm.get("confidence_updates") or {}
        status_updates = llm.get("status_updates") or {}

        for d, items in facts_to_add.items():
            if d == "learning_suitability":
                continue
            if d in state["facts"] and isinstance(items, list):
                for it in items:
                    _dedupe_add(state["facts"][d], str(it))

        for d, v in conf_updates.items():
            if d == "learning_suitability":
                continue
            if d in state["confidence"]:
                try:
                    newv = int(v)
                    # never decrease confidence
                    state["confidence"][d] = max(state["confidence"][d], max(0, min(100, newv)))
                except Exception:
                    pass

        for d, s in status_updates.items():
            if d in state["status"] and s in ("in_progress", "done", "unclear"):
                # Do not downgrade completed dimensions.
                if state["status"].get(d) == "done" and s != "done":
                    continue
                state["status"][d] = s

        # Auto-set done if confidence high enough
        for d in DIM_ORDER:
            if state["confidence"].get(d, 0) >= DONE_CONF:
                state["status"][d] = "done"

        # Promote dims to done based on evidence in facts (prevents redundant re-asking)
        _maybe_autocomplete_dims(state)

        # If we have now completed the diagnostic, stop and present the closure summary.
        if _all_dimensions_done(state):
            state["closure_stage"] = "awaiting_corrections"
            msg = _format_closure_message(state)
            _append_turn(state, "assistant", msg, meta={"source": "system", "focus_dimension": "closure"})
            state["focus_dimension"] = "closure"
            state["last_question"] = {"text": msg, "dimension": "closure", "id": "closure_summary"}
            state["question_source"] = "system"
            return state

        # If model tries to ask about a done dimension, override focus AND override the question.
        if _dimension_done(state, focus_dim):
            focus_dim = _pick_focus_dimension(state)
            assistant_message = _fallback(focus_dim)

        # Anti-loop: ensure non-repeat
        assistant_message = _force_nonrepeat_question(state, assistant_message, focus_dim)

        # Persist question tracking
        # Final guard: never set focus to a completed dimension.
        if _dimension_done(state, focus_dim):
            focus_dim = _pick_focus_dimension(state)
            assistant_message = _fallback(focus_dim)
        state["focus_dimension"] = focus_dim
        state["question_source"] = llm.get("question_source") or "llm"
        state["used_fallback"] = False  # successful llm turn resets this
        qid = llm.get("question_id") or f"q_{focus_dim}_{len(state['turns'])}"
        state["last_question"] = {"text": assistant_message, "dimension": focus_dim, "id": qid}
        state["asked_questions"].append(_norm_q(assistant_message))

        _append_turn(
            state,
            "assistant",
            assistant_message,
            meta={
                "source": state["question_source"],
                "focus_dimension": focus_dim,
                "question_id": qid,
            },
        )
        return state

    except Exception as e:
        # If the model fails but the diagnostic is already complete, do NOT ask fallbacks.
        if _all_dimensions_done(state):
            state["closure_stage"] = "awaiting_corrections"
            msg = _format_closure_message(state)
            _append_turn(state, "assistant", msg, meta={"source": "system", "focus_dimension": "closure"})
            state["focus_dimension"] = "closure"
            state["last_question"] = {"text": msg, "dimension": "closure", "id": "closure_summary"}
            state["question_source"] = "system"
            return state

        fb = _fallback_next(state, str(e))
        dim = fb["focus_dimension"]
        q = _force_nonrepeat_question(state, fb["assistant_message"], dim)

        state["focus_dimension"] = dim
        state["question_source"] = fb["question_source"]
        state["last_question"] = {"text": q, "dimension": dim, "id": fb["question_id"]}
        state["asked_questions"].append(_norm_q(q))

        _append_turn(
            state,
            "assistant",
            q,
            meta={
                "source": fb["question_source"],
                "focus_dimension": dim,
                "question_id": fb["question_id"],
            },
        )
        return state


def record_closure_response(state: Dict[str, Any], correction_text: str) -> Dict[str, Any]:
    state["closure_corrections"].append({"ts": int(time.time()), "text": correction_text})
    # Also append into turns so the alignment generator can see it
    _append_turn(state, "user", f"[Correction / additional detail]\n{correction_text}")
    return state


def _derive_learning_implications(state: Dict[str, Any]) -> List[str]:
    """Consultant-derived learning implications (no solution-mode questioning).

    We infer likely capability areas from the diagnosed performance gaps and root causes.
    This is intentionally conservative and phrased as capability focus areas (not programme design).
    """
    text_blob = " ".join(
        (state.get("facts", {}).get("performance_gaps", []) or [])
        + (state.get("facts", {}).get("root_causes", []) or [])
        + (state.get("facts", {}).get("business_problem", []) or [])
    ).lower()

    suggestions: List[str] = []

    def add(item: str):
        if item and item not in suggestions:
            suggestions.append(item)

    # Heuristic signals → capability areas
    if any(k in text_blob for k in ["value", "articulat", "position", "reframe", "context", "tailor", "adapt pitch", "adjust"]):
        add("Translate product capabilities into customer-specific value (reframing and positioning).")
        add("Tailor sales conversations to different customer contexts (avoid script-only pitching).")

    if any(k in text_blob for k in ["discover", "diagnos", "customer business", "problems", "needs", "question", "listen"]):
        add("Consultative discovery: asking questions to understand the customer’s business and problems.")
        add("Active listening and probing to surface and validate customer needs.")

    if any(k in text_blob for k in ["prepare", "preparation", "plan", "research"]):
        add("Structured meeting preparation: clarifying customer intent, hypotheses, and desired outcomes.")

    if any(k in text_blob for k in ["objection", "challeng", "pushback", "why do you keep talking"]):
        add("Handling challenge and objection: respond to pushback by linking back to customer value.")

    # Generic fallback
    if not suggestions:
        suggestions = [
            "Clarify and communicate customer value in sales conversations.",
            "Adapt approach during client interactions based on customer context.",
        ]

    return suggestions[:5]


def _derive_learning_indicators(state: Dict[str, Any]) -> List[str]:
    """Derive behavioural indicators (what 'good' looks like) from evidence.

    These are used for the consultant-facing Summary & Alignment page. They are
    intentionally generic-but-useful (no programme design).
    """
    text_blob = " ".join(
        (state.get("facts", {}).get("performance_gaps", []) or [])
        + (state.get("facts", {}).get("root_causes", []) or [])
        + (state.get("facts", {}).get("business_problem", []) or [])
    ).lower()

    indicators: List[str] = []

    def add(item: str):
        if item and item not in indicators:
            indicators.append(item)

    # Discovery / consultative sales
    if any(k in text_blob for k in ["discover", "question", "listen", "needs", "diagnos"]):
        add("Reps ask purposeful discovery questions before presenting a solution.")
        add("Reps reflect back the customer problem and confirm understanding before pitching.")

    # Value articulation / tailoring
    if any(k in text_blob for k in ["value", "articulat", "tailor", "adapt", "context", "position"]):
        add("Reps translate features into customer outcomes (value framed in the customer's language).")
        add("Pitch is adapted to stakeholder priorities rather than delivered as a fixed script.")

    # Preparation
    if any(k in text_blob for k in ["prepare", "preparation", "plan", "research"]):
        add("Each call has a simple pre-call plan (hypothesis, desired outcome, next step).")

    # Objection handling
    if any(k in text_blob for k in ["objection", "pushback", "challeng"]):
        add("When challenged, reps link back to customer value rather than reverting to product detail.")

    if not indicators:
        indicators = [
            "Reps demonstrate a consistent customer-focused conversation structure.",
            "Sales conversations adapt based on customer context and decision drivers.",
        ]

    return indicators[:6]


def build_consultant_insights(state: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Create consultant-style narrative summaries for each diagnostic dimension.

    This powers the Summary & Alignment page. It does NOT replace the underlying
    evidence used to generate the final JSON; it interprets it.
    """
    facts = state.get("facts", {}) or {}

    def _clean_fact(s: str) -> str:
        t = str(s).strip()
        if t.lower().startswith("[from message]"):
            t = t[len("[from message]") :].strip(" :\t")
        return t

    def _all_facts(dim: str) -> List[str]:
        return [_clean_fact(x) for x in (facts.get(dim, []) or []) if _clean_fact(x)]

    def _collect(dims: List[str]) -> List[str]:
        out: List[str] = []
        for d in dims:
            out.extend(_all_facts(d))
        # de-dup while preserving order
        seen = set()
        deduped: List[str] = []
        for x in out:
            nx = _norm_q(x)
            if nx and nx not in seen:
                seen.add(nx)
                deduped.append(x)
        return deduped

    # ------------------------------------------------------------------
    # v57.3: Signal-driven synopses (no evidence text is used verbatim).
    # We extract lightweight "signals" (numbers, themes, constraints) from
    # the evidence, then write fresh synopses from those signals.
    # This prevents quote-like summaries and mid-sentence truncation.
    # ------------------------------------------------------------------

    ALL_TEXT = "\n".join(
        _collect(
            [
                "business_problem",
                "business_impact",
                "target_audience",
                "performance_gaps",
                "root_causes",
                "constraints",
                "non_learning_contributors",
            ]
        )
    )
    low_all = ALL_TEXT.lower()

    def _extract_first_pct(text: str) -> Optional[int]:
        # Matches "20%" or "20 percent"
        m = re.search(r"\b(\d{1,3})\s*(%|percent)\b", text, flags=re.IGNORECASE)
        if not m:
            return None
        try:
            return int(m.group(1))
        except Exception:
            return None

    def _extract_team_size(text: str) -> Optional[int]:
        # Common phrases: "50 sales reps", "team of 50", "50 people"
        m = re.search(r"\bteam of\s+(\d{1,4})\b", text, flags=re.IGNORECASE)
        if m:
            return int(m.group(1))
        m = re.search(r"\b(\d{1,4})\s+(sales\s+reps|reps|sales\s+people|people|sellers)\b", text, flags=re.IGNORECASE)
        if m:
            return int(m.group(1))
        return None

    def _extract_countries(text: str) -> Optional[int]:
        m = re.search(r"\b(\d{1,3})\s+countries\b", text, flags=re.IGNORECASE)
        if m:
            return int(m.group(1))
        return None

    def _extract_conversion_pair(text: str) -> Dict[str, Optional[int]]:
        # e.g. "conversion rate is 10% should be 30%"
        out = {"current": None, "target": None}
        m = re.search(
            r"conversion\s+rate[^\d]*(\d{1,3})\s*%[^\d]*(?:should|target|aim)[^\d]*(\d{1,3})\s*%",
            text,
            flags=re.IGNORECASE,
        )
        if m:
            out["current"] = int(m.group(1))
            out["target"] = int(m.group(2))
            return out
        return out

    signals: Dict[str, Any] = {
        "revenue_shortfall_pct": _extract_first_pct(low_all) if "short" in low_all or "miss" in low_all else None,
        "conversion": _extract_conversion_pair(ALL_TEXT),
        "team_size": _extract_team_size(ALL_TEXT),
        "countries": _extract_countries(ALL_TEXT),
        "mentions_morale": any(k in low_all for k in ["morale", "stress", "pressure", "confidence"]),
        "mentions_commission": "commission" in low_all,
        "mentions_job_risk": any(k in low_all for k in ["job", "jobs", "redund", "risk"]),
        "gap_value_articulation": any(k in low_all for k in ["value", "articul", "position", "outcome"]),
        "gap_discovery": any(k in low_all for k in ["discovery", "question", "ask", "listen"]),
        "gap_adaptation": any(k in low_all for k in ["adapt", "tailor", "context", "script", "standard pitch"]),
        "gap_preparation": any(k in low_all for k in ["prepare", "preparation", "plan", "research"]),
        "constraint_time": any(k in low_all for k in ["time", "bandwidth", "capacity"]),
        "constraint_span": any(k in low_all for k in ["direct reports", "span", "50 direct"]),
        "constraint_global": any(k in low_all for k in ["glob", "countries", "distributed", "time zones"]),
        "nonlearning_tools": any(k in low_all for k in ["crm", "tools", "process", "system"]),
        "nonlearning_incentives": any(k in low_all for k in ["incent", "commission", "territ", "quota"]),
    }

    # -------------------------- Fresh synopses --------------------------
    # Business Problem (outcome + likely driver)
    bp_parts: List[str] = []
    conv = signals["conversion"]
    if conv.get("current") and conv.get("target"):
        bp_parts.append(
            f"You are operating with a low conversion rate (around {conv['current']}%) relative to the desired level (around {conv['target']}%)."
        )
    elif signals.get("revenue_shortfall_pct"):
        bp_parts.append(
            f"You are experiencing a material performance shortfall (around {signals['revenue_shortfall_pct']}%) against the required commercial outcome."
        )
    else:
        bp_parts.append("You are experiencing a material performance shortfall against the required commercial outcome.")

    drivers: List[str] = []
    if signals["gap_value_articulation"]:
        drivers.append("inconsistent value articulation")
    if signals["gap_discovery"]:
        drivers.append("insufficient discovery to understand customer context")
    if signals["gap_adaptation"]:
        drivers.append("limited ability to adapt the pitch when challenged")
    if drivers:
        # Light causal language, neutral tone
        bp_parts.append("This appears to be driven by " + ", ".join(drivers[:3]) + ".")

    business_problem_syn = " ".join(bp_parts).strip()

    business_problem_insight = (
        "In our experience, this pattern is common when teams are operating with a product-led script rather than a customer-led conversation. "
        "When confidence and shared practice are still forming, individuals revert to familiar messaging instead of adapting to customer context."
    )

    business_problem_reassure = (
        "This is solvable: once expectations, a repeatable conversation structure, and coaching routines are in place, performance typically improves quickly."
    )

    # Business Impact (consequences)
    bi_bits: List[str] = []
    if signals["mentions_commission"]:
        bi_bits.append("The shortfall is affecting commission and perceived earnings potential.")
    if signals["mentions_morale"]:
        bi_bits.append("It is also creating pressure on confidence and morale, which can further depress performance.")
    if signals["mentions_job_risk"]:
        bi_bits.append("There is also perceived organisational risk if performance does not recover.")
    impact_syn = " ".join(bi_bits).strip() or "The shortfall is creating pressure on confidence, morale, and organisational risk if performance does not recover."
    impact_insight = (
        "When targets are consistently missed, the secondary effects (stress, reduced confidence, and short-term firefighting) can further depress performance. "
        "Stabilising the core performance behaviours often helps the broader environment recover."
    )

    # Target Audience (who is affected + implications)
    ta_bits: List[str] = []
    if signals.get("team_size"):
        ta_bits.append(f"The primary audience is a sales population of roughly {signals['team_size']} people.")
    else:
        ta_bits.append("The primary audience is the sales population responsible for delivering the required commercial outcome.")
    if signals.get("countries"):
        ta_bits.append(f"The group is distributed across roughly {signals['countries']} countries, which creates variability in context and support.")
    elif signals["constraint_global"]:
        ta_bits.append("The group is geographically distributed, which creates variability in context and support.")
    # Tenure/experience variability is often present in your evidence; keep it neutral.
    ta_bits.append("There is meaningful variation in tenure and confidence, which affects how consistently the desired behaviours can be applied.")
    ta_syn = " ".join(ta_bits).strip()
    ta_insight = (
        "Audience variability (tenure, confidence, role expectations) matters: newer sellers often need structure and examples, while experienced sellers need targeted feedback and refinement."
    )

    # Performance Gaps (observable behaviours)
    pg_behaviours: List[str] = []
    if signals["gap_preparation"]:
        pg_behaviours.append("pre-call preparation is inconsistent")
    if signals["gap_discovery"]:
        pg_behaviours.append("discovery is not consistently used to understand customer needs")
    if signals["gap_value_articulation"]:
        pg_behaviours.append("value is not consistently articulated in the customer's terms")
    if signals["gap_adaptation"]:
        pg_behaviours.append("sellers revert to a standard script when challenged")
    if pg_behaviours:
        pg_syn = "The evidence suggests several observable gaps: " + ", ".join(pg_behaviours[:4]) + "."
    else:
        pg_syn = "The evidence suggests observable gaps in preparation, discovery, and adapting the sales conversation to customer context."
    pg_insight = (
        "Performance gaps are most actionable when translated into observable behaviours (what people do differently in calls, preparation, and follow-up) rather than generic capability labels."
    )

    # Root Causes (why behaviours are happening)
    rc_causes: List[str] = []
    if signals["gap_value_articulation"]:
        rc_causes.append("limited shared understanding of customer value")
    if signals["gap_adaptation"]:
        rc_causes.append("insufficient practice and feedback on adapting messaging")
    if signals["constraint_time"] or signals["constraint_span"]:
        rc_causes.append("limited coaching bandwidth to reinforce behaviours")
    if rc_causes:
        rc_syn = "This appears to be driven by " + ", ".join(rc_causes[:3]) + "."
    else:
        rc_syn = "Likely contributors include incomplete understanding of customer value, limited practice in adapting pitches, and unclear coaching expectations."
    rc_insight = (
        "Root causes typically cluster into three buckets: capability (know-how), environment (systems/process/incentives), and expectation/coaching (what is reinforced day to day)."
    )

    # Constraints
    co_bits: List[str] = []
    if signals["constraint_time"]:
        co_bits.append("Time and bandwidth constraints will limit what can be done through heavy facilitation.")
    if signals["constraint_span"]:
        co_bits.append("Span of control (e.g., high number of direct reports) reduces the feasibility of intensive 1:1 coaching.")
    if signals["constraint_global"]:
        co_bits.append("Geographical distribution will require approaches that work across time zones and local contexts.")
    co_syn = " ".join(co_bits).strip() or "Constraints around time, geography, and manager bandwidth will shape what is feasible."
    co_insight = (
        "Constraints are important design inputs: if manager time is limited, solutions must rely on simple routines and job-embedded practice rather than heavy facilitation."
    )

    # Non-learning contributors (classification + boundary)
    nl_bits: List[str] = []
    if signals["constraint_time"] or signals["constraint_span"]:
        nl_bits.append("A key non-learning contributor is limited coaching capacity (time/span of control).")
    if signals["nonlearning_tools"]:
        nl_bits.append("Tools/process constraints may also be contributing and would need addressing in parallel.")
    if signals["nonlearning_incentives"]:
        nl_bits.append("Incentives/targets may be shaping behaviours; training alone is unlikely to resolve this if misaligned.")
    if nl_bits:
        nl_syn = " ".join(nl_bits)
    else:
        nl_syn = "No confirmed non-learning contributors were captured yet."

    nl_insight = (
        "Non-learning contributors are those that training alone will not fix (e.g., time/bandwidth, tools/processes, incentives, lead quality). "
        "Where these are present, they should be addressed in parallel so learning is not used to compensate for structural issues."
    )

    # Learning suitability (consultant view)
    capability_areas = _derive_learning_implications(state)
    indicators = _derive_learning_indicators(state)

    ls_syn = "Based on the evidence, training is most likely to help by strengthening a small number of repeatable sales behaviours and capability areas."
    ls_insight = (
        "We recommend focusing on capability areas that directly change what happens in real sales conversations: discovery, value articulation, and adapting messaging to customer context."
    )

    out: Dict[str, Dict[str, Any]] = {
        "business_problem": {
            "synopsis": business_problem_syn,
            "insight": business_problem_insight,
            "reassurance": business_problem_reassure,
        },
        "business_impact": {
            "synopsis": impact_syn,
            "insight": impact_insight,
        },
        "target_audience": {
            "synopsis": ta_syn,
            "insight": ta_insight,
        },
        "performance_gaps": {
            "synopsis": pg_syn,
            "insight": pg_insight,
        },
        "root_causes": {
            "synopsis": rc_syn,
            "insight": rc_insight,
        },
        "constraints": {
            "synopsis": co_syn,
            "insight": co_insight,
        },
        "non_learning_contributors": {
            "synopsis": nl_syn,
            "insight": nl_insight,
        },
        "learning_suitability": {
            "synopsis": ls_syn,
            "insight": ls_insight,
            "capability_areas": capability_areas,
            "behavioural_indicators": indicators,
        },
    }

    return out

def build_alignment_summary(state: Dict[str, Any]) -> Dict[str, Any]:
    """    Creates a clean, de-duplicated alignment summary for the "Summary & Alignment" page.

    Returns a dict that supports BOTH:
      - template access by dimension key: summary["business_problem"] -> [..]
      - output building via summary["sections"] -> [(title, [..]), ...]
    """

    def _strip_prefix(s: str) -> str:
        """Facts are sometimes stored with a provenance prefix like '[From message]'.
        Keep the content but drop the prefix for display/output cleanliness.
        """
        if not isinstance(s, str):
            return ""
        t = s.strip()
        if t.lower().startswith("[from message]"):
            t = t[len("[from message]") :].strip(" :\t")
        return t

    def uniq(lst: List[str]) -> List[str]:
        out: List[str] = []
        seen = set()
        for x in lst or []:
            sx = _strip_prefix(x)
            nx = _norm_q(sx)
            if nx and nx not in seen:
                seen.add(nx)
                out.append(sx)
        return out

    facts = state.get("facts") or {}
    by_dim: Dict[str, List[str]] = {}

    for d in DIM_ORDER:
        by_dim[d] = uniq(facts.get(d, []))

    # Learning suitability is consultant-derived (inferred from evidence)
    by_dim["learning_suitability"] = _derive_learning_implications(state)

    # Helpful placeholders for sections that are often missing
    if not by_dim.get("constraints"):
        by_dim["constraints"] = [
            "Unclear: constraints not specified yet (time, geography, workload, tools, approvals)."
        ]

    if not by_dim.get("non_learning_contributors"):
        by_dim["non_learning_contributors"] = [
            "Optional/unclear: no confirmed non-learning contributors captured yet."
        ]

    # Mark missing core sections explicitly (so the user sees what’s incomplete)
    for d in REQUIRED_DIMS:
        if not by_dim.get(d):
            by_dim[d] = ["(not yet confirmed)"]

    sections = [
        ("PRIMARY BUSINESS PROBLEM", by_dim["business_problem"]),
        ("BUSINESS IMPACT", by_dim["business_impact"]),
        ("TARGET AUDIENCE", by_dim["target_audience"]),
        ("PERFORMANCE GAPS", by_dim["performance_gaps"]),
        ("LEARNING-RELATED ROOT CAUSES", by_dim["root_causes"]),
        ("LEARNING IMPLICATIONS (CONSULTANT VIEW)", by_dim["learning_suitability"]),
        ("CONSTRAINTS", by_dim["constraints"]),
        (
            "NON-LEARNING CONTRIBUTORS IDENTIFIED (NOT ADDRESSED BY THIS PROGRAMME)",
            by_dim["non_learning_contributors"],
        ),
    ]

    # Return a single object usable by both templates and final output generator
    out: Dict[str, Any] = dict(by_dim)
    out["sections"] = sections
    return out



def generate_final_json(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Generates the final requirement JSON payload (used on output page).
    """
    summary = build_alignment_summary(state)

    def section_to_list(title: str) -> List[str]:
        for t, items in summary["sections"]:
            if t == title:
                return items
        return []

    return {
        "session_id": state.get("session_id"),
        "generated_at": int(time.time()),
        "diagnostic": {
            "primary_business_problem": section_to_list("PRIMARY BUSINESS PROBLEM"),
            "business_impact": section_to_list("BUSINESS IMPACT"),
            "target_audience": section_to_list("TARGET AUDIENCE"),
            "performance_gaps": section_to_list("PERFORMANCE GAPS"),
            "learning_related_root_causes": section_to_list("LEARNING-RELATED ROOT CAUSES"),
            "learning_suitability": section_to_list("LEARNING IMPLICATIONS (CONSULTANT VIEW)"),
            "constraints": section_to_list("CONSTRAINTS"),
            "non_learning_contributors_identified": section_to_list("NON-LEARNING CONTRIBUTORS IDENTIFIED (NOT ADDRESSED BY THIS PROGRAMME)"),
        },
        "confidence": state.get("confidence", {}),
        "status": state.get("status", {}),
        "closure_corrections": state.get("closure_corrections", []),
        "notes": {
            "no_solution_mode_questions": True,
            "closure_invitation": "Anything I’ve missed?",
        },
    }


# Backwards compatibility aliases (prevents import errors when app.py changes)
def build_diagnostic_summary(state: Dict[str, Any]) -> Dict[str, Any]:
    return build_alignment_summary(state)


# -----------------------------
# Persistence
# -----------------------------

def _session_path(sessions_dir: str, sid: str) -> str:
    return os.path.join(sessions_dir, f"{sid}.json")


def save_state(sessions_dir: str, sid: str, state: Dict[str, Any]) -> None:
    path = _session_path(sessions_dir, sid)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def load_state(sessions_dir: str, sid: str) -> Optional[Dict[str, Any]]:
    path = _session_path(sessions_dir, sid)
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None
