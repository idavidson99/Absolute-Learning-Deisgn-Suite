import os
import uuid
import html
import re
import json
import time
from pathlib import Path

from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    make_response,
    send_file,
    jsonify,
)

# ------------------------------
# Requirements Discovery imports
# ------------------------------
from requirements_logic import (
    DIM_ORDER,
    DIM_LABELS,
    init_state,
    ensure_opening_message,
    handle_user_turn,
    build_alignment_summary,
    build_consultant_insights,
    generate_final_json,
    record_closure_response,
    load_state,
    save_state,
)

# ------------------------------
# Learning Designer imports
# ------------------------------
from program_logic import (
    Intake,
    build_program,
    build_program_from_selection,
    list_modules_for_audience,
    ensure_module_previews,
    render_program_map,
    export_powerpoint_16x9,
)


app = Flask(__name__)
app.config["TEMPLATES_AUTO_RELOAD"] = True


# ----------
# Paths
# ----------

APP_DIR = Path(__file__).resolve().parent

SESSIONS_DIR = APP_DIR / "sessions"
SESSIONS_DIR.mkdir(exist_ok=True)

STATIC_DIR = APP_DIR / "static"
STATIC_DIR.mkdir(exist_ok=True)

# Learning Designer persistence
DESIGNER_STATE_DIR = STATIC_DIR / "designer"
DESIGNER_STATE_DIR.mkdir(exist_ok=True)

LAST_INTAKE_PATH = DESIGNER_STATE_DIR / "last_intake.json"
LAST_PROGRAM_PATH = DESIGNER_STATE_DIR / "last_program.json"
LAST_REQUIREMENTS_JSON_PATH = DESIGNER_STATE_DIR / "last_requirements.json"

PROGRAM_PNG_PATH = DESIGNER_STATE_DIR / "program_map.png"
PROGRAM_PPTX_PATH = DESIGNER_STATE_DIR / "learner_journey.pptx"

MODULE_CATALOGUE_PATH = APP_DIR / "module_catalogue.json"
PORTFOLIO_PDF_PATH = APP_DIR / "portfolio.pdf"  # optional; safe if missing


# ----------------------------
# Test Harness (developer tool)
# ----------------------------

SCENARIOS_DIR = APP_DIR / "test_scenarios"
SCENARIOS_DIR.mkdir(exist_ok=True)


def _normalize_state_for_views(state: dict) -> dict:
    """Ensure required keys exist so templates never crash."""

    state.setdefault("turns", [])
    state.setdefault("facts", {})
    state.setdefault("confidence", {})
    state.setdefault("status", {})
    for d in DIM_ORDER:
        state["facts"].setdefault(d, [])
        state["confidence"].setdefault(d, 0)
        state["status"].setdefault(d, "not_started")

    # Debug-ish keys used by templates
    state.setdefault("errors", 0)
    state.setdefault("used_fallback", False)
    state.setdefault("llm_ok", True)
    state.setdefault("last_error", "")
    state.setdefault("question_source", "")
    state.setdefault("closure_stage", "")
    state.setdefault("closure_corrections", [])
    state.setdefault("final_json", None)
    return state


def _deep_merge(base: dict, overlay: dict) -> dict:
    for k, v in (overlay or {}).items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_merge(base[k], v)
        else:
            base[k] = v
    return base


# ------------------------------
# Small utilities
# ------------------------------


def _safe_int(value, default):
    try:
        return int(value)
    except Exception:
        return default


def _read_json(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def _write_json(path: Path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def render_text_to_html(text: str) -> str:
    """Render a tiny subset of markdown for chat bubbles.

    - Preserves line breaks
    - Converts **bold** to <strong>
    """

    text = text or ""
    esc = html.escape(text)
    esc = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", esc)
    esc = esc.replace("\n", "<br>")
    return esc


def build_view_state(state: dict) -> dict:
    """Create a template-friendly view-model for Requirements pages."""

    state = state or {}
    view_state = dict(state)

    view_state["debug"] = {
        "question_source": state.get("question_source"),
        "llm_ok": state.get("llm_ok"),
        "errors": state.get("errors", []),
        "last_error": state.get("last_error"),
        "used_fallback": bool(state.get("used_fallback")),
    }

    view_state["dimensions_order"] = list(DIM_ORDER)
    dimensions = {}
    for d in DIM_ORDER:
        facts = (state.get("facts") or {}).get(d, []) or []
        status = (state.get("status") or {}).get(d, "not_started")
        confidence = (state.get("confidence") or {}).get(d, 0)
        percent = 100 if status == "done" else max(0, min(100, int(confidence or 0)))
        latest_fact = facts[-1] if facts else ""
        dimensions[d] = {
            "label": DIM_LABELS.get(d, d.replace("_", " ").title()),
            "status": status,
            "facts": facts,
            "percent": percent,
            "latest_fact": latest_fact,
        }
    view_state["dimensions"] = dimensions
    return view_state


def _requirements_json_to_designer_fields(req_payload: dict) -> tuple[str, str, str]:
    """Map requirements JSON -> (target_kpi, business_problem, refinement_notes)."""

    req_payload = req_payload or {}
    insights = req_payload.get("insights") or {}
    facts = req_payload.get("facts") or {}

    # KPI
    kpi = ""
    # Prefer explicit impact / metrics from evidence
    impact = " ".join((facts.get("business_impact") or [])[:4])
    if re.search(r"\b\d+\b", impact):
        kpi = "Improve the primary business metric(s) described (e.g., conversion, revenue attainment)."
    else:
        kpi = "Improve on-the-job performance against the stated business objective."

    # Business problem briefing (use consultant synopses if available)
    def _syn(dim):
        block = insights.get(dim) or {}
        return (block.get("synopsis") or "").strip()

    parts = []
    for dim, title in [
        ("business_problem", "Business problem"),
        ("business_impact", "Business impact"),
        ("performance_gaps", "Performance gaps"),
        ("root_causes", "Root causes"),
        ("constraints", "Constraints"),
        ("target_audience", "Target audience"),
        ("non_learning_contributors", "Non-learning contributors (out of scope)"),
    ]:
        s = _syn(dim)
        if s:
            parts.append(f"{title}: {s}")

    if not parts:
        # Fallback: use top-level evidence
        for dim in ["business_problem", "business_impact", "performance_gaps"]:
            ev = (facts.get(dim) or [])[:2]
            if ev:
                parts.append(f"{dim.replace('_',' ').title()}: {' '.join(ev)}")

    business_problem = "\n\n".join(parts).strip() or "Business challenge supplied via requirements JSON."

    # Refinement notes: learning suitability capability areas / indicators if present
    ls = insights.get("learning_suitability") or {}
    cap = ls.get("capability_areas") or []
    ind = ls.get("behavioural_indicators") or []
    notes_parts = []
    if cap:
        notes_parts.append("Trainable capability areas:\n- " + "\n- ".join(cap))
    if ind:
        notes_parts.append("Behavioural indicators:\n- " + "\n- ".join(ind))
    refinement_notes = "\n\n".join(notes_parts).strip()

    return kpi, business_problem, refinement_notes


def _infer_designer_defaults_from_requirements(req_payload: dict) -> dict:
    """Best-effort inference of designer defaults (audience, headcount) from Requirements JSON."""
    req_payload = req_payload or {}
    insights = req_payload.get("insights") or {}
    facts = req_payload.get("facts") or {}

    # Pull any text we can search.
    ta = (insights.get("target_audience") or {}).get("synopsis") or ""
    ta2 = " ".join((facts.get("target_audience") or [])[:6])
    blob = f"{ta}\n{ta2}".lower()

    # Audience tag for catalogue filtering.
    audience = "leaders"
    if any(w in blob for w in ["sales", "seller", "sellers", "rep", "reps", "account executive", "ae"]):
        audience = "sales"
    elif any(w in blob for w in ["commercial", "commercial leaders"]):
        audience = "commercial_leaders"
    elif any(w in blob for w in ["all employees", "everyone", "entire org", "whole organisation", "whole organization"]):
        audience = "all"

    # Headcount: pick the largest plausible number referenced near "sales"/"people".
    headcount = None
    for m in re.finditer(r"\b(\d{1,4})\b", blob):
        n = int(m.group(1))
        if 1 <= n <= 5000:
            # Heuristic: if the blob contains "sales" treat it as likely cohort population.
            if headcount is None or n > headcount:
                headcount = n

    return {
        "audience": audience,
        "headcount": headcount,
    }


# ------------------------------
# Landing
# ------------------------------


@app.get("/")
def landing():
    return render_template("landing.html")


# ------------------------------
# Requirements routes
# ------------------------------


@app.route("/requirements/chat", methods=["GET", "POST"])
def requirements_chat():
    sid = request.args.get("sid")
    if not sid:
        sid = str(uuid.uuid4())
        return redirect(url_for("requirements_chat", sid=sid))

    state = load_state(str(SESSIONS_DIR), sid) or init_state(sid)
    state = ensure_opening_message(state)

    if request.method == "POST":
        user_text = (request.form.get("user_text") or "").strip()
        if user_text:
            state = handle_user_turn(state, user_text)
            save_state(str(SESSIONS_DIR), sid, state)
        return redirect(url_for("requirements_chat", sid=sid))

    save_state(str(SESSIONS_DIR), sid, state)

    view_state = build_view_state(state)
    summary = build_alignment_summary(state)
    render_turns = [{**t, "html": render_text_to_html(t.get("text", ""))} for t in (state.get("turns") or [])]

    return render_template(
        "requirements_chat.html",
        session_id=sid,
        state=state,
        render_turns=render_turns,
        view_state=view_state,
        summary=summary,
    )


@app.route("/requirements/align", methods=["GET", "POST"])
def align():
    sid = request.args.get("sid")
    if not sid:
        return redirect(url_for("requirements_chat"))

    state = load_state(str(SESSIONS_DIR), sid) or init_state(sid)
    summary = build_alignment_summary(state)
    insights = build_consultant_insights(state)
    view_state = build_view_state(state)

    if request.method == "POST":
        action = request.form.get("action")

        if action == "send_correction":
            correction = (request.form.get("correction_text") or "").strip()
            if correction:
                state = record_closure_response(state, correction)
                save_state(str(SESSIONS_DIR), sid, state)
            return redirect(url_for("align", sid=sid))

        if action == "confirm_generate":
            final_json = generate_final_json(state)
            state["final_json"] = final_json
            save_state(str(SESSIONS_DIR), sid, state)
            return redirect(url_for("output", sid=sid))

    return render_template(
        "requirements_align.html",
        session_id=sid,
        state=view_state,
        view_state=view_state,
        summary=summary,
        insights=insights,
    )


@app.get("/requirements/output")
def output():
    sid = request.args.get("sid")
    if not sid:
        return redirect(url_for("requirements_chat"))

    state = load_state(str(SESSIONS_DIR), sid) or init_state(sid)
    final_json = state.get("final_json") or generate_final_json(state)
    render_turns = [{**t, "html": render_text_to_html(t.get("text", ""))} for t in (state.get("turns") or [])]
    return render_template(
        "requirements_output.html",
        session_id=sid,
        state=state,
        render_turns=render_turns,
        final_json=final_json,
    )


@app.get("/requirements/export-summary")
def export_summary():
    sid = request.args.get("sid")
    if not sid:
        return redirect(url_for("requirements_chat"))

    raw_state = load_state(str(SESSIONS_DIR), sid) or init_state(sid)
    summary = build_alignment_summary(raw_state)
    insights = build_consultant_insights(raw_state)

    payload = {
        "session_id": sid,
        "generated_at": None,
        "insights": insights,
        "evidence": {d: summary.get(d, []) for d in DIM_ORDER},
        "facts": (raw_state.get("facts") or {}),
        "status": (raw_state.get("status") or {}),
        "confidence": (raw_state.get("confidence") or {}),
        "turn_count": len(raw_state.get("turns") or []),
    }

    data = json.dumps(payload, indent=2, ensure_ascii=False)
    resp = make_response(data)
    resp.headers["Content-Type"] = "application/json; charset=utf-8"
    resp.headers["Content-Disposition"] = f"attachment; filename=summary_{sid}.json"
    return resp


@app.get("/requirements/proceed-to-designer")
def proceed_to_designer():
    """Save the current Requirements summary payload as the 'last requirements' JSON
    for the Learning Designer, then redirect to Designer intake.

    This removes the need for users to download/upload JSON between modules.
    """

    sid = request.args.get("sid")
    if not sid:
        return redirect(url_for("designer_intake"))

    raw_state = load_state(str(SESSIONS_DIR), sid) or init_state(sid)
    summary = build_alignment_summary(raw_state)
    insights = build_consultant_insights(raw_state)

    payload = {
        "session_id": sid,
        "generated_at": None,
        "insights": insights,
        "evidence": {d: summary.get(d, []) for d in DIM_ORDER},
        "facts": (raw_state.get("facts") or {}),
        "status": (raw_state.get("status") or {}),
        "confidence": (raw_state.get("confidence") or {}),
        "turn_count": len(raw_state.get("turns") or []),
    }

    try:
        _write_json(LAST_REQUIREMENTS_JSON_PATH, payload)
    except Exception:
        # Even if saving fails, still attempt to take user to the designer.
        pass

    # Auto-open the designer in Integrated mode without requiring user to load/upload JSON.
    return redirect(url_for("designer_intake", mode="integrated", auto="1"))


@app.get("/requirements/new")
def new_requirements_session():
    sid = str(uuid.uuid4())
    state = init_state(sid)
    save_state(str(SESSIONS_DIR), sid, state)
    return redirect(url_for("requirements_chat", sid=sid))


# ------------------------------
# Learning Designer routes
# ------------------------------


@app.get("/designer")
def designer_home():
    return redirect(url_for("designer_intake"))


@app.get("/designer/intake")
def designer_intake():
    last = _read_json(LAST_INTAKE_PATH, {})
    last_req = _read_json(LAST_REQUIREMENTS_JSON_PATH, None)

    # Mode & auto-prefill controls.
    requested_mode = (request.args.get("mode") or "").strip().lower()
    mode = requested_mode if requested_mode in {"manual", "integrated"} else ("integrated" if last_req else "manual")
    auto = (request.args.get("auto") or "").strip() == "1"

    mapped = None
    if last_req:
        try:
            mapped = _requirements_json_to_designer_fields(last_req)
        except Exception:
            mapped = None

    prefill = None
    if mode == "integrated" and last_req and mapped:
        # If we arrived from Requirements (auto=1) we want to prefill the top fields immediately.
        # We also prefill by default in integrated mode so users don't have to press another button.
        prefill = {
            "target_kpi": mapped[0],
            "business_problem": mapped[1],
            "refinement_notes": mapped[2],
        }

        # Also infer sensible defaults (audience/headcount) from the requirements
        # so programme design targets the right group by default.
        try:
            inferred = _infer_designer_defaults_from_requirements(last_req)
        except Exception:
            inferred = {}
        # Only override if user hasn't already created an intake.
        if not last:
            last = {}
        if inferred.get("audience") and not last.get("audience"):
            last["audience"] = inferred["audience"]
        if inferred.get("headcount") and (not last.get("headcount") or str(last.get("headcount")) == "400"):
            last["headcount"] = inferred["headcount"]

    hide_mode_panel = bool(auto and mode == "integrated" and last_req)

    return render_template(
        "designer/index.html",
        last=last,
        last_requirements=bool(last_req),
        mapped=mapped,
        mode=mode,
        prefill=prefill,
        hide_mode_panel=hide_mode_panel,
    )


@app.post("/designer/load-requirements")
def designer_load_requirements():
    f = request.files.get("requirements_json")
    if not f:
        return redirect(url_for("designer_intake"))
    try:
        payload = json.loads(f.read().decode("utf-8"))
        _write_json(LAST_REQUIREMENTS_JSON_PATH, payload)

        # Seed simple defaults so the designer form doesn't default to Leaders
        # when the requirements clearly describe a different cohort.
        try:
            inferred = _infer_designer_defaults_from_requirements(payload)
            existing = _read_json(LAST_INTAKE_PATH, {})
            if not existing:
                existing = {}
            changed = False
            if inferred.get("audience") and not existing.get("audience"):
                existing["audience"] = inferred["audience"]
                changed = True
            if inferred.get("headcount") and (not existing.get("headcount") or str(existing.get("headcount")) in {"", "0", "400"}):
                existing["headcount"] = inferred["headcount"]
                changed = True
            if changed:
                _write_json(LAST_INTAKE_PATH, existing)
        except Exception:
            pass
    except Exception:
        # swallow; keep UX simple
        return redirect(url_for("designer_intake"))
    # After loading, auto-open in integrated mode and prefill.
    return redirect(url_for("designer_intake", mode="integrated", auto="1"))


@app.post("/designer/generate")
def designer_generate():
    mode = (request.form.get("mode") or "manual").strip().lower()

    target_kpi = (request.form.get("target_kpi") or "").strip()
    business_problem = (request.form.get("business_problem") or "").strip()
    refinement_notes = (request.form.get("refinement_notes") or "").strip()

    # Pull remaining fields early so we can override defaults in Integrated mode.
    audience_val = (request.form.get("audience") or "leaders").strip()
    headcount_val = _safe_int(request.form.get("headcount"), 400)

    if mode == "integrated":
        req_payload = _read_json(LAST_REQUIREMENTS_JSON_PATH, None)
        if req_payload:
            kpi, bp, rn = _requirements_json_to_designer_fields(req_payload)
            target_kpi = target_kpi or kpi
            business_problem = business_problem or bp
            refinement_notes = refinement_notes or rn

            # If user left defaults, set audience/headcount inferred from requirements.
            try:
                inferred = _infer_designer_defaults_from_requirements(req_payload)
                if inferred.get("audience") and (audience_val in {"", "leaders"}):
                    audience_val = inferred["audience"]
                if inferred.get("headcount") and (headcount_val in {0, 400}):
                    headcount_val = int(inferred["headcount"])
            except Exception:
                pass

    if not business_problem or not target_kpi:
        last = request.form.to_dict(flat=True)
        return render_template(
            "designer/index.html",
            last=last,
            last_requirements=LAST_REQUIREMENTS_JSON_PATH.exists(),
            mapped=_requirements_json_to_designer_fields(_read_json(LAST_REQUIREMENTS_JSON_PATH, {}))
            if LAST_REQUIREMENTS_JSON_PATH.exists()
            else None,
            error="Business problem and KPI are required.",
        ), 200

    # Normalise to catalogue cohorts (the uploaded catalogue uses 'commercial'
    # as the sales cohort tag).
    if audience_val.strip().lower() == "sales":
        audience_val = "commercial"

    intake = Intake(
        target_kpi=target_kpi,
        business_problem=business_problem,
        go_live_date=(request.form.get("go_live_date") or "").strip() or "2026-02-01",
        time_horizon_days=_safe_int(request.form.get("time_horizon_days"), 90),
        headcount=headcount_val,
        cohort_size=_safe_int(request.form.get("cohort_size"), 12),
        regions=(request.form.get("regions") or "EUR,NAM,APA,LAM,IMEA").strip(),
        language=(request.form.get("language") or "English").strip(),
        modality=(request.form.get("modality") or "Virtual").strip(),
        tools=(request.form.get("tools") or "Teams").strip(),
        program_length_weeks=_safe_int(request.form.get("program_length_weeks"), 12),
        audience=audience_val,
        refinement_notes=refinement_notes,
    )

    program = build_program(intake, MODULE_CATALOGUE_PATH)
    render_program_map(program, PROGRAM_PNG_PATH)

    _write_json(LAST_INTAKE_PATH, intake.to_dict())
    _write_json(LAST_PROGRAM_PATH, program)
    return redirect(url_for("designer_result"))


@app.get("/designer/result")
def designer_result():
    intake = _read_json(LAST_INTAKE_PATH, None)
    program = _read_json(LAST_PROGRAM_PATH, None)
    if not intake or not program:
        return redirect(url_for("designer_intake"))

    # Best-effort previews (safe if pdf missing)
    try:
        if PORTFOLIO_PDF_PATH.exists():
            ensure_module_previews(MODULE_CATALOGUE_PATH, PORTFOLIO_PDF_PATH, DESIGNER_STATE_DIR / "module_previews")
    except Exception:
        pass

    audience = intake.get("audience", "leaders")
    available = []
    try:
        available = list_modules_for_audience(MODULE_CATALOGUE_PATH, audience)
    except Exception:
        available = []

    selected_ids = [m.get("id") for m in program.get("modules", []) if m.get("id")]
    available = [m for m in available if m.get("id") not in selected_ids]

    previews_dir = DESIGNER_STATE_DIR / "module_previews"
    module_previews = {}
    if previews_dir.exists():
        for p in previews_dir.glob("*.png"):
            module_previews[p.stem] = f"/static/designer/module_previews/{p.name}"

    return render_template(
        "designer/result.html",
        intake=intake,
        program=program,
        created=str(time.time_ns()),
        module_previews=module_previews,
        available_modules=available,
    )


@app.get("/designer/module/<module_id>")
def designer_module_details(module_id: str):
    try:
        catalogue = _read_json(MODULE_CATALOGUE_PATH, [])
        m = next((x for x in catalogue if x.get("id") == module_id), None)
    except Exception:
        m = None
    if not m:
        return jsonify({"error": "not_found"}), 404

    previews_dir = DESIGNER_STATE_DIR / "module_previews"
    preview_path = previews_dir / f"{module_id}.png"
    preview_url = f"/static/designer/module_previews/{module_id}.png" if preview_path.exists() else None

    return jsonify(
        {
            "id": m.get("id"),
            "title": m.get("title"),
            "learning_objectives": m.get("learning_objectives", []),
            "description": m.get("description", ""),
            "preview_url": preview_url,
        }
    )


@app.post("/designer/apply-selection")
def designer_apply_selection():
    intake = _read_json(LAST_INTAKE_PATH, None)
    if not intake:
        return redirect(url_for("designer_intake"))

    selected_ids = request.form.getlist("selected_ids[]") or request.form.getlist("selected_ids")
    circle_after_raw = request.form.getlist("circle_after[]") or request.form.getlist("circle_after")
    circle_after = [int(x) for x in circle_after_raw if str(x).isdigit()]

    if not selected_ids:
        current = _read_json(LAST_PROGRAM_PATH, {})
        selected_ids = [m.get("id") for m in current.get("modules", []) if m.get("id")]
        if not circle_after:
            circle_after = [int(x) for x in current.get("circles_after", []) if str(x).isdigit()]

    program = build_program_from_selection(
        intake_dict=intake,
        selected_module_ids=selected_ids,
        circle_after_steps=circle_after,
        module_catalogue_path=MODULE_CATALOGUE_PATH,
    )

    render_program_map(program, PROGRAM_PNG_PATH)
    _write_json(LAST_PROGRAM_PATH, program)
    return redirect(url_for("designer_result"))


@app.post("/designer/refine-with-gpt")
def designer_refine_with_gpt():
    intake = _read_json(LAST_INTAKE_PATH, None)
    program = _read_json(LAST_PROGRAM_PATH, None)
    if not intake or not program:
        return redirect(url_for("designer_intake"))

    note = (request.form.get("refine_notes") or "").strip()
    intake["refinement_notes"] = note

    updated = build_program(
        Intake.from_dict(intake),
        MODULE_CATALOGUE_PATH,
        existing_program=program,
    )

    render_program_map(updated, PROGRAM_PNG_PATH)
    _write_json(LAST_INTAKE_PATH, intake)
    _write_json(LAST_PROGRAM_PATH, updated)
    return redirect(url_for("designer_result"))


@app.get("/designer/download/png")
def designer_download_png():
    if not PROGRAM_PNG_PATH.exists():
        return redirect(url_for("designer_result"))
    return send_file(PROGRAM_PNG_PATH, as_attachment=True, download_name="learner_journey.png")


@app.get("/designer/download/pptx")
def designer_download_pptx():
    program = _read_json(LAST_PROGRAM_PATH, None)
    if not program:
        return redirect(url_for("designer_result"))
    export_powerpoint_16x9(program, PROGRAM_PNG_PATH, PROGRAM_PPTX_PATH)
    return send_file(PROGRAM_PPTX_PATH, as_attachment=True, download_name="learner_journey.pptx")


# Serve module preview images from /static/designer/module_previews
@app.get("/static/designer/module_previews/<path:filename>")
def designer_module_preview_file(filename: str):
    previews_dir = DESIGNER_STATE_DIR / "module_previews"
    return send_file(previews_dir / filename)


@app.route("/test-harness", methods=["GET", "POST"])
def test_harness():
    """Developer tool to load pre-canned scenarios quickly."""
    scenario_files = sorted([p.name for p in SCENARIOS_DIR.glob("*.json")])

    if request.method == "POST":
        scenario_name = (request.form.get("scenario") or "").strip()
        stage = (request.form.get("stage") or "chat").strip()

        if not scenario_name or scenario_name not in scenario_files:
            return render_template(
                "test_harness.html",
                session_id="test",
                active_page="test",
                scenarios=scenario_files,
                error="Please select a scenario.",
            )

        scenario_path = SCENARIOS_DIR / scenario_name
        overlay = json.loads(scenario_path.read_text(encoding="utf-8"))

        sid = str(uuid.uuid4())
        base_state = init_state(sid)
        base_state = _normalize_state_for_views(base_state)
        _deep_merge(base_state, overlay)
        base_state["session_id"] = sid
        save_state(str(SESSIONS_DIR), sid, base_state)

        if stage == "align":
            return redirect(url_for("align", sid=sid))
        if stage == "output":
            return redirect(url_for("output", sid=sid))
        return redirect(url_for("requirements_chat", sid=sid))

    return render_template(
        "test_harness.html",
        session_id="test",
        active_page="test",
        scenarios=scenario_files,
        error="",
    )


if __name__ == "__main__":
    print("Starting Combined Requirements + Learning Designer App…")
    print("OPENAI_API_KEY present:", bool(os.getenv("OPENAI_API_KEY")))
    app.run(debug=True)
