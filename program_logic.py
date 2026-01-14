from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# --- Optional GPT support (new OpenAI python SDK) ---
# We never hard-fail if OpenAI isn't installed or key isn't present.
try:
    from openai import OpenAI  # type: ignore
except Exception:  # pragma: no cover
    OpenAI = None  # type: ignore

# --- PDF preview rendering (PyMuPDF) ---
try:
    import fitz  # PyMuPDF
except Exception:  # pragma: no cover
    fitz = None  # type: ignore

# --- PowerPoint export (python-pptx) ---
try:
    from pptx import Presentation
    from pptx.util import Inches, Pt
except Exception:  # pragma: no cover
    Presentation = None  # type: ignore
    Inches = None  # type: ignore
    Pt = None  # type: ignore

# --- Image rendering (Pillow) ---
from PIL import Image, ImageDraw, ImageFont


EUR_PER_MODULE = 2000
EUR_PER_CIRCLE = 2000
DEFAULT_GAP_WEEKS = 3

# Lepaya-ish palette
NAVY = (26, 42, 66)
BG = (244, 246, 250)
CARD_BG = (255, 255, 255)
BORDER = (210, 218, 231)
TEXT = (30, 36, 48)
MUTED = (107, 114, 128)
ACCENT = (255, 77, 79)  # warm coral/red
LINE = (45, 56, 77)

CIRCLE_RING = (255, 77, 79)
CIRCLE_FILL = (255, 255, 255)


@dataclass
class Intake:
    target_kpi: str
    business_problem: str
    go_live_date: str = "2026-02-01"
    time_horizon_days: int = 90
    headcount: int = 400
    cohort_size: int = 12
    regions: str = "EUR,NAM,APA,LAM,IMEA"
    language: str = "English"
    modality: str = "Virtual"
    tools: str = "Teams"
    program_length_weeks: int = 12
    audience: str = "leaders"
    refinement_notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "target_kpi": self.target_kpi,
            "business_problem": self.business_problem,
            "go_live_date": self.go_live_date,
            "time_horizon_days": self.time_horizon_days,
            "headcount": self.headcount,
            "cohort_size": self.cohort_size,
            "regions": self.regions,
            "language": self.language,
            "modality": self.modality,
            "tools": self.tools,
            "program_length_weeks": self.program_length_weeks,
            "audience": self.audience,
            "refinement_notes": self.refinement_notes,
        }

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "Intake":
        return Intake(
            target_kpi=d.get("target_kpi", ""),
            business_problem=d.get("business_problem", ""),
            go_live_date=d.get("go_live_date", "2026-02-01"),
            time_horizon_days=int(d.get("time_horizon_days", 90)),
            headcount=int(d.get("headcount", 400)),
            cohort_size=int(d.get("cohort_size", 12)),
            regions=d.get("regions", "EUR,NAM,APA,LAM,IMEA"),
            language=d.get("language", "English"),
            modality=d.get("modality", "Virtual"),
            tools=d.get("tools", "Teams"),
            program_length_weeks=int(d.get("program_length_weeks", 12)),
            audience=d.get("audience", "leaders"),
            refinement_notes=d.get("refinement_notes", ""),
        )


def _load_catalogue(path: Path) -> List[Dict[str, Any]]:
    """Load catalogue and normalise schema.

    Supports both:
    - legacy schema: {audiences: [...]} 
    - designer schema: {cohorts_designed: [...], cohorts_suitable: [...]} 
    """
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        return []

    items: List[Dict[str, Any]] = []
    for x in raw:
        if not isinstance(x, dict):
            continue
        m = dict(x)
        # Normalise audience/cohort fields
        if "audiences" not in m:
            cohorts = m.get("cohorts_suitable") or m.get("cohorts_designed") or []
            if isinstance(cohorts, str):
                cohorts = [cohorts]
            m["audiences"] = [str(c) for c in cohorts if c]
        items.append(m)
    return items


def list_modules_for_audience(module_catalogue_path: Path, audience: str) -> List[Dict[str, Any]]:
    cat = _load_catalogue(module_catalogue_path)
    audience_raw = (audience or "").strip().lower()

    # Be forgiving: allow common synonyms so we don't accidentally filter
    # to an empty list (which breaks the refine UI).
    synonyms = {
        # Catalogue cohorts use 'commercial' for sales populations.
        "sales": "commercial",
        "seller": "sales",
        "sellers": "sales",
        "salespeople": "sales",
        "sales_people": "sales",
        "sales reps": "sales",
        "sales_reps": "sales",
        "ic": "all",
        "individual_contributors": "all",
    }
    audience = synonyms.get(audience_raw, audience_raw) or "all"
    if audience == "sales":
        audience = "commercial"

    def ok(m: Dict[str, Any]) -> bool:
        audiences = [a.lower() for a in (m.get("audiences") or [])]
        if not audiences:
            return True  # legacy catalogues
        # modules can be tagged with 'all' or specific audiences
        return audience in audiences or "all" in audiences

    items = [m for m in cat if ok(m)]
    # If nothing matches, fall back to the full catalogue so the user can
    # still refine/override.
    if not items:
        items = list(cat)
    items.sort(key=lambda x: (x.get("title", ""), x.get("id", "")))
    return items


def ensure_module_previews(module_catalogue_path: Path, portfolio_pdf_path: Path, out_dir: Path) -> None:
    """
    Renders a PNG preview for each module from its source_page in the catalogue.
    Best-effort: if PyMuPDF or PDF is missing, it silently does nothing.
    """
    try:
        if fitz is None:
            return
        if not portfolio_pdf_path.exists():
            return
        out_dir.mkdir(parents=True, exist_ok=True)

        cat = _load_catalogue(module_catalogue_path)
        doc = fitz.open(str(portfolio_pdf_path))
        for m in cat:
            mid = m.get("id")
            page_num = m.get("source_page")
            if not mid or not isinstance(page_num, int):
                continue
            out_path = out_dir / f"{mid}.png"
            if out_path.exists():
                continue

            # catalogue source_page is 1-based in our build
            p = page_num - 1
            if p < 0 or p >= doc.page_count:
                continue

            page = doc.load_page(p)
            mat = fitz.Matrix(2, 2)  # zoom for clarity
            pix = page.get_pixmap(matrix=mat, alpha=False)
            pix.save(str(out_path))

        doc.close()
    except Exception:
        # Never crash the app just because previews failed
        return


# -----------------------------
# Simple similarity / fallback
# -----------------------------
_WORD = re.compile(r"[A-Za-z][A-Za-z']{2,}")


def _tokens(text: str) -> set[str]:
    return {w.lower() for w in _WORD.findall(text or "")}


def _score_module(intake: Intake, module: Dict[str, Any]) -> float:
    t = _tokens(intake.business_problem + " " + intake.target_kpi)
    m = _tokens(module.get("title", "") + " " + " ".join(module.get("learning_objectives", [])))
    if not m:
        return 0.0
    overlap = len(t & m)
    return overlap / (len(m) ** 0.5)


def _select_fallback(intake: Intake, catalogue: List[Dict[str, Any]], k: int) -> List[Dict[str, Any]]:
    ranked = sorted(catalogue, key=lambda m: _score_module(intake, m), reverse=True)
    # Keep 1-10, but bias to 4-6 unless explicitly asked for more
    k = max(1, min(10, k))
    return ranked[:k]


# -----------------------------
# GPT helpers
# -----------------------------
def _get_client() -> Optional[Any]:
    if OpenAI is None:
        return None
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        return None
    try:
        return OpenAI()
    except Exception:
        return None


def _safe_json_extract(text: str) -> Optional[dict]:
    """
    Extract the first JSON object in text. Handles:
    - wrapped in ```json fences
    - leading commentary
    - trailing commentary
    """
    if not text:
        return None

    # Prefer fenced JSON
    m = re.search(r"```json\s*(\{.*?\})\s*```", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1))
        except Exception:
            pass

    # Fallback: find first '{'...' }' balanced-ish
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    snippet = text[start : end + 1]
    try:
        return json.loads(snippet)
    except Exception:
        return None


def _gpt_design(
    intake: Intake,
    catalogue: List[Dict[str, Any]],
    existing_program: Optional[Dict[str, Any]] = None,
) -> Tuple[Optional[dict], Optional[str]]:
    """
    Returns (json, error). JSON schema:
    {
      "modules":[{"id":"...","gap_weeks_after":3}, ...],
      "circles_after_steps":[1,3],
      "commentary":{
        "why_modules":"...",
        "red_thread":"...",
        "spacing":"...",
        "circles":"...",
        "reverse_validation":{
          "how_it_meets_needs":"...",
          "extra_value":"...",
          "gaps_or_risks":"..."
        }
      }
    }
    """
    client = _get_client()
    if not client:
        return None, "GPT not available (missing openai package or OPENAI_API_KEY)."

    # Compact catalogue: id, title, objectives, audience tags
    cat_compact = [
        {
            "id": m.get("id"),
            "title": m.get("title"),
            "learning_objectives": m.get("learning_objectives", [])[:8],
            "audiences": m.get("audiences", []),
            "modality": m.get("modality", "virtual"),
            "default_duration_min": m.get("default_duration_min", 180),
        }
        for m in catalogue
    ]

    sys = (
        "You are an expert learning designer. Build a coherent learner journey using ONLY modules from the provided catalogue. "
        "Choose 1-10 modules. Default gap between modules is 3 weeks unless you justify otherwise. "
        f"Each module costs €{EUR_PER_MODULE}. Each Circle (optional, 1.5h in groups of 6) costs €{EUR_PER_CIRCLE}. "
        "Add Circles only when transfer risk is high or practice/peer coaching is valuable; otherwise explicitly say why you did NOT add circles. "
        "Return STRICT JSON only."
    )

    user = {
        "intake": intake.to_dict(),
        "catalogue": cat_compact,
        "existing_program": existing_program or None,
        "instructions": (
            "Design a journey that fits the audience level (avoid too-basic modules for senior audiences; avoid too-advanced for young talent). "
            "Explain WHY these modules in THIS order. Provide a 'red thread' narrative as a learner story. "
            "Provide reverse validation: how the selected learning objectives map to the business problem/KPI, and what extra value the journey adds."
        ),
        "output_schema": {
            "modules": [{"id": "module_id", "gap_weeks_after": 3}],
            "circles_after_steps": [1, 3],
            "commentary": {
                "why_modules": "paragraph",
                "red_thread": "paragraph",
                "spacing": "paragraph",
                "circles": "paragraph",
                "reverse_validation": {
                    "how_it_meets_needs": "paragraph",
                    "extra_value": "paragraph",
                    "gaps_or_risks": "paragraph",
                },
            },
        },
    }

    try:
        resp = client.chat.completions.create(
            model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
            messages=[
                {"role": "system", "content": sys},
                {"role": "user", "content": json.dumps(user, ensure_ascii=False)},
            ],
            temperature=0.4,
        )
        text = resp.choices[0].message.content or ""
        parsed = _safe_json_extract(text)
        if not parsed:
            return None, "GPT returned non-JSON (could not parse)."
        return parsed, None
    except Exception as e:
        return None, f"GPT call failed: {e!r}"


# -----------------------------
# Public API
# -----------------------------
def build_program(
    intake: Intake,
    module_catalogue_path: Path,
    existing_program: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    catalogue = list_modules_for_audience(module_catalogue_path, intake.audience)

    # Decide target size
    desired_n = 5
    notes = (intake.refinement_notes or "").lower()
    if "expand" in notes or "more modules" in notes or "deeper" in notes:
        desired_n = 8
    if "short" in notes or "fewer" in notes:
        desired_n = 4

    gpt_json, err = _gpt_design(intake, catalogue, existing_program=existing_program)

    if gpt_json:
        module_ids = []
        gaps = []
        for item in gpt_json.get("modules", []):
            mid = item.get("id")
            if not mid:
                continue
            if any(m.get("id") == mid for m in catalogue):
                module_ids.append(mid)
                gaps.append(int(item.get("gap_weeks_after", DEFAULT_GAP_WEEKS)))
        module_ids = module_ids[:10]
        if not module_ids:
            err = "GPT returned empty modules; falling back."
            gpt_json = None

    if not gpt_json:
        # Fallback selection
        picked = _select_fallback(intake, catalogue, desired_n)
        module_ids = [m["id"] for m in picked]
        gaps = [DEFAULT_GAP_WEEKS for _ in range(len(module_ids))]
        commentary = _fallback_commentary(intake, picked, err)
        circles = []  # fallback doesn't add circles automatically
    else:
        # Commentary from GPT
        commentary = gpt_json.get("commentary", {}) or {}
        circles = [int(x) for x in (gpt_json.get("circles_after_steps", []) or []) if str(x).isdigit()]

    modules = [_by_id(catalogue, mid) for mid in module_ids]
    modules = [m for m in modules if m]
    steps = []
    for i, m in enumerate(modules, start=1):
        steps.append(
            {
                "step": i,
                "id": m["id"],
                "title": m.get("title", ""),
                "learning_objectives": m.get("learning_objectives", [])[:6],
                "default_duration_min": int(m.get("default_duration_min", 180)),
                "modality": m.get("modality", "virtual"),
                "gap_weeks_after": gaps[i - 1] if i - 1 < len(gaps) else DEFAULT_GAP_WEEKS,
            }
        )

    total_cost = len(steps) * EUR_PER_MODULE + len(circles) * EUR_PER_CIRCLE

    program = {
        "created": int(time.time()),
        "summary": "AI-designed journey (budget-aware)",
        "intake": intake.to_dict(),
        "modules": steps,
        "circles_after_steps": circles,
        "estimated_cost_eur": total_cost,
        "commentary": _normalize_commentary(commentary, intake, steps, circles, err),
    }
    return program


def build_program_from_selection(
    intake_dict: Dict[str, Any],
    selected_module_ids: List[str],
    circle_after_steps: List[int],
    module_catalogue_path: Path,
) -> Dict[str, Any]:
    intake = Intake.from_dict(intake_dict)
    catalogue = list_modules_for_audience(module_catalogue_path, intake.audience)

    selected_module_ids = [mid for mid in selected_module_ids if _by_id(catalogue, mid)]
    selected_module_ids = selected_module_ids[:10]

    steps = []
    for i, mid in enumerate(selected_module_ids, start=1):
        m = _by_id(catalogue, mid)
        if not m:
            continue
        steps.append(
            {
                "step": i,
                "id": m["id"],
                "title": m.get("title", ""),
                "learning_objectives": m.get("learning_objectives", [])[:6],
                "default_duration_min": int(m.get("default_duration_min", 180)),
                "modality": m.get("modality", "virtual"),
                "gap_weeks_after": DEFAULT_GAP_WEEKS,
            }
        )

    circles = sorted({s for s in circle_after_steps if 1 <= s <= len(steps)})

    total_cost = len(steps) * EUR_PER_MODULE + len(circles) * EUR_PER_CIRCLE

    program = {
        "created": int(time.time()),
        "summary": "Refined journey (manual selection)",
        "intake": intake.to_dict(),
        "modules": steps,
        "circles_after_steps": circles,
        "estimated_cost_eur": total_cost,
        "commentary": _normalize_commentary({}, intake, steps, circles, None),
    }
    return program


def _by_id(catalogue: List[Dict[str, Any]], mid: str) -> Optional[Dict[str, Any]]:
    for m in catalogue:
        if m.get("id") == mid:
            return m
    return None


def _fallback_commentary(intake: Intake, modules: List[Dict[str, Any]], err: Optional[str]) -> Dict[str, Any]:
    titles = [m.get("title", "") for m in modules]
    why = (
        "Fallback mode (GPT not available). Selected the highest-scoring modules based on overlap with the business problem and KPI wording. "
        "To improve relevance, set OPENAI_API_KEY so GPT can consider nuance (seniority, sequencing, budget)."
    )
    if err:
        why += f" GPT failed, using fallback: {err}"

    red = "Red thread: define the target behaviour → practise core conversations → apply in real work → consolidate and sustain."
    spacing = f"Default spacing is {DEFAULT_GAP_WEEKS} weeks between modules for practice and habit formation."
    circles = "No Circles were added in fallback mode."
    rv = {
        "how_it_meets_needs": "The selected modules cover key behaviours implied by the problem statement, but should be reviewed for seniority-fit.",
        "extra_value": "Some modules may add broader leadership capabilities beyond the KPI.",
        "gaps_or_risks": "Without GPT, sequencing may be less tailored. Consider manual refine to adjust order and add Circles where transfer risk is high.",
    }
    return {"why_modules": why, "red_thread": red, "spacing": spacing, "circles": circles, "reverse_validation": rv}


def _normalize_commentary(
    commentary: Dict[str, Any],
    intake: Intake,
    steps: List[Dict[str, Any]],
    circles_after: List[int],
    err: Optional[str],
) -> Dict[str, Any]:
    # Ensure all keys exist and are narrative paragraphs (not empty).
    c = commentary or {}
    def _get(k, default):
        v = c.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
        return default

    why_default = (
        "This journey is designed to address the problem you described by building capability progressively. "
        "It starts with a foundation module, then strengthens day‑to‑day behaviours, and ends with consolidation into consistent execution. "
        "Budget is considered by keeping the journey lean unless you explicitly request depth."
    )
    if err and "Fallback" in (c.get("why_modules","") or ""):
        why_default += f" ({err})"

    circles_default = (
        "Circles are optional. If included, they sit after modules where transfer risk is highest (right after introducing a new behaviour), "
        "so learners can bring real cases and get coached practice. If no Circles are included, that means the journey assumes managers will embed practice in the 3‑week gap."
    )

    rv_default = {
        "how_it_meets_needs": "Across the modules, the learning objectives collectively address the capabilities implied in the problem and KPI.",
        "extra_value": "The journey also develops adjacent leadership capabilities that improve decision quality, collaboration, and follow-through.",
        "gaps_or_risks": "If some modules feel too basic/advanced for your audience, use ‘Refine this journey’ to swap modules and rerun validation.",
    }
    rv = c.get("reverse_validation") if isinstance(c.get("reverse_validation"), dict) else {}
    rv = {
        "how_it_meets_needs": _get_nested(rv, "how_it_meets_needs", rv_default["how_it_meets_needs"]),
        "extra_value": _get_nested(rv, "extra_value", rv_default["extra_value"]),
        "gaps_or_risks": _get_nested(rv, "gaps_or_risks", rv_default["gaps_or_risks"]),
    }

    # If GPT didn't add circles, we still want a clear explanation.
    if not circles_after:
        circles_default = (
            "No Circles were added. Reason: the journey already includes structured application gaps (default 3 weeks) and the content is not deemed "
            "high transfer‑risk enough to require facilitated peer case practice. If you want more support, add Circles after the hardest modules in ‘Refine this journey’."
        )

    out = {
        "why_modules": _get("why_modules", why_default),
        "red_thread": _get("red_thread", "Red thread: clarity → capability → application → consolidation."),
        "spacing": _get("spacing", f"Default spacing is {DEFAULT_GAP_WEEKS} weeks between modules to create a deliberate practice cycle."),
        "circles": _get("circles", circles_default),
        "reverse_validation": rv,
        "gpt_error": err or "",
    }
    return out


def _get_nested(d: Dict[str, Any], key: str, default: str) -> str:
    v = d.get(key)
    if isinstance(v, str) and v.strip():
        return v.strip()
    return default


# -----------------------------
# Rendering: program map PNG
# -----------------------------
def render_program_map(program: Dict[str, Any], out_path: Path) -> None:
    modules = program.get("modules", [])
    # Defensive normalisation: circles may be stored as strings in older saves.
    circles_after = {
        int(x)
        for x in (program.get("circles_after_steps", []) or [])
        if str(x).strip().isdigit()
    }

    # Layout parameters designed to fit in the web card width.
    # Keep the map readable by wrapping modules into rows.
    # (If we render everything in one very wide row, the browser scales the
    # image down and text becomes illegible.)
    cols = 3
    if len(modules) and len(modules) < cols:
        cols = len(modules)
    card_w = 320
    card_h = 250
    gap_x = 60
    gap_y = 80
    margin = 60
    header_h = 110

    rows = (len(modules) + cols - 1) // cols
    # Wrap connector right gutter
    # A small right gutter is enough to render the "Circle" labels.
    right_gutter = 90

    width = margin * 2 + cols * card_w + (cols - 1) * gap_x + right_gutter
    height = header_h + margin + rows * card_h + (rows - 1) * gap_y + margin

    img = Image.new("RGB", (width, height), BG)
    d = ImageDraw.Draw(img)

    font_title = _font(42, bold=True)
    font_sub = _font(16)
    font_h = _font(16, bold=True)
    font_s = _font(13)
    font_sm = _font(12)

    # Header bar
    d.rounded_rectangle([20, 20, width - 20, header_h], radius=16, fill=NAVY)
    d.text((55, 45), "Learner Journey", fill=(255, 255, 255), font=font_title)
    d.text((55, 90), "AI-designed journey (budget-aware)", fill=(200, 210, 225), font=font_sub)

    summary = f"Modules: {len(modules)} • Circles: {len(circles_after)} • Estimated cost: €{program.get('estimated_cost_eur', 0)}"
    d.text((55, header_h + 10), summary, fill=MUTED, font=font_sm)

    # Card positions
    positions: List[Tuple[int, int]] = []
    for i in range(len(modules)):
        r = i // cols
        c = i % cols
        x = margin + c * (card_w + gap_x)
        y = header_h + margin + r * (card_h + gap_y)
        positions.append((x, y))

    # Draw connectors first (behind cards)
    for i in range(len(modules) - 1):
        x1, y1 = positions[i]
        x2, y2 = positions[i + 1]
        same_row = (i // cols) == ((i + 1) // cols)

        if same_row:
            _draw_between_cards_connector(
                d=d,
                from_card=(x1, y1, card_w, card_h),
                to_card=(x2, y2, card_w, card_h),
                gap_weeks=int(modules[i].get("gap_weeks_after", DEFAULT_GAP_WEEKS)),
                show_circle=(i + 1) in circles_after,  # circle after step i+1
                font=font_sm,
            )
        else:
            # Wrap connector: from last card on row to first card next row
            _draw_wrap_connector(
                d=d,
                from_card=(x1, y1, card_w, card_h),
                to_card=(x2, y2, card_w, card_h),
                right_edge=width - margin,
                gap_weeks=int(modules[i].get("gap_weeks_after", DEFAULT_GAP_WEEKS)),
                show_circle=(i + 1) in circles_after,
                font=font_sm,
            )

    # If the user adds a Circle "after the last step" (e.g., after step 8 when there
    # are 8 modules), draw a short terminal connector and place the Circle on it.
    last_step = len(modules)
    if last_step > 0 and last_step in circles_after:
        last_x, last_y = positions[-1]
        y_mid = last_y + card_h // 2
        start_x = last_x + card_w

        # Extend to the right a bit (but keep inside the canvas) so the Circle can sit
        # on the connector rather than floating.
        # Use the local spacing (gap_x) rather than a global constant.
        # This keeps placement consistent even if spacing is tuned.
        extend = int(gap_x * 0.9)
        end_x = min(width - margin, start_x + extend)

        d.line([(start_x, y_mid), (end_x, y_mid)], fill=LINE, width=3)

        cx = (start_x + end_x) // 2
        _draw_circle_lollipop(d, cx, y_mid, above_line=True, font=font_sm)

        gap_weeks = int(modules[-1].get("gap_weeks_after", DEFAULT_GAP_WEEKS))
        d.text(
            (cx - 18, y_mid + 18),
            f"{gap_weeks} week\napplication\nsprint",
            fill=MUTED,
            font=font_sm,
            align="center",
        )

    # Draw cards
    for i, m in enumerate(modules):
        x, y = positions[i]
        _draw_module_card(d, x, y, card_w, card_h, m, font_h, font_s, font_sm)

    # Footer tip
    tip = "Tip: Use gap weeks for application. Use Circles when transfer risk is high and cases are complex."
    d.text((55, height - 45), tip, fill=MUTED, font=font_sm)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def _draw_module_card(d: ImageDraw.ImageDraw, x: int, y: int, w: int, h: int, m: Dict[str, Any], font_h, font_s, font_sm) -> None:
    # Card base
    d.rounded_rectangle([x, y, x + w, y + h], radius=16, fill=CARD_BG, outline=BORDER, width=2)

    # Step pill
    pill_w, pill_h = 70, 24
    d.rounded_rectangle([x + 14, y + 14, x + 14 + pill_w, y + 14 + pill_h], radius=12, fill=(237, 241, 247))
    d.text((x + 26, y + 18), f"Step {m.get('step')}", fill=MUTED, font=_font(12, bold=True))

    # Title
    title = m.get("title", "")
    d.text((x + 14, y + 48), _truncate(title, 28), fill=TEXT, font=font_h)

    # Duration line
    dur = f"{int(m.get('default_duration_min', 180))//60}h {m.get('modality','virtual')} classroom"
    d.text((x + 14, y + 70), dur, fill=MUTED, font=font_sm)

    # Divider
    d.line([x + 14, y + 92, x + w - 14, y + 92], fill=BORDER, width=2)

    d.text((x + 14, y + 104), "Learning objectives", fill=MUTED, font=font_sm)

    # Bullets
    oy = y + 124
    for obj in (m.get("learning_objectives", [])[:5]):
        # bullet dot
        d.ellipse([x + 14, oy + 4, x + 18, oy + 8], fill=ACCENT)
        d.text((x + 24, oy), _wrap_one_line(obj, 34), fill=TEXT, font=font_sm)
        oy += 22

    # Accent bar
    d.rounded_rectangle([x + 14, y + h - 16, x + w - 14, y + h - 10], radius=3, fill=ACCENT)


def _draw_between_cards_connector(
    d: ImageDraw.ImageDraw,
    from_card: Tuple[int, int, int, int],
    to_card: Tuple[int, int, int, int],
    gap_weeks: int,
    show_circle: bool,
    font,
) -> None:
    x, y, w, h = from_card
    x2, y2, w2, h2 = to_card

    y_mid = y + h // 2
    start = (x + w, y_mid)
    end = (x2, y2 + h2 // 2)

    # main line
    d.line([start, end], fill=LINE, width=3)
    # arrow head
    _arrow(d, end[0], end[1], direction="right")

    # Put duration under the line, centered between cards
    cx = (start[0] + end[0]) // 2
    d.text((cx - 18, y_mid + 18), f"{gap_weeks} week\napplication\nsprint", fill=MUTED, font=font, align="center")

    if show_circle:
        _draw_circle_lollipop(d, cx, y_mid, above_line=True, font=font)


def _draw_wrap_connector(
    d: ImageDraw.ImageDraw,
    from_card: Tuple[int, int, int, int],
    to_card: Tuple[int, int, int, int],
    right_edge: int,
    gap_weeks: int,
    show_circle: bool,
    font,
) -> None:
    """
    Connector from last card of a row to first card next row.
    We go: from mid-right of last card -> extend right -> (circle centered on that extension)
           -> drop down -> go left -> drop into next row first card.
    """
    x, y, w, h = from_card
    nx, ny, nw, nh = to_card

    y_mid = y + h // 2
    start = (x + w, y_mid)

    # Make the right extension longer (space for circle + text)
    extend = 120
    x_ext = min(right_edge, start[0] + extend)

    # Path points
    p1 = start
    p2 = (x_ext, y_mid)
    p3 = (x_ext, ny - 20)  # down to above next row
    p4 = (nx, ny - 20)
    p5 = (nx, ny)  # into top of next card

    d.line([p1, p2], fill=LINE, width=3)
    d.line([p2, p3], fill=LINE, width=3)
    d.line([p3, p4], fill=LINE, width=3)
    d.line([p4, p5], fill=LINE, width=3)
    _arrow(d, p5[0], p5[1], direction="down")

    # Circle and duration centered on the extension
    cx = (p1[0] + p2[0]) // 2
    if show_circle:
        _draw_circle_lollipop(d, cx, y_mid, above_line=True, font=font)

    d.text((cx - 18, y_mid + 18), f"{gap_weeks} week\napplication\nsprint", fill=MUTED, font=font, align="center")


def _draw_circle_lollipop(d: ImageDraw.ImageDraw, cx: int, cy: int, above_line: bool, font) -> None:
    """
    Draws a 'lollipop' circle whose stick touches the connector line at (cx, cy).
    Circle sits above the line.
    """
    stick_h = 28
    r_outer = 14
    r_inner = 8

    # Stick
    d.line([(cx, cy), (cx, cy - stick_h)], fill=LINE, width=4)
    # Outer ring
    d.ellipse([cx - r_outer, cy - stick_h - r_outer, cx + r_outer, cy - stick_h + r_outer], outline=CIRCLE_RING, width=5, fill=CIRCLE_FILL)
    # Inner dot
    d.ellipse([cx - r_inner, cy - stick_h - r_inner, cx + r_inner, cy - stick_h + r_inner], fill=CIRCLE_RING)

    d.text((cx - 18, cy - stick_h - r_outer - 18), "Circle", fill=MUTED, font=font)


def _arrow(d: ImageDraw.ImageDraw, x: int, y: int, direction: str) -> None:
    if direction == "right":
        d.polygon([(x, y), (x - 12, y - 6), (x - 12, y + 6)], fill=LINE)
    elif direction == "down":
        d.polygon([(x, y), (x - 6, y - 12), (x + 6, y - 12)], fill=LINE)


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    # DejaVu is typically available in Windows/Pillow installs
    try:
        if bold:
            return ImageFont.truetype("DejaVuSans-Bold.ttf", size)
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except Exception:
        return ImageFont.load_default()


def _truncate(s: str, n: int) -> str:
    s = s or ""
    return s if len(s) <= n else s[: n - 1] + "…"


def _wrap_one_line(s: str, n: int) -> str:
    s = (s or "").strip()
    if len(s) <= n:
        return s
    return s[: n - 1] + "…"


# -----------------------------
# PowerPoint export (16:9)
# -----------------------------
def export_powerpoint_16x9(program: Dict[str, Any], png_path: Path, out_pptx_path: Path) -> None:
    """
    Creates a single-slide 16:9 deck containing the Learner Journey PNG scaled to fit.
    """
    if Presentation is None:
        raise RuntimeError("python-pptx not installed")

    prs = Presentation()
    # 13.333 x 7.5 inches (16:9)
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank

    # Add image with margins
    left = Inches(0.4)
    top = Inches(0.4)
    max_w = prs.slide_width - Inches(0.8)
    max_h = prs.slide_height - Inches(0.8)

    # Compute image aspect fit
    img = Image.open(png_path)
    iw, ih = img.size
    img.close()

    img_ratio = iw / ih
    box_ratio = max_w / max_h

    if img_ratio > box_ratio:
        w = max_w
        h = w / img_ratio
    else:
        h = max_h
        w = h * img_ratio

    slide.shapes.add_picture(str(png_path), left, top, width=int(w), height=int(h))
    out_pptx_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out_pptx_path))
