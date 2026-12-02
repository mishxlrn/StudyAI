"""
StudyAI: a local-first study planner with a dark, space-themed interface.

Setup (once):
    python -m pip install -U "streamlit>=1.40" pypdf

Run:
    streamlit run StudyAI_Pro.py

Optional but recommended: put config.toml in a folder named .streamlit next to this file
(.streamlit/config.toml) so Streamlit's own slider, pop-ups and calendar match the dark theme.

What it does
    * Study setup: subject, exam date, daily study time, confidence, topics.
    * Library: import PDF / TXT notes and past papers and preview the extracted text.
    * Roadmap: a transparent, rule-based day-by-day schedule you can export as CSV.

Nothing is sent to an AI service. Files are read inside the running Streamlit session.

Notes for maintainers
    * Visual effects (starfield, 3D orb, liquid cursor) live in FX_JS and are mounted
      into the host page by inject_fx(). If you change FX_JS, bump FX_VERSION.
    * All user-provided text is escaped with esc() before it is placed inside HTML.
    * PDF support is optional (pypdf). TXT files always work.
"""

from __future__ import annotations

import csv
import hashlib
import html
import inspect
import io
import json
import re
from datetime import date, timedelta
from typing import Any, TypedDict

import streamlit as st

try:
    from pypdf import PdfReader
except ImportError:  # PDF support is optional
    PdfReader = None  # type: ignore[assignment,misc]


# =====================================================================
# Configuration
# =====================================================================
APP_NAME = "StudyAI"
MIN_STREAMLIT = (1, 40)

MAX_FILE_MB = 15
MAX_FILES = 10
MAX_PDF_PAGES = 200
MAX_CHARS_PER_FILE = 600_000
MAX_TOPICS = 80
PREVIEW_CHARS = 12_000

NAV_PAGES = ["Overview", "Setup", "Library", "Roadmap"]

# Share of each topic's time spent on practice questions, by confidence level.
CONFIDENCE_LEVELS = {
    "Low — I need help with the basics": 0.25,
    "Medium — I understand some topics": 0.45,
    "High — I mainly need practice": 0.65,
}
DEFAULT_CONFIDENCE = "Medium — I understand some topics"

CATEGORY_NOTES = "Study material"
CATEGORY_PAPER = "Question paper"


# =====================================================================
# Types
# =====================================================================
class Document(TypedDict):
    name: str
    size: int
    text: str
    pages: list[dict[str, Any]]
    error: str | None
    warnings: list[str]
    sha: str
    category: str


class Profile(TypedDict):
    subject: str
    exam_date: date
    minutes: int
    confidence: str
    topics_raw: str


class PlanItem(TypedDict):
    topic: str
    start: date
    end: date
    learn: int
    practice: int


# =====================================================================
# Pure logic (no Streamlit calls: easy to test)
# =====================================================================
def esc(value: object) -> str:
    """Escape text for safe use inside HTML that is rendered through Markdown."""
    return html.escape(str(value), quote=True).replace("$", "&#36;").replace("`", "&#96;")


def compact_html(markup: str) -> str:
    """Strip indentation and blank lines so Markdown keeps an HTML block in one piece."""
    return "".join(line.strip() for line in markup.strip().splitlines())


_MD_SPECIAL = re.compile(r"([\\`*_{}\[\]()#+\-.!|~<>$:&])")


def escape_markdown(text: str) -> str:
    """Backslash-escape Markdown syntax (for labels that are rendered as Markdown)."""
    return _MD_SPECIAL.sub(r"\\\1", text)


def _decode_text(raw: bytes) -> tuple[str, str | None]:
    """Decode a text file. Returns (text, optional warning). Raises UnicodeError."""
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16"), None
    try:
        return raw.decode("utf-8-sig"), None
    except UnicodeDecodeError:
        text = raw.decode("cp1252")  # common for files saved by Windows Notepad
        return text, "This file was not UTF-8, so it was read as Windows-1252. Check accents and symbols."


def extract_document(name: str, raw: bytes) -> Document:
    """Extract readable text from the bytes of an uploaded TXT or PDF file."""
    result: Document = {
        "name": name,
        "size": len(raw),
        "pages": [],
        "text": "",
        "error": None,
        "warnings": [],
        "sha": hashlib.sha256(raw).hexdigest()[:12],
        "category": "",
    }
    lowered = name.lower()

    if not raw:
        result["error"] = "The file is empty."
        return result
    if len(raw) > MAX_FILE_MB * 1024 * 1024:
        result["error"] = f"The file is larger than {MAX_FILE_MB} MB."
        return result

    if lowered.endswith(".txt"):
        try:
            text, warning = _decode_text(raw)
        except UnicodeError:
            result["error"] = "Could not decode this text file. Save it as UTF-8 and try again."
            return result
        if "\x00" in text:
            result["error"] = "This does not look like a supported plain-text file."
            return result
        text = text.strip()
        if len(text) > MAX_CHARS_PER_FILE:
            result["error"] = "This file contains too much text. Split it into smaller files."
            return result
        result["text"] = text
        result["pages"] = [{"number": None, "text": text}]
        if warning:
            result["warnings"].append(warning)
        if not text:
            result["warnings"].append("No readable text was found.")
        return result

    if not lowered.endswith(".pdf"):
        result["error"] = "Only PDF and TXT files are supported."
        return result
    if PdfReader is None:
        result["error"] = "PDF support is not installed. In your terminal run: python -m pip install pypdf"
        return result

    try:
        reader = PdfReader(io.BytesIO(raw))
        if reader.is_encrypted:
            try:
                unlocked = bool(reader.decrypt(""))
            except Exception:
                unlocked = False
            if not unlocked:
                result["error"] = "This PDF is password-protected. Upload an unlocked copy you are authorized to use."
                return result
        if len(reader.pages) > MAX_PDF_PAGES:
            result["error"] = f"This PDF has more than {MAX_PDF_PAGES} pages. Split it into smaller PDFs."
            return result

        extracted: list[str] = []
        total = 0
        for number, page in enumerate(reader.pages, start=1):
            try:
                page_text = (page.extract_text() or "").strip()
            except Exception:
                page_text = ""
                result["warnings"].append(f"Page {number} could not be read.")
            total += len(page_text)
            if total > MAX_CHARS_PER_FILE:
                result["error"] = "This PDF contains too much text. Split it into smaller PDFs."
                result["pages"] = []
                return result
            result["pages"].append({"number": number, "text": page_text})
            if page_text:
                extracted.append(f"[PDF page {number}]\n{page_text}")

        result["text"] = "\n\n".join(extracted)
        if not result["text"]:
            result["warnings"].append(
                "No selectable text was found. This may be a scanned PDF; OCR is not included in this version."
            )
    except Exception:
        result["error"] = "The PDF could not be opened. Try exporting or downloading it again."
    return result


def clean_topic_lines(raw: str | None) -> list[str]:
    """Turn a comma, semicolon or newline separated list into unique, tidy topics."""
    seen: set[str] = set()
    topics: list[str] = []
    for piece in re.split(r"[,;\n]+", raw or ""):
        topic = re.sub(r"\s+", " ", piece).strip(" •-\t")
        key = topic.casefold()
        if topic and key not in seen:
            topics.append(topic)
            seen.add(key)
    return topics[:MAX_TOPICS]


def build_plan(
    topics: list[str],
    exam_day: date,
    minutes_per_day: int,
    confidence: str,
    today: date | None = None,
) -> list[PlanItem]:
    """Create a transparent rule-based plan: topics share the days before the exam evenly."""
    today = today or date.today()
    days_left = max(1, (exam_day - today).days)
    practice_ratio = CONFIDENCE_LEVELS.get(confidence, CONFIDENCE_LEVELS[DEFAULT_CONFIDENCE])

    if not topics:
        topics = ["Review your notes", "Practice questions", "Revise key concepts"]

    count = len(topics)
    total_minutes = days_left * minutes_per_day
    allocated = max(15, total_minutes // count)
    plan: list[PlanItem] = []
    for index, topic in enumerate(topics):
        start_day = min(days_left - 1, index * days_left // count)
        end_day = min(days_left, max(start_day + 1, (index + 1) * days_left // count))
        practice = int(allocated * practice_ratio)
        plan.append(
            {
                "topic": topic,
                "start": today + timedelta(days=start_day),
                "end": today + timedelta(days=max(start_day, end_day - 1)),
                "learn": allocated - practice,
                "practice": practice,
            }
        )
    return plan


def _csv_safe(value: str) -> str:
    """Neutralise spreadsheet formulas ("=...", "+...", "@...") in exported text."""
    return "'" + value if value[:1] in ("=", "+", "-", "@", "\t", "\r") else value


def roadmap_csv(plan: list[PlanItem]) -> bytes:
    """Serialise the plan as UTF-8 CSV (with BOM so Excel reads accents correctly)."""
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\r\n")
    writer.writerow(["Topic", "Start date", "End date", "Learn minutes", "Practice minutes"])
    for item in plan:
        writer.writerow(
            [_csv_safe(item["topic"]), item["start"].isoformat(), item["end"].isoformat(), item["learn"], item["practice"]]
        )
    return ("\ufeff" + buffer.getvalue()).encode("utf-8")


# =====================================================================
# Visual system
# =====================================================================
THEME_CSS = r'''@import url('https://fonts.googleapis.com/css2?family=Montserrat:wght@300;400;500;600&display=swap');

:root{
  --void:#05060b; --ink:#f2f4f8; --mist:#a3acbf; --dim:#6f7a90;
  --line:rgba(255,255,255,.10); --line-2:rgba(255,255,255,.22);
  --glass:rgba(255,255,255,.035); --glass-2:rgba(255,255,255,.07);
  --violet:#7c6cff; --cyan:#4fd2ff; --ok:#6ee7b7; --warn:#fbbf77; --err:#ff8f8f;
  --font:'Montserrat','Avenir Next','Segoe UI','Helvetica Neue',Arial,sans-serif;
  --ease:cubic-bezier(.2,.7,.2,1);
  color-scheme:dark;
}

/* ---------- base ---------- */
html,body{background:var(--void)!important;font-family:var(--font)}
.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"],.stMain{background:transparent!important}
.stApp{position:relative;z-index:1;color:var(--ink)!important;font-family:var(--font)!important}
.stApp p,.stApp li,.stApp label,.stApp summary,.stApp button,.stApp input,.stApp textarea,
.stApp [data-baseweb],.stApp [data-testid="stMarkdownContainer"],.stApp [data-testid="stWidgetLabel"]{font-family:var(--font)!important}
.stApp [data-testid="stMarkdownContainer"] p{color:var(--mist)}
.stApp [data-testid="stCaptionContainer"],.stApp .stCaption{color:var(--dim)!important}
.stApp ::selection{background:rgba(124,108,255,.55);color:#fff}
[data-testid="stHeader"]{background:transparent!important}
[data-testid="stToolbar"],[data-testid="stDecoration"],[data-testid="stStatusWidget"],.stAppDeployButton,#MainMenu,footer{display:none!important}
[data-testid="stSidebar"],[data-testid="stSidebarCollapsedControl"],[data-testid="collapsedControl"]{display:none!important}
.stApp .block-container,.stApp [data-testid="stMainBlockContainer"]{max-width:1180px;padding:1.6rem 2rem 3rem!important}
.stApp [data-testid="stHeaderActionElements"]{display:none!important}
.stApp a{color:var(--ink)}
:focus-visible{outline:2px solid rgba(170,160,255,.95)!important;outline-offset:3px!important}

/* hide the zero-height component iframe that mounts the effects */
.stApp [data-testid="stElementContainer"]:has(> iframe[height="0"]),
.stApp .stElementContainer:has(iframe[height="0"]),
.stApp [data-testid="stIFrame"][height="0"]{position:absolute!important;width:0!important;height:0!important;margin:0!important;padding:0!important;overflow:hidden!important;opacity:0;pointer-events:none}

/* ---------- top bar ---------- */
.stApp .st-key-topbar{margin-bottom:1.4rem;gap:0!important}
.brand{display:flex;align-items:center;gap:.8rem;color:var(--ink)}
.brand-mark{width:38px;height:38px;flex:0 0 auto}
.brand-name{font:500 .95rem/1 var(--font);letter-spacing:.14em}
.st-key-topbar [data-testid="stRadio"] [role="radiogroup"]{display:flex;flex-wrap:wrap;justify-content:flex-end;gap:.25rem}
.st-key-topbar [data-testid="stRadio"] label{margin:0!important;padding:.45rem 1.05rem;border-radius:999px;cursor:pointer;color:var(--mist);transition:color .2s,background .2s}
.st-key-topbar [data-testid="stRadio"] label>div:not([data-testid="stMarkdownContainer"]):not(:has([data-testid="stMarkdownContainer"])){display:none!important}
.st-key-topbar [data-testid="stRadio"] label input[type="radio"]{position:absolute!important;opacity:0!important;width:1px!important;height:1px!important;margin:0!important;pointer-events:none}
.st-key-topbar [data-testid="stRadio"] label p{margin:0!important;color:inherit!important;font:500 .86rem/1 var(--font)!important;letter-spacing:.04em}
.st-key-topbar [data-testid="stRadio"] label:hover{color:var(--ink)}
.st-key-topbar [data-testid="stRadio"] label:has(input:checked){color:var(--ink);background:var(--glass-2);box-shadow:inset 0 0 0 1px var(--line)}
.st-key-topbar [data-testid="stRadio"] label:has(input:focus-visible){outline:2px solid rgba(170,160,255,.95);outline-offset:2px}
@media (max-width:760px){.st-key-topbar [data-testid="stRadio"] [role="radiogroup"]{justify-content:flex-start;margin-top:.4rem}}

/* ---------- hero ---------- */
.stApp .st-key-hero{box-sizing:border-box;position:relative;isolation:isolate;overflow:hidden;min-height:clamp(480px,64vh,620px);display:flex;flex-direction:column;align-items:center;justify-content:center;gap:0!important;padding:3rem 1.5rem;border:1px solid var(--line);border-radius:6px;background:linear-gradient(180deg,rgba(255,255,255,.02),rgba(255,255,255,0) 60%)}
.stApp .st-key-hero>*:not(canvas){position:relative;z-index:1}
.hero-copy{text-align:center}
.stApp h1.hero-title{font:300 clamp(2.3rem,8.2vw,5.4rem)/1 var(--font)!important;letter-spacing:.34em;padding:0 0 0 .34em!important;margin:0!important;text-transform:uppercase;color:var(--ink)!important;text-shadow:0 2px 44px rgba(0,0,0,.7);animation:saiRise 1.5s var(--ease) both}
.hero-rule{width:56px;height:1px;background:rgba(255,255,255,.42);margin:1.7rem auto 1.4rem}
.stApp p.hero-tag{font:500 .74rem/1.5 var(--font)!important;letter-spacing:.34em;text-transform:uppercase;color:var(--mist)!important;padding-left:.34em;margin:0!important;text-shadow:0 1px 20px rgba(0,0,0,.8)}
.stApp .st-key-hero_cta{margin-top:2.2rem;width:auto!important}
.stApp .st-key-hero_cta button{padding:.9rem 2.6rem!important;min-height:3rem!important;border-color:rgba(255,255,255,.6)!important;background:rgba(5,6,11,.35)!important;backdrop-filter:blur(6px)}
@keyframes saiRise{from{opacity:0;letter-spacing:.72em;filter:blur(10px)}to{opacity:1;letter-spacing:.34em;filter:blur(0)}}

/* ---------- page header ---------- */
.stApp h1.page-title{font:300 clamp(1.4rem,2.5vw,2rem)/1.15 var(--font)!important;letter-spacing:.3em;text-transform:uppercase;color:var(--ink)!important;margin:.6rem 0 0!important;padding:0!important}
.page-rule{width:44px;height:1px;background:var(--line-2);margin:1.2rem 0 1rem}
.stApp p.page-sub{color:var(--mist)!important;font-size:.95rem!important;line-height:1.75;max-width:62ch;margin:0 0 1.6rem!important}

/* ---------- stats ---------- */
.stats{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));border-top:1px solid var(--line);border-bottom:1px solid var(--line);margin:1.6rem 0 1.4rem}
.stat{padding:1.15rem 1.3rem;border-left:1px solid var(--line)}
.stat:first-child{border-left:0;padding-left:.2rem}
.stat-label{font-size:.78rem;color:var(--mist);font-weight:500}
.stat-value{font:300 1.9rem/1.2 var(--font);letter-spacing:.02em;color:var(--ink);margin:.35rem 0 .15rem}
.stat-note{font-size:.74rem;color:var(--dim)}
@media (max-width:760px){.stats{grid-template-columns:repeat(2,minmax(0,1fr))}.stat:nth-child(odd){border-left:0;padding-left:.2rem}.stat:nth-child(n+3){border-top:1px solid var(--line)}}

/* ---------- panels ---------- */
.stApp [class*="st-key-box-"]{background:var(--glass);border:1px solid var(--line);border-radius:16px;padding:1.5rem 1.6rem!important;backdrop-filter:blur(14px);-webkit-backdrop-filter:blur(14px)}
.stApp h3.box-title{font:500 1.02rem/1.3 var(--font)!important;letter-spacing:.01em;color:var(--ink)!important;margin:0 0 .25rem!important;padding:0!important}
.stApp p.box-sub{font-size:.86rem!important;color:var(--mist)!important;margin:0 0 .6rem!important;line-height:1.65}

/* ---------- workflow ---------- */
.flow{margin-top:.5rem}
.flow-row{display:flex;gap:1rem;align-items:center;padding:.95rem 0;border-top:1px solid var(--line)}
.flow-row:first-child{border-top:0}
.flow-num{flex:0 0 2rem;width:2rem;height:2rem;border:1px solid var(--line-2);border-radius:50%;display:grid;place-items:center;font-size:.76rem;font-weight:500;color:var(--mist)}
.flow-row.is-done .flow-num{background:var(--ink);border-color:var(--ink);color:var(--void)}
.flow-body{flex:1 1 auto;min-width:0}
.flow-title{font-weight:500;font-size:.95rem;color:var(--ink)}
.flow-detail{font-size:.84rem;color:var(--mist);margin-top:.1rem}
.flow-state{font-size:.78rem;color:var(--dim);white-space:nowrap}
.flow-row.is-done .flow-state{color:var(--ok)}

/* ---------- notices ---------- */
.notice{padding:.85rem 1.1rem;border:1px solid var(--line);border-left:2px solid var(--cyan);border-radius:10px;background:var(--glass);font-size:.9rem;color:var(--ink);line-height:1.6;margin:.2rem 0 1.1rem}
.notice-success{border-left-color:var(--ok)}.notice-warning{border-left-color:var(--warn)}.notice-error{border-left-color:var(--err)}
.stApp p.fineprint{font-size:.78rem!important;color:var(--dim)!important;line-height:1.7;margin:0!important}

/* ---------- roadmap ---------- */
.rm{border-top:1px solid var(--line)}
.rm-row{display:grid;grid-template-columns:minmax(120px,170px) minmax(0,1fr) 88px;gap:1.4rem;align-items:center;padding:1.1rem 1rem;border-bottom:1px solid var(--line)}
.rm-row.is-now{background:linear-gradient(90deg,rgba(124,108,255,.10),rgba(124,108,255,0));box-shadow:inset 2px 0 0 var(--violet)}
.rm-dates{font-weight:500;font-size:.9rem;color:var(--ink)}
.rm-span{font-size:.76rem;color:var(--dim);margin-top:.15rem}
.rm-topic{font-weight:500;font-size:.98rem;color:var(--ink);overflow-wrap:anywhere}
.rm-bar{display:flex;height:4px;border-radius:99px;overflow:hidden;background:var(--glass-2);margin:.65rem 0 .45rem}
.rm-learn{background:linear-gradient(90deg,var(--violet),#9a8dff)}
.rm-practice{background:var(--cyan)}
.rm-legend{font-size:.76rem;color:var(--mist)}
.rm-badge{justify-self:end;font-size:.72rem;font-weight:500;letter-spacing:.12em;text-transform:uppercase;color:var(--ink);border:1px solid var(--line-2);border-radius:999px;padding:.3rem .8rem}
@media (max-width:760px){.rm-row{grid-template-columns:1fr;gap:.5rem}}

/* ---------- inputs ---------- */
.stApp [data-testid="stWidgetLabel"],.stApp [data-testid="stWidgetLabel"] p,.stApp label p{color:var(--mist)!important;font-size:.84rem!important;font-weight:500!important}
.stApp [data-baseweb="input"],.stApp [data-baseweb="base-input"],.stApp [data-baseweb="textarea"]{background:rgba(255,255,255,.04)!important;border-radius:10px!important;border-color:var(--line)!important}
.stApp [data-baseweb="input"],.stApp [data-baseweb="textarea"]{border:1px solid var(--line)!important}
.stApp [data-baseweb="input"] input,.stApp [data-baseweb="textarea"] textarea,.stApp textarea,.stApp input[type="text"]{color:var(--ink)!important;-webkit-text-fill-color:var(--ink)!important;caret-color:#fff;background:transparent!important}
.stApp textarea:disabled{-webkit-text-fill-color:var(--mist)!important;color:var(--mist)!important;opacity:1!important}
.stApp ::placeholder{color:var(--dim)!important;-webkit-text-fill-color:var(--dim)!important;opacity:1!important}
.stApp [data-baseweb="input"]:focus-within,.stApp [data-baseweb="textarea"]:focus-within{border-color:rgba(170,160,255,.8)!important;box-shadow:0 0 0 3px rgba(124,108,255,.22)!important}
.stApp [data-baseweb="select"]>div{background:rgba(255,255,255,.04)!important;border:1px solid var(--line)!important;border-radius:10px!important;color:var(--ink)!important}
.stApp [data-baseweb="select"]>div *{color:var(--ink)!important;-webkit-text-fill-color:var(--ink)!important}
.stApp [data-baseweb="select"] svg{fill:var(--mist)!important}
.stApp [data-baseweb="select"]>div:focus-within{border-color:rgba(170,160,255,.8)!important;box-shadow:0 0 0 3px rgba(124,108,255,.22)!important}
.stApp [data-testid="stSlider"] [role="slider"]{background:var(--ink)!important;box-shadow:0 0 0 4px rgba(124,108,255,.35)!important}
.stApp [data-testid="stSliderThumbValue"],.stApp [data-testid="stSliderThumbValue"] *{color:var(--ink)!important;background:transparent!important}
.stApp [data-testid="stTickBarMin"],.stApp [data-testid="stTickBarMax"]{color:var(--dim)!important}
.stApp [data-testid="stForm"]{border:0!important;padding:0!important;background:transparent!important}

/* ---------- buttons ---------- */
.stApp .stButton>button,.stApp .stDownloadButton>button,.stApp .stFormSubmitButton>button,
.stApp [data-testid="stFormSubmitButton"]>button,.stApp [data-testid="stFileUploaderDropzone"] button{
  background:transparent!important;color:var(--ink)!important;border:1px solid rgba(255,255,255,.5)!important;border-radius:999px!important;
  padding:.62rem 1.6rem!important;min-height:2.7rem;font:500 .72rem/1 var(--font)!important;letter-spacing:.22em!important;text-transform:uppercase;
  box-shadow:none!important;transition:background .25s var(--ease),color .25s var(--ease),border-color .25s var(--ease),transform .2s var(--ease)}
.stApp .stButton>button:hover,.stApp .stDownloadButton>button:hover,.stApp .stFormSubmitButton>button:hover,
.stApp [data-testid="stFormSubmitButton"]>button:hover,.stApp [data-testid="stFileUploaderDropzone"] button:hover{background:var(--ink)!important;color:var(--void)!important;border-color:var(--ink)!important}
.stApp .stButton>button:active,.stApp .stDownloadButton>button:active,.stApp [data-testid="stFormSubmitButton"]>button:active{transform:scale(.98)}
.stApp .stButton>button p,.stApp .stDownloadButton>button p,.stApp .stFormSubmitButton>button p,.stApp [data-testid="stFormSubmitButton"]>button p,.stApp [data-testid="stFileUploaderDropzone"] button p,
.stApp .stButton>button div,.stApp .stDownloadButton>button div,.stApp [data-testid="stFormSubmitButton"]>button div{color:inherit!important;font:inherit!important;letter-spacing:inherit!important;margin:0!important}

/* ---------- uploader, expander, misc ---------- */
.stApp [data-testid="stFileUploaderDropzone"]{background:rgba(255,255,255,.03)!important;border:1px dashed var(--line-2)!important;border-radius:14px!important}
.stApp [data-testid="stFileUploaderDropzone"] *{color:var(--mist)!important}
.stApp [data-testid="stFileUploaderDropzone"] button,.stApp [data-testid="stFileUploaderDropzone"] button *{color:var(--ink)!important}
.stApp [data-testid="stFileUploaderDropzone"] button:hover,.stApp [data-testid="stFileUploaderDropzone"] button:hover *{color:var(--void)!important}
.stApp [data-testid="stFileUploaderFile"] *{color:var(--mist)!important}
.stApp [data-testid="stExpander"],.stApp [data-testid="stExpander"] details{background:var(--glass)!important;border:1px solid var(--line)!important;border-radius:12px!important}
.stApp [data-testid="stExpander"] summary,.stApp [data-testid="stExpander"] summary *{color:var(--ink)!important}
.stApp [data-testid="stExpander"] summary:hover{background:var(--glass-2)!important}
.stApp [data-testid="stSpinner"] *{color:var(--mist)!important}
.stApp hr{border-color:var(--line)!important}
.foot{margin-top:2.4rem;padding-top:1.4rem;border-top:1px solid var(--line)}

@media (max-width:760px){
  .stApp .block-container,.stApp [data-testid="stMainBlockContainer"]{padding:1rem 1rem 2.5rem!important}
  .stApp [class*="st-key-box-"]{padding:1.2rem 1.1rem!important}
  .stApp .st-key-hero{min-height:480px;padding:2.5rem 1rem}
}
@media (prefers-reduced-motion:reduce){
  .stApp *,.stApp *::before,.stApp *::after{animation:none!important;transition:none!important}
}
.stApp .stButton>button:disabled,.stApp .stButton>button:disabled:hover{opacity:.35;cursor:not-allowed;background:transparent!important;color:var(--ink)!important;border-color:rgba(255,255,255,.5)!important}
.stat-value.is-text{font-size:1.2rem;font-weight:400;line-height:1.5;overflow-wrap:anywhere}
'''

FX_VERSION = "1.0.0"
FX_JS = r'''/* StudyAI FX engine: starfield, 3D orb, liquid cursor reveal. Runs in the host page. */
(function () {
  "use strict";
  var VERSION = "__VERSION__";
  var w = window;
  if (w.__studyaiFx && w.__studyaiFx.version === VERSION) return;
  if (w.__studyaiFx && w.__studyaiFx.destroy) { try { w.__studyaiFx.destroy(); } catch (e) {} }

  var doc = document;
  var reduced = w.matchMedia && w.matchMedia("(prefers-reduced-motion: reduce)").matches;
  var finePointer = w.matchMedia && w.matchMedia("(hover: hover) and (pointer: fine)").matches;
  var disposers = [];
  var rafId = 0;
  var alive = true;

  function on(target, type, fn, opts) {
    target.addEventListener(type, fn, opts);
    disposers.push(function () { target.removeEventListener(type, fn, opts); });
  }
  function clamp(v, a, b) { return Math.min(b, Math.max(a, v)); }

  function makeCanvas(id, css) {
    var c = doc.createElement("canvas");
    c.id = id;
    c.setAttribute("aria-hidden", "true");
    c.style.cssText = css;
    return c;
  }
  function getGL(canvas, opts) {
    try {
      return canvas.getContext("webgl", opts) || canvas.getContext("experimental-webgl", opts);
    } catch (e) { return null; }
  }
  function compile(gl, type, src) {
    var s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
      var log = gl.getShaderInfoLog(s);
      gl.deleteShader(s);
      throw new Error("shader: " + log);
    }
    return s;
  }
  function program(gl, vs, fs) {
    var p = gl.createProgram();
    gl.attachShader(p, compile(gl, gl.VERTEX_SHADER, vs));
    gl.attachShader(p, compile(gl, gl.FRAGMENT_SHADER, fs));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error("link: " + gl.getProgramInfoLog(p));
    return p;
  }

  /* ---------------------------------------------------------------- stars */
  var stars = (function () {
    var canvas = makeCanvas("sai-stars",
      "position:fixed;inset:0;width:100vw;height:100vh;z-index:0;pointer-events:none;display:block;background:radial-gradient(120% 90% at 50% 12%,rgba(46,40,96,.32) 0%,rgba(12,12,26,.12) 55%,rgba(5,6,11,0) 100%);");
    doc.body.insertBefore(canvas, doc.body.firstChild);
    disposers.push(function () { canvas.remove(); });
    var ctx = canvas.getContext("2d");
    var list = [], W = 0, H = 0, dpr = 1;
    var seed = 20241;
    function rnd() { seed = (seed * 16807) % 2147483647; return (seed - 1) / 2147483646; }
    function resize() {
      dpr = Math.min(w.devicePixelRatio || 1, 2);
      W = w.innerWidth; H = w.innerHeight;
      canvas.width = Math.floor(W * dpr); canvas.height = Math.floor(H * dpr);
      seed = 20241; list = [];
      var n = Math.round(clamp(W * H / 5200, 90, 380));
      for (var i = 0; i < n; i++) {
        list.push({
          x: rnd(), y: rnd(),
          r: 0.35 + Math.pow(rnd(), 3) * 1.5,
          a: 0.25 + rnd() * 0.65,
          tw: 0.4 + rnd() * 1.6, ph: rnd() * 6.283,
          z: 0.15 + rnd() * 0.85
        });
      }
    }
    resize();
    on(w, "resize", resize);
    var mx = 0, my = 0, sx = 0, sy = 0;
    on(w, "pointermove", function (e) { mx = e.clientX / w.innerWidth - 0.5; my = e.clientY / w.innerHeight - 0.5; }, { passive: true });
    var lastDraw = -1e9;
    function draw(t) {
      if (t - lastDraw < 32 && lastDraw > 0) return;
      lastDraw = t;
      sx += (mx - sx) * 0.08; sy += (my - sy) * 0.08;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, W, H);
      for (var i = 0; i < list.length; i++) {
        var s = list[i];
        var tw = reduced ? 1 : 0.65 + 0.35 * Math.sin(t * 0.001 * s.tw + s.ph);
        var x = ((s.x * W + sx * -26 * s.z) % W + W) % W;
        var y = ((s.y * H + sy * -26 * s.z) % H + H) % H;
        ctx.globalAlpha = s.a * tw;
        ctx.fillStyle = "#dfe6ff";
        ctx.beginPath(); ctx.arc(x, y, s.r, 0, 6.2832); ctx.fill();
      }
      ctx.globalAlpha = 1;
    }
    return { draw: draw };
  })();

  /* ------------------------------------------------------------------ orb */
  var NOISE = [
    "vec3 mod289(vec3 x){return x-floor(x*(1.0/289.0))*289.0;}",
    "vec4 mod289(vec4 x){return x-floor(x*(1.0/289.0))*289.0;}",
    "vec4 permute(vec4 x){return mod289(((x*34.0)+1.0)*x);}",
    "vec4 taylorInvSqrt(vec4 r){return 1.79284291400159-0.85373472095314*r;}",
    "float snoise(vec3 v){",
    " const vec2 C=vec2(1.0/6.0,1.0/3.0); const vec4 D=vec4(0.0,0.5,1.0,2.0);",
    " vec3 i=floor(v+dot(v,C.yyy)); vec3 x0=v-i+dot(i,C.xxx);",
    " vec3 g=step(x0.yzx,x0.xyz); vec3 l=1.0-g; vec3 i1=min(g.xyz,l.zxy); vec3 i2=max(g.xyz,l.zxy);",
    " vec3 x1=x0-i1+C.xxx; vec3 x2=x0-i2+C.yyy; vec3 x3=x0-D.yyy;",
    " i=mod289(i);",
    " vec4 p=permute(permute(permute(i.z+vec4(0.0,i1.z,i2.z,1.0))+i.y+vec4(0.0,i1.y,i2.y,1.0))+i.x+vec4(0.0,i1.x,i2.x,1.0));",
    " float n_=0.142857142857; vec3 ns=n_*D.wyz-D.xzx;",
    " vec4 j=p-49.0*floor(p*ns.z*ns.z); vec4 x_=floor(j*ns.z); vec4 y_=floor(j-7.0*x_);",
    " vec4 x=x_*ns.x+ns.yyyy; vec4 y=y_*ns.x+ns.yyyy; vec4 h=1.0-abs(x)-abs(y);",
    " vec4 b0=vec4(x.xy,y.xy); vec4 b1=vec4(x.zw,y.zw);",
    " vec4 s0=floor(b0)*2.0+1.0; vec4 s1=floor(b1)*2.0+1.0; vec4 sh=-step(h,vec4(0.0));",
    " vec4 a0=b0.xzyw+s0.xzyw*sh.xxyy; vec4 a1=b1.xzyw+s1.xzyw*sh.zzww;",
    " vec3 p0=vec3(a0.xy,h.x); vec3 p1=vec3(a0.zw,h.y); vec3 p2=vec3(a1.xy,h.z); vec3 p3=vec3(a1.zw,h.w);",
    " vec4 norm=taylorInvSqrt(vec4(dot(p0,p0),dot(p1,p1),dot(p2,p2),dot(p3,p3)));",
    " p0*=norm.x; p1*=norm.y; p2*=norm.z; p3*=norm.w;",
    " vec4 m=max(0.6-vec4(dot(x0,x0),dot(x1,x1),dot(x2,x2),dot(x3,x3)),0.0); m=m*m;",
    " return 42.0*dot(m*m,vec4(dot(p0,x0),dot(p1,x1),dot(p2,x2),dot(p3,x3)));",
    "}"
  ].join("\n");

  var ORB_VS = [
    "precision highp float;",
    "attribute vec3 position;",
    "uniform float uTime; uniform mat4 uProj; uniform mat4 uView; uniform float uAmp;",
    "varying vec3 vN; varying vec3 vP; varying float vH;",
    NOISE,
    "float field(vec3 p){",
    " vec3 q=p*0.95+vec3(0.0,uTime*0.04,uTime*0.025);",
    " float base=snoise(q)*0.42;",
    " float rn=snoise(q*1.7+7.3); float ridge=1.0-sqrt(rn*rn+0.03);",
    " ridge=ridge*ridge*0.26;",
    " float fold=sin(dot(p,vec3(1.1,3.4,0.8))*3.2+snoise(q*1.3)*2.0)*0.21;",
    " return (base+ridge+fold)*uAmp;",
    "}",
    "vec3 displaced(vec3 p){return p*(1.0+field(p)*0.34);}",
    "void main(){",
    " vec3 p=normalize(position);",
    " vec3 up=abs(p.y)>0.98?vec3(1.0,0.0,0.0):vec3(0.0,1.0,0.0);",
    " vec3 t1=normalize(cross(up,p)); vec3 t2=cross(p,t1);",
    " float e=0.02;",
    " vec3 a=displaced(p);",
    " vec3 b=displaced(normalize(p+t1*e));",
    " vec3 c=displaced(normalize(p+t2*e));",
    " vN=normalize(cross(b-a,c-a));",
    " if(dot(vN,p)<0.0) vN=-vN;",
    " vP=a; vH=field(p);",
    " vec4 vp=uView*vec4(a,1.0);",
    " gl_Position=uProj*vp;",
    "}"
  ].join("\n");

  var ORB_FS = [
    "precision highp float;",
    "varying vec3 vN; varying vec3 vP; varying float vH;",
    "uniform mat4 uView; uniform float uTime; uniform vec2 uMouse;",
    "void main(){",
    " vec3 n=normalize(mat3(uView)*vN);",
    " vec3 V=vec3(0.0,0.0,1.0);",
    " vec3 L1=normalize(vec3(-0.85+uMouse.x*0.6,0.55-uMouse.y*0.5,0.22));",
    " vec3 L2=normalize(vec3(0.9,-0.1,-0.45));",
    " float d1=max(dot(n,L1),0.0); float d2=pow(max(dot(n,L2),0.0),2.0);",
    " float fres=pow(1.0-max(dot(n,V),0.0),2.6);",
    " vec3 H1=normalize(L1+V); float spec=pow(max(dot(n,H1),0.0),42.0);",
    " float ao=smoothstep(-0.55,0.45,vH);",
    " vec3 base=vec3(0.020,0.022,0.030);",
    " vec3 col=base+vec3(0.80,0.81,0.84)*pow(d1,1.5)*0.72+vec3(0.24,0.27,0.36)*d2*0.42;",
    " col*=0.30+0.70*ao;",
    " col+=vec3(0.62,0.66,0.76)*fres*0.26;",
    " col+=vec3(1.0)*spec*0.40;",
    " gl_FragColor=vec4(col,1.0);",
    "}"
  ].join("\n");

  function perspective(fovy, aspect, near, far) {
    var f = 1 / Math.tan(fovy / 2), nf = 1 / (near - far);
    return new Float32Array([f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) * nf, -1, 0, 0, 2 * far * near * nf, 0]);
  }
  function viewMatrix(rx, ry, dist) {
    var cx = Math.cos(rx), sx = Math.sin(rx), cy = Math.cos(ry), sy = Math.sin(ry);
    // translate(0,0,-dist) * rotX(rx) * rotY(ry), column-major
    return new Float32Array([
      cy, sx * sy, -cx * sy, 0,
      0, cx, sx, 0,
      sy, -sx * cy, cx * cy, 0,
      0, 0, -dist, 1
    ]);
  }
  function sphere(seg, ring) {
    var verts = [], idx = [];
    for (var y = 0; y <= ring; y++) {
      var v = y / ring, th = v * Math.PI;
      for (var x = 0; x <= seg; x++) {
        var u = x / seg, ph = u * Math.PI * 2;
        verts.push(Math.sin(th) * Math.cos(ph), Math.cos(th), Math.sin(th) * Math.sin(ph));
      }
    }
    for (var j = 0; j < ring; j++) for (var i = 0; i < seg; i++) {
      var a = j * (seg + 1) + i, b = a + seg + 1;
      idx.push(a, b, a + 1, b, b + 1, a + 1);
    }
    return { verts: new Float32Array(verts), idx: new Uint16Array(idx) };
  }

  var orb = (function () {
    var canvas = makeCanvas("sai-orb",
      "position:absolute;left:50%;top:45%;width:min(78%,580px);aspect-ratio:1/1;transform:translate(-50%,-50%);z-index:0;pointer-events:none;display:block;");
    var gl = getGL(canvas, { alpha: true, antialias: true, premultipliedAlpha: true, powerPreference: "default" });
    if (!gl) return null;
    var prog;
    try { prog = program(gl, ORB_VS, ORB_FS); } catch (e) { if (w.console) console.warn("[StudyAI] orb disabled:", e.message); return null; }
    gl.useProgram(prog);
    var mesh = sphere(128, 96);
    var vb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, vb); gl.bufferData(gl.ARRAY_BUFFER, mesh.verts, gl.STATIC_DRAW);
    var ib = gl.createBuffer(); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ib); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, mesh.idx, gl.STATIC_DRAW);
    var loc = gl.getAttribLocation(prog, "position");
    gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, 3, gl.FLOAT, false, 0, 0);
    var U = {};
    ["uTime", "uProj", "uView", "uAmp", "uMouse"].forEach(function (n) { U[n] = gl.getUniformLocation(prog, n); });
    gl.enable(gl.DEPTH_TEST); gl.enable(gl.CULL_FACE); gl.cullFace(gl.BACK);
    gl.clearColor(0, 0, 0, 0);
    var host = null, lastW = 0, lastH = 0, mx = 0, my = 0, smx = 0, smy = 0;
    on(w, "pointermove", function (e) { mx = e.clientX / w.innerWidth - 0.5; my = e.clientY / w.innerHeight - 0.5; }, { passive: true });
    var lost = false;
    on(canvas, "webglcontextlost", function (e) { e.preventDefault(); lost = true; });
    on(canvas, "webglcontextrestored", function () { lost = false; });

    function attach() {
      var h = doc.querySelector(".st-key-hero");
      if (h === host && canvas.parentNode === host) return;
      host = h;
      if (host) { host.insertBefore(canvas, host.firstChild); }
      else if (canvas.parentNode) canvas.parentNode.removeChild(canvas);
    }
    function size() {
      var r = canvas.getBoundingClientRect();
      var dpr = Math.min(w.devicePixelRatio || 1, 2);
      var pw = Math.max(2, Math.round(r.width * dpr)), ph = Math.max(2, Math.round(r.height * dpr));
      if (pw !== lastW || ph !== lastH) { canvas.width = pw; canvas.height = ph; lastW = pw; lastH = ph; gl.viewport(0, 0, pw, ph); }
    }
    function draw(t) {
      if (!host || !canvas.isConnected || lost) return;
      var r = canvas.getBoundingClientRect();
      if (r.bottom < 0 || r.top > w.innerHeight || r.width < 4) return;
      size();
      smx += (mx - smx) * 0.05; smy += (my - smy) * 0.05;
      var time = reduced ? 8.0 : t * 0.001;
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.uniform1f(U.uTime, time);
      gl.uniform1f(U.uAmp, 0.95);
      gl.uniform2f(U.uMouse, smx, smy);
      gl.uniformMatrix4fv(U.uProj, false, perspective(0.62, 1, 0.1, 20));
      gl.uniformMatrix4fv(U.uView, false, viewMatrix(0.30 + smy * 0.30, (reduced ? 0.6 : time * 0.09) + smx * 0.45, 5.8));
      gl.drawElements(gl.TRIANGLES, mesh.idx.length, gl.UNSIGNED_SHORT, 0);
    }
    disposers.push(function () {
      canvas.remove();
      var ext = gl.getExtension("WEBGL_lose_context"); if (ext) ext.loseContext();
    });
    return { attach: attach, draw: draw };
  })();

  /* -------------------------------------------------------- liquid cursor */
  var MAXP = 28;
  var LIQ_VS = "attribute vec2 p;void main(){gl_Position=vec4(p,0.0,1.0);}";
  var LIQ_FS = [
    "precision highp float;",
    "uniform vec2 uRes; uniform float uTime; uniform vec4 uPts[" + MAXP + "]; uniform float uGlow;",
    NOISE,
    "float smin(float a,float b,float k){float h=max(k-abs(a-b),0.0)/k;return min(a,b)-h*h*k*0.25;}",
    "void main(){",
    " vec2 px=gl_FragCoord.xy; vec2 uv=px/uRes;",
    " float warp=snoise(vec3(px*0.011,uTime*0.35))*9.0+snoise(vec3(px*0.027,uTime*0.6+4.0))*3.5;",
    " vec2 q=px+vec2(warp,snoise(vec3(px*0.011+9.0,uTime*0.35))*9.0);",
    " float d=1e5;",
    " for(int i=0;i<" + MAXP + ";i++){",
    "  vec4 pt=uPts[i]; if(pt.w<=0.0) continue;",
    "  d=smin(d,length(q-pt.xy)-pt.z,pt.z*1.1+8.0);",
    " }",
    " if(d>40.0){gl_FragColor=vec4(0.0);return;}",
    " float edge=1.5;",
    " float mask=1.0-smoothstep(-edge,edge,d);",
    " float depth=clamp(-d/42.0,0.0,1.0);",
    " float rim=smoothstep(-9.0,0.0,d)*(1.0-smoothstep(0.0,2.5,d));",
    " vec3 c1=vec3(0.40,0.34,0.96); vec3 c2=vec3(0.28,0.82,1.0); vec3 c3=vec3(0.95,0.55,0.98);",
    " float flow=snoise(vec3(px*0.004,uTime*0.18))*0.5+0.5;",
    " float flow2=snoise(vec3(px*0.007+3.0,uTime*0.25))*0.5+0.5;",
    " vec3 col=mix(c1,c2,smoothstep(0.30,0.70,flow)); col=mix(col,c3,smoothstep(0.45,0.80,flow2)*0.7);",
    " vec2 g=fract(px/22.0)-0.5; float dots=smoothstep(0.16,0.04,length(g));",
    " vec2 cell=floor(px/22.0); float tw=0.55+0.45*sin(uTime*2.0+dot(cell,vec2(12.9898,78.233)));",
    " vec3 fill=col*(0.55+0.45*depth)+vec3(0.85,0.92,1.0)*dots*0.85*tw*(0.35+0.65*depth);",
    " vec3 edgeCol=vec3(0.88,0.93,1.0)*rim*0.85;",
    " float a=mask*clamp(0.58+0.38*depth+rim*0.4,0.0,1.0)*uGlow;",
    " gl_FragColor=vec4((fill+edgeCol)*a,a);",
    "}"
  ].join("\n");

  var liquid = (function () {
    if (reduced || !finePointer) return null;
    var canvas = makeCanvas("sai-liquid",
      "position:fixed;inset:0;width:100vw;height:100vh;z-index:99990;pointer-events:none;mix-blend-mode:screen;display:block;");
    var gl = getGL(canvas, { alpha: true, antialias: false, premultipliedAlpha: true, powerPreference: "low-power" });
    if (!gl) return null;
    var prog;
    try { prog = program(gl, LIQ_VS, LIQ_FS); } catch (e) { if (w.console) console.warn("[StudyAI] liquid cursor disabled:", e.message); return null; }
    doc.body.appendChild(canvas);
    disposers.push(function () {
      canvas.remove();
      var ext = gl.getExtension("WEBGL_lose_context"); if (ext) ext.loseContext();
    });
    gl.useProgram(prog);
    var qb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, qb);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
    var pl = gl.getAttribLocation(prog, "p"); gl.enableVertexAttribArray(pl); gl.vertexAttribPointer(pl, 2, gl.FLOAT, false, 0, 0);
    var uRes = gl.getUniformLocation(prog, "uRes"), uTime = gl.getUniformLocation(prog, "uTime"),
        uPts = gl.getUniformLocation(prog, "uPts"), uGlow = gl.getUniformLocation(prog, "uGlow");
    gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.clearColor(0, 0, 0, 0);

    var SCALE = 0.5, W = 0, H = 0, lost = false;
    function resize() {
      W = Math.max(2, Math.round(w.innerWidth * SCALE)); H = Math.max(2, Math.round(w.innerHeight * SCALE));
      canvas.width = W; canvas.height = H; gl.viewport(0, 0, W, H);
    }
    resize(); on(w, "resize", resize);
    on(canvas, "webglcontextlost", function (e) { e.preventDefault(); lost = true; });
    on(canvas, "webglcontextrestored", function () { lost = false; });

    var pts = [], head = { x: -999, y: -999, vx: 0, vy: 0 }, target = { x: -999, y: -999 };
    var seen = false, lastSpawn = { x: 0, y: 0 }, lastMove = 0, active = false, cleared = true, glow = 0;
    var data = new Float32Array(MAXP * 4);

    on(w, "pointermove", function (e) {
      if (e.pointerType && e.pointerType !== "mouse" && e.pointerType !== "pen") return;
      target.x = e.clientX; target.y = e.clientY; lastMove = performance.now();
      if (!seen) { seen = true; head.x = target.x; head.y = target.y; lastSpawn.x = head.x; lastSpawn.y = head.y; }
      active = true;
    }, { passive: true });
    on(doc.documentElement, "pointerleave", function () { active = false; });
    on(w, "blur", function () { active = false; });

    function spawn(x, y, life, rad, now) {
      pts.push({ x: x, y: y, born: now, life: life, rad: rad });
      if (pts.length > MAXP - 1) pts.shift();
    }
    function draw(t, dt) {
      if (lost) return;
      var now = t;
      if (seen) {
        var k = 1 - Math.pow(0.0009, dt / 1000);
        var px = head.x, py = head.y;
        head.x += (target.x - head.x) * k; head.y += (target.y - head.y) * k;
        head.vx = (head.x - px) / Math.max(dt, 1) * 16; head.vy = (head.y - py) / Math.max(dt, 1) * 16;
        var dist = Math.hypot(head.x - lastSpawn.x, head.y - lastSpawn.y);
        var speed = Math.hypot(head.vx, head.vy);
        if (active && dist > 9) {
          var steps = Math.min(8, Math.floor(dist / 9));
          for (var s = 1; s <= steps; s++) {
            var f = s / steps;
            spawn(lastSpawn.x + (head.x - lastSpawn.x) * f, lastSpawn.y + (head.y - lastSpawn.y) * f,
              950 + Math.min(speed, 40) * 9, 15 + Math.min(speed, 40) * 0.55, now);
          }
          lastSpawn.x = head.x; lastSpawn.y = head.y;
        }
      }
      for (var i = pts.length - 1; i >= 0; i--) if (now - pts[i].born > pts[i].life) pts.splice(i, 1);

      var idle = !active && pts.length === 0;
      glow += ((active || pts.length ? 1 : 0) - glow) * 0.12;
      if (idle) { if (!cleared) { gl.clear(gl.COLOR_BUFFER_BIT); cleared = true; } return; }
      cleared = false;

      data.fill(0);
      var n = 0;
      for (var j = 0; j < pts.length && n < MAXP - 1; j++, n++) {
        var p = pts[j], age = (now - p.born) / p.life, e = 1 - age;
        var r = p.rad * (0.25 + 0.75 * e * e * (3 - 2 * e)) * SCALE;
        data[n * 4] = p.x * SCALE; data[n * 4 + 1] = (w.innerHeight - p.y) * SCALE; data[n * 4 + 2] = r; data[n * 4 + 3] = 1;
      }
      if (seen && (active || pts.length)) {
        var hr = (active ? 24 : 12) * SCALE;
        data[n * 4] = head.x * SCALE; data[n * 4 + 1] = (w.innerHeight - head.y) * SCALE; data[n * 4 + 2] = hr; data[n * 4 + 3] = 1;
      }
      gl.clear(gl.COLOR_BUFFER_BIT);
      gl.uniform2f(uRes, W, H);
      gl.uniform1f(uTime, now * 0.001);
      gl.uniform1f(uGlow, clamp(glow, 0, 1));
      gl.uniform4fv(uPts, data);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }
    return { draw: draw };
  })();

  /* ----------------------------------------------------------- cursor ring */
  var ring = (function () {
    if (!finePointer) return null;
    var el = doc.createElement("div");
    el.id = "sai-ring"; el.setAttribute("aria-hidden", "true");
    el.style.cssText = "position:fixed;left:0;top:0;width:34px;height:34px;margin:-17px 0 0 -17px;border:1px solid rgba(255,255,255,.55);border-radius:50%;z-index:99995;pointer-events:none;opacity:0;transition:opacity .25s ease,width .25s ease,height .25s ease,margin .25s ease,background .25s ease,border-color .25s ease;will-change:transform;";
    doc.body.appendChild(el);
    disposers.push(function () { el.remove(); });
    var x = -100, y = -100, tx = -100, ty = -100, shown = false, big = false;
    var SEL = "a,button,[role=button],[role=tab],input,textarea,select,label,summary,[data-baseweb=select],[data-testid=stFileUploaderDropzone]";
    on(w, "pointermove", function (e) {
      if (e.pointerType && e.pointerType !== "mouse" && e.pointerType !== "pen") return;
      tx = e.clientX; ty = e.clientY;
      if (!shown) { x = tx; y = ty; shown = true; el.style.opacity = "1"; }
      var hit = e.target && e.target.closest ? e.target.closest(SEL) : null;
      if (!!hit !== big) {
        big = !!hit;
        el.style.width = el.style.height = big ? "54px" : "34px";
        el.style.margin = big ? "-27px 0 0 -27px" : "-17px 0 0 -17px";
        el.style.background = big ? "rgba(255,255,255,.06)" : "transparent";
        el.style.borderColor = big ? "rgba(255,255,255,.85)" : "rgba(255,255,255,.55)";
      }
    }, { passive: true });
    on(doc.documentElement, "pointerleave", function () { el.style.opacity = "0"; shown = false; });
    return {
      draw: function (dt) {
        var k = 1 - Math.pow(0.0004, dt / 1000);
        x += (tx - x) * k; y += (ty - y) * k;
        el.style.transform = "translate3d(" + x.toFixed(1) + "px," + y.toFixed(1) + "px,0)";
      }
    };
  })();

  /* ---------------------------------------------------------------- loop */
  var last = performance.now();
  var mo = null, moQueued = false;
  function queueAttach() {
    if (moQueued) return; moQueued = true;
    w.requestAnimationFrame(function () { moQueued = false; if (alive && orb) orb.attach(); });
  }
  if (orb) {
    orb.attach();
    if (w.MutationObserver) {
      mo = new MutationObserver(queueAttach);
      mo.observe(doc.body, { childList: true, subtree: true });
      disposers.push(function () { mo.disconnect(); });
    }
  }
  var starsDrawn = false;
  function frame(t) {
    if (!alive) return;
    rafId = w.requestAnimationFrame(frame);
    var dt = Math.min(64, t - last); last = t;
    if (!doc.hidden) {
      if (!reduced || !starsDrawn) { stars.draw(t); starsDrawn = true; }
      if (orb) orb.draw(t);
      if (liquid) liquid.draw(t, dt);
      if (ring) ring.draw(dt);
    }
  }
  rafId = w.requestAnimationFrame(frame);

  w.__studyaiFx = {
    version: VERSION,
    destroy: function () {
      alive = false; w.cancelAnimationFrame(rafId);
      for (var i = 0; i < disposers.length; i++) { try { disposers[i](); } catch (e) {} }
      disposers.length = 0; delete w.__studyaiFx;
    }
  };
})();
'''


def inject_theme() -> None:
    st.markdown(f"<style>{THEME_CSS}</style>", unsafe_allow_html=True)


def inject_fx() -> None:
    """Mount the starfield, 3D orb and liquid cursor in the host page (idempotent)."""
    script = FX_JS.replace("__VERSION__", FX_VERSION)

    html_params = _parameters(st.html)
    if "unsafe_allow_javascript" in html_params:
        try:
            st.html(f"<script>{script}</script>", unsafe_allow_javascript=True)
            return
        except Exception:
            pass

    import streamlit.components.v1 as components

    payload = json.dumps(script).replace("</", "<\\/")
    components.html(
        "<script>(function(){try{var h=window.parent;if(!h||h===window)return;"
        "var d=h.document,s=d.createElement('script');s.textContent=" + payload + ";"
        "d.head.appendChild(s);s.remove();}catch(e){console.warn('StudyAI effects unavailable',e);}})();</script>",
        height=0,
    )


def _parameters(fn: Any) -> dict[str, Any]:
    try:
        return dict(inspect.signature(fn).parameters)
    except (TypeError, ValueError):
        return {}


def stretch(fn: Any) -> dict[str, Any]:
    """Full-width keyword for a Streamlit widget, across old and new Streamlit versions."""
    params = _parameters(fn)
    if "width" in params:
        return {"width": "stretch"}
    if "use_container_width" in params:
        return {"use_container_width": True}
    return {}


BRAND_HTML = compact_html(
    """
    <div class="brand">
      <svg class="brand-mark" viewBox="0 0 40 40" fill="none" stroke="currentColor" aria-hidden="true">
        <circle cx="20" cy="20" r="19" stroke-width="1.2"/>
        <path d="M13.5 26 20 13l6.5 13M16.4 21.5h7.2" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>
      </svg>
      <span class="brand-name">StudyAI</span>
    </div>
    """
)

HERO_HTML = compact_html(
    """
    <div class="hero-copy">
      <h1 class="hero-title">StudyAI</h1>
      <div class="hero-rule"></div>
      <p class="hero-tag">Turn your exam date into a plan</p>
    </div>
    """
)


# =====================================================================
# UI helpers
# =====================================================================
def render(markup: str) -> None:
    st.markdown(compact_html(markup), unsafe_allow_html=True)


def notice(kind: str, message: str) -> None:
    """Quiet inline message. kind: info | success | warning | error."""
    role = "alert" if kind == "error" else "status"
    body = esc(message).replace("\n", "<br>")
    render(f'<div class="notice notice-{esc(kind)}" role="{role}">{body}</div>')


def flash(kind: str, message: str) -> None:
    """Queue a message to show at the top of the next run (survives st.rerun)."""
    st.session_state["flash"].append((kind, message))


def render_flash() -> None:
    queued = st.session_state.get("flash") or []
    st.session_state["flash"] = []
    for kind, message in queued:
        notice(kind, message)


def go(page: str) -> None:
    """Request navigation. Safe as a button callback; applied before the nav widget is built."""
    st.session_state["_goto"] = page


def page_header(title: str, subtitle: str) -> None:
    render(
        f'<h1 class="page-title">{esc(title)}</h1><div class="page-rule"></div>'
        f'<p class="page-sub">{esc(subtitle)}</p>'
    )


def stats_strip(items: list[tuple[str, str, str]], text_first: bool = False) -> None:
    cells = []
    for index, (label, value, note) in enumerate(items):
        css = "stat-value is-text" if (text_first and index == 0) else "stat-value"
        cells.append(
            f'<div class="stat"><div class="stat-label">{esc(label)}</div>'
            f'<div class="{css}">{esc(value)}</div><div class="stat-note">{esc(note)}</div></div>'
        )
    render(f'<div class="stats">{"".join(cells)}</div>')


def current_profile() -> Profile | None:
    return st.session_state.get("study_profile")


def current_docs() -> list[Document]:
    return st.session_state.get("study_docs", [])


def remove_doc(sha: str) -> None:
    st.session_state["study_docs"] = [d for d in current_docs() if d["sha"] != sha]


def next_step() -> tuple[str, str]:
    """Label and target page for the main call to action."""
    if not current_profile():
        return "Set up my plan", "Setup"
    if not current_docs():
        return "Add my materials", "Library"
    return "Open my roadmap", "Roadmap"


# =====================================================================
# Chrome: state, navigation, footer
# =====================================================================
def init_state() -> None:
    st.session_state.setdefault("study_docs", [])
    st.session_state.setdefault("study_profile", None)
    st.session_state.setdefault("flash", [])
    st.session_state.setdefault("upload_gen", 0)


def apply_pending_navigation() -> None:
    """Must run before the nav radio is created (widget state is locked afterwards)."""
    target = st.session_state.pop("_goto", None)
    if target in NAV_PAGES:
        st.session_state["nav"] = target
    if st.session_state.get("nav") not in NAV_PAGES:
        st.session_state["nav"] = NAV_PAGES[0]


def render_topbar() -> str:
    with st.container(key="topbar"):
        left, right = st.columns([1, 2.6], vertical_alignment="center")
        with left:
            st.markdown(BRAND_HTML, unsafe_allow_html=True)
        with right:
            return st.radio("Navigate", NAV_PAGES, key="nav", horizontal=True, label_visibility="collapsed")


def render_footer() -> None:
    render(
        '<div class="foot"><p class="fineprint">No account needed. Your files are read inside this app session '
        "and are not sent to an AI service. Always check extracted text against your originals, especially "
        "formulas, tables and scanned pages.</p></div>"
    )


# =====================================================================
# Pages
# =====================================================================
def page_overview() -> None:
    profile = current_profile()
    docs = current_docs()
    topics = clean_topic_lines(profile["topics_raw"]) if profile else []

    label, target = next_step()
    with st.container(key="hero"):
        st.markdown(HERO_HTML, unsafe_allow_html=True)
        st.button(label, key="hero_cta", on_click=go, args=(target,))

    if profile:
        days = (profile["exam_date"] - date.today()).days
        days_value = "Today" if days == 0 else ("Passed" if days < 0 else str(days))
    else:
        days_value = "—"
    stats_strip(
        [
            ("Days to exam", days_value, "" if profile else "Set your exam date"),
            ("Daily target", f"{profile['minutes']} min" if profile else "—", "Planned study time"),
            ("Documents", str(len(docs)), "Notes and past papers"),
            ("Topics", str(len(topics)) if profile else "—", "In your roadmap"),
        ]
    )

    left, right = st.columns([1.35, 1], gap="large")
    steps = [
        ("Set your target", "Choose the subject, exam date and a realistic daily study time.", bool(profile), "Done", "To do"),
        ("Add your materials", "Upload class notes and previous-year question papers.", bool(docs), "Done", "To do"),
        ("Organize your topics", "List the chapters or topics you need to cover.", bool(topics), "Done", "To do"),
        ("Follow your roadmap", "Work through the schedule one day at a time.", bool(profile), "Ready", "Locked"),
    ]
    with left:
        with st.container(key="box-flow"):
            rows = "".join(
                f'<div class="flow-row{" is-done" if done else ""}">'
                f'<div class="flow-num">{"✓" if done else index}</div>'
                f'<div class="flow-body"><div class="flow-title">{esc(title)}</div>'
                f'<div class="flow-detail">{esc(detail)}</div></div>'
                f'<div class="flow-state">{esc(on if done else off)}</div></div>'
                for index, (title, detail, done, on, off) in enumerate(steps, start=1)
            )
            render(f'<h3 class="box-title">Your study path</h3><div class="flow">{rows}</div>')
    with right:
        with st.container(key="box-actions"):
            render(
                '<h3 class="box-title">Pick up where you left off</h3>'
                '<p class="box-sub">Jump straight to the part of your plan you want to work on.</p>'
            )
            st.button("Study setup", key="act_setup", on_click=go, args=("Setup",), **stretch(st.button))
            st.button("Document library", key="act_library", on_click=go, args=("Library",), **stretch(st.button))
            st.button(
                "Study roadmap",
                key="act_roadmap",
                on_click=go,
                args=("Roadmap",),
                disabled=profile is None,
                **stretch(st.button),
            )

    notice(
        "info",
        "AI topic analysis and automatic past-paper pattern detection are not connected yet. "
        "Your roadmap is built from simple rules using the topics and time you enter.",
    )


def page_setup() -> None:
    page_header("Study setup", "Tell StudyAI what you’re preparing for. You can change these details whenever you need.")
    current: dict[str, Any] = dict(current_profile() or {})
    today = date.today()
    default_exam = max(current.get("exam_date", today + timedelta(days=30)), today)

    confidence_options = list(CONFIDENCE_LEVELS)
    previous = current.get("confidence", DEFAULT_CONFIDENCE)
    confidence_index = confidence_options.index(previous) if previous in confidence_options else 1

    with st.container(key="box-setup"):
        with st.form("setup_form"):
            col1, col2 = st.columns(2, gap="large")
            with col1:
                subject = st.text_input(
                    "Subject", value=current.get("subject", ""), placeholder="e.g. Physics", max_chars=80
                )
                exam_day = st.date_input("Exam date", value=default_exam, min_value=today)
            with col2:
                minutes = st.slider(
                    "Available study time each day", 15, 240, int(current.get("minutes", 60)), 15, format="%d minutes"
                )
                confidence = st.selectbox("How confident do you feel?", confidence_options, index=confidence_index)
            topics_raw = st.text_area(
                "Topics or chapters to study",
                value=current.get("topics_raw", ""),
                placeholder="One topic per line, e.g.\nMotion in a Straight Line\nLaws of Motion\nWork, Energy and Power",
                height=150,
                max_chars=8000,
                help="Enter topics from your syllabus. Separate them with commas or put each on a new line.",
            )
            saved = st.form_submit_button("Save and build roadmap", **stretch(st.form_submit_button))

    if not saved:
        return
    if not subject.strip():
        notice("error", "Enter a subject before saving.")
    elif not isinstance(exam_day, date) or exam_day < today:
        notice("error", "Choose today or a future date for your exam.")
    else:
        st.session_state["study_profile"] = {
            "subject": subject.strip(),
            "exam_date": exam_day,
            "minutes": int(minutes),
            "confidence": confidence,
            "topics_raw": topics_raw,
        }
        flash("success", "Setup saved. Your roadmap is ready.")
        go("Roadmap")
        st.rerun()


def import_documents(notes: list[Any], papers: list[Any]) -> None:
    """Read the chosen uploads into the session library and queue a summary message."""
    incoming = [(f, CATEGORY_NOTES) for f in notes] + [(f, CATEGORY_PAPER) for f in papers]
    if not incoming:
        flash("warning", "Choose at least one file to import.")
        return

    docs = current_docs()
    known = {d["sha"] for d in docs}
    added = duplicates = skipped = 0
    errors: list[str] = []

    with st.spinner("Reading your documents…"):
        for upload, category in incoming:
            if len(docs) >= MAX_FILES:
                skipped += 1
                continue
            doc = extract_document(upload.name, upload.getvalue())
            if doc["error"]:
                errors.append(f"{doc['name']}: {doc['error']}")
                continue
            if doc["sha"] in known:
                duplicates += 1
                continue
            doc["category"] = category
            docs.append(doc)
            known.add(doc["sha"])
            added += 1

    st.session_state["study_docs"] = docs
    if added:
        message = f"Imported {added} new document{'s' if added != 1 else ''}."
        if duplicates:
            message += f" Skipped {duplicates} duplicate{'s' if duplicates != 1 else ''}."
        flash("success", message)
    elif duplicates and not errors:
        flash("info", "Those documents are already in your library.")
    if skipped:
        flash("warning", f"Your library holds up to {MAX_FILES} documents, so {skipped} file{'s were' if skipped != 1 else ' was'} not imported. Remove some first.")
    if errors:
        flash("error", "\n".join(errors))
    if added or duplicates:
        st.session_state["upload_gen"] += 1  # resets the uploaders


def page_library() -> None:
    page_header(
        "Library", "Add your notes and past papers. StudyAI extracts selectable text so you can check what was imported."
    )
    if PdfReader is None:
        notice("warning", "PDF reading needs the optional pypdf package. Run: python -m pip install pypdf. TXT files work without it.")

    generation = st.session_state["upload_gen"]
    with st.container(key="box-upload"):
        with st.form("upload_form"):
            notes = st.file_uploader(
                "Class notes and study materials", type=["pdf", "txt"], accept_multiple_files=True, key=f"notes_{generation}"
            )
            papers = st.file_uploader(
                "Previous-year question papers", type=["pdf", "txt"], accept_multiple_files=True, key=f"papers_{generation}"
            )
            submitted = st.form_submit_button("Import documents", **stretch(st.form_submit_button))

    if submitted:
        import_documents(notes or [], papers or [])
        st.rerun()

    docs = current_docs()
    render(f'<h3 class="box-title" style="margin-top:1.6rem">Imported files ({len(docs)})</h3>')
    if not docs:
        notice("info", "Your library is empty. Add a PDF or TXT file above to get started.")
    for doc in docs:
        with st.expander(f"{escape_markdown(doc['name'])} ({doc['category'].lower()})", expanded=False):
            st.caption(f"{doc['category']} · {doc['size'] / 1024:.1f} KB · ID {doc['sha']}")
            for warning in doc["warnings"]:
                notice("warning", warning)
            st.caption(f"Extracted {len(doc['text']):,} characters.")
            if doc["text"]:
                st.text_area(
                    "Extracted text preview",
                    value=doc["text"][:PREVIEW_CHARS],
                    height=220,
                    key=f"preview_{doc['sha']}",
                    disabled=True,
                )
                if len(doc["text"]) > PREVIEW_CHARS:
                    st.caption(f"Preview limited to the first {PREVIEW_CHARS:,} characters.")
            st.button("Remove file", key=f"remove_{doc['sha']}", on_click=remove_doc, args=(doc["sha"],))


def roadmap_rows(plan: list[PlanItem], today: date) -> str:
    rows = []
    for item in plan:
        total = item["learn"] + item["practice"]
        learn_pct = round(100 * item["learn"] / total) if total else 100
        span = (item["end"] - item["start"]).days + 1
        is_now = item["start"] <= today <= item["end"]
        dates = item["start"].strftime("%d %b")
        if item["end"] != item["start"]:
            dates += " – " + item["end"].strftime("%d %b")
        badge = '<div class="rm-badge">Today</div>' if is_now else "<div></div>"
        rows.append(
            f'<div class="rm-row{" is-now" if is_now else ""}">'
            f'<div><div class="rm-dates">{esc(dates)}</div><div class="rm-span">{span} day{"s" if span != 1 else ""}</div></div>'
            f'<div><div class="rm-topic">{esc(item["topic"])}</div>'
            f'<div class="rm-bar"><span class="rm-learn" style="width:{learn_pct}%"></span>'
            f'<span class="rm-practice" style="width:{100 - learn_pct}%"></span></div>'
            f'<div class="rm-legend">Learn {item["learn"]} min &nbsp;/&nbsp; Practice {item["practice"]} min</div></div>'
            f"{badge}</div>"
        )
    return f'<div class="rm">{"".join(rows)}</div>'


def page_roadmap() -> None:
    page_header("Study roadmap", "A day-by-day schedule built from your exam date, daily time and topics.")
    profile = current_profile()
    if not profile:
        notice("info", "Save your subject, exam date and daily study time in Setup to create a roadmap.")
        st.button("Go to Setup", key="rm_go_setup", on_click=go, args=("Setup",))
        return

    today = date.today()
    days_left = (profile["exam_date"] - today).days
    topics = clean_topic_lines(profile["topics_raw"])
    plan = build_plan(topics, profile["exam_date"], profile["minutes"], profile["confidence"], today)

    if days_left < 0:
        notice("warning", "Your exam date has passed. Update it in Setup to build a new roadmap.")
    if not topics:
        notice("info", "You haven’t listed any topics, so this roadmap uses a general plan. Add your chapters in Setup for a tailored one.")

    days_value = "Today" if days_left == 0 else ("Passed" if days_left < 0 else str(days_left))
    stats_strip(
        [
            ("Subject", profile["subject"], ""),
            ("Exam date", profile["exam_date"].strftime("%d %b %Y"), ""),
            ("Days remaining", days_value, ""),
            ("Daily study time", f"{profile['minutes']} min", ""),
        ],
        text_first=True,
    )

    render(roadmap_rows(plan, today))
    st.markdown("")
    st.caption(
        "This is a rule-based draft schedule using the topics and time you entered. "
        "Adjust it to match your teacher’s priorities. It is kept in this session only, not saved to an account."
    )
    col1, col2, _ = st.columns([1, 1, 2])
    with col1:
        st.download_button(
            "Download CSV",
            data=roadmap_csv(plan),
            file_name="studyai_roadmap.csv",
            mime="text/csv",
            key="dl_roadmap",
            **stretch(st.download_button),
        )
    with col2:
        st.button("Edit setup", key="rm_edit_setup", on_click=go, args=("Setup",), **stretch(st.button))


PAGES = {
    "Overview": page_overview,
    "Setup": page_setup,
    "Library": page_library,
    "Roadmap": page_roadmap,
}


# =====================================================================
# Entry point
# =====================================================================
def streamlit_version() -> tuple[int, int]:
    parts = [int(p) for p in re.findall(r"\d+", getattr(st, "__version__", "0"))[:2]]
    return (parts + [0, 0])[0], (parts + [0, 0])[1]


def main() -> None:
    st.set_page_config(
        page_title=f"{APP_NAME} | Your study workspace",
        page_icon=":material/school:",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    if streamlit_version() < MIN_STREAMLIT:
        st.error(
            f"{APP_NAME} needs Streamlit {MIN_STREAMLIT[0]}.{MIN_STREAMLIT[1]} or newer. "
            'Run: python -m pip install -U "streamlit>=1.40"'
        )
        st.stop()

    init_state()
    inject_theme()
    apply_pending_navigation()

    page = render_topbar()
    render_flash()
    PAGES[page]()
    render_footer()
    inject_fx()


if __name__ == "__main__":
    main()
