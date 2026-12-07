
import os
import re
import json
import sqlite3
import secrets
import mimetypes
import base64
import urllib.request
import urllib.error

from pathlib import Path
from datetime import datetime
from flask import Flask, render_template, request, jsonify, session, send_file
from werkzeug.utils import secure_filename
from werkzeug.exceptions import RequestEntityTooLarge


# --------------------------------------------------
# APP CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)
DB = DATA / "briefready.sqlite3"

app = Flask(__name__)

app.config.update(
    SECRET_KEY=os.environ.get("SECRET_KEY") or secrets.token_hex(32),
    MAX_CONTENT_LENGTH=8 * 1024 * 1024,
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=os.environ.get("COOKIE_SECURE", "true").lower() == "true",
)

# Grok / xAI configuration
GROK_API_KEY = os.environ.get("XAI_API_KEY", "").strip()
GROK_MODEL = os.environ.get("GROK_MODEL", "grok-3-mini").strip()
GROK_API_URL = "https://api.x.ai/v1/chat/completions"


# --------------------------------------------------
# DATABASE
# --------------------------------------------------

def connect():
    c = sqlite3.connect(DB)
    c.row_factory = sqlite3.Row
    return c


def init_db():
    with connect() as c:
        c.execute("""
            CREATE TABLE IF NOT EXISTS projects (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                owner TEXT,
                title TEXT,
                source TEXT,
                analysis TEXT,
                created TEXT
            )
        """)


# --------------------------------------------------
# SESSION AND SECURITY
# --------------------------------------------------

def owner():
    if "owner" not in session:
        session["owner"] = secrets.token_urlsafe(24)

    if "csrf" not in session:
        session["csrf"] = secrets.token_urlsafe(32)

    return session["owner"]


@app.before_request
def prepare():
    owner()


@app.after_request
def headers(resp):
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["X-Frame-Options"] = "DENY"
    resp.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"

    resp.headers["Content-Security-Policy"] = (
        "default-src 'self'; "
        "img-src 'self' data: blob:; "
        "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
        "font-src 'self' https://fonts.gstatic.com; "
        "script-src 'self'; "
        "connect-src 'self'; "
        "object-src 'none'; "
        "frame-ancestors 'none'"
    )

    return resp


def check_csrf():
    token = request.headers.get("X-CSRF-Token", "")
    return bool(
        token and secrets.compare_digest(
            token, session.get("csrf", "")
        )
    )


# --------------------------------------------------
# GROK API CONNECTION
# Uses xAI's OpenAI-compatible chat completions API
# --------------------------------------------------

def grok_request(messages, json_mode=False, max_tokens=5000):
    if not GROK_API_KEY:
        raise RuntimeError(
            "Grok API key is missing. Add XAI_API_KEY in Render Environment."
        )

    payload = {
        "model": GROK_MODEL,
        "messages": messages,
        "max_tokens": max_tokens
    }

    if json_mode:
        payload["response_format"] = {"type": "json_object"}

    body = json.dumps(payload).encode("utf-8")

    req = urllib.request.Request(
        GROK_API_URL,
        data=body,
        headers={
            "Authorization": "Bearer " + GROK_API_KEY,
            "Content-Type": "application/json"
        },
        method="POST"
    )

    try:
        with urllib.request.urlopen(req, timeout=120) as response:
            result = json.loads(response.read().decode("utf-8"))

    except urllib.error.HTTPError as e:
        error_body = e.read().decode("utf-8", errors="replace")

        try:
            error_data = json.loads(error_body)
            message = (
                error_data.get("error", {}).get("message")
                or error_data.get("message")
                or error_body
            )
        except (json.JSONDecodeError, AttributeError):
            message = error_body or str(e)

        app.logger.error("Grok API HTTP error %s: %s", e.code, message)

        raise RuntimeError(
            "Grok API error (" + str(e.code) + "): " + str(message)[:700]
        )

    except urllib.error.URLError as e:
        app.logger.exception("Could not connect to Grok API")
        raise RuntimeError(
            "Could not connect to Grok API. Check the Render service connection."
        ) from e

    except TimeoutError as e:
        raise RuntimeError("Grok API request timed out. Please try again.") from e

    except json.JSONDecodeError as e:
        raise RuntimeError("Grok returned an invalid API response.") from e

    choices = result.get("choices", [])

    if not choices:
        raise RuntimeError("Grok returned an empty response.")

    content = choices[0].get("message", {}).get("content", "")

    if isinstance(content, list):
        content = "".join(
            part.get("text", "")
            for part in content
            if isinstance(part, dict)
        )

    if not isinstance(content, str) or not content.strip():
        raise RuntimeError("Grok returned an empty message.")

    return content.strip()


# --------------------------------------------------
# FILE EXTRACTION
# --------------------------------------------------

def extract_upload(f):
    name = secure_filename(f.filename or "")
    ext = Path(name).suffix.lower()

    if ext not in {".txt", ".md", ".eml", ".pdf", ".docx"}:
        raise ValueError(
            "Supported documents: TXT, MD, EML, PDF and DOCX."
        )

    temp = DATA / (secrets.token_hex(12) + ext)
    f.save(temp)

    try:
        if ext in {".txt", ".md", ".eml"}:
            return temp.read_text(
                encoding="utf-8", errors="replace"
            )[:100000]

        if ext == ".pdf":
            from pypdf import PdfReader
            return "\n".join(
                p.extract_text() or ""
                for p in PdfReader(str(temp)).pages
            )[:100000]

        from docx import Document
        return "\n".join(
            p.text for p in Document(str(temp)).paragraphs
        )[:100000]

    finally:
        temp.unlink(missing_ok=True)


def image_data_url(image_bytes, image_mime):
    encoded = base64.b64encode(image_bytes).decode("ascii")
    return "data:" + image_mime + ";base64," + encoded


# --------------------------------------------------
# FALLBACK TEXT ANALYSIS
# --------------------------------------------------

def analyze_text(source):
    sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+|\n+", source)
        if s.strip()
    ]

    vague = {
        "modern": "Design direction needs examples or a style reference.",
        "simple": "The expected user journey and functionality need clarification.",
        "user-friendly": "Usability expectations are not measurable yet.",
        "quickly": "No exact delivery date is stated.",
        "asap": "No exact deadline is stated.",
        "soon": "No exact deadline is stated.",
        "high quality": "Quality and acceptance criteria are not defined."
    }

    confirmed = []
    unclear = []

    for sentence in sentences:
        low = sentence.lower()
        terms = [t for t in vague if t in low]

        if terms:
            for term in terms:
                unclear.append({
                    "text": sentence,
                    "source": sentence,
                    "reason": vague[term]
                })

        elif re.search(
            r"\b(website|web app|mobile app|dashboard|landing page|"
            r"online store|e-commerce|booking system|login|payment|"
            r"admin panel|contact form|portfolio)\b",
            low
        ):
            confirmed.append({
                "text": sentence,
                "source": sentence
            })

    checks = [
        ("Pages and scope", r"\b(page|pages|home|about|services|contact|dashboard)\b",
         "Which pages or screens must the project include?"),
        ("Features", r"\b(feature|features|login|payment|booking|search|filter|checkout|form)\b",
         "Which specific functions must users be able to perform?"),
        ("Content and assets", r"\b(content|copy|images|logo|video|provided by|supply)\b",
         "Who will provide the text, images, logo and other assets?"),
        ("Deadline", r"\b(deadline|due date|deliver by|milestone|by \w+)\b",
         "What is the target delivery date and are there milestones?"),
        ("Budget", r"\b(budget|₹|rs\.?|inr|payment|cost|price|fee)\b",
         "What budget range and payment milestones have been agreed?"),
        ("Target users", r"\b(customer|customers|audience|users|visitors|students)\b",
         "Who are the primary users of the project?"),
        ("Acceptance criteria", r"\b(approved|acceptance|revisions|done when|completion criteria)\b",
         "What will make the final delivery acceptable?"),
        ("Responsibilities", r"\b(client will|we will|you will|responsible|hosting|maintain)\b",
         "Who handles hosting, maintenance, approvals and content?")
    ]

    missing = []
    questions = []

    for label, pattern, question in checks:
        if not re.search(pattern, source, re.I):
            missing.append({
                "item": label,
                "reason": "Not clearly specified in the supplied request."
            })
            questions.append({
                "priority": "Important",
                "topic": label,
                "question": question
            })

    for item in unclear:
        questions.append({
            "priority": "Important",
            "topic": "Clarify vague wording",
            "question": "What specifically do you mean by: " + item["text"] + "?"
        })

    return {
        "confirmed": confirmed,
        "unclear": unclear,
        "missing": missing,
        "questions": questions,
        "summary": (
            "First-pass review only. Confirm every finding with the client "
            "before treating it as agreed scope."
        ),
        "editable_brief": "\n".join(
            ["PROJECT BRIEF", "", "CONFIRMED SCOPE"]
            + ["- " + x["text"] for x in confirmed]
            + ["", "UNCLEAR"]
            + ["- " + x["text"] for x in unclear]
            + ["", "MISSING / TO BE CONFIRMED"]
            + ["- " + x["item"] for x in missing]
        )
    }


# --------------------------------------------------
# GROK PROJECT ANALYSIS
# --------------------------------------------------

def grok_analyze(source, image_bytes=None, image_mime=None):
    instruction = """
You are BriefReady, a careful project-brief analyst for freelancers
and small teams.

Analyze only what is present in the client's request and any supplied
reference image.

Never invent client commitments. Never infer missing details as facts.

Return ONLY valid JSON with this exact structure:

{
  "confirmed": [
    {"text": "explicit requirement", "source": "exact short quote"}
  ],
  "unclear": [
    {
      "text": "ambiguous wording or requirement",
      "source": "exact short quote",
      "reason": "why it needs clarification"
    }
  ],
  "missing": [
    {"item": "decision area", "reason": "not stated in request"}
  ],
  "questions": [
    {
      "priority": "High or Normal",
      "topic": "topic",
      "question": "specific question for client"
    }
  ],
  "summary": "short plain-language overview",
  "editable_brief": "Markdown project brief using confirmed facts only.
  Mark unknown details as To be confirmed."
}

Use exact evidence quotes wherever possible.

Check scope, pages, features, content, assets, deadline, budget,
users, platform, integrations, accessibility, acceptance criteria,
responsibilities and maintenance when relevant.

If a section has no items, return an empty array.

If an image is supplied, describe only relevant visible details.
Do not treat visual guesses as confirmed client instructions.
"""

    user_content = [
        {
            "type": "text",
            "text": "CLIENT REQUEST:\n" + source
        }
    ]

    if image_bytes and image_mime:
        user_content.append({
            "type": "image_url",
            "image_url": {
                "url": image_data_url(image_bytes, image_mime)
            }
        })

    messages = [
        {"role": "system", "content": instruction},
        {"role": "user", "content": user_content}
    ]

    raw = grok_request(messages, json_mode=True)

    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        app.logger.error("Grok returned invalid analysis JSON")
        raise RuntimeError(
            "Grok returned an unreadable analysis. Please try again."
        )

    for key in ("confirmed", "unclear", "missing", "questions"):
        if not isinstance(data.get(key), list):
            data[key] = []

    if not isinstance(data.get("editable_brief"), str):
        data["editable_brief"] = ""

    if not isinstance(data.get("summary"), str):
        data["summary"] = "Grok completed a first-pass review."

    return data


# --------------------------------------------------
# HOME AND STATUS
# --------------------------------------------------

@app.get("/")
def home():
    return render_template("index.html", csrf=session["csrf"])


@app.get("/api/status")
def status():
    return jsonify(
        provider="Grok",
        configured=bool(GROK_API_KEY),
        model=GROK_MODEL
    )


# --------------------------------------------------
# PROJECT HISTORY
# --------------------------------------------------

@app.get("/api/projects")
def projects():
    with connect() as c:
        rows = c.execute(
            """
            SELECT id, title, created
            FROM projects
            WHERE owner=?
            ORDER BY id DESC
            LIMIT 50
            """,
            (owner(),)
        ).fetchall()

    return jsonify([dict(r) for r in rows])


@app.get("/api/projects/<int:pid>")
def get_project(pid):
    with connect() as c:
        r = c.execute(
            "SELECT * FROM projects WHERE id=? AND owner=?",
            (pid, owner())
        ).fetchone()

    if not r:
        return jsonify(error="Project not found."), 404

    return jsonify(
        id=r["id"],
        title=r["title"],
        source=r["source"],
        analysis=json.loads(r["analysis"])
    )


@app.post("/api/projects/<int:pid>/update")
def update_project(pid):
    if not check_csrf():
        return jsonify(error="Session expired. Refresh the page."), 400

    data = request.get_json(silent=True) or {}
    brief = str(data.get("brief", ""))[:30000]
    title = str(data.get("title", "Untitled"))[:120]

    with connect() as c:
        r = c.execute(
            "SELECT analysis FROM projects WHERE id=? AND owner=?",
            (pid, owner())
        ).fetchone()

        if not r:
            return jsonify(error="Project not found."), 404

        analysis = json.loads(r["analysis"])
        analysis["user_edited_brief"] = brief

        c.execute(
            """
            UPDATE projects
            SET analysis=?, title=?
            WHERE id=? AND owner=?
            """,
            (json.dumps(analysis), title, pid, owner())
        )

    return jsonify(ok=True)


# --------------------------------------------------
# ANALYZE PROJECT REQUEST
# --------------------------------------------------

@app.post("/api/analyze")
def analyze():
    if not check_csrf():
        return jsonify(
            error="Session expired. Refresh the page and try again."
        ), 400

    source = (request.form.get("text") or "").strip()
    f = request.files.get("file")

    image_bytes = None
    image_mime = None

    if f and f.filename:
        ext = Path(secure_filename(f.filename)).suffix.lower()

        if ext in {".png", ".jpg", ".jpeg", ".webp"}:
            image_bytes = f.read()
            image_mime = (
                f.mimetype or mimetypes.guess_type(f.filename)[0]
            )

            if not image_mime or not image_mime.startswith("image/"):
                return jsonify(error="Unsupported image format."), 400

        else:
            try:
                source = (source + "\n" + extract_upload(f)).strip()
            except Exception as e:
                return jsonify(error=str(e)), 400

    if len(source) < 12 and not image_bytes:
        return jsonify(
            error="Paste a longer client request or attach a supported file/image."
        ), 400

    if len(source) > 100000:
        return jsonify(
            error="Request is too long. Maximum 100,000 characters."
        ), 400

    try:
        result = grok_analyze(
            source or (
                "Please review the attached project reference image "
                "and identify visible project requirements versus assumptions."
            ),
            image_bytes,
            image_mime
        )

    except Exception as e:
        app.logger.exception("Grok analysis failed")
        return jsonify(error=str(e)), 503

    result["summary"] = (
        result.get("summary")
        or "Grok completed a first-pass review. Confirm all findings with the client."
    )

    title = (
        request.form.get("title") or "Untitled project"
    ).strip()[:120]

    with connect() as c:
        cur = c.execute(
            """
            INSERT INTO projects(owner,title,source,analysis,created)
            VALUES(?,?,?,?,?)
            """,
            (
                owner(),
                title,
                source,
                json.dumps(result),
                datetime.utcnow().isoformat() + "Z"
            )
        )

        result["project_id"] = cur.lastrowid

    return jsonify(source=source, analysis=result)


# --------------------------------------------------
# TXT AND PDF EXPORT
# --------------------------------------------------

@app.get("/api/export/<int:pid>/<kind>")
def export(pid, kind):
    with connect() as c:
        r = c.execute(
            "SELECT * FROM projects WHERE id=? AND owner=?",
            (pid, owner())
        ).fetchone()

    if not r:
        return jsonify(error="Project not found."), 404

    analysis = json.loads(r["analysis"])

    lines = [
        r["title"],
        "",
        "ORIGINAL REQUEST",
        r["source"],
        "",
        "CONFIRMED"
    ]

    lines += [
        "- " + x.get("text", "")
        + " | Source: " + x.get("source", "")
        for x in analysis.get("confirmed", [])
    ]

    lines += ["", "UNCLEAR"]

    lines += [
        "- " + x.get("text", "")
        + " | " + x.get("reason", "")
        for x in analysis.get("unclear", [])
    ]

    lines += ["", "MISSING"]

    lines += [
        "- " + x.get("item", "")
        + ": " + x.get("reason", "")
        for x in analysis.get("missing", [])
    ]

    lines += ["", "CLIENT QUESTIONS"]

    lines += [
        "- " + x.get("question", "")
        for x in analysis.get("questions", [])
    ]

    if kind == "txt":
        path = DATA / f"brief-{pid}.txt"
        path.write_text("\n".join(lines), encoding="utf-8")

        return send_file(
            path,
            as_attachment=True,
            download_name=f"briefready-{pid}.txt"
        )

    if kind == "pdf":
        try:
            from reportlab.platypus import (
                SimpleDocTemplate, Paragraph, Spacer
            )
            from reportlab.lib.styles import getSampleStyleSheet
            from reportlab.lib.pagesizes import A4
            from reportlab.lib.units import mm
            from xml.sax.saxutils import escape

            path = DATA / f"brief-{pid}.pdf"
            styles = getSampleStyleSheet()
            story = []

            for line in lines:
                if line in {
                    "CONFIRMED",
                    "UNCLEAR",
                    "MISSING",
                    "CLIENT QUESTIONS",
                    "ORIGINAL REQUEST"
                }:
                    story.append(
                        Paragraph(escape(line), styles["Heading2"])
                    )
                elif line:
                    story.append(
                        Paragraph(escape(line), styles["BodyText"])
                    )

                story.append(Spacer(1, 2 * mm))

            SimpleDocTemplate(
                str(path),
                pagesize=A4,
                leftMargin=18 * mm,
                rightMargin=18 * mm
            ).build(story)

            return send_file(
                path,
                as_attachment=True,
                download_name=f"briefready-{pid}.pdf"
            )

        except ImportError:
            return jsonify(
                error="PDF dependency missing. Install requirements.txt."
            ), 500

    return jsonify(error="Unsupported export format."), 400


# --------------------------------------------------
# GROK CHAT ASSISTANT
# --------------------------------------------------

@app.post("/api/chat")
def chat():
    if not check_csrf():
        return jsonify(
            error="Session expired. Refresh the page and try again."
        ), 400

    message = (request.form.get("message") or "").strip()
    history_raw = request.form.get("history", "[]")

    try:
        history = json.loads(history_raw)
        if not isinstance(history, list):
            history = []
    except json.JSONDecodeError:
        history = []

    image = request.files.get("image")
    image_bytes = None
    image_mime = None

    if image and image.filename:
        image_bytes = image.read()
        image_mime = (
            image.mimetype or mimetypes.guess_type(image.filename)[0]
        )

        if not image_mime or not image_mime.startswith("image/"):
            return jsonify(error="Please attach a supported image."), 400

    if not message and not image_bytes:
        return jsonify(
            error="Write a message or attach an image first."
        ), 400

    system_prompt = (
        "You are BriefReady AI, a helpful general-purpose assistant "
        "with special expertise in project briefs, freelancing, web "
        "development, requirements, client communication and productivity. "
        "Answer accurately, clearly and naturally. Do not claim uncertain "
        "details as facts."
    )

    messages = [
        {"role": "system", "content": system_prompt}
    ]

    for item in history[-12:]:
        if not isinstance(item, dict):
            continue

        role = item.get("role")
        text = item.get("text")

        if role == "user" and isinstance(text, str):
            messages.append({
                "role": "user",
                "content": text[:5000]
            })

        elif role == "model" and isinstance(text, str):
            messages.append({
                "role": "assistant",
                "content": text[:5000]
            })

    if image_bytes:
        user_content = []

        if message:
            user_content.append({
                "type": "text",
                "text": message
            })

        user_content.append({
            "type": "image_url",
            "image_url": {
                "url": image_data_url(image_bytes, image_mime)
            }
        })

        messages.append({
            "role": "user",
            "content": user_content
        })

    else:
        messages.append({
            "role": "user",
            "content": message
        })

    try:
        reply = grok_request(messages, max_tokens=4000)

        return jsonify(
            reply=reply,
            mode="grok"
        )

    except Exception as e:
        app.logger.exception("Grok chat failed")
        return jsonify(error=str(e)), 503


# --------------------------------------------------
# ERROR HANDLING
# --------------------------------------------------

@app.errorhandler(RequestEntityTooLarge)
def too_large(_):
    return jsonify(
        error="Upload exceeds the 8 MB limit."
    ), 413


# --------------------------------------------------
# START DATABASE AND APP
# --------------------------------------------------

init_db()

if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False
    )
