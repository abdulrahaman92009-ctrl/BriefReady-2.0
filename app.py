import os, re, json, sqlite3, secrets, mimetypes
from pathlib import Path
from datetime import datetime
from flask import Flask, render_template, request, jsonify, session, send_file
from werkzeug.utils import secure_filename
from werkzeug.exceptions import RequestEntityTooLarge

try:
    from google import genai
    from google.genai import types
except ImportError:
    genai = None
    types = None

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

def connect():
    c = sqlite3.connect(DB)
    c.row_factory = sqlite3.Row
    return c

def init_db():
    with connect() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS projects (
            id INTEGER PRIMARY KEY AUTOINCREMENT, owner TEXT, title TEXT,
            source TEXT, analysis TEXT, created TEXT)""")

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
        "default-src 'self'; img-src 'self' data: blob:; "
        "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
        "font-src 'self' https://fonts.gstatic.com; script-src 'self'; "
        "connect-src 'self'; object-src 'none'; frame-ancestors 'none'"
    )
    return resp

def check_csrf():
    token = request.headers.get("X-CSRF-Token", "")
    return bool(token and secrets.compare_digest(token, session.get("csrf", "")))

def extract_upload(f):
    name = secure_filename(f.filename or "")
    ext = Path(name).suffix.lower()
    if ext not in {".txt", ".md", ".eml", ".pdf", ".docx"}:
        raise ValueError("Supported files: TXT, MD, EML, PDF and DOCX.")
    temp = DATA / (secrets.token_hex(12) + ext)
    f.save(temp)
    try:
        if ext in {".txt", ".md", ".eml"}:
            return temp.read_text(encoding="utf-8", errors="replace")[:100000]
        if ext == ".pdf":
            from pypdf import PdfReader
            return "\n".join(p.extract_text() or "" for p in PdfReader(str(temp)).pages)[:100000]
        from docx import Document
        return "\n".join(p.text for p in Document(str(temp)).paragraphs)[:100000]
    finally:
        temp.unlink(missing_ok=True)

def analyze_text(source):
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", source) if s.strip()]
    vague = {
        "modern": "Design direction needs examples or a style reference.",
        "simple": "The expected user journey and functionality need clarification.",
        "user-friendly": "Usability expectations are not measurable yet.",
        "quickly": "No exact delivery date is stated.",
        "asap": "No exact deadline is stated.",
        "soon": "No exact deadline is stated.",
        "high quality": "Quality and acceptance criteria are not defined."
    }
    confirmed, unclear = [], []
    for s in sentences:
        low = s.lower()
        terms = [t for t in vague if t in low]
        if terms:
            for term in terms:
                unclear.append({"text": s, "source": s, "reason": vague[term]})
        elif re.search(r"\b(website|web app|mobile app|dashboard|landing page|online store|e-commerce|booking system|login|payment|admin panel|contact form|portfolio)\b", low):
            confirmed.append({"text": s, "source": s})
    checks = [
        ("Pages and scope", r"\b(page|pages|home|about|services|contact|dashboard)\b", "Which pages or screens must the project include?"),
        ("Features", r"\b(feature|features|login|payment|booking|search|filter|checkout|form)\b", "Which specific functions must users be able to perform?"),
        ("Content and assets", r"\b(content|copy|images|logo|video|provided by|supply)\b", "Who will provide the text, images, logo and other assets?"),
        ("Deadline", r"\b(deadline|due date|deliver by|milestone|by \w+)\b", "What is the target delivery date and are there milestones?"),
        ("Budget", r"\b(budget|₹|rs\.?|inr|payment|cost|price|fee)\b", "What budget range and payment milestones have been agreed?"),
        ("Target users", r"\b(customer|customers|audience|users|visitors|students)\b", "Who are the primary users of the project?"),
        ("Acceptance criteria", r"\b(approved|acceptance|revisions|done when|completion criteria)\b", "What will make the final delivery acceptable?"),
        ("Responsibilities", r"\b(client will|we will|you will|responsible|hosting|maintain)\b", "Who handles hosting, maintenance, approvals and content?")
    ]
    missing = [{"item": label, "reason": "Not clearly specified in the supplied request."}
               for label, pattern, question in checks if not re.search(pattern, source, re.I)]
    questions = [{"priority": "Important", "topic": label, "question": q}
                 for label, pattern, q in checks if not re.search(pattern, source, re.I)]
    for item in unclear:
        questions.append({"priority": "Important", "topic": "Clarify vague wording",
                          "question": "What specifically do you mean by: " + item["text"] + "?"})
    return {
        "confirmed": confirmed, "unclear": unclear, "missing": missing, "questions": questions,
        "summary": "First-pass review only. Confirm every finding with the client before treating it as agreed scope.",
        "editable_brief": {"deliverables": [x["text"] for x in confirmed]}
    }


def gemini_client():
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise RuntimeError("Gemini is not configured. Add GEMINI_API_KEY in Render environment variables.")
    if genai is None:
        raise RuntimeError("Gemini SDK is missing. Redeploy after installing requirements.txt.")
    return genai.Client(api_key=key)


def gemini_model():
    return os.environ.get(
        "GEMINI_MODEL",
        "gemini-3.5-flash-lite"
    ).strip()


def call_gemini(contents, system_instruction=None, json_mode=False):
    client = gemini_client()
    config_args = {"system_instruction": system_instruction, "max_output_tokens": 5000}
    if json_mode:
        config_args["response_mime_type"] = "application/json"
    response = client.models.generate_content(
        model=gemini_model(),
        contents=contents,
        config=types.GenerateContentConfig(**config_args)
    )
    text = getattr(response, "text", None)
    if not text:
        raise RuntimeError("Gemini returned an empty response. Please try again.")
    return text

def gemini_analyze(source, image_bytes=None, image_mime=None):
    instruction = """
You are BriefReady, a careful project-brief analyst for freelancers and small teams.
Analyze only what is present in the client's request and any supplied reference image.
Never invent client commitments. Do not infer missing details as facts.
Return ONLY valid JSON with this exact structure:
{
 "confirmed":[{"text":"explicit requirement","source":"exact short quote from request"}],
 "unclear":[{"text":"ambiguous wording or requirement","source":"exact short quote","reason":"why it needs clarification"}],
 "missing":[{"item":"decision area","reason":"not stated in request"}],
 "questions":[{"priority":"High or Normal","topic":"topic","question":"specific question for client"}],
 "summary":"short plain-language overview",
 "editable_brief":"Markdown project brief; use confirmed facts only and mark unknowns To be confirmed"
}
If a reference image is provided, describe relevant visible design/content facts separately in the summary or unclear items, and do not treat visual guesses as confirmed client instructions.
Use exact evidence quotes where possible. If a section has no items, return [].
Check scope/pages, features, content/assets, deadline, budget, users, platform, integrations, accessibility, acceptance criteria, responsibilities and maintenance when relevant.
"""
    parts = [instruction, "CLIENT REQUEST:\n" + source]
    if image_bytes and image_mime:
        parts.append(types.Part.from_bytes(data=image_bytes, mime_type=image_mime))
    raw = call_gemini(parts, json_mode=True)
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        raise RuntimeError("Gemini returned an unreadable analysis. Please run the analysis again.")
    for key in ("confirmed", "unclear", "missing", "questions"):
        if not isinstance(data.get(key), list):
            data[key] = []
    if not isinstance(data.get("editable_brief"), str):
        data["editable_brief"] = ""
    return data

@app.get("/")
def home():
    return render_template("index.html", csrf=session["csrf"])

@app.get("/api/status")
def status():
    return jsonify(gemini_configured=bool(os.environ.get("GEMINI_API_KEY")), model=gemini_model())

@app.get("/api/projects")
def projects():
    with connect() as c:
        rows = c.execute("SELECT id,title,created FROM projects WHERE owner=? ORDER BY id DESC LIMIT 50",
                         (owner(),)).fetchall()
    return jsonify([dict(r) for r in rows])

@app.post("/api/analyze")
def analyze():
    if not check_csrf():
        return jsonify(error="Session expired. Refresh the page and try again."), 400
    source = (request.form.get("text") or "").strip()
    f = request.files.get("file")
    image_bytes, image_mime = None, None
    if f and f.filename:
        ext = Path(secure_filename(f.filename)).suffix.lower()
        if ext in {".png", ".jpg", ".jpeg", ".webp"}:
            image_bytes = f.read()
            image_mime = f.mimetype or mimetypes.guess_type(f.filename)[0]
            if not image_mime or not image_mime.startswith("image/"):
                return jsonify(error="Unsupported image format."), 400
        else:
            try:
                source = (source + "\n" + extract_upload(f)).strip()
            except Exception as e:
                return jsonify(error=str(e)), 400
    if len(source) < 12 and not image_bytes:
        return jsonify(error="Paste a longer client request or attach a supported file/image."), 400
    if len(source) > 100000:
        return jsonify(error="Request is too long. Maximum 100,000 characters."), 400
    try:
        result = gemini_analyze(source or "Please review the attached project reference image and identify visible project requirements versus assumptions.", image_bytes, image_mime)
    except Exception as e:
        app.logger.exception("Gemini analysis failed")
        return jsonify(error=str(e)), 503
    result["summary"] = result.get("summary") or "Gemini completed a first-pass review. Confirm all findings with the client."
    title = (request.form.get("title") or "Untitled project").strip()[:120]
    with connect() as c:
        cur = c.execute("INSERT INTO projects(owner,title,source,analysis,created) VALUES(?,?,?,?,?)",
                        (owner(), title, source, json.dumps(result), datetime.utcnow().isoformat() + "Z"))
        result["project_id"] = cur.lastrowid
    return jsonify(source=source, analysis=result)

@app.get("/api/projects/<int:pid>")
def get_project(pid):
    with connect() as c:
        r = c.execute("SELECT * FROM projects WHERE id=? AND owner=?", (pid, owner())).fetchone()
    if not r:
        return jsonify(error="Project not found."), 404
    return jsonify(id=r["id"], title=r["title"], source=r["source"], analysis=json.loads(r["analysis"]))

@app.post("/api/projects/<int:pid>/update")
def update_project(pid):
    if not check_csrf():
        return jsonify(error="Session expired. Refresh the page."), 400
    data = request.get_json(silent=True) or {}
    brief = str(data.get("brief", ""))[:30000]
    with connect() as c:
        r = c.execute("SELECT analysis FROM projects WHERE id=? AND owner=?", (pid, owner())).fetchone()
        if not r:
            return jsonify(error="Project not found."), 404
        a = json.loads(r["analysis"])
        a["user_edited_brief"] = brief
        c.execute("UPDATE projects SET analysis=?,title=? WHERE id=? AND owner=?",
                  (json.dumps(a), str(data.get("title", "Untitled"))[:120], pid, owner()))
    return jsonify(ok=True)

@app.get("/api/export/<int:pid>/<kind>")
def export(pid, kind):
    with connect() as c:
        r = c.execute("SELECT * FROM projects WHERE id=? AND owner=?", (pid, owner())).fetchone()
    if not r:
        return jsonify(error="Project not found."), 404
    a = json.loads(r["analysis"])
    lines = [r["title"], "", "ORIGINAL REQUEST", r["source"], "", "CONFIRMED"]
    lines += ["- " + x["text"] + " | Source: " + x["source"] for x in a["confirmed"]]
    lines += ["", "UNCLEAR"] + ["- " + x["text"] + " | " + x["reason"] for x in a["unclear"]]
    lines += ["", "MISSING"] + ["- " + x["item"] + ": " + x["reason"] for x in a["missing"]]
    lines += ["", "CLIENT QUESTIONS"] + [f"- {x['question']}" for x in a["questions"]]
    if kind == "txt":
        path = DATA / f"brief-{pid}.txt"
        path.write_text("\n".join(lines), encoding="utf-8")
        return send_file(path, as_attachment=True, download_name=f"briefready-{pid}.txt")
    if kind == "pdf":
        try:
            from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
            from reportlab.lib.styles import getSampleStyleSheet
            from reportlab.lib.pagesizes import A4
            from reportlab.lib.units import mm
            from xml.sax.saxutils import escape
            path = DATA / f"brief-{pid}.pdf"
            styles = getSampleStyleSheet()
            story = []
            for line in lines:
                if line in {"CONFIRMED", "UNCLEAR", "MISSING", "CLIENT QUESTIONS", "ORIGINAL REQUEST"}:
                    story.append(Paragraph(escape(line), styles["Heading2"]))
                elif line:
                    story.append(Paragraph(escape(line), styles["BodyText"]))
                story.append(Spacer(1, 2*mm))
            SimpleDocTemplate(str(path), pagesize=A4, leftMargin=18*mm, rightMargin=18*mm).build(story)
            return send_file(path, as_attachment=True, download_name=f"briefready-{pid}.pdf")
        except ImportError:
            return jsonify(error="PDF dependency missing. Install requirements.txt."), 500
    return jsonify(error="Unsupported export format."), 400

@app.post("/api/chat")
def chat():
    if not check_csrf():
        return jsonify(error="Session expired. Refresh the page and try again."), 400
    message = (request.form.get("message") or "").strip()
    history_raw = request.form.get("history", "[]")
    try:
        history = json.loads(history_raw)
        if not isinstance(history, list):
            history = []
    except json.JSONDecodeError:
        history = []
    image = request.files.get("image")
    image_bytes, image_mime = None, None
    if image and image.filename:
        image_bytes = image.read()
        image_mime = image.mimetype or mimetypes.guess_type(image.filename)[0]
        if not image_mime or not image_mime.startswith("image/"):
            return jsonify(error="Please attach a supported image."), 400
    if not message and not image_bytes:
        return jsonify(error="Write a message or attach an image first."), 400
    prompt = "You are BriefReady AI, a helpful general-purpose assistant with special expertise in project briefs, freelancing, web development, requirements, client communication and productivity. Answer accurately, clearly and naturally. Do not claim uncertain details as facts."
    contents = [prompt]
    for item in history[-12:]:
        if isinstance(item, dict) and item.get("role") in ("user", "model") and isinstance(item.get("text"), str):
            contents.append(types.Content(role=item["role"], parts=[types.Part.from_text(text=item["text"][:5000])]))
    contents.append(message or "Please describe and analyze the attached image.")
    if image_bytes:
        contents.append(types.Part.from_bytes(data=image_bytes, mime_type=image_mime))
    try:
        reply = call_gemini(contents)
        return jsonify(reply=reply, mode="gemini")
    except Exception as e:
        app.logger.exception("Gemini chat failed")
        return jsonify(error=str(e)), 503

@app.errorhandler(RequestEntityTooLarge)
def too_large(_):
    return jsonify(error="Upload exceeds the 8 MB limit."), 413

init_db()
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
