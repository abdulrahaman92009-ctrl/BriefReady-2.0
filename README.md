# BriefReady AI — Gemini-powered project brief workspace

## Run locally
1. Python 3.10+
2. `python -m venv .venv`
3. Activate it
4. `pip install -r requirements.txt`
5. Set `GEMINI_API_KEY` and `SECRET_KEY` as environment variables.
6. Optional: set `GEMINI_MODEL` (default: `gemini-3.8-flash`).
7. `python app.py`
8. Open http://127.0.0.1:5000

## Deploy to Render
1. Push the project files to GitHub.
2. Create a Render Web Service connected to the repository.
3. Build command: `pip install -r requirements.txt`
4. Start command: `gunicorn app:app --workers 2 --threads 4 --timeout 120`
5. In Render Environment, add `GEMINI_API_KEY` as a secret value. Never paste it into source code or commit it to GitHub.
6. Keep `GEMINI_MODEL=gemini-3.8-flash`, unless your Google AI Studio project has access to a different model.
7. Attach persistent storage and configure a persistent database path before relying on project history.

## Gemini features
- Gemini-powered structured project analysis
- Confirmed / Unclear / Missing classification with evidence quotes
- Contextual client-question generation
- Editable project brief generation
- General multi-turn Gemini assistant
- Image input in analysis and assistant chat
- Browser voice dictation (browser support required)

## Security and limitations
The API key is only read by the server from environment variables. The browser never receives it. The app includes session CSRF checks, upload size limits, secure cookies (HTTPS deployment), basic security headers and session-scoped project records. Add real user authentication, rate limiting, managed persistent database, backups and monitoring before a public production launch. The current project history uses a random browser session owner, not account-based authentication.
