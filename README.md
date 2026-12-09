# Real-time Speech to Text (Hindi + English)

Speak in Hindi, English, or a mix of both and watch the text appear live. Every session is saved to a database and managed from a dashboard (create, read, update, delete, search).

**Live demo:** https://speech-to-text-7mc8.onrender.com
**Demo video:** https://drive.google.com/file/d/1q5SdZRXiGpEVUI9g_W_BpGy4f9wHEqxW/view?usp=drivesdk

> The demo runs on free tiers (Render + Neon). If it has been idle, the first load can take about a minute to wake up.

## How it works

```
Browser mic -> AudioWorklet (resample to 16 kHz PCM16)
   -> WebSocket /ws/transcribe -> FastAPI -> Gemini Live (input transcription)
   <- interim + final text <- FastAPI
   -> fast Gemini model fixes scripts while you speak (Hindi in Devanagari, English in Latin)
   -> on Stop: raw text saved first, then cleaned and the same row updated
Dashboard <-> REST /api/transcriptions (SQLAlchemy -> SQLite or PostgreSQL)
```

Design choices
- **WebSocket**: low-latency, two-way streaming of audio up and text down.
- **Backend proxy**: the Gemini API key stays on the server and never reaches the browser.
- **16 kHz PCM16 mono**: the input format Gemini Live expects; the browser captures at 44.1/48 kHz, so an AudioWorklet downsamples it.
- **Save raw first, clean second**: a transcript is never lost if the clean-up model fails. Clean-up tries fallback models and verifies the scripts.
- **Auto-reconnect**: if the Gemini Live connection drops mid-speech, the server reconnects and keeps buffering audio, so the recording does not stop by itself.
- **SQLAlchemy**: SQLite for local use, PostgreSQL (Neon) in production, selected purely by environment variables.

## Run locally

**Windows (PowerShell)**
```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
copy .env.example .env      # then put your GEMINI_API_KEY in .env
python -m uvicorn app.main:app --reload
```
If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process Bypass` first.

**macOS / Linux**
```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then put your GEMINI_API_KEY in .env
python -m uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000 (the mic needs `localhost` or HTTPS).

## Docker

```bash
docker build -t speech-to-text .
docker run -p 8000:8000 --env-file .env speech-to-text
```

## Configuration (environment variables)

| Variable | Purpose |
|---|---|
| `GEMINI_API_KEY` | Your key from aistudio.google.com |
| `GEMINI_LIVE_MODEL` | Live transcription model |
| `GEMINI_CLEAN_MODEL` / `GEMINI_CLEAN_FALLBACKS` | Text clean-up model and fallbacks |
| `DATABASE_URL` | `sqlite:///./transcripts.db` (default) or a PostgreSQL URL |
| `DB_HOST`, `DB_USER`, `DB_PASSWORD`, `DB_NAME`, `DB_PORT` | Optional. If `DB_HOST` is set, the PostgreSQL URL is built from these and `DATABASE_URL` is ignored (avoids URL-encoding problems with passwords). Used for the Neon deployment. |

## Deployment

- **Backend + frontend:** Render (Docker web service, free tier).
- **Database:** Neon PostgreSQL (free tier).
- Secrets (`GEMINI_API_KEY`, database credentials) are set as Render environment variables and are not stored in the repository.

## API

`GET/POST /api/transcriptions` · `GET/PUT/DELETE /api/transcriptions/{id}` · `POST /api/transcriptions/{id}/clean` · `GET /api/health` · `WS /ws/transcribe`

## Tests

```bash
pytest
```

## Known limitations / next steps
- No authentication: all visitors share one history. Next: user accounts and per-user transcripts.
- No rate limiting on the WebSocket. Next: per-IP limits and a maximum session length to protect API quota.
- Free-tier hosts with SQLite lose data on redeploy, which is why production uses PostgreSQL.
- Possible fallback: a self-hosted open-source model (e.g. Whisper) if the Gemini API is unavailable.