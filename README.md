# TaraAgent — AI Voice Interview System

AI-powered voice interviewer. A candidate talks in their browser; audio is
relayed by **LiveKit Cloud** to a Python worker; the worker runs **Gemini Live**
(Google AI Studio, API-key auth) for real-time voice conversation; transcripts
stream to **Redis**; after the interview, **Gemini 2.5 Pro** generates a
structured report saved to **MongoDB Atlas**.

```
Browser (React + LiveKit JS, mic/OPUS)
        │  WebRTC (SRTP/TURN)
        ▼
   LiveKit Cloud  ──────────────►  worker.py (LiveKit Agents SDK)
                                        │  audio frames
                                        ▼
                                  Gemini Live API  (voice in → voice out)
                                        │  transcripts (both sides)
                        ┌───────────────┼─────────────────┐
                        ▼               ▼                 ▼
                     Redis           MongoDB            AWS S3
              (state+transcript)  (report/audit)   (resume/JD PDFs)
                                        ▲
                                Gemini 2.5 Pro (report, after interview)
```

## Components

| File                    | Role |
|-------------------------|------|
| `worker.py`             | LiveKit worker/agent. Hooks: `on_enter`, transcript capture, `end_interview` tool, timeout, report trigger. |
| `gemini_live_client.py` | Builds the Gemini Live `RealtimeModel` (LiveKit google plugin) + Tara persona. |
| `report_generator.py`   | Post-interview report via Gemini 2.5 Pro (text-only, structured JSON). |
| `storage.py`            | Redis / MongoDB / S3 helpers. |
| `token_server.py`       | FastAPI endpoint that mints LiveKit tokens + creates rooms with metadata. |
| `frontend/`             | React + Vite + `livekit-client` candidate app. |

> **Auth note:** Gemini uses the Google AI Studio **API key only**
> (`GEMINI_API_KEY`). No Vertex AI, no `google-cloud-aiplatform`, no service
> accounts. The Live API and the report both use the unified `google-genai` SDK.

## Prerequisites

- Python 3.10+
- Node 18+
- A LiveKit Cloud project (URL + API key/secret)
- A Google AI Studio API key
- Redis, MongoDB Atlas, and an S3 bucket (S3 optional if you pass JD text inline)

## Setup

### 1. Python

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# bash:
source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env   # then fill in values
```

### 2. Frontend

```bash
cd frontend
npm install
```

## Run (3 processes)

**A. Token server** (mints LiveKit tokens for the browser):
```bash
uvicorn token_server:app --port 8080
```

**B. The agent worker** (registers with LiveKit, joins interview rooms):
```bash
python worker.py dev
```

**C. Frontend** (candidate UI; dev proxy sends `/api` → token server):
```bash
cd frontend
npm run dev      # http://localhost:5173
```

Open the frontend, enter a name + role, click **Start interview**, allow mic
access, and talk to Tara.

## How a session flows

1. Browser POSTs `/join` → token server creates a LiveKit room stamped with
   interview metadata (candidate, role, optional `resume_s3_key` / `jd_s3_key`)
   and returns a signed token.
2. Browser connects and publishes its mic (OPUS over WebRTC).
3. LiveKit dispatches the room to `worker.py`. On `on_enter`, Tara loads the
   resume/JD from S3, seeds Redis state, and greets the candidate.
4. Gemini Live runs the bidirectional voice conversation. Each finalized
   utterance (both sides) is appended to Redis (`interview:{room}:transcript`,
   2h TTL).
5. Interview ends when Tara calls the `end_interview` tool **or** the hard
   timeout (`INTERVIEW_MAX_DURATION_SECONDS`) fires.
6. `report_generator.generate_report()` pulls the transcript text and asks
   Gemini 2.5 Pro for a structured report → saved to MongoDB `reports`.
7. All lifecycle events + errors are written to MongoDB `audit`.

## Data model (MongoDB `taraagent`)

- `reports` — `{ session_id, candidate_id, role_title, report: {...}, ... }`
- `audit`   — `{ event, session_id, level, details, ts }`
- `candidates` — candidate profiles (`candidate_id`, `name`, ...)

## Environment variables

See `.env.example`. Key ones:

| Var | Purpose |
|-----|---------|
| `GEMINI_API_KEY` | Google AI Studio key (Live + report). |
| `GEMINI_LIVE_MODEL` | Live voice model (default `gemini-3.1-flash-live-preview`). |
| `GEMINI_REPORT_MODEL` | Report model (default `gemini-2.5-pro`). |
| `LIVEKIT_URL/API_KEY/API_SECRET` | LiveKit Cloud. |
| `REDIS_URL` | Session state + transcript. |
| `MONGODB_URI` / `MONGODB_DB` | Reports + audit. |
| `AWS_*` / `S3_BUCKET_NAME` | Resume / JD PDFs. |
| `INTERVIEW_MAX_DURATION_SECONDS` | Hard interview timeout. |
| `SESSION_TTL_SECONDS` | Redis TTL (default 7200 = 2h). |

## Notes / production hardening

- **Plugin kwargs vary by version.** `gemini_live_client.create_realtime_model`
  probes the `RealtimeModel` constructor signature and only passes
  transcription / session-resumption kwargs when supported, so it degrades
  gracefully across `livekit-plugins-google` releases. If your version exposes
  these under different names, adjust there.
- **CORS** in `token_server.py` is wide open for dev — lock `allow_origins` down.
- **Model id** — `gemini-3.1-flash-live-preview` is set as the default per your
  selection; change `GEMINI_LIVE_MODEL` if your AI Studio account exposes a
  different Live model id.
- **Auth** — the candidate `/join` endpoint is unauthenticated here; gate it
  behind your own auth before exposing publicly.
```
