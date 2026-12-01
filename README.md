# Vision Assistant

Vision Assistant is a Multimedia Databases and Image Processing course project: an assistive visual-memory and voice-question-answering system for blind and visually impaired users. A Flutter phone streams camera video to a laptop, which stores selected blurred frames in a searchable multimedia database and answers questions about the current scene or recent visual memory in English or Arabic.

> **Safety notice:** This is a helper, not a replacement for a cane, guide dog, professional mobility training, or other navigation support. It does not guarantee a route is safe or clear.

## Contents

- [Features](#features)
- [Architecture](#architecture)
- [Technologies and models](#technologies-and-models)
- [Image-processing workflow](#image-processing-workflow)
- [Database and multimedia retrieval](#database-and-multimedia-retrieval)
- [Question-answering workflow](#question-answering-workflow)
- [Mobile app and dashboard](#mobile-app-and-dashboard)
- [Prerequisites and setup](#prerequisites-and-setup)
- [Running the application](#running-the-application)
- [Testing and evaluation](#testing-and-evaluation)
- [Privacy security and limitations](#privacy-security-and-limitations)
- [Project structure](#project-structure)
- [Team contributions](#team-contributions)
- [Known configuration inconsistencies](#known-configuration-inconsistencies)
- [References](#references)

## Features

- Phone camera streaming through WebRTC/WHIP, MediaMTX, and RTSP.
- A latest-frame ingestion worker and short blurred in-memory live buffer.
- Hold-to-talk questions and spoken answers in the Flutter app.
- Groq Whisper speech-to-text with local `faster-whisper` fallback.
- Current-scene answers from a live frame and historical-memory answers from stored session frames.
- English and Arabic question-answering. The mobile UI offers French TTS, but French backend question-answering is not implemented.
- Selective storage using image-quality measurements, enhancement, YOLOE, dHash novelty, Canny edge density, YuNet face blurring, EasyOCR, and CLIP embeddings.
- PostgreSQL/pgvector multimedia memory with hybrid vector, OCR, object, recency, and quality ranking.
- Consent-aware sessions, deletion, retention, dashboard telemetry, WebSocket events, and recovery/fallback paths.

## Architecture

```mermaid
flowchart LR
    Phone[Flutter phone app\ncamera, questions, TTS] --> WHIP[WebRTC / WHIP]
    WHIP --> MTX[MediaMTX]
    MTX --> RTSP[RTSP]
    RTSP --> Worker[Python ingest worker]
    Worker --> Buffer[Blurred live buffer]
    Worker --> Pipe[Quality, enhancement, YOLOE, novelty, OCR, CLIP]
    Pipe --> Files[Blurred JPEG files]
    Pipe --> DB[(PostgreSQL\npgvector + pg_trgm)]
    Phone --> API[FastAPI]
    API --> Assistant[STT, intent, retrieval,\nevidence gate, safety]
    Assistant -->|live question| Buffer
    Assistant -->|memory question| DB
    Assistant --> Gemini[Google Gemini]
    Assistant --> API --> Phone
    Worker --> Hub[EventHub / WebSockets]
    API --> Hub
    Hub --> Dashboard[React dashboard]
    MTX --> WHEP[WebRTC / WHEP] --> Dashboard
```

M1, M2, and M3 contribute to one local system rather than three separately deployed backends. The ingestion worker runs in its own thread with a synchronous database connection; FastAPI routes use an async pool. The EventHub transfers worker events to WebSocket clients, and the live buffer is lock-protected.

## Technologies and models

| Technology or model | Purpose |
|---|---|
| Flutter, Dart | Android phone application |
| React, TypeScript, Vite | Dashboard |
| FastAPI, Uvicorn | REST and WebSocket backend |
| MediaMTX, WebRTC, RTSP | Live-video relay and playback |
| OpenCV | Video reading, image processing, JPEGs |
| YOLOE `yoloe-26s-seg.pt` | Main object detector |
| YuNet ONNX | Face detection before blurring |
| EasyOCR | English/Arabic OCR and sign crops |
| CLIP ViT-B/32 multilingual | Image/text embeddings |
| Groq Whisper / `faster-whisper` medium | Primary and local fallback STT |
| Gemini `gemini-3.6-flash` / `gemini-3.5-flash-lite` | Visual answering and fallback |
| PostgreSQL, pgvector, pg_trgm, Psycopg 3 | Multimedia metadata and retrieval |
| Docker, PyTorch, CUDA | Database container and model runtime |
| ElevenLabs, `flutter_tts` | Optional server TTS and device fallback |

YOLOE, YuNet, EasyOCR, CLIP, Whisper, and Gemini are pretrained models. dHash, Laplacian sharpness, gamma/CLAHE enhancement, unsharp masking, and Canny edges are classical techniques.

## Image-processing workflow

The implementation in [`server/ingest/`](server/ingest/) follows this order:

1. Read RTSP continuously and sample the newest frame at a fixed rate.
2. Measure sharpness, brightness, contrast, and frame quality.
3. Apply configured enhancement for dark, low-contrast, or slightly soft frames.
4. Detect configured target classes with YOLOE.
5. Use dHash/Hamming distance and labels for novelty selection.
6. Use edge density and quality to choose a best frame within a short window.
7. Blur faces with YuNet before persistence or cloud visual answering.
8. Run EasyOCR on the full frame and relevant enhanced sign crops.
9. Create a CLIP image embedding.
10. Store JPEGs, paths, detections, OCR, quality values, embeddings, reasons, and timings.
11. Run retention, metrics, and sampler recovery handling.

The live buffer is separate from persistent memory and contains recent blurred JPEGs for “what is in front of me?” questions.

## Database and multimedia retrieval

JPEG files live under `DATA_DIR` (`frames/`, `thumbs/`, and optionally `originals/`). PostgreSQL stores relative paths and searchable metadata. Main tables are `sessions`, `frames`, `detections`, `ocr_texts`, `questions`, `question_evidence`, and `alerts`.

Each frame includes a 512-dimensional CLIP embedding. SQL candidate retrieval combines pgvector cosine similarity (`s_clip`), normalized OCR/pg_trgm similarity (`s_text`), and YOLOE target-label matching (`s_obj`) in [`server/common/queries.sql`](server/common/queries.sql). [`server/assistant/retrieve.py`](server/assistant/retrieve.py) then applies intent-specific weighting, recency, quality, and near-duplicate removal. SQL candidate search and final assistant ranking are separate stages.

## Question-answering workflow

1. The phone records a short WAV question and sends it to `POST /v1/ask`.
2. Groq Whisper transcribes it; local `faster-whisper` is attempted after Groq failure.
3. Query understanding determines language, intent, time window, target labels, and normalized search text.
4. Current-scene intents use a recent blurred live frame; historical intents retrieve evidence from the active session.
5. Weak stored evidence returns an uncertainty answer without Gemini.
6. Gemini receives selected images plus the question and structured context.
7. The safety filter removes unsafe navigation claims before the answer is spoken.

Implemented intents are `LIVE_SCENE`, `READ_TEXT_NOW`, `READ_TEXT_PAST`, `MEMORY`, `FIND_OBJECT`, `IDENTITY`, and `OUT_OF_SCOPE`. Identity questions are refused in code; the system does not perform face recognition, age, gender, or emotion inference.

If Gemini fails, a template fallback can describe stored detections/OCR. This can be past tense because it describes stored evidence rather than the current live image.

## Mobile app and dashboard

The Flutter app supports rear-camera preview, WHIP publishing, session/WebSocket setup, hold-to-talk upload, language and speech-rate controls, alerts, device TTS, and barge-in. ElevenLabs is optional; device `flutter_tts` remains the fallback.

The React dashboard supports WHEP playback with an iframe fallback, status telemetry, frame timeline/search, frame details, question history, alerts, and WebSocket reconnect backoff. It displays cloud-status fields supplied by the backend; these are not a complete external-provider health monitor.

## Prerequisites and setup

Use Windows 11 and PowerShell. Install Python **3.12** through [uv](https://docs.astral.sh/uv/), Docker Desktop, Node.js/npm, Flutter with Android tooling, MediaMTX, and FFmpeg for recorded-stream tests. The configured model stack is designed for NVIDIA/CUDA systems. Put phone and laptop on the same Private Wi-Fi network and disable VPNs during local streaming.

Create `.env` without committing it:

```powershell
Copy-Item .env.example .env
uv sync
Set-Location dashboard
npm install
Set-Location ..
```

Set `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DB`, `GEMINI_API_KEY`, and `GROQ_API_KEY`. `ELEVENLABS_API_KEY` is optional. The current phone path is intended to be:

```env
RTSP_URL=rtsp://localhost:8554/mystream
```

Download MediaMTX and configure the firewall:

```powershell
.\infra\scripts\get_mediamtx.ps1
# Run this command from an Administrator PowerShell.
.\infra\scripts\firewall.ps1
```

The firewall script creates Private-profile inbound rules for TCP 8000, TCP 8889, and UDP 8189.

## Running the application

Preferred startup:

```powershell
.\start.ps1
```

`start.ps1` detects a LAN IP, rewrites IP-like values in MediaMTX, Flutter, dashboard configuration, and one dashboard test, then starts Postgres, MediaMTX, and FastAPI in separate windows. Inspect `git diff` afterwards; do not commit its IP-only edits.

Manual startup:

```powershell
docker compose --env-file .env -f infra/docker-compose.yml up -d db
.\infra\mediamtx.exe infra\mediamtx.yml
uv run python -m server
```

Run the dashboard:

```powershell
Set-Location dashboard
npm run dev
```

Run the phone app after an IP change:

```powershell
Set-Location mobile
flutter devices
flutter run --release -d <device-id>
```

Open FastAPI at `http://localhost:8000/docs` and the dashboard at `http://localhost:5173`.

Stop the database with the environment-aware command:

```powershell
docker compose --env-file .env -f infra/docker-compose.yml stop
```

Close the FastAPI and MediaMTX windows separately. Do not rely on `stop.ps1` as the documented command: it runs Compose without `--env-file .env`, although the Compose file requires `POSTGRES_*` values.

## Testing and evaluation

Python:

```powershell
uv run --env-file .env pytest
uv run ruff check .
uv run ruff format --check .
uv run --env-file .env pytest server/tests/test_pipeline.py -v
```

Flutter:

```powershell
Set-Location mobile
flutter analyze
flutter test
```

Dashboard:

```powershell
Set-Location dashboard
npm test
npm run lint
npm run build
```

Database readiness:

```powershell
docker compose --env-file .env -f infra/docker-compose.yml ps
```

Existing utilities in [`eval/`](eval/) include `check_stt.py`, `check_answers.py`, `check_arabic.py`, `try_ranking.py`, and `test_check_arabic.py`. The evaluation README mentions `questions.csv`, `run.py`, `score.py`, `results/`, and `docs/results.md`, but those files are absent from the audited remote `dev`; no benchmark scores or evaluation results are claimed here.

## Privacy security and limitations

- Session creation records consent metadata.
- Audio is processed in memory and is not stored as a project artifact.
- YuNet blurs detected faces before persistence and cloud visual answering.
- Session deletion removes associated media, and retention periodically removes expired data.
- Identity questions are refused before Gemini; weak evidence is answered with uncertainty.
- Selected speech/images may be sent to Groq or Gemini when their cloud paths are used.
- Face blurring, OCR, detection, STT, and AI answers can be incomplete or incorrect.
- The system is not a safe-navigation guarantee.
- The dashboard’s database-frame count is global and is not a guarantee that those rows belong to the current session or that every referenced file exists.

## Project structure

```text
vision-assistant/
├── contracts/      REST and WebSocket contracts
├── dashboard/      React/Vite dashboard
├── docs/           commands, consent, architecture source
├── eval/           implemented evaluation utilities
├── infra/          Docker, MediaMTX, setup/test scripts
├── mobile/         Flutter Android application
├── server/
│   ├── assistant/  STT, understanding, retrieval, Gemini, safety
│   ├── common/     schemas, database utilities, hybrid SQL
│   ├── db/         PostgreSQL schema
│   ├── ingest/     worker, pipeline, persistence, retention
│   └── routes/     API, session, dashboard, WebSocket routes
├── .env.example
├── start.ps1
├── stop.ps1
└── Vision_Assistant_Design.md
```

## Team contributions

| Role | Main responsibility |
|---|---|
| **M1** | Flutter app, streaming infrastructure, MediaMTX integration, React dashboard |
| **M2** | Ingestion, image processing, multimedia database, hybrid SQL retrieval |
| **M3** | FastAPI, events, STT, intent understanding, ranking, answers, safety, evaluation |

## Known configuration inconsistencies

The current remote `dev` contains path inconsistencies that must be resolved by the team:

| Area | Current value or behavior |
|---|---|
| Flutter publishing and `.env.example` | `/mystream` |
| Explicit MediaMTX publisher path | `mystream` |
| Session API WHIP URL and many design/examples | `/phone` |
| `push_test_video.ps1`, `verify_stream.py`, commands guide | `/phone` |
| `test_stream.py` | `/mystream` |

For the current Flutter app, configure the backend RTSP reader and phone publisher consistently as `/mystream`. A local camera preview does not prove the backend is receiving RTSP frames.

## References

- [System design](Vision_Assistant_Design.md)
- [API and event contracts](contracts/)
- [Command guide](docs/commands.md)
- [Architecture source diagram](docs/architecture.drawio)
- [Consent form](docs/consent_form.md)
- [MediaMTX download script](infra/scripts/get_mediamtx.ps1)
- [Project rules](AGENTS.md)
