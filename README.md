# MICA — Multimodal Intelligent Clinical Assistant

**Clinical Decision Support & Automated Medical Reporting System**

MICA is an AI-powered clinical documentation platform designed to reduce physician administrative workload and improve clinical information organization through multimodal data processing. It analyzes recorded doctor-patient consultations (Egyptian Arabic + English medical terminology), laboratory test reports, and chest X-ray images, then synthesizes them into a structured, physician-reviewable Arabic medical report.

---

## Key Capabilities

- **Arabic/English Consultation ASR & Diarization (`services/asr`)**
  - Transcribes Egyptian Arabic consultations with mixed English medical/drug terminology using `faster-whisper` (`large-v3` on GPU, `small` on CPU).
  - Distinguishes between **Doctor** and **Patient** turns using `pyannote/speaker-diarization-3.1` with optional LLM-assisted hybrid turn splitting and context-aware correction.
  - Supports running locally via Docker or remotely on GPU (e.g., Kaggle) exposed through `ASR_URL`.
- **Laboratory Report OCR & Parsing (`services/labs`)**
  - Extracts test names, numeric values, units, and reference ranges from uploaded lab report images/PDFs with plausibility checks.
- **Chest X-Ray Analysis & Explainability (`services/xray`)**
  - Runs chest X-ray pathology classification and generates **Grad-CAM** heatmaps so physicians can visually inspect model attention.
- **Clinical Extraction & Arabic Report Generation (`services/llm`)**
  - Extracts structured clinical entities (chief complaint, HPI, history, medications, allergies) and generates a 7-section Arabic medical report with grounding/claim-verification warnings.
  - Supports local inference (Ollama) or external OpenAI-compatible endpoints (e.g., Groq), with an automatic `llm_external` privacy indicator on `/health`.
- **Physician-in-the-Loop Web UI (`services/ui`)**
  - Arabic RTL React + Vite interface served via Nginx (with `/api/` reverse proxy to the backend).
  - Real-time background pipeline progress, side-by-side evidence review (transcript, lab table, X-ray + Grad-CAM), editable report sections, and print/export support.
- **Privacy, Retention & Security**
  - JWT authentication, audit logging, and configurable data retention (`ARTIFACT_RETENTION_HOURS`, `CLEANUP_INTERVAL_MIN`, `XRAY_OUT_RETENTION_HOURS`).
  - Supports fake/fixture mode (`*_FAKE=1`) for fast end-to-end testing without GPU weights.

---

## System Architecture

| Component | Role | Stack |
| --- | --- | --- |
| `services/ui` | Arabic RTL clinical web interface & Nginx `/api/` proxy | React, Vite, Nginx (`:3000`) |
| `services/api` | REST API, auth, case management, file uploads, retention cleanup | FastAPI, SQLAlchemy, PostgreSQL (`:8000`) |
| `services/worker` | Asynchronous multimodal pipeline orchestration | Celery, Redis |
| `services/asr` | Speech-to-text & speaker diarization (`asr` GPU / `asr-cpu`) | FastAPI, `faster-whisper`, `pyannote.audio` |
| `services/labs` | Lab report OCR & structured value/unit/range extraction | FastAPI, OCR |
| `services/xray` | Chest X-ray inference & Grad-CAM (`xray` GPU / `xray-cpu`) | FastAPI, PyTorch, TorchXRayVision |
| `services/llm` | Clinical extraction, Arabic report generation & privacy guard | FastAPI, OpenAI-compatible (Ollama / Groq) |
| `schemas/` | Shared Pydantic data contracts (`mica_schemas`) | Python, Pydantic |

---

## Quick Start

### 1. Configure Environment
```bash
cp .env.example .env
```
Edit `.env` to set your secrets (`JWT_SECRET`, `LLM_API_KEY`, `HF_TOKEN` if using real diarization) and choose whether each service runs in real (`0`) or fake (`1`) mode.

### 2. Run with Docker Compose

- **Standard stack (API, Worker, UI, Labs, LLM, Postgres, Redis):**
  ```bash
  docker compose up -d --build
  ```
- **With CPU profiles for ASR & X-ray (no local NVIDIA GPU required):**
  ```bash
  docker compose --profile cpu up -d --build
  ```
- **With GPU profiles:**
  ```bash
  docker compose --profile gpu up -d --build
  ```
- **With external ASR (e.g., Kaggle GPU tunnel):**
  Set `ASR_URL=https://<your-tunnel-url>` in `.env`, then restart `api` and `worker`:
  ```bash
  docker compose up -d api worker
  ```
- **X-ray model weights (`XRAY_FAKE=0`):**
  Download `xray_v2_bundle.zip` from the repository **Releases** page (tag `xray-v2.0`, RSNA adult pneumonia checkpoint), extract it, and copy the files into the `xray` Docker volume:
  ```powershell
  docker compose --profile cpu cp "PATH\ckpt_stage2.pt" xray-cpu:/models/xray/ckpt_stage2.pt
  docker compose --profile cpu cp "PATH\calibration.json" xray-cpu:/models/xray/calibration.json
  # optional OOD gate (may flag real X-rays from other scanners/views as uncertain):
  # docker compose --profile cpu cp "PATH\ood_gate.npz" xray-cpu:/models/xray/ood_gate.npz
  docker compose --profile cpu restart xray-cpu
  ```

Open the application at **http://localhost:3000** (API docs available at **http://localhost:8000/docs**).

### 3. Optional: experiment tracking (MLflow)

The `mlflow` service ships with the stack (Postgres-backed; UI on **http://localhost:5000**).
Tracking is disabled by default. To enable it, set `MLFLOW_TRACKING_URI=http://mlflow:5000`
in `.env` and restart the services that should log. When the variable is unset or the server
is unreachable, model code and tests run exactly as before. Each service logs its own
experiment: `mica-labs`, `mica-asr`, `mica-xray`.

Every run carries two tags you can filter on: `service` (`labs` / `asr` / `xray`) and
`source` (`serving` for live requests, `eval` for the evaluation scripts).

---

## Running Tests

Each service includes unit/integration tests runnable inside Docker:

```bash
docker compose run --rm api python -m pytest -q
docker compose run --rm llm python -m pytest -q
docker compose run --rm asr-cpu python -m pytest -q
docker compose run --rm xray-cpu python -m pytest -q
```

---

## Clinical Safety & Privacy Notice

- MICA is a **clinical documentation and decision-support assistant**, not an autonomous diagnostic device. All extracted findings and generated reports require physician review and sign-off.
- When `LLM_BASE_URL` points to an external provider, consultation transcripts leave the local machine; only synthetic or de-identified data should be sent to external endpoints, and real patient data must never be committed to the repository.

---
## Team Members
1. Amr Abdelfatah Mahmoud Abdelmonem (Leader)
2. Mohamed Abdelhalim Hassan Mohamed
3. Donya Mahmoud Elshahawy
4. Hager Mohamed Hussien
5. Seif Tamer Hassan
6. Mohamed Ayman
