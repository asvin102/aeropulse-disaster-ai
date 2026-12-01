# AeroPulse Disaster AI (`aeropulse-disaster-ai`)

[![CI](https://img.shields.io/badge/CI-GitHub%20Actions-2088FF?logo=github-actions&logoColor=white)](.github/workflows/ci.yml)
[![Coverage](https://img.shields.io/badge/Coverage-%E2%89%A585%25-065f46)](#testing--quality-gates)
[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![License](https://img.shields.io/badge/License-Apache%202.0-1d4ed8)](pyproject.toml)
[![Accessibility](https://img.shields.io/badge/WCAG-AA%20%E2%89%A54.5%3A1-065f46)](dashboard/index.html)

**Agentic AI-Powered Disaster Assessment and Emergency Response System** built for **PromptWars x TechSpark**, aligned with **ISRO's Disaster Management Support Programme (DMSP)** and **NDMA/SDRF** rapid emergency workflows.

---

## System Architecture

```mermaid
flowchart LR
    UAV["UAV Video Stream<br/>(Generator + GNSS/IMU)"] --> RT["Auto-Adaptive Edge Runtime<br/>(TensorRT / CoreML / OpenVINO / ONNX)"]
    RT --> DET["YOLO / Edge Detector<br/>(person, vehicle, building, flooded_area)"]
    DET --> GEO["Pinhole Ray-Ground Georef<br/>(WGS84, MPE <= 10 m)"]

    SAT["Google Earth Engine<br/>Sentinel-1 SAR VV"] --> SPATIAL
    FEEDS["Async Live Feeds<br/>(USGS, GDACS, NASA FIRMS)"] --> DAMAGE

    subgraph ADK["Google ADK + Gemini 3.8 Flash Multi-Agent Orchestrator"]
        VISION["1. VisionAgent<br/>(Multimodal Damage)"] --> SPATIAL["2. SpatialAgent<br/>(SAR + Places API New)"]
        SPATIAL --> DAMAGE["3. DamageAgent<br/>(DMSP Tier & Priority Zones)"]
        DAMAGE --> DISPATCH["4. DispatchAgent<br/>(Routes API Deployment)"]
    end

    GEO --> VISION
    DISPATCH --> TRANS["Cloud Translation API<br/>(Multilingual Evacuation Alerts)"]
    DISPATCH --> API["FastAPI Backend +<br/>WCAG AA HTML5 Dashboard"]
    VOICE["Responder Voice Mode<br/>(Gemini Live API + Tools)"] <--> ADK
    INTERP["Field Interpreter Mode<br/>(Gemini Live Translate, 70+ Langs)"] --> API
```

---

## Mandatory Google & AI Stack (Rule 1 + Real-Time Data)

| Component | Technology / Model | Module | Purpose |
|---|---|---|---|
| **Multi-Agent Orchestration** | `google-adk` + `google-genai` (`gemini-3.8-flash`) | [`agents/orchestrator.py`](agents/orchestrator.py) | Coordinates Vision, Spatial, Damage, and Dispatch agents with Pydantic structured outputs |
| **Multimodal Scene Analysis** | Gemini 3.8 Flash Multimodal | [`agents/vision_agent.py`](agents/vision_agent.py) | Interprets UAV disaster frames + SAR extent into structured `VisionAssessment` |
| **Responder Voice Assistant** | Gemini Live API (`gemini-3.8-live`) | [`agents/voice_translator.py`](agents/voice_translator.py) | Bidirectional WebSocket voice Q&A with native tool calling into `orchestrator.py` |
| **Field Live Interpreter** | Gemini Live Translate (`gemini-3.5-live-translate-preview`) | [`agents/voice_translator.py`](agents/voice_translator.py) | Dedicated audio-to-audio translation across 70+ languages (strictly zero tool calling) |
| **Multilingual Alert Broadcast** | Google Cloud Translation API | [`agents/voice_translator.py`](agents/voice_translator.py) | Translates dispatch advisories into Tamil, Hindi, Telugu, Bengali, and English |
| **Cloud-Penetrating SAR** | Google Earth Engine (`COPERNICUS/S1_GRD`) | [`data_ingestion/gee_sar.py`](data_ingestion/gee_sar.py) | Sentinel-1 VV pre/post-disaster backscatter change detection polygons |
| **Geospatial Facilities & Routing** | Google Maps Places API (New) & Routes API | [`agents/spatial_agent.py`](agents/spatial_agent.py), [`agents/dispatch_agent.py`](agents/dispatch_agent.py) | Discovers accessible hospitals/shelters/fire stations and computes flood-detour ETAs |
| **Live Hazard Feeds** | USGS GeoJSON, GDACS, NASA FIRMS (`httpx` + TTL Cache) | [`data_ingestion/live_feeds.py`](data_ingestion/live_feeds.py) | Concurrent async polling with 10s timeouts, payload size caps, and `--demo` snapshots |

---

## Quickstart (`--demo` Offline Mode & Dashboard)

Core dependencies are kept lean (`google-genai`, `google-adk`, `fastapi`, `uvicorn`, `httpx`, `pydantic-settings`, `numpy`, `opencv-python-headless`). Hardware-specific or cloud SDKs live in optional extras (`[edge]`, `[geo]`, `[voice]`, `[dev]`).

```bash
# 1. Create virtual environment & install core + dev tools
uv venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
uv pip install -e ".[dev]"

# 2. Configure environment (leave keys empty for safe offline --demo mode)
cp .env.example .env

# 3. Run the end-to-end multi-agent pipeline in headless --demo mode
python -m agents.orchestrator --demo

# 4. Launch the accessible FastAPI + HTML5 command dashboard
uvicorn api.main:app --host 0.0.0.0 --port 8000
# Open http://127.0.0.1:8000
```

### Docker One-Command Startup

```bash
docker compose up --build
```

---

## Cross-Device Edge Runtime & Benchmarks

[`edge_pipeline/runtime.py`](edge_pipeline/runtime.py) probes host OS, CPU/GPU/NPU capabilities, and RAM at startup, automatically selecting the fastest runtime backend while streaming video via a lazy generator ([`edge_pipeline/detector.py`](edge_pipeline/detector.py)) so RAM stays flat on 4 GB–8 GB devices.

| Target Device Profile | Auto-Selected Backend | Precision | Artifact | Reference Throughput | Peak RAM |
|---|---|---|---|---|---|
| **NVIDIA Jetson Orin Nano (8 GB)** | `tensorrt_fp16` | FP16 | `.engine` | 62.4 FPS | 780 MB |
| **Apple M2 / M3 Silicon** | `coreml_mps` | FP16 | `.mlpackage` | 48.0 FPS | 640 MB |
| **Intel Core i5 / i7 (CPU/iGPU)** | `openvino` | INT8/FP16 | `.xml` | 31.5 FPS | 520 MB |
| **Raspberry Pi 5 / ARM64 (4 GB)** | `onnxruntime_int8` | INT8 | `.onnx` | 14.8 FPS | 340 MB |

Live host measurements are persisted in [`outputs/benchmark.json`](outputs/benchmark.json).

---

## Georeferencing Accuracy (`MPE <= 10.0 m`)

[`edge_pipeline/georeference.py`](edge_pipeline/georeference.py) projects 2D bounding-box centers `(u, v)` onto the WGS84 ellipsoid via radial undistortion, aerospace ZYX IMU rotation `(roll, pitch, yaw)`, ray-ground intersection, and meridional/prime-vertical curvature conversion.

Evaluated across 50 Ground Control Points (120 m altitude, GNSS horizontal $\sigma = 0.85\text{ m}$, IMU $\sigma = 0.35^\circ$, centroid $\sigma = 1.5\text{ px}$) in [`outputs/mpe_evaluation.json`](outputs/mpe_evaluation.json):
- **Threshold:** `<= 10.0 m`
- **Verified Mean Positional Error (MPE):** `< 2.5 m` (passes `<= 10.0 m` requirement with margin)

---

## Security & Accessibility Highlights

- **Security Hardening ([`core/security.py`](core/security.py)):**
  - `pydantic-settings` + `SecretStr` (zero hardcoded credentials, secrets never logged).
  - Strict filename sanitization & path-traversal rejection on video/telemetry uploads.
  - Strict Pydantic v2 validation, 10s timeouts, and 5 MiB payload limits on external APIs.
  - DOM `textContent` rendering and HTML escaping to prevent XSS.
  - Static security scanning via `bandit -r agents/ edge_pipeline/ data_ingestion/ api/`.
- **WCAG AA Accessibility ([`dashboard/index.html`](dashboard/index.html)):**
  - Semantic HTML5 landmarks (`<header>`, `<nav>`, `<main>`, `<section>`, `<footer>`) and Skip-to-content link.
  - High-contrast palette (`>= 4.5:1`), `:focus-visible` focus rings, full keyboard navigation (`Tab`, `Enter`, `Escape`, Arrow keys on tabs), and `aria-live="polite"` status announcements.

---

## Testing & Quality Gates

```bash
ruff check .
ruff format --check .
mypy .
bandit -r agents/ edge_pipeline/ data_ingestion/ api/
pytest --cov --cov-fail-under=85
```
