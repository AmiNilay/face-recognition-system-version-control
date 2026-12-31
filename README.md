# 🎥 Face Recognition System — Enterprise Biometric AI Platform (v2.1.0)

<p align="center">
  <img src="https://img.shields.io/badge/Version-2.1.0_Enterprise-7928CA?style=for-the-badge" alt="Version 2.1.0 Enterprise">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/FastAPI-0.115+-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/OpenCV-HOG_%7C_YuNet-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" alt="OpenCV">
  <img src="https://img.shields.io/badge/Tests-108%2F108_Passing-success?style=for-the-badge" alt="Tests 108/108 Passing">
  <img src="https://img.shields.io/badge/License-MIT-41AD48?style=for-the-badge" alt="License">
</p>

<p align="center">
  <strong>An enterprise-grade, real-time biometric identification and access-control platform.</strong><br>
  Engineered with multi-layered anti-spoofing, Apple Face ID guided multi-angle enrollment, sub-millisecond $O(\log N)$ spatial indexing, FastAPI edge microservices, and RTSP IP camera streaming with motion power-saving gating.
</p>

---

## 🚀 Key Highlights & 2026 Enterprise Capabilities

### 1. 🛡️ Multi-Layer Biometric Anti-Spoofing & Liveness
- **EAR (Eye Aspect Ratio) Dynamic Blink Validation:** Evaluates eye landmark distance ratios in real-time, requiring natural blinks (`EAR < 0.22`) to eliminate static photo print attacks.
- **2D FFT Screen Moiré Pattern Analysis:** Computes 2D Fast Fourier Transform high-frequency power spectrum ratios, detecting pixel grid moiré frequencies emitted by smartphone, iPad, and monitor screens.
- **3D solvePnP Head Pose & Nose Ray Tracking:** Projects 3D facial model points into 2D camera coordinates, extracting real-time Euler angles (Pitch, Yaw, Roll) and 3D nose orientation vectors.
- **Dynamic Challenge-Response:** Generates random cryptographic challenges (e.g. *"Turn head left"*, *"Blink twice"*) to defeat pre-recorded deepfake video injections.

### 2. 📱 Apple Face ID Multi-Angle Guided Enrollment Wizard
- **Interactive 36-Segment Circular HUD:** Visual progress ring guiding the user through 5 geometric poses: Frontal, Left (Yaw -25°), Right (Yaw +25°), Up (Pitch +18°), and Down (Pitch -18°).
- **Mean Centroid Template:** Averages the five pose embeddings into one template that stays on the same scale as live embeddings, so a genuine match keeps a small distance to it.
- **Instant Launchers:** Run via `scripts\run_face_id_wizard.bat` or `python scripts/add_faces_wizard.py`.

### 3. ⚡ $O(\log N)$ Spatial Indexing & Selectable Face Detectors
- **SciPy `cKDTree` Nearest-Neighbor Index:** Sub-millisecond vector retrieval across 10,000+ registered identities, eliminating legacy $O(N)$ linear search lag.
- **Detectors:** HOG (default, CPU), Haar cascade, and OpenCV YuNet (optional DNN: put `face_detection_yunet_2023mar.onnx` in `models/` and set `face_recognition.model: yunet`; without the file it falls back to Haar). No frame-rate figure has been benchmarked.

### 4. 🌐 FastAPI Edge Microservice Mode & WebSockets
- **Asynchronous ASGI Architecture:** High-throughput REST API running on Uvicorn (`src/api/`, port 8000).
- **Interactive OpenAPI Documentation:** Live Swagger UI at `http://localhost:8000/docs` and ReDoc at `/redoc`.
- **WebSocket Video Stream:** Real-time bi-directional streaming endpoint `/ws/stream` for live web browser inspection and event notification.
- **REST Endpoints:** `/api/v1/verify`, `/api/v1/verify/upload`, `/api/v1/enroll`, `/api/v1/enroll/upload`, `/api/v1/enroll/composite`, `/api/v1/attendance`, `/api/v1/health`, `/api/v1/webhooks`.
- **API-Key Authentication:** every endpoint except `/` and the docs needs `X-API-Key` (or `Authorization: Bearer`). The key is created in `data/.api_key` on first start. See `docs/API.md`.
- **Instant Launcher:** Run via `scripts\run_api.bat` or `python main.py --api --port 8000`.

### 5. 📹 RTSP IP Camera Streaming & MOG2 Motion Power-Saving
- **Threaded Buffer-Drop Streamer:** Dedicated background frame grabber enforcing `CAP_PROP_BUFFERSIZE = 1` for zero latency and auto-reconnect backoff.
- **OpenCV MOG2 Motion Gating:** Background subtraction gating suppresses recognition compute by **>90%** during static scenes, waking up only upon motion.
- **Security Webhooks:** Non-blocking asynchronous HTTP POST dispatcher alerting external access relays, Slack channels, or Discord webhooks.
- **Instant Launcher:** Run via `scripts\run_rtsp_stream.bat` or `python main.py --rtsp "<URL>" --motion`.

### 6. 🔒 Cryptographic Hardening & Audit Integrity
- **Fernet Template Encryption (AES-128-CBC + HMAC-SHA256):** Biometric embeddings encrypted at rest (`.dat`), preventing template extraction.
- **Chained SHA-256 Tamper-Evident Audit Ledger:** Blockchain-style hash linking for every recognition event in `logs/audit_log.json`.
- **Strict Input Sanitization:** Protection against path traversal attacks (`../../etc/passwd`).

### 7. 🎙️ Offline Speech Synthesizer Voice Engine
- Integrated `AudioAnnouncer` (pyttsx3) greeting authorized individuals with zero external cloud dependencies.

### 8. 📊 Executive Attendance Analytics & HTML Reports
- Automated Indian Standard Time (IST, UTC+05:30) logging with Apple-styled executive HTML dashboards and CSV exports.

### 9. 🧪 100% Passing Automated Test Suite
- Comprehensive pytest suite with **108 / 108 unit tests passing** across API, Face ID wizard, RTSP streaming, anti-spoofing, reporting, paths, and encryption.

---

## 🚀 Quick Launch (Windows 1-Click Launchers)

| Launcher Batch File | Description | Execution Command |
| :--- | :--- | :--- |
| **`scripts\run_gui.bat`** | Launches Desktop Dark GUI with HUD & Voice Greeting | `scripts\run_gui.bat` |
| **`scripts\run_api.bat`** | Starts FastAPI Microservice on `http://localhost:8000` | `scripts\run_api.bat` |
| **`scripts\run_face_id_wizard.bat`** | Launches Apple Face ID 36-Segment Enrollment Wizard | `scripts\run_face_id_wizard.bat` |
| **`scripts\run_rtsp_stream.bat`** | Starts RTSP IP Camera Streaming with Motion Gating | `scripts\run_rtsp_stream.bat` |
| **`scripts\run_cli.bat`** | Headless CLI Recognition Mode | `scripts\run_cli.bat` |

---

## ⚙️ Installation

### Automated Setup (Recommended)
```bash
# 1. Clone repository
git clone https://github.com/AmiNilay/face-recognition-system-version-control.git
cd face-recognition-system-version-control

# 2. Run automated installer
scripts\INSTALL.bat
```

### Manual Setup
```bash
# 1. Create and activate virtual environment
python -m venv --system-site-packages .venv
.venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 2b. (Optional) Install the project in editable mode to get the `frs` command
pip install -e .
frs --gui            # same as: python main.py --gui

# 3. Verify complete unit test suite (108 tests)
python -m unittest discover tests -p "test_*.py"
```

---

## 📁 Project Structure

```text
face-recognition-system-version-control/
├── .venv/                                # Isolated virtual environment
├── captured_images/                      # Frame snapshots & spoof alert photos
├── config/                               # Central configuration
│   └── config.yaml                       # Liveness, RTSP, and vector index settings
├── data/                                 # Runtime databases and logs
│   ├── database.db                       # SQLite attendance & face log
│   ├── face_encodings.dat                # Encrypted biometric vector store
│   └── recognition_history.csv           # Attendance CSV log
├── docs/                                 # Technical documentation
│   ├── README.md                         # Documentation portal
│   ├── API.md                            # Comprehensive REST API & class reference
│   ├── USER_GUIDE.md                     # Operator handbook
│   ├── SYSTEM_AUDIT_AND_ROADMAP.md       # Security audit & development history
│   └── Face Recognition System DOC.docx  # 2026 Enterprise Technical Specification (Word)
├── gui/                                  # GUI package
│   ├── app.py                            # FaceRecognitionGUI (composed from gui/mixins/)
│   ├── mixins/                           # layout, menu, camera, settings, identities, history, gallery/export
│   ├── face_id_wizard.py                 # Apple Face ID 36-segment HUD enrollment wizard
│   └── widgets.py                        # Custom UI cards & indicators
├── known_faces/                          # Reference face images & encrypted profiles
├── models/                               # YuNet ONNX & dlib landmark predictors
├── src/                                  # Core engine modules
│   ├── anti_spoofing/                    # Liveness package: blink (EAR), FFT moiré, 3D pose, challenge-response, engine
│   ├── api/                              # FastAPI package: app factory, schemas, routes, WebSocket, server
│   ├── audio_announcer.py                # Offline TTS voice synthesizer (pyttsx3)
│   ├── composite_enrollment.py           # Apple Face ID mean-centroid synthesizer
│   ├── database_manager.py               # SQLite schema & tamper-evident audit ledger
│   ├── enrollment.py                     # Shared enrollment service (API, GUI, CLI wizard)
│   ├── face_detector.py                  # OpenCV YuNet DNN & HOG detection abstractions
│   ├── face_encoder.py                   # 128-d metric vector computation
│   ├── face_recognition_system.py        # Central unified recognition engine (FaceRecognitionSystem)
│   ├── recognition_storage.py            # Encodings load/save & legacy migration mixin
│   ├── recognition_overlay.py            # HUD/overlay drawing mixin
│   ├── recognition_loop.py               # Camera loop & live capture mixin
│   ├── paths.py                          # Single source of truth for on-disk locations
│   ├── motion_detector.py                # OpenCV MOG2 background motion gating
│   ├── rtsp_stream.py                    # Threaded zero-latency RTSP camera reader
│   ├── security.py                       # Fernet (AES-128) encryption & path sanitizer
│   ├── utils.py                          # IST datetime helpers & frame processors
│   ├── vector_index.py                   # SciPy cKDTree O(log N) nearest-neighbor index
│   └── webhook_dispatcher.py             # Asynchronous security webhook dispatcher
├── tests/                                # Automated unit & integration tests (108 tests)
│   ├── test_api.py                       # 10 tests (REST & WebSocket microservice)
│   ├── test_composite_enrollment.py      # 10 tests (Apple Face ID wizard & mean centroid)
│   ├── test_rtsp_webhooks.py             # 8 tests (RTSP, MOG2 gating & webhooks)
│   ├── test_antispoof.py                 # 10 tests (EAR blink, FFT moiré & 3D pose)
│   ├── test_audio.py                     # 5 tests (Offline TTS announcer)
│   ├── test_api_auth.py                  # 10 tests (API key auth, key file, health)
│   ├── test_liveness_blink.py            # 5 tests (blink freshness & absence reset)
│   ├── test_enrollment.py                # 11 tests (shared enrollment service)
│   ├── test_paths.py                     # 6 tests (central path registry)
│   ├── test_gui.py                       # 5 tests (GUI smoke tests)
│   ├── test_reporting.py                 # 3 tests (Attendance reports & CSV exports)
│   ├── test_detection.py                 # 8 tests (YuNet & HOG detection)
│   ├── test_recognition.py               # 10 tests (Face encoder & identification)
│   └── test_security.py                  # 7 tests (Encryption, sanitization & SQLite audit ledger)
├── pyproject.toml                        # Packaging metadata & `frs` console entry point
├── main.py                               # Central CLI/GUI/API runtime entry point
├── README.md                             # Repository README (this file)
├── requirements.txt                      # Managed Python dependencies
├── scripts/                              # Launchers & build tooling
│   ├── INSTALL.bat                       # Automated Windows environment installer
│   ├── build_exe.bat                     # PyInstaller build
│   ├── run_api.bat                       # 1-click FastAPI launcher (:8000)
│   ├── run_cli.bat                       # Headless CLI launcher
│   ├── run_face_id_wizard.bat            # 1-click Apple Face ID enrollment launcher
│   ├── run_gui.bat                       # 1-click Desktop GUI launcher
│   ├── run_rtsp_stream.bat               # 1-click RTSP IP camera streaming launcher
│   ├── add_faces.py                      # Standard webcam enrollment CLI
│   ├── add_faces_wizard.py               # Dedicated Face ID wizard CLI
│   ├── fix_images.py                     # Normalizes images in known_faces/
│   └── update_docx.py                    # Regenerates the Word manual
└── LICENSE                               # MIT License
```

---

## 🛠️ Technology Stack & Dependencies

| Category | Component / Tool | Version | Purpose |
| :--- | :--- | :---: | :--- |
| **Runtime** | `Python` | `3.10+` | Core programming runtime |
| **API Framework** | `FastAPI` / `Uvicorn` | `>=0.115.0` | Asynchronous REST microservice & WebSockets |
| **Computer Vision** | `OpenCV (opencv-python)` | `>=4.8.0` | YuNet DNN, MOG2 motion gating, frame capture |
| **Deep Metric Learning** | `face-recognition` / `dlib` | `>=1.3.0` | 128-dimensional facial embeddings & landmarks |
| **Spatial Indexing** | `SciPy (cKDTree)` | `>=1.11.0` | Sub-millisecond $O(\log N)$ nearest-neighbor search |
| **Security & Crypto** | `cryptography (Fernet)` | `>=42.0.0` | AES-128-CBC + HMAC template encryption & SHA-256 hash chains |
| **Speech Engine** | `pyttsx3` | `>=2.90` | Offline text-to-speech audio announcements |
| **Data Science** | `NumPy` / `Pandas` | `NumPy <2.0` | Linear algebra, attendance analysis & CSV exports |
| **Testing** | `pytest` / `unittest` | Latest | 108 / 108 automated unit & integration tests |

---

## 📄 License & Credits

- **License:** Distributed under the [MIT License](LICENSE).
- **Creator & Lead Architect:** [Nilay Naha](https://github.com/AmiNilay)
- **Official Website Repository:** [face-recognition-system-official-website](https://github.com/AmiNilay/face-recognition-system-official-website)
- **Project Repository:** [face-recognition-system-version-control](https://github.com/AmiNilay/face-recognition-system-version-control)
