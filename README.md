<div align="center">

# DETECT — AI-Powered Security Camera System

> Real-time RTSP face detection, anti-spoofing, person tracking, Telegram alerting, and face enrollment — all controlled from a single GUI dashboard.

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![CUDA](https://img.shields.io/badge/CUDA-12.1-green?logo=nvidia)
![License](https://img.shields.io/badge/License-Internal-red)

</div>

---

<details>
<summary><b>Table of Contents</b></summary>

- [Overview](#overview)
- [Features](#features)
- [System Architecture](#system-architecture)
- [File Structure](#file-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
  - [Running the Dashboard](#running-the-dashboard)
  - [Enrolling Faces](#enrolling-faces)
  - [Managing the Database](#managing-the-database)
  - [Telegram Setup](#telegram-setup)
- [How It Works](#how-it-works)
  - [Detection Pipeline](#detection-pipeline)
  - [Anti-Spoof System](#anti-spoof-system)
  - [State Machine](#state-machine)
  - [Alert Escalation](#alert-escalation)
  - [Session Snapshots](#session-snapshots)
- [Scripts Reference](#scripts-reference)
- [Keyboard Shortcuts (Enroll)](#keyboard-shortcuts-enroll)
- [Troubleshooting](#troubleshooting)
- [Known Limitations](#known-limitations)

</details>

---

## Overview

DETECT is a Python-based AI security surveillance system built for D-Link RTSP IP cameras. It runs six concurrent AI threads — face detection, anti-spoofing, person counting (YOLO), semantic blockage/cover detection (CLIP), and face recognition (ArcFace) — and presents everything through a Tkinter GUI dashboard with an embedded live stream viewer.

All five component scripts are launched and monitored by `main.py`, which captures their stdout in real time and displays it in styled console panels inside the GUI.

---

## Features

| Feature | Details |
| :--- | :--- |
| **Live stream** | RTSP IP camera or laptop webcam; embedded in GUI window |
| **Person detection** | YOLOv8n — bounding boxes, confidence scores, count |
| **Face detection** | InsightFace buffalo_l — 512-d ArcFace embeddings |
| **Anti-spoofing** | Quantized ONNX model — 5-second temporal vote + CLIP cross-validation |
| **Face recognition** | Cosine similarity against database.npy; known / unknown / masked labels |
| **Blockage detection** | CLIP ViT-B/32 full-frame semantic check |
| **Face covering** | CLIP per-person upper-body crop check |
| **Audio alerts** | pygame — warning beeps, mask alarm, unknown-person alarm |
| **Telegram alerts** | Photo + caption sent to paired chat when suspicious session ends |
| **Face enrollment** | GUI-driven capture; supports multiple photos per person |
| **Database management** | Delete persons, clear all, refresh — directly from GUI |
| **Session snapshots** | Clean visits → snapshots/ ; suspicious → sus images/ |

---

## System Architecture

```text
main.py (Tkinter GUI)
│
├── combined.py          ← subprocess (headless, HEADLESS=1)
│   ├── Thread 1: Capture       (cv2.VideoCapture)
│   ├── Thread 2: Face Detect   (InsightFace)
│   ├── Thread 3: Spoof         (ONNX + FaceAccumulator)
│   ├── Thread 4: YOLO          (YOLOv8n)
│   ├── Thread 5: CLIP          (blockage / cover / spoof nudge)
│   └── Thread 6: ArcFace       (face recognition)
│       └── writes annotated frame → /tmp/detect_frame.jpg
│
├── enroll.py            ← subprocess (headless, HEADLESS=1)
│   └── writes enrollment frame → /tmp/enroll_frame.jpg
│
├── telegram_bot.py      ← subprocess (long-running)
├── folder_watcher.py    ← subprocess (long-running)
└── pairing_generator.py ← subprocess (run-once)

database.npy  ←→  enroll.py / combined.py / main.py (Manage DB)
pairing.json  ←→  pairing_generator.py / telegram_bot.py
devices.json  ←→  telegram_bot.py / folder_watcher.py
```

**IPC mechanisms:**

| Direction | Method |
| :--- | :--- |
| `main.py` → subprocess | stdin pipe (camera choice, CAPTURE / SAVE / CANCEL) |
| subprocess → `main.py` | stdout pipe → Queue → root.after() polling |
| `combined.py` → GUI viewer | temp JPEG file (mtime polling, BGR→RGB via cv2) |

---

## File Structure

```text
Dlink Proj/
├── main.py                     # GUI dashboard (Tkinter)
├── combined.py                 # 6-thread AI detection engine
├── enroll.py                   # Face enrollment
├── telegram_bot.py             # Telegram pairing bot
├── folder_watcher.py           # Suspicious image alert dispatcher
├── pairing_generator.py        # One-time pairing code generator
│
├── database.npy                # Face embedding database (numpy)
├── pairing.json                # Active pairing codes
├── devices.json                # device_id → telegram chat_id
│
├── best_model_quantized.onnx   # Anti-spoof model
├── yolov8n.pt                  # YOLOv8 nano weights
├── 1.mp3                       # Unknown person alarm audio
├── 2.mp3                       # Mask / cover warning audio
│
├── snapshots/                  # Clean session frames
└── sus images/                 # Suspicious session frames
```

---

## Requirements

### Hardware
- NVIDIA GPU with CUDA 11.8 or 12.1+ (RTX 3060 or better recommended)
- 16 GB RAM
- Windows 10/11 (64-bit)
- D-Link or compatible RTSP IP camera on local network

### Python
- Python 3.11

---

## Installation

### 1. Clone / copy the project
```bash
cd "C:\Users\YourName\Desktop\Dlink Proj"
```

### 2. Install CUDA-enabled PyTorch
Check your CUDA version first:
```bash
nvidia-smi
```

Then install the matching PyTorch build:
```bash
# CUDA 12.1
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# CUDA 11.8
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

Verify GPU is working:
```bash
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
# Should print: True  |  NVIDIA GeForce RTX XXXX
```

### 3. Install remaining dependencies
```bash
pip install ultralytics insightface onnxruntime-gpu open_clip_torch
pip install opencv-python pillow pygame python-telegram-bot requests numpy
```

### 4. Create output directories
```bash
mkdir snapshots
mkdir "sus images"
```

### 5. Place model files
Ensure these files are in the project root:
- `best_model_quantized.onnx`
- `yolov8n.pt`
- `1.mp3`
- `2.mp3`

---

## Configuration

Edit the following constants directly in each script:

### combined.py
```python
RTSP_URL        = "rtsp://admin:admin@192.168.1.11:554/avstream/channel=1/stream=0.sdp"
MODEL_PATH      = "best_model_quantized.onnx"
YOLO_MODEL_PATH = "yolov8n.pt"
SNAPSHOT_DIR    = r"C:\Users\...\snapshots"
SUS_DIR         = r"C:\Users\...\sus images"
AUDIO_UNKNOWN   = r"C:\Users\...\1.mp3"
AUDIO_MASK      = r"C:\Users\...\2.mp3"
```

### folder_watcher.py
```python
TOKEN        = "YOUR_TELEGRAM_BOT_TOKEN"
WATCH_FOLDER = r"C:\Users\...\sus images"
DEVICE_ID    = "DCS-F5615-L1C"
```

### telegram_bot.py
```python
TOKEN = "YOUR_TELEGRAM_BOT_TOKEN"
```

### Key detection constants (combined.py)

| Constant | Default | Effect |
| :--- | :--- | :--- |
| `ANALYSE_SECS` | `5.0` | Spoof voting window in seconds |
| `SPOOF_VOTE_FRAC` | `0.55` | Fraction of votes needed to declare SPOOF |
| `SPOOF_RAW_THR` | `0.55` | Per-frame spoof probability threshold |
| `PERSON_DET_CONF` | `0.20` | YOLO minimum confidence |
| `YOLO_INTERVAL` | `0.15` | Seconds between YOLO runs |
| `UNKNOWN_TIME_THRESHOLD` | `1.1` | Seconds before unknown-face alarm fires |
| `WARNING_TIMEOUT` | `10` | Seconds before mask warning escalates to alarm |
| `NO_FACE_TIMEOUT` | `15` | Seconds with no face before returning to idle |

---

## Usage

### Running the Dashboard
```bash
python main.py
```
The GUI opens at 1700×1000. Use the four tabs at the top right to navigate between scenes.

### Enrolling Faces
1. Go to the **Enroll** tab
2. Select camera from the dropdown (RTSP Camera or Laptop Webcam)
3. Click **▶ Start Enrollment**
4. Wait for the stream to appear (model loading takes ~10–20 seconds)
5. Use the control panel buttons:
   - **[C] Capture face** — freezes frame and detects face
   - Type the person's name in the **Name to enroll** field
   - **[Enter] Save & enroll** — saves embedding to database.npy
   - **[Esc] Cancel capture** — returns to live stream
6. Click **■ Stop Enrollment** when done — database is auto-refreshed

> **Multiple photos per person:** Enroll the same name multiple times. Each capture adds to that person's embedding pool and the mean is recalculated, improving recognition accuracy.

### Managing the Database
1. Go to the **Manage DB** tab
2. The database preview loads automatically
3. Use the control panel:
   - **Delete person** — opens a selection dialog
   - **Clear database** — removes all persons (requires confirmation)
   - **Refresh list** — re-reads database.npy from disk

### Telegram Setup

#### Step 1 — Create a bot
Talk to [@BotFather](https://t.me/BotFather) on Telegram, create a new bot, copy the token into `telegram_bot.py` and `folder_watcher.py`.

#### Step 2 — Start the bot and watcher
Go to the **Telegram** tab and click **▶ Start Bot** and **▶ Start Watcher**.

#### Step 3 — Pair a device
1. Click **▶ Gen Pair Code** — a 6-character code appears in the golden box
2. Share the code with the user (WhatsApp, voice, etc.)
3. User opens Telegram and sends `/pair CODE` to your bot
4. Bot asks for device model number; user replies with `DCS-F5615-L1C`
5. Device is now paired — suspicious session photos will be sent automatically

---

## How It Works

### Detection Pipeline
```text
Camera frame
    ↓
Downscale to 640px wide
    ↓
InsightFace → face bboxes + embeddings
    ↓
Scale bboxes back to full resolution
    ↓
┌─────────────────────────────────────────┐
│  Per face (up to 4 simultaneous):       │
│  Multi-scale ONNX crop → spoof_prob     │
│  FaceAccumulator → 5s temporal vote     │
│  CLIP nudge if uncertain (0.49–0.55)    │
│  Verdict: OK / SPOOF / analysing        │
└─────────────────────────────────────────┘
    ↓
YOLOv8 (full frame + right-half crop)
→ person count + bounding boxes
    ↓
CLIP checks (periodic):
  • Full frame  → blocked / clear
  • Head crops  → face covered / visible
  • Face crops  → CLIP spoof nudge
    ↓
ArcFace (after spoof verdict locked):
  • Cosine similarity vs database.npy
  • Known / UNKNOWN / Masked / Obscured
    ↓
State machine + alerts
    ↓
Annotated frame → temp JPEG → GUI viewer
```

### Anti-Spoof System
The ONNX model outputs a per-frame spoof probability. Each face is tracked across frames using IoU matching into a `FaceAccumulator` slot. The accumulator collects probabilities over `ANALYSE_SECS` (5 seconds) and applies a majority vote:
- If ≥ 55% of readings are above 0.55 → **SPOOF**
- Otherwise → **OK**

CLIP adds a second layer. If the ONNX accumulator average is in the uncertain band (0.49–0.55), a CLIP score weighted at 15% is blended in. If CLIP directly scores above 0.70 on spoof prompts, the slot is immediately flagged regardless of the accumulator.

### State Machine
```text
         motion detected
         or YOLO > 0
IDLE ─────────────────────► MOTION
 ▲                              │
 │  no motion + YOLO = 0        │ face found
 │◄──────────────────────────── │
 │                              ▼
 │      no face for 15s        FACE
 └◄──────────────────────────── │
                                │
                        ArcFace running
                        Alerts / audio active
```

### Alert Escalation

| Condition | Immediate | After 10 seconds |
| :--- | :--- | :--- |
| Face covered | Warning beep every 3s | Obstruction alarm + unknown audio loop |
| Masked face | Warning beep every 3s | Full alarm |
| Unknown face | — | Alarm after 1.1s (UNKNOWN_TIME_THRESHOLD) |

All conditions auto-clear after `WARNING_CLEAR_HOLD` (5 seconds) of clean state.

### Session Snapshots
A **session** starts when the first person enters the frame and ends when the frame is empty. Snapshots are captured on person-count or face-count increases.

At session end, images are classified:

| Condition | Destination |
| :--- | :--- |
| Single known person, no threats, no spoof | `snapshots/` |
| Unknown person, multiple people, spoof, mask, blockage | `sus images/` |

`folder_watcher.py` monitors `sus images/` and sends new images to the paired Telegram chat within 2 seconds.

---

## Scripts Reference

| Script | Run Mode | Notes |
| :--- | :--- | :--- |
| `main.py` | `python main.py` | Main entry point; launches all others |
| `combined.py` | Via main.py (or standalone) | Standalone: camera prompt in terminal |
| `enroll.py` | Via main.py (or standalone) | Standalone: keyboard C/Enter/Esc/Q |
| `telegram_bot.py` | Via main.py (or standalone) | Runs until stopped |
| `folder_watcher.py` | Via main.py (or standalone) | Runs until stopped |
| `pairing_generator.py` | Via main.py (or standalone) | Runs once and exits |

---

## Keyboard Shortcuts (Enroll)

When running `enroll.py` standalone (not via main.py):

| Key | Action |
| :--- | :--- |
| `C` | Capture current frame (must detect exactly 1 face) |
| Type name | Enters name text on the frozen frame |
| `Enter` | Save face with typed name |
| `Esc` | Cancel capture, return to live stream |
| `Q` | Quit enrollment and save database |

When running via main.py, use the GUI buttons in the control panel instead.

---

## Troubleshooting

<details>
<summary><b><code>AssertionError: Torch not compiled with CUDA enabled</code></b></summary>

<br>

CPU-only PyTorch is installed. Reinstall:
```bash
pip uninstall torch torchvision torchaudio -y
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

</details>

<details>
<summary><b><code>UnicodeEncodeError: charmap codec can't encode character</code></b></summary>

<br>

Windows cp1252 cannot encode emoji from the Telegram scripts. Fixed in main.py by setting `PYTHONIOENCODING=utf-8` in the subprocess environment. If running scripts standalone, add to the top of the file:
```python
import sys
sys.stdout.reconfigure(encoding="utf-8")
```

</details>

<details>
<summary><b>Stream viewer shows "Stream stopped" immediately</b></summary>

<br>

The `FrameFileReader` label update must happen on the Tkinter main thread. Ensure `root.after(33, self._schedule_ui)` is used rather than calling `label.config()` directly from the background thread.

</details>

<details>
<summary><b>Enrollment hangs after selecting camera</b></summary>

<br>

The stdin reader thread started before `input()` consumed the camera selection line. The thread must start **after** the camera selection while loop exits.

</details>

<details>
<summary><b>RTSP stream not connecting</b></summary>

<br>

Verify the URL works in VLC first:
```text
Media → Open Network Stream → rtsp://admin:admin@192.168.1.X:554/...
```

</details>

<details>
<summary><b>Pairing code box stays on "generating..."</b></summary>

<br>

Check that `pairing_generator.py` prints using `[PAIR CODE]:` format (ASCII only, no emoji) so `_poll_output()` can match it.

</details>

<details>
<summary><b>Database not updating after enrollment</b></summary>

<br>

Confirm `DB_PATH` uses:
```python
DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "database.npy")
```
This ensures the path is always relative to the script location, not the current working directory.

</details>

---

## Known Limitations

- **Webcam + headless mode conflict**: When using a laptop webcam (index 0), only one process can hold the camera at a time. If both `combined.py` and the embedded preview try to open it simultaneously, one will fail. Use RTSP for dual-stream operation.
- **Windows only**: `msvcrt` is used for headless keyboard input in `enroll.py`. Linux/macOS would need a `select`-based alternative.
- **database.npy portability**: Uses `allow_pickle=True`; not portable across major numpy version changes. Back up before upgrades.
- **Telegram rate limits**: Sending too many images too quickly may trigger Telegram's Bot API rate limiter. The 2-second polling interval in `folder_watcher.py` provides natural throttling.
- **GPU required for full performance**: CLIP inference is expensive. On CPU-only hardware, CLIP checks will introduce significant lag. Disable or increase intervals if no GPU is available.

---

## License

Internal use only. Not for public distribution.
