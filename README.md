# 🚗 DriveGuard AI
### Real-Time Edge AI Driver Drowsiness & Distraction Detection System
**Tata Technologies InnoVent 2027 | Domain: Automotive Safety / ADAS**

---

![Python](https://img.shields.io/badge/Python-3.9+-blue?logo=python)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8+-green?logo=opencv)
![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-red?logo=streamlit)
![License](https://img.shields.io/badge/License-MIT-yellow)
![Edge AI](https://img.shields.io/badge/Edge%20AI-No%20Cloud-brightgreen)

---

## 📌 Problem Statement

Driver drowsiness and distraction cause **over 20% of road fatalities** in India annually. Existing solutions (lane departure, in-car sensors) are expensive hardware additions available only in premium vehicles. There is no affordable, software-only solution that runs on any device with a camera.

**DriveGuard AI** solves this: a **pure software, zero-cost, real-time** driver monitoring system that runs entirely on the device's CPU — no cloud, no special hardware, no internet required.

---

## 🎯 Key Features

| Feature | Description |
|---------|-------------|
| 👁️ Eye Closure Detection | Detects when eyes close using Eye Aspect Ratio (EAR) |
| 😮 Yawn Detection | Detects mouth-open patterns indicating fatigue |
| 👀 Head Pose / Distraction | Detects when driver looks away from road |
| 🔴 Drowsiness Alert | Triggers visual + audio alert after 2 seconds of closed eyes |
| 📊 Driver Risk Score | Real-time 0–100 score combining all signals |
| 📈 Live Dashboard | Streamlit UI with live video, metrics, and risk chart |
| 📋 Event Log | CSV log of all unsafe events for review |
| 🔊 Audio Alerts | Programmatic beep sounds (no audio file needed) |

---

## 🏗️ System Architecture

```
Webcam Input (30fps)
        │
        ▼
┌─────────────────────────────────┐
│     OpenCV Frame Capture        │
│   (flip, resize, grayscale)     │
└────────────┬────────────────────┘
             │
             ▼
┌─────────────────────────────────┐
│    Haar Cascade Detection       │
│  Face → Eye Region → Eye Boxes  │
└────────┬──────────┬─────────────┘
         │          │
   Eye EAR      Mouth ROI
   Ratio        Variance
         │          │
         ▼          ▼
┌─────────────────────────────────┐
│     Signal Analysis Engine      │
│  EAR < 0.20 → eyes closing      │
│  No eyes 2s → DROWSY ALERT      │
│  Yawn ratio > 0.35 → YAWN       │
│  Head offset > 0.18 → DISTRACT  │
└──────────────┬──────────────────┘
               │
               ▼
┌─────────────────────────────────┐
│       Risk Score 0–100          │
│  Safe / Caution / Warning /     │
│         Danger                  │
└──────────────┬──────────────────┘
               │
       ┌───────┴────────┐
       ▼                ▼
  Audio Alert      Event Logger
  (pygame)         (CSV file)
       │                │
       └───────┬─────── ┘
               ▼
    Streamlit Dashboard UI
  (live video + metrics + chart)
```

---

## 📁 Project Structure

```
driveguard_ai/
│
├── app.py              ← Streamlit dashboard (main UI)
├── detector.py         ← Core detection engine (OpenCV + math)
├── alert_sound.py      ← Audio alert system (pygame)
├── run_standalone.py   ← Test without Streamlit (OpenCV window)
├── requirements.txt    ← Python dependencies
├── README.md           ← This file
│
└── logs/
    └── events_log.csv  ← Auto-created on first run
```

---

## ⚙️ Tech Stack

| Layer | Technology | Why |
|-------|-----------|-----|
| Language | Python 3.9+ | Beginner-friendly, rich CV ecosystem |
| Vision | OpenCV 4.8+ | Built-in Haar cascades, no model download |
| Face Detection | `haarcascade_frontalface_default.xml` | Bundled with OpenCV |
| Eye Detection | `haarcascade_eye.xml` | Bundled with OpenCV |
| Math | NumPy | Array operations for EAR/MAR |
| UI | Streamlit | Fast dashboard, minimal code |
| Audio | Pygame | Programmatic beep, no audio files needed |
| Logging | Python csv module | Zero dependency event logging |

> ✅ **Zero external model downloads** — all detection uses OpenCV's bundled cascades.

---

## 🚀 Installation & Setup

### Prerequisites
- Python 3.9 or higher
- Webcam (built-in or USB)
- VS Code (recommended)

### Step 1: Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/driveguard-ai.git
cd driveguard-ai
```

### Step 2: Create virtual environment
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### Step 3: Install dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Run the dashboard
```bash
streamlit run app.py
```
Browser opens at `http://localhost:8501`

### Alternative: Standalone OpenCV mode (no Streamlit)
```bash
python run_standalone.py
```

---

## 🎮 How to Use

1. Open terminal in the project folder
2. Run `streamlit run app.py`
3. In the sidebar: adjust camera index if needed (0 = built-in webcam)
4. Click **▶ START**
5. Sit in front of webcam as a driver would
6. Test alerts by:
   - Closing eyes for 2+ seconds → **DROWSY alert**
   - Opening mouth wide for 1.5s → **YAWN detected**
   - Turning head sideways for 2.5s → **DISTRACTED alert**
7. View event log in `logs/events_log.csv`

---

## 📊 Detection Logic Explained

### Eye Aspect Ratio (EAR)
```
EAR = eye_height / eye_width

Open eye  → EAR ≈ 0.28–0.45
Closing   → EAR ≈ 0.15–0.20
Threshold → 0.20 (configurable in sidebar)
```

### Yawn Detection
```
Mouth ROI = lower 35% of face region
Yawn signal = std_dev(mouth) / 128 × 0.6 + brightness_diff × 0.4

Open mouth → high pixel variance (teeth vs dark interior)
Threshold  → 0.35 (configurable)
```

### Head Pose (Distraction)
```
head_offset = |face_center_x - frame_center_x| / (frame_width / 2)

Centered   → offset ≈ 0.0
Looking away → offset > 0.18
```

### Risk Score Formula
```
Risk = eye_signal (0–40)
     + yawn_signal (0–20)  
     + head_signal (0–30)
     + streak_bonus (0–10)
     
Clamped to 0–100
```

---

## 🌍 Real-World Impact

- **India**: 1.5 lakh road deaths/year; 20%+ are fatigue-related
- **No special hardware**: works on any ₹5,000 laptop or phone
- **Edge AI**: no internet = works in remote highway areas
- **Fleet use**: trucking companies, cab aggregators, bus operators
- **Scalable**: can run on Raspberry Pi 4 for embedded in-vehicle deployment

---

## 🔮 Future Improvements

- [ ] Phone holder mount angle calibration
- [ ] Raspberry Pi deployment (edge hardware)
- [ ] YOLOv8-face upgrade for night/low-light detection
- [ ] Phone distraction detection (looking down at phone)
- [ ] CAN bus integration for real vehicle systems
- [ ] Session PDF report generation
- [ ] Multi-driver profile management
- [ ] Integration with vehicle horn/brake warning

---

## 🏆 Hackathon Fit — Tata Technologies InnoVent

| Criterion | How DriveGuard AI fits |
|-----------|----------------------|
| AI at the Edge | Runs 100% on device CPU, zero cloud dependency |
| Automotive Safety | Directly targets ADAS driver monitoring category |
| Practical Prototype | Working demo-able on any laptop webcam |
| Innovation | Novel EAR + yawn-variance hybrid approach with risk scoring |
| Social Impact | Addresses India's road safety crisis |
| Zero Cost | OpenCV built-in cascades, no paid APIs |

---

## 👨‍💻 Team

Built for **Tata Technologies InnoVent 2027**  
Domain: Automotive Safety / ADAS  
Theme: AI at the Edge / Smart Mobility

---

## 📄 License
MIT License — free to use and modify.
