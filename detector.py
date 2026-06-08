"""
DriveGuard AI - Core Detection Engine
Pure OpenCV approach: Haar Cascades + geometry math
No external model downloads needed. Works 100% offline.

Detection approach:
  - Face detection      → haarcascade_frontalface_default
  - Eye detection       → left/right eye split cascades
  - Eye openness ratio  → eye bounding box height/width ratio (EAR proxy)
  - Yawn detection      → mouth region brightness/height analysis
  - Head pose           → face bounding box position relative to frame
  - Risk score          → weighted combination of all signals
"""

import cv2
import numpy as np
import time
import csv
import os
from datetime import datetime

# ─────────────────────────────────────────────────────────
# Load cascades (bundled with OpenCV, no download needed)
# ─────────────────────────────────────────────────────────
_data = cv2.data.haarcascades

FACE_CASCADE     = cv2.CascadeClassifier(_data + 'haarcascade_frontalface_default.xml')
EYE_CASCADE      = cv2.CascadeClassifier(_data + 'haarcascade_eye.xml')
LEFT_EYE_CASCADE = cv2.CascadeClassifier(_data + 'haarcascade_lefteye_2splits.xml')
RIGHT_EYE_CASCADE= cv2.CascadeClassifier(_data + 'haarcascade_righteye_2splits.xml')

# ─────────────────────────────────────────────────────────
# Thresholds
# ─────────────────────────────────────────────────────────
EAR_THRESHOLD       = 0.20   # Eye height/width ratio below this = closing
YAWN_THRESHOLD      = 0.35   # Mouth open ratio above this = yawning
DROWSY_TIME_SEC     = 2.0    # Seconds of no-eye-detect before DROWSY alert
DISTRACT_TIME_SEC   = 2.5    # Seconds of face off-center before DISTRACT alert
YAWN_TIME_SEC       = 1.5    # Seconds of open mouth before yawn counted

LOG_FILE = os.path.join(os.path.dirname(__file__), "logs", "events_log.csv")


# ─────────────────────────────────────────────────────────
# Utilities
# ─────────────────────────────────────────────────────────

def ensure_log_file():
    os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
    if not os.path.exists(LOG_FILE):
        with open(LOG_FILE, "w", newline="") as f:
            csv.writer(f).writerow(
                ["timestamp", "event", "ear", "yawn_ratio", "head_offset", "risk_score"]
            )

def log_event(event, ear, yawn_ratio, head_offset, risk_score):
    with open(LOG_FILE, "a", newline="") as f:
        csv.writer(f).writerow([
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            event,
            round(ear, 3),
            round(yawn_ratio, 3),
            round(head_offset, 3),
            risk_score
        ])

def get_risk_level(score):
    if score < 25:   return "SAFE",    (34, 197, 94)
    if score < 50:   return "CAUTION", (234, 179, 8)
    if score < 75:   return "WARNING", (249, 115, 22)
    return                  "DANGER",  (239, 68,  68)

def compute_risk_score(ear, eyes_found, yawn_ratio, head_offset,
                        drowsy_streak, distract_streak):
    score = 0

    # Eye signal: 0-40
    if not eyes_found:
        score += min(40, int(drowsy_streak / DROWSY_TIME_SEC * 40))
    elif ear < EAR_THRESHOLD:
        score += min(25, int((DROWSY_TIME_SEC - ear) * 20))

    # Yawn signal: 0-20
    if yawn_ratio > YAWN_THRESHOLD:
        score += min(20, int(yawn_ratio * 25))

    # Head pose signal: 0-30
    if head_offset > 0.15:
        score += min(30, int(distract_streak / DISTRACT_TIME_SEC * 30))

    # Distraction streak bonus
    if distract_streak > DISTRACT_TIME_SEC:
        score = min(100, score + 10)

    return min(100, score)


# ─────────────────────────────────────────────────────────
# Main Detector
# ─────────────────────────────────────────────────────────

class DriveGuardDetector:
    def __init__(self):
        # Timers
        self.no_eye_start       = None
        self.yawn_start         = None
        self.distracted_start   = None

        # Session counters
        self.yawn_count         = 0
        self.drowsy_alerts      = 0
        self.distract_alerts    = 0

        # Streak durations
        self.drowsy_streak_sec  = 0.0
        self.distract_streak_sec = 0.0

        # Alert state
        self.alert_message  = ""
        self.alert_color    = (255, 255, 255)
        self.alert_expiry   = 0.0

        # Smoothing buffers
        self._ear_buffer    = []
        self._yawn_buffer   = []

        ensure_log_file()

    # ──────────────────────────────────────────
    def process_frame(self, frame):
        """
        Input : BGR frame (numpy array)
        Output: annotated BGR frame, metrics dict
        """
        h, w = frame.shape[:2]
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray  = cv2.equalizeHist(gray)   # improve contrast for cascade

        now = time.time()

        metrics = dict(
            face_detected=False, eyes_found=False,
            ear=0.0, yawn_ratio=0.0, head_offset=0.0,
            risk_score=0, risk_level="NO FACE",
            alert="",
            yawn_count=self.yawn_count,
            drowsy_alerts=self.drowsy_alerts,
            distract_alerts=self.distract_alerts,
            drowsy_streak=0.0, distract_streak=0.0,
        )

        # ── 1. Detect face ──────────────────────
        faces = FACE_CASCADE.detectMultiScale(
            gray, scaleFactor=1.15, minNeighbors=5,
            minSize=(100, 100), flags=cv2.CASCADE_SCALE_IMAGE
        )

        if len(faces) == 0:
            # No face: reset timers, show message
            self.no_eye_start      = None
            self.distracted_start  = None
            self.drowsy_streak_sec = 0.0
            self.distract_streak_sec = 0.0
            cv2.putText(frame, "NO FACE DETECTED", (w//2 - 140, h//2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 255), 2)
            metrics["alert"] = self.alert_message if now < self.alert_expiry else ""
            return frame, metrics

        # Use largest face
        fx, fy, fw, fh = max(faces, key=lambda r: r[2] * r[3])
        metrics["face_detected"] = True

        # Draw face rectangle
        cv2.rectangle(frame, (fx, fy), (fx+fw, fy+fh), (80, 200, 120), 2)

        # ── 2. Head pose (face center offset) ──
        face_cx      = fx + fw // 2
        frame_cx     = w // 2
        head_offset  = abs(face_cx - frame_cx) / (w // 2)   # 0.0 = centered, 1.0 = edge
        metrics["head_offset"] = round(head_offset, 3)

        # ── 3. Eye detection in face ROI ────────
        face_roi_gray  = gray[fy:fy+fh, fx:fx+fw]
        face_roi_color = frame[fy:fy+fh, fx:fx+fw]

        # Upper half of face = eye region
        eye_region_gray = face_roi_gray[:fh//2, :]

        eyes = EYE_CASCADE.detectMultiScale(
            eye_region_gray, scaleFactor=1.1, minNeighbors=8,
            minSize=(fw//8, fw//8)
        )

        eyes_found = len(eyes) >= 1   # At least one eye visible
        ear        = 0.0

        if eyes_found:
            ears = []
            for (ex, ey, ew, eh) in eyes[:2]:
                # EAR proxy: height/width of eye bounding box
                # Open eye: ~0.3-0.5, Closed eye: ~0.15-0.22
                ear_val = eh / (ew + 1e-6)
                ears.append(ear_val)
                # Draw eye rectangle on frame
                cv2.rectangle(face_roi_color,
                               (ex, ey), (ex+ew, ey+eh),
                               (0, 255, 200), 1)
            ear = float(np.mean(ears))

        # Smooth EAR over 5 frames
        self._ear_buffer.append(ear)
        if len(self._ear_buffer) > 5:
            self._ear_buffer.pop(0)
        ear_smooth = float(np.mean(self._ear_buffer))
        metrics["ear"] = round(ear_smooth, 3)
        metrics["eyes_found"] = eyes_found

        # ── 4. Yawn detection ───────────────────
        # Mouth is in lower 35% of face
        mouth_y1 = int(fh * 0.60)
        mouth_y2 = int(fh * 0.95)
        mouth_roi = face_roi_gray[mouth_y1:mouth_y2, int(fw*0.2):int(fw*0.8)]

        yawn_ratio = 0.0
        if mouth_roi.size > 0:
            # Variance of mouth region: high variance when open (teeth visible)
            # Normalize to 0-1 scale
            mouth_var   = float(np.std(mouth_roi)) / 128.0
            # Also check brightness difference top-bottom of mouth
            top_half    = mouth_roi[:mouth_roi.shape[0]//2, :]
            bot_half    = mouth_roi[mouth_roi.shape[0]//2:, :]
            bright_diff = abs(float(np.mean(top_half)) - float(np.mean(bot_half))) / 255.0
            yawn_ratio  = (mouth_var * 0.6 + bright_diff * 0.4)

        # Smooth yawn ratio
        self._yawn_buffer.append(yawn_ratio)
        if len(self._yawn_buffer) > 6:
            self._yawn_buffer.pop(0)
        yawn_smooth = float(np.mean(self._yawn_buffer))
        metrics["yawn_ratio"] = round(yawn_smooth, 3)

        # ── 5. Drowsiness logic ─────────────────
        if not eyes_found or ear_smooth < EAR_THRESHOLD:
            if self.no_eye_start is None:
                self.no_eye_start = now
            self.drowsy_streak_sec = now - self.no_eye_start

            if self.drowsy_streak_sec >= DROWSY_TIME_SEC:
                self.alert_message = "DROWSY! EYES CLOSED"
                self.alert_expiry  = now + 2.5
                self.drowsy_alerts += 1
                log_event("DROWSY", ear_smooth, yawn_smooth, head_offset,
                          compute_risk_score(ear_smooth, eyes_found, yawn_smooth,
                                             head_offset, self.drowsy_streak_sec,
                                             self.distract_streak_sec))
                self.no_eye_start = now   # reset to avoid spam
        else:
            self.no_eye_start      = None
            self.drowsy_streak_sec = 0.0

        # ── 6. Yawn logic ───────────────────────
        if yawn_smooth > YAWN_THRESHOLD:
            if self.yawn_start is None:
                self.yawn_start = now
            if now - self.yawn_start >= YAWN_TIME_SEC:
                self.yawn_count += 1
                self.alert_message = "YAWN DETECTED"
                self.alert_expiry  = now + 1.5
                log_event("YAWN", ear_smooth, yawn_smooth, head_offset,
                          compute_risk_score(ear_smooth, eyes_found, yawn_smooth,
                                             head_offset, self.drowsy_streak_sec,
                                             self.distract_streak_sec))
                self.yawn_start = now
        else:
            self.yawn_start = None

        # ── 7. Distraction logic ─────────────────
        if head_offset > 0.18:
            if self.distracted_start is None:
                self.distracted_start = now
            self.distract_streak_sec = now - self.distracted_start

            if self.distract_streak_sec >= DISTRACT_TIME_SEC:
                self.alert_message = "DISTRACTED! LOOK AHEAD"
                self.alert_expiry  = now + 2.0
                self.distract_alerts += 1
                log_event("DISTRACT", ear_smooth, yawn_smooth, head_offset,
                          compute_risk_score(ear_smooth, eyes_found, yawn_smooth,
                                             head_offset, self.drowsy_streak_sec,
                                             self.distract_streak_sec))
                self.distracted_start = now
        else:
            self.distracted_start   = None
            self.distract_streak_sec = 0.0

        # ── 8. Risk score ────────────────────────
        risk = compute_risk_score(
            ear_smooth, eyes_found, yawn_smooth, head_offset,
            self.drowsy_streak_sec, self.distract_streak_sec
        )
        level, _ = get_risk_level(risk)
        metrics["risk_score"]         = risk
        metrics["risk_level"]         = level
        metrics["drowsy_streak"]      = round(self.drowsy_streak_sec, 1)
        metrics["distract_streak"]    = round(self.distract_streak_sec, 1)
        metrics["yawn_count"]         = self.yawn_count
        metrics["drowsy_alerts"]      = self.drowsy_alerts
        metrics["distract_alerts"]    = self.distract_alerts
        metrics["alert"]              = self.alert_message if now < self.alert_expiry else ""

        # ── 9. Draw HUD ──────────────────────────
        frame = self._draw_hud(frame, w, h, metrics, now)
        return frame, metrics

    # ──────────────────────────────────────────
    def _draw_hud(self, frame, w, h, m, now):
        """Render the heads-up display on the frame."""
        _, rc = get_risk_level(m["risk_score"])

        # Semi-transparent panel
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (240, 175), (15, 15, 15), -1)
        cv2.addWeighted(overlay, 0.60, frame, 0.40, 0, frame)

        # Metric lines
        def txt(msg, y, color=(210, 210, 210)):
            cv2.putText(frame, msg, (8, y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.52, color, 1, cv2.LINE_AA)

        eye_c = (0, 220, 80) if m["eyes_found"] else (0, 60, 230)
        txt(f"EAR    : {m['ear']:.3f}  {'OPEN' if m['eyes_found'] else 'CLOSED'}", 22, eye_c)
        txt(f"YAWN   : {m['yawn_ratio']:.3f}", 44)
        txt(f"HEAD   : {m['head_offset']:.3f}", 66)
        txt(f"RISK   : {m['risk_score']:3d}/100", 88, rc)
        txt(f"YAWNS  : {m['yawn_count']}", 110, (200, 200, 50))
        txt(f"D-ALERT: {m['drowsy_alerts']}  T-ALERT: {m['distract_alerts']}", 132, (180, 140, 180))
        txt(f"LEVEL  : {m['risk_level']}", 154, rc)

        # Risk badge top-right
        badge_txt = m["risk_level"]
        badge_w   = len(badge_txt) * 14 + 20
        cv2.rectangle(frame, (w - badge_w - 4, 4), (w - 4, 38), rc, -1)
        cv2.putText(frame, badge_txt, (w - badge_w, 29),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)

        # Alert banner bottom
        alert = m.get("alert", "")
        if alert and now < self.alert_expiry:
            banner = frame.copy()
            cv2.rectangle(banner, (0, h - 55), (w, h), (20, 20, 180), -1)
            cv2.addWeighted(banner, 0.80, frame, 0.20, 0, frame)
            cv2.putText(frame, f"!  {alert}  !",
                        (w // 2 - len(alert) * 8, h - 16),
                        cv2.FONT_HERSHEY_DUPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)

        return frame

    # ──────────────────────────────────────────
    def reset_counters(self):
        self.yawn_count          = 0
        self.drowsy_alerts       = 0
        self.distract_alerts     = 0
        self.drowsy_streak_sec   = 0.0
        self.distract_streak_sec = 0.0
        self._ear_buffer.clear()
        self._yawn_buffer.clear()
