"""
DriveGuard AI — Streamlit Dashboard
Run:  streamlit run app.py
"""

import streamlit as st
import cv2
import numpy as np
import pandas as pd
import time, os
from detector import DriveGuardDetector, get_risk_level
from alert_sound import play_alert

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DriveGuard AI",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
[data-testid="stAppViewContainer"]{background:#0d1117;color:#e6edf3}
[data-testid="stSidebar"]{background:#161b22}
.card{background:linear-gradient(135deg,#1c2128,#21262d);
      border:1px solid #30363d;border-radius:12px;
      padding:18px 20px;text-align:center;margin-bottom:8px}
.cval{font-size:2rem;font-weight:800;font-family:'Courier New',monospace}
.clbl{font-size:.7rem;color:#8b949e;text-transform:uppercase;letter-spacing:1.5px;margin-top:4px}
.alert-on{background:linear-gradient(90deg,#7f1d1d,#991b1b);
           border:1px solid #ef4444;border-radius:8px;padding:14px;
           text-align:center;font-size:1rem;font-weight:700;color:#fff;
           animation:blink .7s infinite}
.alert-off{background:#1c2128;border:1px solid #30363d;border-radius:8px;
            padding:14px;text-align:center;color:#3fb950;font-weight:600}
@keyframes blink{50%{opacity:.4}}
.title{font-size:1.75rem;font-weight:800;
       background:linear-gradient(90deg,#58a6ff,#3fb950);
       -webkit-background-clip:text;-webkit-text-fill-color:transparent}
.sub{font-size:.78rem;color:#8b949e;margin-bottom:16px}
</style>
""", unsafe_allow_html=True)

# ── Session state ──────────────────────────────────────────────────────────────
def _init_state():
    if "det"       not in st.session_state: st.session_state.det       = DriveGuardDetector()
    if "running"   not in st.session_state: st.session_state.running   = False
    if "history"   not in st.session_state: st.session_state.history   = []
    if "t_start"   not in st.session_state: st.session_state.t_start   = None
_init_state()

det = st.session_state.det

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🚗 DriveGuard AI")
    st.caption("Edge AI Driver Safety System")
    st.divider()

    cam_idx   = st.selectbox("Camera", [0,1,2], help="0 = built-in webcam")
    sound_on  = st.toggle("🔊 Sound alerts", value=True)
    st.divider()

    st.markdown("**Sensitivity**")
    ear_t  = st.slider("EAR threshold",     0.10, 0.35, 0.20, 0.01)
    yawn_t = st.slider("Yawn threshold",    0.20, 0.60, 0.35, 0.05)
    d_sec  = st.slider("Drowsy alert (s)",  1.0,  5.0,  2.0,  0.5)
    t_sec  = st.slider("Distract alert (s)",1.0,  5.0,  2.5,  0.5)
    st.divider()

    c1, c2 = st.columns(2)
    if c1.button("▶ START", type="primary", use_container_width=True):
        st.session_state.running = True
        st.session_state.t_start = time.time()
    if c2.button("⏹ STOP", use_container_width=True):
        st.session_state.running = False

    st.divider()
    if st.session_state.t_start and st.session_state.running:
        e = int(time.time() - st.session_state.t_start)
        st.info(f"⏱ Session: {e//60:02d}:{e%60:02d}")
    if st.button("🔄 Reset counters"):
        det.reset_counters()
        st.session_state.history = []
        st.success("Reset!")

# Apply thresholds
import detector as _dm
_dm.EAR_THRESHOLD    = ear_t
_dm.YAWN_THRESHOLD   = yawn_t
_dm.DROWSY_TIME_SEC  = d_sec
_dm.DISTRACT_TIME_SEC= t_sec

# ── Layout ─────────────────────────────────────────────────────────────────────
st.markdown('<div class="title">🚗 DriveGuard AI</div>', unsafe_allow_html=True)
st.markdown('<div class="sub">Real-Time Edge AI • Driver Drowsiness & Distraction Detection • Tata Technologies InnoVent</div>', unsafe_allow_html=True)

vcol, mcol = st.columns([3, 2], gap="medium")
frame_ph   = vcol.empty()

with mcol:
    alert_ph = st.empty()
    st.divider()
    r1c1, r1c2 = st.columns(2)
    ear_ph  = r1c1.empty()
    yawn_ph = r1c2.empty()
    r2c1, r2c2 = st.columns(2)
    risk_ph  = r2c1.empty()
    count_ph = r2c2.empty()

st.divider()
gc, lc = st.columns([2,3], gap="medium")
gc.markdown("#### 📈 Live Risk Score")
chart_ph = gc.empty()
lc.markdown("#### 📋 Event Log (latest 10)")
log_ph   = lc.empty()

# ── Helpers ────────────────────────────────────────────────────────────────────
RISK_COLORS = {"SAFE":"#3fb950","CAUTION":"#d29922","WARNING":"#f78166","DANGER":"#ff3333","NO FACE":"#8b949e"}

def card(ph, label, value, color="#58a6ff"):
    ph.markdown(f'<div class="card"><div class="cval" style="color:{color}">{value}</div>'
                f'<div class="clbl">{label}</div></div>', unsafe_allow_html=True)

def show_alert(ph, txt):
    if txt:
        ph.markdown(f'<div class="alert-on">🚨 {txt}</div>', unsafe_allow_html=True)
    else:
        ph.markdown('<div class="alert-off">✅ Driver: NORMAL</div>', unsafe_allow_html=True)

def show_log(ph):
    lf = os.path.join(os.path.dirname(__file__), "logs", "events_log.csv")
    if not os.path.exists(lf): ph.info("No events yet."); return
    try:
        df = pd.read_csv(lf)
        if df.empty: ph.info("No events yet."); return
        ph.dataframe(df.tail(10).iloc[::-1], use_container_width=True, hide_index=True)
    except Exception:
        ph.info("Log empty.")

def idle_screen(ph):
    ph.markdown("""
    <div style="background:#161b22;border:1px solid #30363d;border-radius:12px;
         padding:60px 20px;text-align:center;color:#8b949e;min-height:280px">
        <div style="font-size:3rem">🚗</div>
        <div style="font-size:1.1rem;color:#58a6ff;font-weight:700;margin-top:12px">
            DriveGuard AI Ready</div>
        <div style="margin-top:8px">Press ▶ START in the sidebar to begin monitoring</div>
    </div>""", unsafe_allow_html=True)

# ── Main loop ──────────────────────────────────────────────────────────────────
if st.session_state.running:
    cap = cv2.VideoCapture(int(cam_idx))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not cap.isOpened():
        st.error("❌ Cannot open camera. Try camera index 1 or check permissions.")
        st.session_state.running = False
    else:
        tick = 0
        while st.session_state.running:
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.1); continue

            frame = cv2.flip(frame, 1)
            out, m = det.process_frame(frame)

            # Show video
            frame_ph.image(cv2.cvtColor(out, cv2.COLOR_BGR2RGB),
                           channels="RGB", use_container_width=True)

            # Sound
            alert = m.get("alert", "")
            if sound_on and alert:
                if   "DROWSY"    in alert: play_alert("drowsy")
                elif "YAWN"      in alert: play_alert("yawn")
                elif "DISTRACT"  in alert: play_alert("distract")

            # Update metrics every 3 frames
            if tick % 3 == 0:
                lvl = m["risk_level"]
                rc  = RISK_COLORS.get(lvl, "#8b949e")
                show_alert(alert_ph, alert)
                card(ear_ph,   "EYE RATIO",  m["ear"],
                     "#3fb950" if m.get("eyes_found") else "#ff3333")
                card(yawn_ph,  "YAWN SIGNAL", m["yawn_ratio"],
                     "#ff9900" if m["yawn_ratio"] > yawn_t else "#3fb950")
                card(risk_ph,  f"RISK — {lvl}", f"{m['risk_score']}/100", rc)
                card(count_ph, "YAWNS / ALERTS",
                     f"{m['yawn_count']} / {m['drowsy_alerts']+m['distract_alerts']}",
                     "#d29922")

                st.session_state.history.append(m["risk_score"])
                hist = st.session_state.history[-80:]
                if len(hist) > 2:
                    chart_ph.line_chart(
                        pd.DataFrame({"Risk Score": hist}),
                        height=180, use_container_width=True
                    )
                show_log(log_ph)

            tick += 1
            time.sleep(0.03)

        cap.release()
else:
    idle_screen(frame_ph)
    show_alert(alert_ph, "")
    for ph, lbl in [(ear_ph,"EYE RATIO"),(yawn_ph,"YAWN SIGNAL"),
                    (risk_ph,"RISK SCORE"),(count_ph,"YAWNS / ALERTS")]:
        card(ph, lbl, "—")
    show_log(log_ph)
