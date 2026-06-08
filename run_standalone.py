"""
DriveGuard AI - Standalone OpenCV Mode
Use this to test without Streamlit.
Run: python run_standalone.py
Keys: Q = quit | R = reset counters
"""

import cv2, time
from detector import DriveGuardDetector
from alert_sound import play_alert

def main():
    print("=" * 55)
    print("  DriveGuard AI — Standalone Mode")
    print("  Keys:  Q = quit   R = reset counters")
    print("=" * 55)

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not cap.isOpened():
        print("ERROR: Cannot open webcam.")
        return

    det   = DriveGuardDetector()
    prev  = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        out, m = det.process_frame(frame)

        # FPS
        now  = time.time()
        fps  = 1.0 / max(now - prev, 1e-6)
        prev = now
        cv2.putText(out, f"FPS:{fps:.0f}", (out.shape[1]-70, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180,180,180), 1)

        # Sound
        a = m.get("alert", "")
        if a:
            if   "DROWSY"   in a: play_alert("drowsy")
            elif "YAWN"     in a: play_alert("yawn")
            elif "DISTRACT" in a: play_alert("distract")

        # Terminal readout
        if m["face_detected"]:
            print(f"\r EAR={m['ear']:.3f} YAWN={m['yawn_ratio']:.3f} "
                  f"HEAD={m['head_offset']:.3f} RISK={m['risk_score']:3d} "
                  f"[{m['risk_level']:<8}] YAWNS={m['yawn_count']} FPS={fps:.0f}  ",
                  end="", flush=True)

        cv2.imshow("DriveGuard AI  [Q=quit  R=reset]", out)
        k = cv2.waitKey(1) & 0xFF
        if   k == ord('q'): break
        elif k == ord('r'): det.reset_counters(); print("\n[Counters reset]")

    cap.release()
    cv2.destroyAllWindows()
    print(f"\n\nSession ended.")
    print(f"  Yawns detected : {det.yawn_count}")
    print(f"  Drowsy alerts  : {det.drowsy_alerts}")
    print(f"  Distract alerts: {det.distract_alerts}")
    print(f"  Log saved      : logs/events_log.csv")

if __name__ == "__main__":
    main()
