"""
DriveGuard AI - Alert System
Generates beep sounds programmatically using pygame.
No external audio files needed.
"""

import threading
import time

_pygame_ok = False
_sounds    = {}

def _init():
    global _pygame_ok
    try:
        import pygame
        import numpy as np
        pygame.mixer.init(frequency=22050, size=-16, channels=2, buffer=1024)

        def _make(freq, ms, vol=0.85):
            sr   = 22050
            n    = int(sr * ms / 1000)
            t    = np.linspace(0, ms/1000, n, endpoint=False)
            wave = np.sin(2 * np.pi * freq * t)
            # Smooth fade-out
            fade = int(n * 0.25)
            wave[-fade:] *= np.linspace(1, 0, fade)
            wave = (wave * 32767 * vol).astype(np.int16)
            stereo = np.column_stack([wave, wave])
            return pygame.sndarray.make_sound(stereo)

        _sounds["drowsy"]   = _make(880,  700)
        _sounds["yawn"]     = _make(660,  400)
        _sounds["distract"] = _make(1100, 500)
        _pygame_ok = True
    except Exception:
        pass

_init()
_last = 0.0
COOLDOWN = 3.0

def play_alert(kind="drowsy"):
    global _last
    now = time.time()
    if now - _last < COOLDOWN:
        return
    _last = now

    def _play():
        if _pygame_ok and kind in _sounds:
            _sounds[kind].play()
            time.sleep(0.9)
        else:
            print("\a", end="", flush=True)

    threading.Thread(target=_play, daemon=True).start()
