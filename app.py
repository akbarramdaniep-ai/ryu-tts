"""RYU TTS backend — memakai Supertonic 3 (SDK Python resmi, ONNX) lewat FastAPI."""
import io
import os
import threading
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from scipy.signal import lfilter

# Bobot model diambil dari arsip resmi Supertone (revisi dikunci agar stabil).
MODEL_REPO = "supertone-oss-archive/supertonic-3"
MODEL_REV = "aafc6e32416a594460b32413efc49d7fe4ce6d46"
MODEL_DIR = Path(os.environ.get("MODEL_DIR", "/home/user/assets"))

VOICES = ["M1", "M2", "M3", "M4", "M5", "F1", "F2", "F3", "F4", "F5"]
LANGS = {"id", "en", "ko", "ja", "es", "pt", "fr", "de", "ar", "hi", "na"}
MAX_CHARS = 3000

state = {"tts": None, "styles": {}, "status": "loading", "error": None}
lock = threading.Lock()


def load_engine():
    try:
        from huggingface_hub import snapshot_download
        from supertonic import TTS

        snapshot_download(repo_id=MODEL_REPO, revision=MODEL_REV, local_dir=str(MODEL_DIR))
        tts = TTS(model="supertonic-3", model_dir=MODEL_DIR, auto_download=False)
        state["styles"] = {v: tts.get_voice_style(v) for v in VOICES}
        state["tts"] = tts
        state["status"] = "ready"
    except Exception as e:  # tampilkan error asli ke UI agar mudah di-debug
        state["status"] = "error"
        state["error"] = f"{type(e).__name__}: {e}"


app = FastAPI(title="RYU TTS")


@app.on_event("startup")
def _startup():
    threading.Thread(target=load_engine, daemon=True).start()


class TTSRequest(BaseModel):
    text: str = Field(min_length=1)
    voice: str = "M1"
    lang: str = "id"
    speed: float = Field(1.0, ge=0.7, le=2.0)
    steps: int = Field(8, ge=5, le=12)
    depth: float = Field(0.0, ge=0.0, le=1.0)  # 0 = normal, 1 = paling dalam


def low_shelf(x, fs, gain_db, f0=220.0):
    """Low-shelf EQ (RBJ cookbook) untuk menambah bobot/bass suara."""
    if gain_db <= 0:
        return x
    A = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * f0 / fs
    cosw, sinw = np.cos(w0), np.sin(w0)
    alpha = sinw / 2 * np.sqrt(2)
    sA = 2 * np.sqrt(A) * alpha
    b0 = A * ((A + 1) - (A - 1) * cosw + sA)
    b1 = 2 * A * ((A - 1) - (A + 1) * cosw)
    b2 = A * ((A + 1) - (A - 1) * cosw - sA)
    a0 = (A + 1) + (A - 1) * cosw + sA
    a1 = -2 * ((A - 1) + (A + 1) * cosw)
    a2 = (A + 1) + (A - 1) * cosw - sA
    y = lfilter([b0 / a0, b1 / a0, b2 / a0], [1, a1 / a0, a2 / a0], x, axis=0)
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    return y / peak * 0.98 if peak > 0.98 else y


@app.get("/api/health")
def health():
    return {"status": state["status"], "error": state["error"], "voices": VOICES}


@app.post("/api/tts")
def synth(req: TTSRequest):
    if state["status"] != "ready":
        raise HTTPException(503, f"Mesin belum siap ({state['status']}): {state['error'] or 'sedang memuat model'}")
    if req.voice not in VOICES:
        raise HTTPException(400, "Voice tidak dikenal")
    if req.lang not in LANGS:
        raise HTTPException(400, "Bahasa tidak didukung")
    text = req.text.strip()
    if not text:
        raise HTTPException(400, "Teks kosong")
    if len(text) > MAX_CHARS:
        raise HTTPException(400, f"Maksimal {MAX_CHARS} karakter")

    tts = state["tts"]
    # "Kedalaman": turunkan pitch+formant (efek pita lambat) dengan memberi label
    # sample-rate lebih rendah, dan kompensasi tempo lewat parameter speed.
    ratio = 1.0 - 0.14 * req.depth            # 1.00 .. 0.86
    eff_speed = min(2.0, max(0.7, req.speed * ratio))
    try:
        with lock:
            wav, _ = tts.synthesize(
                text, voice_style=state["styles"][req.voice],
                total_steps=req.steps, speed=eff_speed, lang=req.lang,
            )
    except Exception as e:
        raise HTTPException(500, f"Gagal sintesis: {type(e).__name__}: {e}")

    x = np.asarray(wav, dtype=np.float32).squeeze()
    sr = int(tts.sample_rate)
    x = low_shelf(x, sr, gain_db=6.0 * req.depth)
    out_sr = int(round(sr * ratio))
    buf = io.BytesIO()
    sf.write(buf, x, out_sr, format="WAV", subtype="PCM_16")
    return Response(buf.getvalue(), media_type="audio/wav")


app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
def index():
    return FileResponse("static/index.html")
