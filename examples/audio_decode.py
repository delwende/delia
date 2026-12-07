"""Decode whatever audio a client uploads into 16 kHz mono float32 samples.

Why this exists: the service used `librosa.load(BytesIO(...))`, which only understands what libsndfile reads
(WAV, FLAC, OGG). The Android app records compressed audio (AAC in an M4A/MP4 or 3GP container), which failed
with "Format not recognised" (found 2026-11-24), so every Mooré / Dioula / Fulfulde voice message in the app
came back empty. WhatsApp voice notes (OGG/Opus) worked only when libsndfile was recent enough.

Order of attempts, cheapest first:
  1. libsndfile through librosa (WAV, FLAC, OGG/Vorbis, and OGG/Opus on libsndfile >= 1.1)
  2. PyAV (`pip install av`, ships its own FFmpeg libraries, no system package needed)
  3. the ffmpeg command line, if installed; the input goes through a temporary file because MP4/M4A
     often keeps its index at the end of the file and cannot be read from a pipe
"""
import io
import os
import shutil
import subprocess
import tempfile

import numpy as np

SAMPLE_RATE = 16000


class UnsupportedAudio(Exception):
    pass


def _with_librosa(data: bytes) -> np.ndarray:
    import librosa
    audio, _ = librosa.load(io.BytesIO(data), sr=SAMPLE_RATE, mono=True)
    return audio


def _with_pyav(data: bytes) -> np.ndarray:
    import av
    chunks = []
    with av.open(io.BytesIO(data)) as container:
        stream = next(s for s in container.streams if s.type == "audio")
        resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
        for frame in container.decode(stream):
            for out in resampler.resample(frame):
                chunks.append(out.to_ndarray().reshape(-1))
        for out in resampler.resample(None):          # flush
            chunks.append(out.to_ndarray().reshape(-1))
    if not chunks:
        raise UnsupportedAudio("no audio samples decoded")
    return np.concatenate(chunks).astype(np.float32) / 32768.0


def _with_ffmpeg(data: bytes) -> np.ndarray:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise UnsupportedAudio("ffmpeg is not installed")
    fd, path = tempfile.mkstemp(suffix=".audio")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        proc = subprocess.run(
            [ffmpeg, "-v", "error", "-i", path, "-f", "f32le", "-acodec", "pcm_f32le",
             "-ac", "1", "-ar", str(SAMPLE_RATE), "pipe:1"],
            capture_output=True, timeout=60)
    finally:
        os.unlink(path)
    if proc.returncode != 0 or not proc.stdout:
        raise UnsupportedAudio(proc.stderr.decode(errors="replace")[-200:] or "ffmpeg produced no audio")
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def decode_audio(data: bytes) -> np.ndarray:
    errors = []
    for name, fn in (("libsndfile", _with_librosa), ("pyav", _with_pyav), ("ffmpeg", _with_ffmpeg)):
        try:
            audio = fn(data)
            if audio.size:
                return audio
            errors.append(f"{name}: empty")
        except Exception as e:                         # a decoder that is missing or cannot read this file
            errors.append(f"{name}: {type(e).__name__}: {str(e)[:120]}")
    raise UnsupportedAudio("; ".join(errors))
