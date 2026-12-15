#!/usr/bin/env python3
"""Audio-engineering & perceptual quality meter for MiniMax-H3 audio-video comparisons.

Computes metrics that directly track what human ears hear (harmonic purity, hiss/fizz,
pitch stability, tonal clarity, multi-lag A/V sync, and acoustic similarity to a teacher):
  - hnr_db          : Median Harmonic-to-Noise Ratio (dB) on tonal/voiced frames (higher = cleaner)
  - thd_purity      : Fraction of in-band energy sitting on the fundamental + harmonics 2..8 (higher = purer)
  - f0_jitter_cents : Median frame-to-frame F0 pitch wobble in cents (lower = steadier pitch)
  - hf_fizz_db      : High-freq (>6 kHz) energy relative to core (200-4000 Hz) band in dB (lower = less fizz/hiss)
  - silence_floor_db: 10th-percentile frame RMS in dB (lower = cleaner silent pauses)
  - av_sync_r / lag : Best cross-correlation between audio spectral-flux onsets and visual flow acceleration (lag in [-3..+3] frames)
  - mel_cos_ref     : Cosine similarity of time-averaged log-mel spectral profile vs reference clip (if provided)
"""
from __future__ import annotations

import math
import subprocess
from pathlib import Path

import cv2
import numpy as np


def load_audio_f32(mp4_path: Path, sr: int = 44100) -> np.ndarray:
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", str(mp4_path),
        "-f", "f32le", "-acodec", "pcm_f32le", "-ac", "2", "-ar", str(sr), "-"
    ])
    if not raw:
        return np.zeros((sr, 2), dtype=np.float32)
    return np.frombuffer(raw, dtype=np.float32).reshape(-1, 2)


def log_mel_profile(mono: np.ndarray, sr: int = 44100, n_fft: int = 2048, hop: int = 512, n_mels: int = 64) -> np.ndarray:
    if len(mono) < n_fft:
        return np.zeros(n_mels, dtype=np.float32)
    hann = np.hanning(n_fft).astype(np.float32)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    # Build triangular mel filterbank (60 Hz .. 14 kHz)
    def hz_to_mel(hz): return 2595.0 * np.log10(1.0 + hz / 700.0)
    def mel_to_hz(m): return 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    m_pts = np.linspace(hz_to_mel(60.0), hz_to_mel(14000.0), n_mels + 2)
    hz_pts = mel_to_hz(m_pts)
    fb = np.zeros((n_mels, len(freqs)), dtype=np.float32)
    for m in range(n_mels):
        lo, mid, hi = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        up = (freqs - lo) / max(mid - lo, 1e-6)
        dn = (hi - freqs) / max(hi - mid, 1e-6)
        fb[m] = np.maximum(0.0, np.minimum(up, dn))

    n_frames = (len(mono) - n_fft) // hop + 1
    acc = np.zeros(n_mels, dtype=np.float64)
    for i in range(n_frames):
        seg = mono[i * hop : i * hop + n_fft] * hann
        pwr = np.abs(np.fft.rfft(seg)) ** 2
        acc += np.log1p(fb @ pwr)
    return (acc / max(n_frames, 1)).astype(np.float32)


def score_audio_quality(mp4_path: Path, ref_mel: np.ndarray | None = None, sr: int = 44100) -> dict:
    aud = load_audio_f32(mp4_path, sr=sr)
    mono = aud.mean(axis=1)
    n_samples = len(mono)

    # Frame-level analysis (46ms window, 23ms hop)
    win = 2048
    hop = 1024
    hann = np.hanning(win).astype(np.float32)
    freqs = np.fft.rfftfreq(win, 1.0 / sr)
    core_mask = (freqs >= 200.0) & (freqs <= 4000.0)
    hf_mask = (freqs >= 6000.0) & (freqs <= 16000.0)
    inband_mask = (freqs >= 65.0) & (freqs <= 8000.0)

    min_lag = int(sr / 1100.0)  # 1100 Hz max F0
    max_lag = int(sr / 65.0)    # 65 Hz min F0

    hnrs, f0s, purities, fizz_ratios, frame_rms = [], [], [], [], []
    prev_spec = None
    flux_list = []

    n_frames = max(1, (n_samples - win) // hop)
    for i in range(n_frames):
        raw_seg = mono[i * hop : i * hop + win]
        r = float(np.sqrt(np.mean(raw_seg ** 2) + 1e-12))
        frame_rms.append(r)
        seg = raw_seg * hann
        spec = np.abs(np.fft.rfft(seg))
        pwr = spec ** 2

        if prev_spec is not None:
            flux_list.append(float(np.sum(np.maximum(0.0, spec - prev_spec))))
        prev_spec = spec

        if r < 5e-3:
            continue

        core_e = float(np.sum(pwr[core_mask]) + 1e-12)
        hf_e = float(np.sum(pwr[hf_mask]) + 1e-12)
        fizz_ratios.append(10.0 * math.log10(hf_e / core_e))

        # Autocorrelation via FFT for HNR and F0
        fft_len = 4096
        ac = np.fft.irfft(np.abs(np.fft.rfft(seg, n=fft_len)) ** 2)[:win]
        if ac[0] <= 1e-12:
            continue
        ac_norm = ac / ac[0]
        search = ac_norm[min_lag : min(max_lag, win - 1)]
        if search.size == 0:
            continue
        best_idx = int(np.argmax(search))
        r_max = float(np.clip(search[best_idx], 0.0, 0.9999))
        lag = min_lag + best_idx
        if r_max > 0.25:
            hnrs.append(10.0 * math.log10(r_max / max(1.0 - r_max, 1e-4)))
            f0 = sr / float(lag)
            f0s.append(f0)
            # Harmonic comb purity: energy within +/-1.5 bins of k*f0 (k=1..8)
            inband_e = float(np.sum(pwr[inband_mask]) + 1e-12)
            harm_e = 0.0
            df = sr / float(win)
            for k in range(1, 9):
                fk = k * f0
                if fk > 8000.0:
                    break
                b = int(round(fk / df))
                lo_b = max(0, b - 1)
                hi_b = min(len(pwr), b + 2)
                harm_e += float(np.sum(pwr[lo_b:hi_b]))
            purities.append(min(1.0, harm_e / inband_e))

    # F0 jitter in cents across consecutive voiced frames (skip octave jumps > 300 cents)
    jitters = []
    for i in range(1, len(f0s)):
        c = abs(1200.0 * math.log2(max(f0s[i], 1.0) / max(f0s[i - 1], 1.0)))
        if c < 300.0:
            jitters.append(c)

    rms_arr = np.array(frame_rms, dtype=np.float32)
    sil_floor_db = 20.0 * math.log10(max(float(np.percentile(rms_arr, 10)), 1e-7))

    # Multi-lag A/V onset sync (+/- 3 video frames)
    cap = cv2.VideoCapture(str(mp4_path))
    gray = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        gray.append(cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), (216, 120), interpolation=cv2.INTER_AREA))
    cap.release()
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
    v_flow = [float(np.hypot(*cv2.split(dis.calc(gray[i - 1], gray[i], None))).mean()) for i in range(1, len(gray))]
    v_acc = np.abs(np.diff(np.array(v_flow, dtype=np.float32))) if len(v_flow) > 3 else np.zeros(1)
    # Resample audio spectral flux onto video frame grid
    if len(flux_list) > 3 and len(v_acc) > 5:
        a_flux = np.interp(np.linspace(0, len(flux_list) - 1, len(v_acc)), np.arange(len(flux_list)), flux_list)
        best_r, best_lag = -1.0, 0
        for lag in range(-3, 4):
            if lag >= 0:
                a_s, v_s = a_flux[lag:], v_acc[:len(v_acc) - lag]
            else:
                a_s, v_s = a_flux[:len(a_flux) + lag], v_acc[-lag:]
            if len(a_s) > 5 and np.std(a_s) > 1e-6 and np.std(v_s) > 1e-6:
                r_val = float(np.corrcoef(a_s, v_s)[0, 1])
                if r_val > best_r:
                    best_r, best_lag = r_val, lag
    else:
        best_r, best_lag = 0.0, 0

    mel = log_mel_profile(mono, sr=sr)
    mel_cos = None
    if ref_mel is not None and np.linalg.norm(mel) > 1e-6 and np.linalg.norm(ref_mel) > 1e-6:
        mel_cos = round(float(np.dot(mel, ref_mel) / (np.linalg.norm(mel) * np.linalg.norm(ref_mel))), 4)

    return {
        "hnr_db": round(float(np.median(hnrs)) if hnrs else 0.0, 2),
        "thd_purity": round(float(np.median(purities)) if purities else 0.0, 3),
        "f0_jit_c": round(float(np.median(jitters)) if jitters else 0.0, 1),
        "hf_fizz_db": round(float(np.median(fizz_ratios)) if fizz_ratios else -40.0, 1),
        "sil_flr_db": round(sil_floor_db, 1),
        "av_sync_r": round(best_r, 3),
        "av_lag_f": best_lag,
        "mel_cos_ref": mel_cos,
        "_mel": mel,
    }


if __name__ == "__main__":
    import sys
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/mnt/weights/ai/datasets/h3_motion_clock_phase2/track12_stage1_probe/clips")
    prompts = sorted({p.name.split("__")[0] for p in root.glob("*__*.mp4")})
    for pr in prompts:
        clips = sorted(root.glob(f"{pr}__*.mp4"))
        ref_clip = root / f"{pr}__01_base_20st_ref.mp4"
        ref_mel = score_audio_quality(ref_clip)["_mel"] if ref_clip.exists() else None
        print(f"\n=== {pr} ===")
        print(f"{'Arm':<32} | {'HNR_dB':>6} | {'Purity':>6} | {'F0_jit':>6} | {'HF_fiz':>6} | {'SilFlr':>6} | {'AV_r(lag)':>10} | {'MelRef':>6}")
        print("-" * 100)
        for c in clips:
            aid = c.stem.split("__", 1)[1]
            m = score_audio_quality(c, ref_mel=ref_mel)
            mc = f"{m['mel_cos_ref']:.4f}" if m["mel_cos_ref"] is not None else "   -  "
            print(
                f"{aid:<32} | {m['hnr_db']:>6.2f} | {m['thd_purity']:>6.3f} | {m['f0_jit_c']:>6.1f} | "
                f"{m['hf_fizz_db']:>6.1f} | {m['sil_flr_db']:>6.1f} | {m['av_sync_r']:>+6.3f}({m['av_lag_f']:+d}) | {mc:>6}"
            )
