#!/usr/bin/env python3
"""Isolated, scientifically calibrated Audio + Video + Motion + Reference metrics for MiniMax-H3.

Design principles (aligned with musubi-tuner/tools/h3_motion_clock/audio_meter_v2.py and
benchmark-design discipline):
  1. Every metric is reported in isolation (never collapsed into a single opaque score).
  2. Audio is scored on lossless pre-AAC stereo float32 WAV when available AND on AAC MP4
     when comparing apples-to-apples against existing MP4 baselines (like Pika H3 Flex).
  3. Loudness-normalized to -23.0 LUFS (ITU-R BS.1770 K-weighting in pure scipy) prior to
     spectral/distortion scoring so every metric is gain-invariant.
  4. Real IEEE THD% is strictly gated on ToneSNR >= 10 dB and pitch stability <= 50 cents;
     general broadband audio ALSO reports Broadband SNR (spectral-floor signal-to-noise),
     Autocorrelation HNR (dB), Harmonicity, Sub-cent F0 jitter, Spectral Flatness,
     2-5 kHz Harshness, 6-16 kHz Fizz, 85%/95% Bandwidth Rolloff, 4-16 Hz Modulation Ratio,
     HF Phase-Lock / Metallic Comb Peak, Stereo L/R Band Coherence, Mid/Side width,
     4x True Peak dBTP, Crest Factor, PSR, and Click/Discontinuity Spike Ratio.
  5. Video & Motion metrics report isolated Sharpness (Sobel + Laplacian), High-Frequency
     Detail Energy, Temporal Motion Magnitude (|d1|), Acceleration (|d2|), Jerk (|d3| mean
     and max spike), Brightness Flash Spike, Pairwise PSNR/SSIM vs Reference, First/Last
     Keyframe PSNR/SSIM (for FL2VA pairs), and Reference Appearance Similarity (HSV/Lab hist
     + spatial structure correlation for Ref2VA).
  6. Built-in `--gate1` synthetic perturbation sanity test verifies monotonic response and
     gain/pitch invariance before any GPU run.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import wave
from pathlib import Path
from typing import Any

import av
import cv2
import numpy as np
from PIL import Image, ImageDraw
import scipy.signal as spsig


# ---------------------------------------------------------------------------
# Lossless stereo float32 WAV I/O (zero external soundfile dependency)
# ---------------------------------------------------------------------------

def save_wav_f32(path: Path, stereo_2xt: np.ndarray, sample_rate: int = 32000) -> None:
    """Write stereo float32 [2, T] or [T, 2] as lossless 32-bit float IEEE WAV (or PCM24)."""
    arr = np.asarray(stereo_2xt, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=1)
    elif arr.shape[0] == 2 and arr.shape[1] != 2:
        arr = arr.T
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    # Write standard IEEE float32 WAV (format tag 3) so there is zero quantization noise
    n_frames, n_ch = arr.shape
    data = np.ascontiguousarray(arr, dtype="<f4").tobytes()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    import struct
    byte_rate = sample_rate * n_ch * 4
    block_align = n_ch * 4
    riff_size = 4 + (8 + 16) + (8 + len(data))
    with open(path, "wb") as f:
        f.write(struct.pack("<4sI4s", b"RIFF", riff_size, b"WAVE"))
        f.write(struct.pack("<4sIHHIIHH", b"fmt ", 16, 3, n_ch, sample_rate, byte_rate, block_align, 32))
        f.write(struct.pack("<4sI", b"data", len(data)))
        f.write(data)


def load_stereo_f32(path: Path, target_sr: int = 48000) -> tuple[np.ndarray, int]:
    """Decode any WAV or MP4 audio stream to stereo float32 [T, 2] at target_sr via ffmpeg."""
    path = Path(path)
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(path),
        "-f", "f32le", "-acodec", "pcm_f32le", "-ac", "2", "-ar", str(target_sr), "-",
    ]
    raw = subprocess.check_output(cmd)
    if not raw:
        return np.zeros((target_sr, 2), dtype=np.float32), target_sr
    arr = np.frombuffer(raw, dtype=np.float32).reshape(-1, 2).copy()
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0), target_sr


# ---------------------------------------------------------------------------
# ITU-R BS.1770 K-weighted LUFS (pure scipy biquads at 48 kHz)
# ---------------------------------------------------------------------------

def _k_weight_48k(y: np.ndarray) -> np.ndarray:
    """ITU-R BS.1770-4 Stage 1 (pre-filter shelf) + Stage 2 (RLB high-pass) at 48 kHz."""
    # Exact BS.1770-4 coefficients for fs = 48000 Hz
    b1 = np.array([1.53512485958697, -2.69169618940638, 1.19839281085285], dtype=np.float64)
    a1 = np.array([1.0, -1.69065929318241, 0.73248077421585], dtype=np.float64)
    b2 = np.array([1.0, -2.0, 1.0], dtype=np.float64)
    a2 = np.array([1.0, -1.99004745483398, 0.99007225036621], dtype=np.float64)
    out = spsig.lfilter(b1, a1, y.astype(np.float64), axis=0)
    out = spsig.lfilter(b2, a2, out, axis=0)
    return out


def integrated_lufs_48k(y_stereo: np.ndarray, sr: int = 48000) -> float:
    """Gated ITU-R BS.1770-4 integrated loudness (LUFS) for 48 kHz stereo."""
    if sr != 48000:
        raise ValueError("integrated_lufs_48k expects 48000 Hz")
    if len(y_stereo) < int(0.4 * sr):
        y_stereo = np.pad(y_stereo, ((0, int(0.4 * sr) - len(y_stereo)), (0, 0)))
    yk = _k_weight_48k(y_stereo)
    win = int(0.4 * sr)
    hop = int(0.1 * sr)
    block_l = []
    block_z = []
    for start in range(0, len(yk) - win + 1, hop):
        seg = yk[start : start + win]
        z = float(np.mean(seg[:, 0] ** 2) + np.mean(seg[:, 1] ** 2))
        if z > 1e-12:
            lk = -0.691 + 10.0 * math.log10(z)
            if lk > -70.0:
                block_l.append(lk)
                block_z.append(z)
    if not block_z:
        return -70.0
    z_mean = float(np.mean(block_z))
    rel_gate = -0.691 + 10.0 * math.log10(max(z_mean, 1e-12)) - 10.0
    kept = [z for lk, z in zip(block_l, block_z) if lk > rel_gate]
    if not kept:
        return -70.0
    return float(-0.691 + 10.0 * math.log10(max(float(np.mean(kept)), 1e-12)))


def _band_corr(l_ch: np.ndarray, r_ch: np.ndarray, sr: int, lo_hz: float, hi_hz: float) -> float:
    nyq = 0.5 * sr
    hi = min(hi_hz, nyq * 0.95)
    if lo_hz <= 0:
        sos = spsig.butter(4, hi / nyq, btype="low", output="sos")
    else:
        sos = spsig.butter(4, [lo_hz / nyq, hi / nyq], btype="band", output="sos")
    lb = spsig.sosfiltfilt(sos, l_ch)
    rb = spsig.sosfiltfilt(sos, r_ch)
    denom = float(np.sqrt(np.sum(lb * lb) * np.sum(rb * rb)))
    if denom < 1e-10:
        return 1.0
    return float(np.clip(np.sum(lb * rb) / denom, -1.0, 1.0))


def _measure_real_thd(mono: np.ndarray, sr: int) -> tuple[float | None, float, float]:
    """True IEEE THD% = 100 * sqrt(sum_{k=2..9} P_k / P_1), strictly gated on ToneSNR >= 10 dB."""
    n = len(mono)
    seg = mono[int(0.15 * n) : int(0.85 * n)] if n > sr else mono
    if len(seg) < 4096 or float(np.sqrt(np.mean(seg * seg))) < 1e-4:
        return None, 0.0, -20.0
    win = np.hanning(len(seg))
    spec = np.abs(np.fft.rfft(seg * win)) ** 2
    freqs = np.fft.rfftfreq(len(seg), d=1.0 / sr)
    mask = (freqs >= 60.0) & (freqs <= 4000.0)
    idx_rel = int(np.argmax(spec[mask]))
    f0 = float(freqs[mask][idx_rel])

    sub_n = len(seg) // 4
    sub_f0s = []
    for k in range(4):
        s_k = seg[k * sub_n : (k + 1) * sub_n]
        sp_k = np.abs(np.fft.rfft(s_k * np.hanning(len(s_k)))) ** 2
        fr_k = np.fft.rfftfreq(len(s_k), d=1.0 / sr)
        mk_k = (fr_k >= 60.0) & (fr_k <= 4000.0)
        sub_f0s.append(float(fr_k[mk_k][int(np.argmax(sp_k[mk_k]))]))
    cents_spread = 1200.0 * math.log2(max(sub_f0s) / max(min(sub_f0s), 1.0))

    bw = max(6.0, 0.025 * f0)
    p_fund = float(spec[np.abs(freqs - f0) <= bw].sum())
    p_harm = 0.0
    for h in range(2, 10):
        fh = h * f0
        if fh < sr * 0.45:
            p_harm += float(spec[np.abs(freqs - fh) <= bw * 1.3].sum())
    p_tot = float(spec[(freqs >= 40.0) & (freqs <= 16000.0)].sum()) + 1e-12
    p_noise = max(p_tot - p_fund - p_harm, 1e-12)
    tone_snr_db = 10.0 * math.log10(max(p_fund + p_harm, 1e-12) / p_noise)
    if tone_snr_db < 10.0 or cents_spread > 50.0:
        return None, round(f0, 1), round(tone_snr_db, 2)
    thd_pct = 100.0 * math.sqrt(max(p_harm, 0.0) / max(p_fund, 1e-12))
    return round(min(thd_pct, 500.0), 2), round(f0, 1), round(tone_snr_db, 2)


def _measure_windowed_thd_and_hnr(mono: np.ndarray, sr: int) -> dict[str, Any]:
    """Short-window Boersma-style normalized autocorrelation HNR + parabolic F0 + local THD%.

    Why both global AND short-window THD: real video soundscapes (clashes, trains, speech)
    have transient tonal events (e.g. a 0.5s sword ring or brake squeal) that fail a 5s
    global steady-tone gate. Short 85ms windows capture tonal moments AND compute Boersma HNR!
    """
    win_len = 4096  # 85.3 ms at 48 kHz
    hop = 1024      # 21.3 ms
    hann = np.hanning(win_len)
    # Window autocorrelation for Boersma normalization r_x(tau) / r_w(tau)
    n_fft_ac = 1 << (2 * win_len - 1).bit_length()
    rw = np.fft.irfft(np.abs(np.fft.rfft(hann, n_fft_ac)) ** 2, n_fft_ac)[:win_len]
    rw = rw / max(rw[0], 1e-12)
    lag_min = int(sr / 1400.0)
    lag_max = int(sr / 60.0)

    hnrs, f0s, local_thds = [], [], []
    rms_all = float(np.sqrt(np.mean(mono * mono) + 1e-12))
    active_thr = rms_all * 0.15

    freqs_w = np.fft.rfftfreq(win_len, d=1.0 / sr)
    inb_w = (freqs_w >= 60.0) & (freqs_w <= 16000.0)

    for start in range(0, max(1, len(mono) - win_len + 1), hop):
        seg = mono[start : start + win_len]
        if len(seg) < win_len:
            continue
        seg_rms = float(np.sqrt(np.mean(seg * seg) + 1e-12))
        if seg_rms < active_thr:
            continue
        xw = (seg - float(np.mean(seg))) * hann
        spec = np.fft.rfft(xw, n_fft_ac)
        ac = np.fft.irfft(spec.real ** 2 + spec.imag ** 2, n_fft_ac)[:win_len]
        if ac[0] <= 1e-12:
            continue
        r = (ac / ac[0]) / np.maximum(rw, 1e-4)
        sub = r[lag_min : lag_max + 1]
        if len(sub) < 3:
            continue
        pk = int(np.argmax(sub))
        r_max = float(sub[pk])
        lag = lag_min + pk
        # Parabolic sub-sample peak interpolation
        if 0 < pk < len(sub) - 1:
            y0, y1, y2 = float(sub[pk - 1]), float(sub[pk]), float(sub[pk + 1])
            denom = (y0 - 2.0 * y1 + y2)
            if abs(denom) > 1e-12:
                delta = 0.5 * (y0 - y2) / denom
                lag_interp = lag + float(np.clip(delta, -0.5, 0.5))
                r_max = max(r_max, y1 - 0.25 * (y0 - y2) * delta)
            else:
                lag_interp = float(lag)
        else:
            lag_interp = float(lag)
        r_clip = float(np.clip(r_max, 1e-4, 0.9999))
        hnr_db = 10.0 * math.log10(r_clip / (1.0 - r_clip))
        hnrs.append(hnr_db)

        if r_max >= 0.45:
            f0 = float(sr / lag_interp)
            f0s.append(f0)
            # Local harmonic distortion on tonal windows (gated on local ToneSNR >= 10 dB)
            pwr = np.abs(np.fft.rfft(xw)) ** 2
            bw = max(18.0, 0.03 * f0)
            p1 = float(pwr[np.abs(freqs_w - f0) <= bw].sum())
            ph = 0.0
            for k in range(2, 9):
                fk = k * f0
                if fk < sr * 0.45:
                    ph += float(pwr[np.abs(freqs_w - fk) <= bw * 1.3].sum())
            pt = float(pwr[inb_w].sum()) + 1e-12
            pn = max(pt - p1 - ph, 1e-12)
            lsnr = 10.0 * math.log10(max(p1 + ph, 1e-12) / pn)
            if lsnr >= 10.0 and p1 > 1e-12:
                local_thds.append(min(500.0, 100.0 * math.sqrt(max(ph, 0.0) / p1)))

    if len(f0s) > 3:
        f0_arr = np.asarray(f0s, dtype=np.float64)
        cents_step = np.abs(1200.0 * np.log2(f0_arr[1:] / np.maximum(f0_arr[:-1], 1.0)))
        cents_step = cents_step[cents_step < 250.0]
        f0_jit = float(np.median(cents_step)) if len(cents_step) > 0 else 0.0
        f0_med = float(np.median(f0_arr))
    else:
        f0_jit, f0_med = 0.0, 0.0

    return {
        "ac_hnr_db": round(float(np.median(hnrs)) if hnrs else 0.0, 2),
        "f0_med_hz": round(f0_med, 1),
        "f0_jit_cents": round(f0_jit, 2),
        "tonal_frame_frac": round(len(f0s) / max(len(hnrs), 1), 4),
        "window_thd_pct_med": round(float(np.median(local_thds)), 2) if local_thds else None,
        "window_thd_frames": len(local_thds),
    }


def _mel_filterbank(sr: int, n_fft: int, n_mels: int = 32, fmin: float = 80.0, fmax: float = 14000.0) -> np.ndarray:
    def hz2mel(hz): return 2595.0 * np.log10(1.0 + hz / 700.0)
    def mel2hz(m): return 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    mels = np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2)
    hz = mel2hz(mels)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    fb = np.zeros((n_mels, len(freqs)), dtype=np.float64)
    for i in range(n_mels):
        left, center, right = hz[i], hz[i + 1], hz[i + 2]
        up = (freqs - left) / max(center - left, 1e-6)
        down = (right - freqs) / max(right - center, 1e-6)
        fb[i] = np.maximum(0.0, np.minimum(up, down))
    return fb


def score_audio_isolated(path: Path, *, ref_audio_path: Path | None = None, target_lufs: float = -23.0) -> dict[str, Any]:
    """Compute full suite of isolated audio metrics on a WAV or MP4 file."""
    y_raw, sr = load_stereo_f32(path, target_sr=48000)
    if len(y_raw) < int(0.5 * sr):
        y_raw = np.pad(y_raw, ((0, int(0.5 * sr) - len(y_raw)), (0, 0)))

    lufs = integrated_lufs_48k(y_raw, sr=sr)
    # 4x oversampled true peak (dBTP)
    y_up = spsig.resample_poly(y_raw, 4, 1, axis=0)
    tp_lin = float(np.max(np.abs(y_up)) + 1e-9)
    true_peak_dbtp = 20.0 * math.log10(tp_lin)
    clip_frac = float(np.mean(np.abs(y_raw) >= 0.995))

    # Loudness-normalize to -23 LUFS for gain-invariant spectral/distortion metrics
    if lufs > -65.0:
        gain = 10.0 ** ((target_lufs - lufs) / 20.0)
        y = (y_raw * gain).astype(np.float32)
    else:
        y = y_raw.copy()
    peak_after = float(np.max(np.abs(y)))
    if peak_after > 0.99:
        y = (y * (0.99 / peak_after)).astype(np.float32)

    l_ch, r_ch = y[:, 0], y[:, 1]
    mono = 0.5 * (l_ch + r_ch)
    side = 0.5 * (l_ch - r_ch)

    rms_all = float(np.sqrt(np.mean(mono * mono) + 1e-12))
    crest_db = 20.0 * math.log10((float(np.max(np.abs(mono))) + 1e-9) / rms_all)
    win_st = min(len(mono), int(1.0 * sr))
    hop_st = max(1, win_st // 4)
    st_rms = [
        float(np.sqrt(np.mean(mono[i : i + win_st] ** 2) + 1e-12))
        for i in range(0, max(1, len(mono) - win_st + 1), hop_st)
    ]
    st_ref = float(np.percentile(st_rms, 90)) if st_rms else rms_all
    psr_db = 20.0 * math.log10((float(np.max(np.abs(mono))) + 1e-9) / max(st_ref, 1e-9))

    # Band-wise stereo phase coherence & Mid/Side balance
    corr_low = _band_corr(l_ch, r_ch, sr, 0.0, 200.0)
    corr_mid = _band_corr(l_ch, r_ch, sr, 200.0, 4000.0)
    corr_high = _band_corr(l_ch, r_ch, sr, 4000.0, 16000.0)
    side_mid_db = 10.0 * math.log10((float(np.mean(side * side)) + 1e-12) / (float(np.mean(mono * mono)) + 1e-12))

    # STFT (2048, hop 512)
    n_fft, hop = 2048, 512
    freqs, _t, Z = spsig.stft(mono, fs=sr, window="hann", nperseg=n_fft, noverlap=n_fft - hop, boundary="zeros")
    mag = np.abs(Z)
    pwr = mag * mag

    fr_e = pwr.sum(axis=0)
    e_thr = max(float(np.percentile(fr_e, 90)) * 1e-3, 1e-12)
    act = fr_e > e_thr
    pwr_a = pwr[:, act] if np.any(act) else pwr
    mag_a = mag[:, act] if np.any(act) else mag
    Z_a = Z[:, act] if np.any(act) else Z

    # Broadband SNR proxy: active P90 frame power vs quiet P10 noise floor
    p90_fr = float(np.percentile(fr_e, 90)) + 1e-12
    p10_fr = float(np.percentile(fr_e, 10)) + 1e-12
    dynamic_snr_db = 10.0 * math.log10(p90_fr / p10_fr)
    # Calibrated spectral-floor SNR (dB): for complex Gaussian noise in STFT bins,
    # |Z|^2 ~ Exp(sigma^2), so the 25th-percentile bin across 60..16000 Hz estimates
    # noise PSD via q25 / (-ln(0.75)). Strictly monotonic & calibrated against white noise!
    inb = (freqs >= 60.0) & (freqs <= 16000.0)
    inb_pwr = pwr_a[inb]
    n_inb = int(inb_pwr.shape[0])
    q25_psd = np.percentile(inb_pwr, 25, axis=0) / (-math.log(0.75))
    p_noise_est = q25_psd * n_inb + 1e-12
    p_tot_inb = inb_pwr.sum(axis=0) + 1e-12
    p_sig_est = np.maximum(p_tot_inb - p_noise_est, 1e-12)
    spectral_snr_db = float(np.clip(np.median(10.0 * np.log10(p_sig_est / p_noise_est)), -20.0, 60.0))

    core_m = (freqs >= 200.0) & (freqs <= 2000.0)
    harsh_m = (freqs >= 2000.0) & (freqs <= 5000.0)
    fizz_m = (freqs >= 6000.0) & (freqs <= 16000.0)
    core_e = pwr_a[core_m].sum(axis=0) + 1e-12
    harsh_2_5k_db = float(np.median(10.0 * np.log10((pwr_a[harsh_m].sum(axis=0) + 1e-12) / core_e)))
    fizz_6_16k_db = float(np.median(10.0 * np.log10((pwr_a[fizz_m].sum(axis=0) + 1e-12) / core_e)))

    mean_spec = pwr_a.mean(axis=1)
    csum = np.cumsum(mean_spec)
    bw85_idx = int(np.searchsorted(csum, 0.85 * csum[-1])) if csum[-1] > 0 else 0
    bw95_idx = int(np.searchsorted(csum, 0.95 * csum[-1])) if csum[-1] > 0 else 0
    bw_rolloff85_hz = float(freqs[min(bw85_idx, len(freqs) - 1)])
    bw_rolloff95_hz = float(freqs[min(bw95_idx, len(freqs) - 1)])

    sf_band = pwr_a[(freqs >= 200.0) & (freqs <= 12000.0)] + 1e-12
    spec_flatness_db = float(np.median(10.0 * np.log10(np.exp(np.mean(np.log(sf_band), axis=0)) / np.mean(sf_band, axis=0))))

    # 4-16 Hz temporal modulation spectrum
    fb = _mel_filterbank(sr, n_fft, n_mels=32, fmin=80.0, fmax=14000.0)
    mel = fb @ pwr
    log_mel = np.log1p(mel * 100.0)
    fps_stft = sr / float(hop)
    if log_mel.shape[1] >= 32:
        lm_dc = log_mel - log_mel.mean(axis=1, keepdims=True)
        mod_spec = np.abs(np.fft.rfft(lm_dc, axis=1)) ** 2
        mod_f = np.fft.rfftfreq(lm_dc.shape[1], d=1.0 / fps_stft)
        m_4_16 = float(mod_spec[:, (mod_f >= 4.0) & (mod_f <= 16.0)].sum())
        m_all = float(mod_spec[:, (mod_f >= 0.5) & (mod_f <= 35.0)].sum() + 1e-12)
        mod_4_16_ratio = m_4_16 / m_all
    else:
        mod_4_16_ratio = 0.0

    # HF phase-lock (metallic ringing) & cepstral comb-peak
    hf_idx = (freqs >= 2000.0) & (freqs <= 12000.0)
    ph = np.angle(Z_a[hf_idx])
    if ph.shape[0] > 4 and ph.shape[1] > 2:
        dphi_f = np.diff(ph, axis=0)
        phase_lock_hf = float(np.mean(np.abs(np.mean(np.exp(1j * dphi_f), axis=1))))
    else:
        phase_lock_hf = 0.0

    ac_info = _measure_windowed_thd_and_hnr(mono, sr)
    f0_med_hz = ac_info["f0_med_hz"]

    comb_band = (freqs >= 1000.0) & (freqs <= 10000.0)
    log_mag_cb = np.log(mag_a[comb_band] + 1e-7)
    log_mag_cb = log_mag_cb - log_mag_cb.mean(axis=0, keepdims=True)
    cep_cb = np.abs(np.fft.rfft(log_mag_cb, axis=0))
    span_hz = float(freqs[comb_band][-1] - freqs[comb_band][0])
    c_lo = max(4, int(round(0.001 * span_hz)))
    c_hi = min(cep_cb.shape[0] - 1, int(round(0.010 * span_hz)))
    if c_hi > c_lo:
        c_slice = cep_cb[c_lo:c_hi].copy()
        if f0_med_hz > 60.0:
            q_f0 = span_hz / f0_med_hz
            for mult in range(1, 8):
                b0 = max(0, int(round(q_f0 * mult * 0.85)) - c_lo)
                b1 = min(c_slice.shape[0], int(round(q_f0 * mult * 1.15)) - c_lo + 1)
                if b1 > b0:
                    c_slice[b0:b1] = 0.0
        denom = np.median(cep_cb[c_lo:c_hi], axis=0) + 1e-8
        comb_peak = float(np.median(np.max(c_slice, axis=0) / denom))
    else:
        comb_peak = 0.0

    # Click / discontinuity index
    d2 = np.abs(np.diff(mono, n=2))
    click_spike_ratio = float(np.max(d2) / (float(np.percentile(d2, 95)) + 1e-8))

    # Global gated IEEE THD%
    real_thd_pct, tone_f0_hz, tone_snr_db = _measure_real_thd(mono, sr)

    res: dict[str, Any] = {
        "duration_s": round(len(y_raw) / float(sr), 3),
        "lufs_raw": round(lufs, 2),
        "true_peak_dbtp": round(true_peak_dbtp, 2),
        "clip_frac": round(clip_frac, 6),
        "psr_db": round(psr_db, 2),
        "crest_db": round(crest_db, 2),
        "dynamic_snr_db": round(dynamic_snr_db, 2),
        "spectral_snr_db": round(spectral_snr_db, 2),
        "ac_hnr_db": ac_info["ac_hnr_db"],
        "f0_med_hz": ac_info["f0_med_hz"],
        "f0_jit_cents": ac_info["f0_jit_cents"],
        "tonal_frame_frac": ac_info["tonal_frame_frac"],
        "real_thd_pct": real_thd_pct,
        "tone_f0_hz": tone_f0_hz,
        "tone_snr_db": tone_snr_db,
        "window_thd_pct_med": ac_info["window_thd_pct_med"],
        "window_thd_frames": ac_info["window_thd_frames"],
        "stereo_corr_low": round(corr_low, 4),
        "stereo_corr_mid": round(corr_mid, 4),
        "stereo_corr_high": round(corr_high, 4),
        "side_mid_db": round(side_mid_db, 2),
        "harsh_2_5k_db": round(harsh_2_5k_db, 2),
        "fizz_6_16k_db": round(fizz_6_16k_db, 2),
        "bw_rolloff85_hz": round(bw_rolloff85_hz, 1),
        "bw_rolloff95_hz": round(bw_rolloff95_hz, 1),
        "spec_flatness_db": round(spec_flatness_db, 2),
        "mod_4_16_ratio": round(mod_4_16_ratio, 4),
        "phase_lock_hf": round(phase_lock_hf, 4),
        "comb_peak": round(comb_peak, 4),
        "click_spike_ratio": round(click_spike_ratio, 2),
    }

    # Optional matched-reference audio fidelity (SI-SNR, Log-Mel L1, Multi-Res STFT distance)
    if ref_audio_path is not None and Path(ref_audio_path).is_file():
        y_ref, _ = load_stereo_f32(Path(ref_audio_path), target_sr=sr)
        m = min(len(y_raw), len(y_ref))
        if m >= int(0.25 * sr):
            a_m = 0.5 * (y_raw[:m, 0] + y_raw[:m, 1])
            r_m = 0.5 * (y_ref[:m, 0] + y_ref[:m, 1])
            # Waveform SI-SNR (meaningful for same-seed Dense vs LiteCa / Sparse)
            r_e = float(np.dot(r_m, r_m)) + 1e-12
            proj = (float(np.dot(a_m, r_m)) / r_e) * r_m
            err = a_m - proj
            si_snr = 10.0 * math.log10((float(np.dot(proj, proj)) + 1e-12) / (float(np.dot(err, err)) + 1e-12))
            # Multi-scale log-STFT L1 + spectral convergence
            sc_list, lm_list = [], []
            for nf in (512, 1024, 2048):
                _, _, Za = spsig.stft(a_m, fs=sr, nperseg=nf, noverlap=nf * 3 // 4)
                _, _, Zr = spsig.stft(r_m, fs=sr, nperseg=nf, noverlap=nf * 3 // 4)
                ma, mr = np.abs(Za), np.abs(Zr)
                sc_list.append(float(np.linalg.norm(mr - ma) / (np.linalg.norm(mr) + 1e-8)))
                lm_list.append(float(np.mean(np.abs(np.log(mr + 1e-6) - np.log(ma + 1e-6)))))
            res["ref_si_snr_db"] = round(si_snr, 2)
            res["ref_mrstft_sc"] = round(float(np.mean(sc_list)), 4)
            res["ref_mrstft_logmag_l1"] = round(float(np.mean(lm_list)), 4)
    return res


# ---------------------------------------------------------------------------
# Video, Motion, Keyframe (FL2VA), and Reference (Ref2VA) isolated metrics
# ---------------------------------------------------------------------------

def load_video_rgb_frames(path: Path) -> tuple[np.ndarray, float]:
    """Decode all RGB uint8 frames [T, H, W, 3] and fps via PyAV."""
    frames = []
    fps = 24.0
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        if stream.average_rate is not None:
            fps = float(stream.average_rate)
        for frame in container.decode(stream):
            frames.append(frame.to_ndarray(format="rgb24"))
    return np.stack(frames, axis=0), fps


def _ssim_pair(img_a: np.ndarray, img_b: np.ndarray) -> float:
    """Luminance SSIM (Wang et al. 2004, Gaussian 11x11 sigma=1.5) in pure OpenCV."""
    if img_a.shape != img_b.shape:
        img_b = cv2.resize(img_b, (img_a.shape[1], img_a.shape[0]), interpolation=cv2.INTER_AREA)
    ga = cv2.cvtColor(img_a, cv2.COLOR_RGB2GRAY).astype(np.float64)
    gb = cv2.cvtColor(img_b, cv2.COLOR_RGB2GRAY).astype(np.float64)
    c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
    mu1 = cv2.GaussianBlur(ga, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(gb, (11, 11), 1.5)
    s1 = cv2.GaussianBlur(ga * ga, (11, 11), 1.5) - mu1 * mu1
    s2 = cv2.GaussianBlur(gb * gb, (11, 11), 1.5) - mu2 * mu2
    s12 = cv2.GaussianBlur(ga * gb, (11, 11), 1.5) - mu1 * mu2
    num = (2.0 * mu1 * mu2 + c1) * (2.0 * s12 + c2)
    den = (mu1 * mu1 + mu2 * mu2 + c1) * (s1 + s2 + c2)
    return float(np.mean(num / np.maximum(den, 1e-12)))


def _psnr_pair(img_a: np.ndarray, img_b: np.ndarray) -> float:
    if img_a.shape != img_b.shape:
        img_b = cv2.resize(img_b, (img_a.shape[1], img_a.shape[0]), interpolation=cv2.INTER_AREA)
    mse = float(np.mean((img_a.astype(np.float64) - img_b.astype(np.float64)) ** 2))
    if mse < 1e-10:
        return 60.0
    return float(10.0 * math.log10((255.0 ** 2) / mse))


def _ref_appearance_sim(frames: np.ndarray, ref_img: np.ndarray) -> dict[str, float]:
    """Isolated reference-image appearance adherence: Lab color hist correlation + best-frame SSIM."""
    ref_lab = cv2.cvtColor(ref_img, cv2.COLOR_RGB2LAB)
    ref_hist = cv2.calcHist([ref_lab], [0, 1, 2], None, [12, 12, 12], [0, 256, 0, 256, 0, 256]).flatten()
    ref_hist /= (np.linalg.norm(ref_hist) + 1e-8)

    # Sample up to 12 evenly spaced frames
    idxs = np.linspace(0, len(frames) - 1, min(12, len(frames))).astype(int)
    hist_corrs, ssims, psnrs = [], [], []
    for i in idxs:
        fr = frames[i]
        fr_lab = cv2.cvtColor(fr, cv2.COLOR_RGB2LAB)
        fh = cv2.calcHist([fr_lab], [0, 1, 2], None, [12, 12, 12], [0, 256, 0, 256, 0, 256]).flatten()
        fh /= (np.linalg.norm(fh) + 1e-8)
        hist_corrs.append(float(np.dot(ref_hist, fh)))
        ssims.append(_ssim_pair(fr, ref_img))
        psnrs.append(_psnr_pair(fr, ref_img))
    return {
        "ref_lab_hist_cos_mean": round(float(np.mean(hist_corrs)), 4),
        "ref_lab_hist_cos_max": round(float(np.max(hist_corrs)), 4),
        "ref_frame_ssim_max": round(float(np.max(ssims)), 4),
        "ref_frame_psnr_max": round(float(np.max(psnrs)), 2),
    }


def score_video_isolated(
    path: Path,
    *,
    ref_video_path: Path | None = None,
    first_frame_img: Path | None = None,
    last_frame_img: Path | None = None,
    ref_images: list[Path] | None = None,
) -> dict[str, Any]:
    """Compute isolated spatial quality, motion dynamics, FL keyframe, and Ref2VA metrics."""
    frames, fps = load_video_rgb_frames(path)
    t_len, h, w, _ = frames.shape

    # Grayscale float32 [0..1] for spatial/temporal kinematics
    grays = np.stack([cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames], axis=0).astype(np.float32) / 255.0

    # Spatial sharpness & high-frequency detail (sample every 2nd frame for speed)
    lap_vars, sobel_means, hf_ratios = [], [], []
    for g in grays[::2]:
        lap = cv2.Laplacian(g, cv2.CV_32F, ksize=3)
        lap_vars.append(float(np.var(lap)) * 1000.0)
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        sobel_means.append(float(np.mean(np.sqrt(gx * gx + gy * gy))))
        # High-pass detail ratio vs Gaussian blur
        blur = cv2.GaussianBlur(g, (5, 5), 1.2)
        hf_ratios.append(float(np.mean(np.abs(g - blur))))

    # Temporal kinematics: d1 (motion mag), d2 (accel), d3 (jerk), luma flicker/flash
    d1 = np.abs(np.diff(grays, n=1, axis=0)).mean(axis=(1, 2))
    d2 = np.abs(np.diff(grays, n=2, axis=0)).mean(axis=(1, 2)) if t_len >= 3 else np.zeros(1)
    d3 = np.abs(np.diff(grays, n=3, axis=0)).mean(axis=(1, 2)) if t_len >= 4 else np.zeros(1)
    luma_mean = grays.mean(axis=(1, 2))
    luma_d1 = np.abs(np.diff(luma_mean))
    luma_flash_max = float(np.max(luma_d1)) if len(luma_d1) else 0.0

    # Dense optical flow (Farneback on half-res every 4 frames) for true motion magnitude + coherence
    flow_mags = []
    small = [cv2.resize((g * 255.0).astype(np.uint8), (w // 2, h // 2), interpolation=cv2.INTER_AREA) for g in grays[::3]]
    for i in range(len(small) - 1):
        fl = cv2.calcOpticalFlowFarneback(small[i], small[i + 1], None, 0.5, 3, 15, 3, 5, 1.2, 0)
        mag = np.sqrt(fl[..., 0] ** 2 + fl[..., 1] ** 2)
        flow_mags.append(float(np.mean(mag)))

    res: dict[str, Any] = {
        "width": w,
        "height": h,
        "frames": t_len,
        "fps": round(fps, 2),
        "sharpness_lap_var_mean": round(float(np.mean(lap_vars)), 4),
        "sharpness_sobel_mean": round(float(np.mean(sobel_means)), 5),
        "hf_detail_mean": round(float(np.mean(hf_ratios)), 5),
        "motion_d1_mean": round(float(np.mean(d1)), 5),
        "motion_d1_std": round(float(np.std(d1)), 5),
        "motion_d2_accel_mean": round(float(np.mean(d2)), 5),
        "motion_d3_jerk_mean": round(float(np.mean(d3)), 5),
        "motion_d3_jerk_max": round(float(np.max(d3)), 5),
        "motion_jerk_spike_ratio": round(float(np.max(d3) / (float(np.median(d3)) + 1e-6)), 2),
        "optflow_mag_mean": round(float(np.mean(flow_mags)) if flow_mags else 0.0, 4),
        "optflow_mag_p90": round(float(np.percentile(flow_mags, 90)) if flow_mags else 0.0, 4),
        "luma_flash_max": round(luma_flash_max, 5),
    }

    # Pairwise video fidelity vs Dense/Reference video (same-seed LiteCa/Sparse vs Dense, or AnyFlow vs Pika)
    if ref_video_path is not None and Path(ref_video_path).is_file():
        r_frames, _ = load_video_rgb_frames(Path(ref_video_path))
        n_cmp = min(len(frames), len(r_frames))
        idxs = np.linspace(0, n_cmp - 1, min(16, n_cmp)).astype(int)
        psnrs = [_psnr_pair(frames[i], r_frames[i]) for i in idxs]
        ssims = [_ssim_pair(frames[i], r_frames[i]) for i in idxs]
        res["ref_video_psnr_mean"] = round(float(np.mean(psnrs)), 2)
        res["ref_video_ssim_mean"] = round(float(np.mean(ssims)), 4)
        # Motion profile correlation (temporal |d1| envelope correlation)
        r_grays = np.stack([cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in r_frames[:n_cmp]], axis=0).astype(np.float32) / 255.0
        r_d1 = np.abs(np.diff(r_grays, n=1, axis=0)).mean(axis=(1, 2))
        a_d1 = d1[: len(r_d1)]
        if len(a_d1) > 4 and np.std(a_d1) > 1e-8 and np.std(r_d1) > 1e-8:
            res["ref_motion_env_corr"] = round(float(np.corrcoef(a_d1, r_d1)[0, 1]), 4)
        else:
            res["ref_motion_env_corr"] = None

    # FL2VA first/last keyframe adherence
    if first_frame_img is not None and Path(first_frame_img).is_file():
        f0 = np.asarray(Image.open(first_frame_img).convert("RGB"))
        res["first_frame_psnr"] = round(_psnr_pair(frames[0], f0), 2)
        res["first_frame_ssim"] = round(_ssim_pair(frames[0], f0), 4)
    if last_frame_img is not None and Path(last_frame_img).is_file():
        fl = np.asarray(Image.open(last_frame_img).convert("RGB"))
        res["last_frame_psnr"] = round(_psnr_pair(frames[-1], fl), 2)
        res["last_frame_ssim"] = round(_ssim_pair(frames[-1], fl), 4)

    # Ref2VA reference image appearance similarity
    if ref_images:
        per_ref = []
        for rp in ref_images:
            if Path(rp).is_file():
                ri = np.asarray(Image.open(rp).convert("RGB"))
                per_ref.append(_ref_appearance_sim(frames, ri))
        if per_ref:
            res["ref_image_metrics"] = per_ref
            res["ref_lab_hist_cos_avg"] = round(float(np.mean([x["ref_lab_hist_cos_mean"] for x in per_ref])), 4)
            res["ref_frame_ssim_max_avg"] = round(float(np.mean([x["ref_frame_ssim_max"] for x in per_ref])), 4)

    return res


def make_comparison_strip(rows: list[tuple[str, Path]], out_jpg: Path, n_cols: int = 6, thumb_w: int = 320) -> None:
    """Build a labeled multi-row contact strip comparing videos side by side."""
    valid = [(label, p) for label, p in rows if Path(p).is_file()]
    if not valid:
        return
    decoded = []
    for label, p in valid:
        fr, _ = load_video_rgb_frames(Path(p))
        idxs = np.linspace(0, len(fr) - 1, n_cols).astype(int)
        thumbs = []
        for i in idxs:
            im = Image.fromarray(fr[i])
            tw = thumb_w
            th = max(64, int(round(im.height * tw / im.width)))
            thumbs.append(im.resize((tw, th), Image.Resampling.LANCZOS))
        decoded.append((label, thumbs))

    th = decoded[0][1][0].height
    label_h = 26
    pad = 4
    canvas_w = n_cols * (thumb_w + pad) + pad
    canvas_h = len(decoded) * (th + label_h + pad) + pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), (18, 18, 22))
    draw = ImageDraw.Draw(canvas)
    for r_i, (label, thumbs) in enumerate(decoded):
        y0 = pad + r_i * (th + label_h + pad)
        draw.text((pad + 4, y0 + 5), label, fill=(235, 240, 245))
        for c_i, im in enumerate(thumbs):
            x0 = pad + c_i * (thumb_w + pad)
            canvas.paste(im, (x0, y0 + label_h))
    out_jpg = Path(out_jpg)
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(str(out_jpg), quality=92)


# ---------------------------------------------------------------------------
# Gate 1: Synthetic Perturbation Sanity Suite (must pass 100% before GPU runs)
# ---------------------------------------------------------------------------

def run_gate1_sanity() -> bool:
    sr = 48000
    dur = 3.0
    t = np.linspace(0, dur, int(sr * dur), endpoint=False, dtype=np.float64)
    rng = np.random.default_rng(42)

    def _sc(td: Path, name: str, stereo: np.ndarray) -> dict[str, Any]:
        p = td / f"{name}.wav"
        save_wav_f32(p, stereo.astype(np.float32), sample_rate=sr)
        return score_audio_isolated(p)

    def _st(mono: np.ndarray) -> np.ndarray:
        return np.stack([mono, mono], axis=1)

    with tempfile.TemporaryDirectory() as tds:
        td = Path(tds)
        s100 = _sc(td, "s100", _st(0.25 * np.sin(2 * np.pi * 100.0 * t)))
        s440 = _sc(td, "s440", _st(0.25 * np.sin(2 * np.pi * 440.0 * t)))
        s440_q = _sc(td, "s440_q", _st(0.03 * np.sin(2 * np.pi * 440.0 * t)))
        s1000 = _sc(td, "s1000", _st(0.25 * np.sin(2 * np.pi * 1000.0 * t)))
        d22 = _sc(td, "d22", _st(0.25 * (np.sin(2 * np.pi * 440 * t) + 0.2 * np.sin(2 * np.pi * 880 * t) + 0.1 * np.sin(2 * np.pi * 1320 * t))))
        dsq = _sc(td, "dsq", _st(0.25 * np.sign(np.sin(2 * np.pi * 440.0 * t))))

        vib_f = 220.0 * (2.0 ** ((20.0 * np.sin(2 * np.pi * 5.5 * t)) / 1200.0))
        vib_ph = 2 * np.pi * np.cumsum(vib_f) / sr
        env = 0.5 + 0.5 * np.sin(2 * np.pi * 6.0 * t)
        vc = sum((1.0 / (k ** 1.1)) * np.sin(k * vib_ph) for k in range(1, 20))
        vc = 0.2 * env * vc / np.max(np.abs(vc))
        v_clean = _sc(td, "vc", _st(vc))
        noise = rng.standard_normal(len(t))
        noise = noise / np.sqrt(np.mean(noise ** 2)) * np.sqrt(np.mean(vc ** 2))
        v_n20 = _sc(td, "vn20", _st(vc + 0.1 * noise))
        v_n8 = _sc(td, "vn8", _st(vc + 0.4 * noise))

        sos_lp = spsig.butter(6, 2500.0 / (0.5 * sr), btype="low", output="sos")
        v_lp = _sc(td, "vlp", _st(spsig.sosfiltfilt(sos_lp, vc)))

        breath = 0.025 * (rng.standard_normal(len(t)) / np.sqrt(1.0)) * np.sqrt(np.mean(vc ** 2))
        v_nat = vc + breath
        v_nat_sc = _sc(td, "vnat", _st(v_nat))
        d_s = int(0.0032 * sr)
        comb = v_nat.copy()
        comb[d_s:] += 0.80 * v_nat[:-d_s]
        v_comb = _sc(td, "vcomb", _st(comb))
        v_inv = _sc(td, "vinv", np.stack([vc, -vc], axis=1))
        clk = vc.copy()
        for idx in range(5000, len(clk), 12000):
            clk[idx] += 0.65
        v_clk = _sc(td, "vclk", _st(clk))

        checks = [
            ("Gain invariance (440Hz quiet vs loud HNR)", abs(s440["ac_hnr_db"] - s440_q["ac_hnr_db"]) < 0.3,
             f"{s440['ac_hnr_db']} vs {s440_q['ac_hnr_db']}"),
            ("Pitch accuracy 100 Hz", abs(s100["f0_med_hz"] - 100.0) < 1.5, f"{s100['f0_med_hz']} Hz"),
            ("Pitch accuracy 1000 Hz", abs(s1000["f0_med_hz"] - 1000.0) < 3.0, f"{s1000['f0_med_hz']} Hz"),
            ("Real IEEE THD monotonic (0% < ~22% < >40% sq)",
             s440["real_thd_pct"] is not None and d22["real_thd_pct"] is not None and dsq["real_thd_pct"] is not None
             and s440["real_thd_pct"] < 2.0 and 18.0 < d22["real_thd_pct"] < 26.0 and dsq["real_thd_pct"] > 40.0,
             f"sine={s440['real_thd_pct']}%, d22={d22['real_thd_pct']}%, sq={dsq['real_thd_pct']}%"),
            ("Sub-cent F0 vibrato > 2c", v_clean["f0_jit_cents"] > 2.0, f"{v_clean['f0_jit_cents']}c"),
            ("Noise ladder HNR monotonic (clean > SNR20 > SNR8)",
             v_clean["ac_hnr_db"] > v_n20["ac_hnr_db"] > v_n8["ac_hnr_db"],
             f"{v_clean['ac_hnr_db']} > {v_n20['ac_hnr_db']} > {v_n8['ac_hnr_db']}"),
            ("Noise ladder Spectral SNR monotonic",
             v_clean["spectral_snr_db"] > v_n20["spectral_snr_db"] > v_n8["spectral_snr_db"],
             f"{v_clean['spectral_snr_db']} > {v_n20['spectral_snr_db']} > {v_n8['spectral_snr_db']}"),
            ("Low-pass collapses 95% bandwidth rolloff",
             v_lp["bw_rolloff95_hz"] < v_clean["bw_rolloff95_hz"] * 0.85,
             f"{v_lp['bw_rolloff95_hz']} vs {v_clean['bw_rolloff95_hz']} Hz"),
            ("Comb filter raises cepstral comb_peak",
             v_comb["comb_peak"] > v_nat_sc["comb_peak"] * 1.25,
             f"{v_comb['comb_peak']} vs {v_nat_sc['comb_peak']}"),
            ("Stereo phase inversion caught (corr_mid < -0.9)",
             v_inv["stereo_corr_mid"] < -0.9 and v_clean["stereo_corr_mid"] > 0.9,
             f"inv={v_inv['stereo_corr_mid']} vs clean={v_clean['stereo_corr_mid']}"),
            ("Clicks caught by click_spike_ratio",
             v_clk["click_spike_ratio"] > v_clean["click_spike_ratio"] * 2.0,
             f"{v_clk['click_spike_ratio']} vs {v_clean['click_spike_ratio']}"),
        ]
        all_ok = True
        print("=== GATE 1: ISOLATED AUDIO METER SANITY SUITE ===")
        for label, ok, detail in checks:
            print(f"  [{'PASS' if ok else 'FAIL'}] {label}: {detail}")
            if not ok:
                all_ok = False
        return all_ok


if __name__ == "__main__":
    if "--gate1" in sys.argv:
        sys.exit(0 if run_gate1_sanity() else 1)
    if len(sys.argv) > 1:
        p = Path(sys.argv[1])
        out = {"audio": score_audio_isolated(p)}
        if p.suffix.lower() in (".mp4", ".mov", ".mkv", ".webm"):
            out["video"] = score_video_isolated(p)
        print(json.dumps(out, indent=2))
