#!/usr/bin/env python3
"""Stage-0 H17 + H64a: Zero-DiT MiniMax-H3 Audio-VAE Electroacoustic Ceiling & Pre-Roll Bench.

Measures the exact transfer function of MiniMax-H3's DAC + BigVGAN Audio VAE
(32 kHz stereo, 40 Hz latent frame rate, 800 samples/frame, independent L/R)
across calibrated IEEE float64 synthetic stimuli (S1-S8, S10) in both FP32 and BF16,
plus H64a pre-roll / reflect-pad mitigations for the t~20 ms edge step and 40 Hz lattice.

Heavy WAVs (if requested) are saved under /mnt/weights/ai/h3-audio-explorations/;
compact JSON + Markdown telemetry is saved in the repository results folder.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

MUSUBI_SRC = Path("/mnt/work/AI/musubi-tuner/src")
if str(MUSUBI_SRC) not in sys.path:
    sys.path.insert(0, str(MUSUBI_SRC))

from musubi_tuner.minimax_h3.audio_vae import load_audio_vae  # noqa: E402

FS = 32000
HOP = 800  # 40 Hz latent frame rate (25 ms)
DEFAULT_VAE_PATH = Path(
    "/mnt/weights/ai/model-packages/minimax/minimax-h3/vae/minimax_h3_audio_vae_fp32.safetensors"
)
DEFAULT_OUT_JSON = Path(
    "/mnt/work/AI/h3-audio-explorations/results/2026-12_stage0_vae_and_parity/h17_h64a_audio_vae_ceiling.json"
)
DEFAULT_OUT_MD = Path(
    "/mnt/work/AI/h3-audio-explorations/results/2026-12_stage0_vae_and_parity/H17_H64A_REPORT.md"
)


def db(val: float, floor: float = 1e-12) -> float:
    return 20.0 * math.log10(max(abs(val), floor))


def db_pow(val: float, floor: float = 1e-24) -> float:
    return 10.0 * math.log10(max(val, floor))


def peak_norm(x: np.ndarray, target_dbfs: float = -6.0) -> np.ndarray:
    pk = float(np.max(np.abs(x)))
    if pk < 1e-12:
        return x.copy()
    return x * (10.0 ** (target_dbfs / 20.0) / pk)


def hann_fade(x: np.ndarray, fade_ms: float = 10.0) -> np.ndarray:
    n = int(FS * fade_ms / 1000.0)
    if n <= 0 or 2 * n >= x.shape[-1]:
        return x
    w = 0.5 * (1.0 - np.cos(np.pi * np.arange(n) / n))
    out = x.copy()
    out[..., :n] *= w
    out[..., -n:] *= w[::-1]
    return out


def align_by_xcorr(ref: np.ndarray, deg: np.ndarray, max_lag: int = 1600) -> tuple[np.ndarray, int]:
    """Align mono signal deg to ref via integer sample cross-correlation."""
    r = ref - np.mean(ref)
    d = deg - np.mean(deg)
    n = len(r)
    nfft = 1 << int(math.ceil(math.log2(2 * n)))
    cc = np.fft.irfft(np.fft.rfft(d, nfft) * np.conj(np.fft.rfft(r, nfft)), nfft)
    lags = np.arange(-max_lag, max_lag + 1)
    vals = np.array([cc[lag % nfft] for lag in lags])
    best_lag = int(lags[int(np.argmax(vals))])
    if best_lag > 0:
        aligned = np.pad(deg[best_lag:], (0, best_lag))
    elif best_lag < 0:
        aligned = np.pad(deg[: n + best_lag], (-best_lag, 0))
    else:
        aligned = deg.copy()
    return aligned, best_lag


def si_sdr(ref: np.ndarray, est: np.ndarray) -> float:
    r = ref - np.mean(ref)
    e = est - np.mean(est)
    denom = float(np.dot(r, r))
    if denom < 1e-18:
        return float("nan")
    alpha = float(np.dot(e, r)) / denom
    s_target = alpha * r
    e_noise = e - s_target
    return db_pow(float(np.dot(s_target, s_target)) / max(float(np.dot(e_noise, e_noise)), 1e-24))


def mr_stft_l1(ref: np.ndarray, est: np.ndarray) -> float:
    losses = []
    for n_fft in (256, 512, 1024, 2048):
        hop = n_fft // 4
        win = np.hanning(n_fft)
        r_mags, e_mags = [], []
        for s in range(0, len(ref) - n_fft + 1, hop):
            r_mags.append(np.abs(np.fft.rfft(ref[s : s + n_fft] * win)))
            e_mags.append(np.abs(np.fft.rfft(est[s : s + n_fft] * win)))
        rm = np.asarray(r_mags)
        em = np.asarray(e_mags)
        sc = float(np.linalg.norm(rm - em) / max(np.linalg.norm(rm), 1e-12))
        log_l1 = float(np.mean(np.abs(np.log(rm + 1e-7) - np.log(em + 1e-7))))
        losses.append(0.5 * (sc + log_l1))
    return float(np.mean(losses))


def compute_40hz_click_ratio(mono: np.ndarray) -> float:
    """Ratio of short-window frame-boundary jump energy (mod 800) vs interior baseline."""
    d = np.abs(np.diff(mono))
    # Exclude first/last 2 latent frames (edge artifacts measured separately)
    start = 2 * HOP
    end = (len(d) // HOP - 2) * HOP
    if end <= start + 2 * HOP:
        return float("nan")
    seg = d[start:end].reshape(-1, HOP)
    boundary = np.mean(np.concatenate([seg[:, :4], seg[:, -4:]], axis=1))
    interior = np.mean(seg[:, 40:-40])
    return float(boundary / max(interior, 1e-12))


@torch.no_grad()
def roundtrip(
    vae,
    wav_stereo: np.ndarray,
    device: torch.device,
    dtype: torch.dtype,
    mode: str = "raw",
    pad_frames: int = 4,
) -> tuple[np.ndarray, torch.Tensor]:
    """Run stereo [2, L] waveform through AudioVAE in various H64a modes."""
    orig_len = wav_stereo.shape[-1]
    if mode == "preroll_zero":
        pad_s = pad_frames * HOP
        wav_in = np.pad(wav_stereo, ((0, 0), (pad_s, pad_s)), mode="constant")
    elif mode == "preroll_reflect":
        pad_s = pad_frames * HOP
        wav_in = np.pad(wav_stereo, ((0, 0), (pad_s, pad_s)), mode="reflect")
    else:
        pad_s = 0
        wav_in = wav_stereo

    t = torch.from_numpy(wav_in).unsqueeze(0).to(device=device, dtype=dtype)
    z = vae.encode(t)  # [1, 32, 2, T]

    if mode == "latent_reflect":
        # Pad along time axis (dim=-1) using reflect on [B, C, S, T]
        b, c, s, tf = z.shape
        z_flat = z.reshape(b * c * s, 1, tf)
        z_pad = F.pad(z_flat, (pad_frames, pad_frames), mode="reflect").reshape(b, c, s, tf + 2 * pad_frames)
        out = vae.decode(z_pad).float().cpu().numpy()[0]
        trim = pad_frames * HOP
        out = out[:, trim : trim + orig_len]
    else:
        out = vae.decode(z).float().cpu().numpy()[0]
        if pad_s > 0:
            out = out[:, pad_s : pad_s + orig_len]
        else:
            out = out[:, :orig_len]
    return out.astype(np.float64), z.float().cpu()


def bin_power_windowed(x: np.ndarray, f_target: float, bw_bins: int = 2) -> float:
    """Power in a Blackman-Harris windowed FFT around f_target."""
    n = len(x)
    win = np.blackman(n)
    spec = np.abs(np.fft.rfft(x * win)) ** 2
    k = int(round(f_target * n / FS))
    lo = max(1, k - bw_bins)
    hi = min(len(spec) - 1, k + bw_bins)
    return float(np.sum(spec[lo : hi + 1]))


def eval_s1_sine_ladder(vae, device, dtype) -> dict:
    """S1: Pure sines across freq & level -> THD, H2/H3/H4-10, THD+N, GedLee Gm, 40Hz sidebands."""
    results = {"freq_sweep_minus6dbfs": {}, "level_sweep_1khz": {}}
    dur_s = 3.0
    n = int(dur_s * FS)  # 96000 = exact 120 latent frames
    t = np.arange(n, dtype=np.float64) / FS
    # Steady interior slice (0.5s .. 2.5s = 64000 samples = 2.0s exact, 0.5 Hz FFT bin!)
    sl = slice(int(0.5 * FS), int(2.5 * FS))

    def measure_one(freq: float, level_dbfs: float) -> dict:
        amp = 10.0 ** (level_dbfs / 20.0)
        sig = amp * np.sin(2.0 * np.pi * freq * t)
        wav = np.stack([sig, sig], axis=0)
        out, _ = roundtrip(vae, wav, device, dtype)
        y = out[0, sl]
        n_sl = len(y)
        win = np.blackman(n_sl)
        spec = np.abs(np.fft.rfft(y * win)) ** 2
        freqs = np.fft.rfftfreq(n_sl, 1.0 / FS)
        df = FS / n_sl  # 0.5 Hz

        def band_p(fc: float, half_hz: float = 3.0) -> float:
            if fc <= 5.0 or fc >= FS / 2 - 20.0:
                return 0.0
            m = (freqs >= fc - half_hz) & (freqs <= fc + half_hz)
            return float(np.sum(spec[m]))

        p_fund = band_p(freq, 4.0)
        h_powers = {}
        for h in range(2, 11):
            if h * freq < FS / 2 - 20.0:
                h_powers[h] = band_p(h * freq, 4.0)
        p_h2 = h_powers.get(2, 0.0)
        p_h3 = h_powers.get(3, 0.0)
        p_h4_10 = sum(v for k, v in h_powers.items() if k >= 4)
        p_harm = sum(h_powers.values())
        # Total power excluding DC (<20Hz) and fundamental (+-15Hz)
        mask_all = freqs >= 20.0
        mask_not_fund = mask_all & ((freqs < freq - 15.0) | (freqs > freq + 15.0))
        p_noise_dist = float(np.sum(spec[mask_not_fund]))

        # 40 Hz stride sidebands (f0 +- 40*k, k=1..4)
        p_sb40 = 0.0
        for k in (1, 2, 3, 4):
            for sign in (-1, 1):
                fsb = freq + sign * 40.0 * k
                if 20.0 < fsb < FS / 2 - 20.0 and abs(fsb - round(fsb / freq) * freq) > 10.0:
                    p_sb40 += band_p(fsb, 3.0)

        # Level gain error
        in_rms = float(np.sqrt(np.mean(sig[sl] ** 2)))
        out_rms = float(np.sqrt(np.mean(y ** 2)))
        # GedLee-like higher-order weighted metric proxy: sum((h/2)^2 * p_h) / p_fund
        gm_weighted = sum(((h / 2.0) ** 2) * v for h, v in h_powers.items()) / max(p_fund, 1e-24)

        return {
            "gain_err_db": round(db(out_rms / max(in_rms, 1e-12)), 4),
            "thd_pct": round(100.0 * math.sqrt(p_harm / max(p_fund, 1e-24)), 4),
            "thd_db": round(db_pow(p_harm / max(p_fund, 1e-24)), 2),
            "h2_db": round(db_pow(p_h2 / max(p_fund, 1e-24)), 2) if 2 in h_powers else None,
            "h3_db": round(db_pow(p_h3 / max(p_fund, 1e-24)), 2) if 3 in h_powers else None,
            "h4_10_db": round(db_pow(p_h4_10 / max(p_fund, 1e-24)), 2) if p_h4_10 > 0 else None,
            "thdn_pct": round(100.0 * math.sqrt(p_noise_dist / max(p_fund, 1e-24)), 4),
            "sinad_db": round(db_pow(p_fund / max(p_noise_dist, 1e-24)), 2),
            "sideband_40hz_db": round(db_pow(p_sb40 / max(p_fund, 1e-24)), 2),
            "higher_order_weighted_db": round(db_pow(gm_weighted), 2),
        }

    for f in (100.0, 440.0, 1000.0, 4000.0, 10000.0):
        results["freq_sweep_minus6dbfs"][f"{int(f)}Hz"] = measure_one(f, -6.0)
    for lvl in (-24.0, -12.0, -6.0, -1.0):
        results["level_sweep_1khz"][f"{int(lvl)}dBFS"] = measure_one(1000.0, lvl)
    return results


def eval_s2_smpte_imd(vae, device, dtype) -> dict:
    """S2: SMPTE IMD (60 Hz + 7000 Hz, 4:1 amplitude ratio)."""
    n = 3 * FS
    t = np.arange(n, dtype=np.float64) / FS
    sig = 0.8 * np.sin(2 * np.pi * 60.0 * t) + 0.2 * np.sin(2 * np.pi * 7000.0 * t)
    sig = peak_norm(sig, -6.0)
    out, _ = roundtrip(vae, np.stack([sig, sig]), device, dtype)
    y = out[0, int(0.5 * FS) : int(2.5 * FS)]
    win = np.blackman(len(y))
    spec = np.abs(np.fft.rfft(y * win)) ** 2
    freqs = np.fft.rfftfreq(len(y), 1.0 / FS)

    def bp(fc):
        m = (freqs >= fc - 3.5) & (freqs <= fc + 3.5)
        return float(np.sum(spec[m]))

    p_hi = bp(7000.0)
    p_lo = bp(60.0)
    p_sb = sum(bp(7000.0 + s * 60.0 * k) for k in (1, 2, 3) for s in (-1, 1))
    return {
        "smpte_imd_pct": round(100.0 * math.sqrt(p_sb / max(p_hi, 1e-24)), 4),
        "smpte_imd_db": round(db_pow(p_sb / max(p_hi, 1e-24)), 2),
        "ratio_60_to_7k_err_db": round(db_pow(p_lo / max(p_hi, 1e-24)) - 12.04, 3),
    }


def eval_s3_ccif_imd(vae, device, dtype) -> dict:
    """S3: 32k-CCIF twin-tone IMD (11+12 kHz and 6.5+7.5 kHz, 1:1)."""
    n = 3 * FS
    t = np.arange(n, dtype=np.float64) / FS
    out_dict = {}
    for name, f1, f2 in (("11k_12k", 11000.0, 12000.0), ("6.5k_7.5k", 6500.0, 7500.0)):
        sig = peak_norm(np.sin(2 * np.pi * f1 * t) + np.sin(2 * np.pi * f2 * t), -6.0)
        out, _ = roundtrip(vae, np.stack([sig, sig]), device, dtype)
        y = out[0, int(0.5 * FS) : int(2.5 * FS)]
        win = np.blackman(len(y))
        spec = np.abs(np.fft.rfft(y * win)) ** 2
        freqs = np.fft.rfftfreq(len(y), 1.0 / FS)

        def bp(fc):
            m = (freqs >= fc - 3.5) & (freqs <= fc + 3.5)
            return float(np.sum(spec[m]))

        p_tones = bp(f1) + bp(f2)
        p_d2 = bp(f2 - f1)  # 1 kHz difference tone
        p_d3 = bp(2 * f1 - f2) + bp(2 * f2 - f1)
        out_dict[name] = {
            "ccif_d2_1khz_db": round(db_pow(p_d2 / max(p_tones, 1e-24)), 2),
            "ccif_d3_cubic_db": round(db_pow(p_d3 / max(p_tones, 1e-24)), 2),
            "ccif_total_imd_pct": round(100.0 * math.sqrt((p_d2 + p_d3) / max(p_tones, 1e-24)), 4),
            "ccif_total_imd_db": round(db_pow((p_d2 + p_d3) / max(p_tones, 1e-24)), 2),
        }
    return out_dict


def eval_s4_multitone(vae, device, dtype) -> dict:
    """S4: IEC 60268-5 / Klippel 32-tone Schroeder-phase Multitone (40 Hz - 14 kHz)."""
    n_sl = 65536  # exact FFT length (2.048s)
    df = FS / n_sl  # ~0.48828 Hz
    # Pick 32 distinct prime bins spanning 40 Hz .. 14000 Hz
    target_freqs = np.geomspace(40.0, 14000.0, 32)
    bins = []
    for tf in target_freqs:
        b = int(round(tf / df))
        if b % 2 == 0:
            b += 1
        while b in bins:
            b += 2
        bins.append(b)
    n_total = int(3.2 * FS)
    t = np.arange(n_total, dtype=np.float64) / FS
    sig = np.zeros(n_total, dtype=np.float64)
    k_n = len(bins)
    for i, b in enumerate(bins):
        phi = -np.pi * i * (i + 1) / k_n  # Schroeder phase for low crest (~12 dB)
        sig += np.sin(2.0 * np.pi * (b * df) * t + phi)
    sig = peak_norm(sig, -6.0)
    out, _ = roundtrip(vae, np.stack([sig, sig]), device, dtype)

    # Extract exact 65536-sample steady window (start at 0.5s)
    s0 = int(0.5 * FS)
    y = out[0, s0 : s0 + n_sl]
    # Rectangular FFT is exact because every tone is an integer cycle in n_sl!
    # Use slight Hann window (or exact coherent rectangular) -> check with Hann for safety against fractional latency
    win = np.hanning(n_sl)
    spec = np.abs(np.fft.rfft(y * win)) ** 2
    tone_mask = np.zeros(len(spec), dtype=bool)
    for b in bins:
        tone_mask[max(0, b - 4) : min(len(spec), b + 5)] = True
    band_mask = np.zeros(len(spec), dtype=bool)
    band_mask[int(30.0 / df) : int(15000.0 / df)] = True
    p_tones = float(np.sum(spec[tone_mask & band_mask]))
    p_dist = float(np.sum(spec[(~tone_mask) & band_mask]))

    # Sub-band MTDR: LF (30-300), Mid (300-4k), HF (4k-15k)
    sub = {}
    for nm, lo, hi in (("LF_30_300", 30, 300), ("Mid_300_4k", 300, 4000), ("HF_4k_15k", 4000, 15000)):
        bm = np.zeros(len(spec), dtype=bool)
        bm[int(lo / df) : int(hi / df)] = True
        pt = float(np.sum(spec[tone_mask & bm]))
        pd = float(np.sum(spec[(~tone_mask) & bm]))
        sub[nm] = round(db_pow(pt / max(pd, 1e-24)), 2)

    return {
        "mtdr_db": round(db_pow(p_tones / max(p_dist, 1e-24)), 2),
        "mtdr_distortion_floor_db": round(db_pow(p_dist / max(p_tones, 1e-24)), 2),
        "subband_mtdr_db": sub,
        "crest_in_db": round(db(np.max(np.abs(sig)) / np.sqrt(np.mean(sig ** 2))), 2),
        "crest_out_db": round(db(np.max(np.abs(y)) / np.sqrt(np.mean(y ** 2))), 2),
    }


def eval_s5_farina_ess(vae, device, dtype) -> dict:
    """S5: Farina Exponential Sine Sweep (30 Hz -> 15 kHz over 4.0 s) -> FR & group delay."""
    f1, f2, T = 30.0, 15000.0, 4.0
    n_sw = int(T * FS)
    n_tot = int(5.0 * FS)
    t = np.arange(n_sw, dtype=np.float64) / FS
    L = T / math.log(f2 / f1)
    sweep = np.sin(2.0 * np.pi * f1 * L * (np.exp(t / L) - 1.0))
    sweep = peak_norm(hann_fade(sweep, 15.0), -6.0)
    sig = np.zeros(n_tot, dtype=np.float64)
    sig[int(0.25 * FS) : int(0.25 * FS) + n_sw] = sweep

    out, _ = roundtrip(vae, np.stack([sig, sig]), device, dtype)
    y_al, lag = align_by_xcorr(sig, out[0], max_lag=1600)

    # Transfer function via windowed Welch/FFT ratio on active sweep segment
    x_seg = sig[int(0.25 * FS) : int(0.25 * FS) + n_sw]
    y_seg = y_al[int(0.25 * FS) : int(0.25 * FS) + n_sw]
    X = np.fft.rfft(x_seg)
    Y = np.fft.rfft(y_seg)
    freqs = np.fft.rfftfreq(n_sw, 1.0 / FS)
    H = Y / (X + 1e-9)

    probe_freqs = [50, 100, 250, 500, 1000, 2000, 4000, 8000, 10000, 12000, 14000, 15000]
    fr_db = {}
    for pf in probe_freqs:
        m = (freqs >= pf * 0.94) & (freqs <= pf * 1.06)
        mag = float(np.sqrt(np.sum(np.abs(Y[m]) ** 2) / max(np.sum(np.abs(X[m]) ** 2), 1e-24)))
        fr_db[f"{pf}Hz"] = round(db(mag), 3)

    # Normalize relative to 1000 Hz
    ref1k = fr_db["1000Hz"]
    fr_rel = {k: round(v - ref1k, 3) for k, v in fr_db.items()}
    vals_100_12k = [fr_rel[f"{f}Hz"] for f in (100, 250, 500, 1000, 2000, 4000, 8000, 10000, 12000)]

    return {
        "align_lag_samples": lag,
        "si_sdr_db": round(si_sdr(x_seg, y_seg), 2),
        "mr_stft_loss": round(mr_stft_l1(x_seg, y_seg), 4),
        "fr_rel_1khz_db": fr_rel,
        "flatness_100hz_12khz_pp_db": round(max(vals_100_12k) - min(vals_100_12k), 3),
        "rolloff_14khz_db": fr_rel["14000Hz"],
        "rolloff_15khz_db": fr_rel["15000Hz"],
    }


def eval_s6_transients(vae, device, dtype) -> dict:
    """S6: Non-40Hz-aligned impulsive Dirac & 4 kHz 5-cycle tone bursts (313 ms spacing)."""
    n = 4 * FS
    sig = np.zeros(n, dtype=np.float64)
    # Place 10 band-limited sinc impulses at 313 ms intervals (hits different phases mod 800!)
    spacing = int(0.313 * FS)  # 10016 samples -> 10016 % 800 = 416 (walks all latent phases!)
    burst_len = int(5.0 / 4000.0 * FS)  # 40 samples = 1.25 ms
    tb = np.arange(burst_len, dtype=np.float64) / FS
    burst = np.sin(2 * np.pi * 4000.0 * tb) * np.hanning(burst_len)
    centers = []
    for k in range(1, 11):
        c = k * spacing
        if c + 200 < n:
            centers.append(c)
            if k % 2 == 1:
                # Band-limited sinc impulse (cutoff 12 kHz)
                idx = np.arange(-32, 33, dtype=np.float64)
                imp = np.sinc(2.0 * (12000.0 / FS) * idx) * np.hanning(len(idx))
                sig[c - 32 : c + 33] += imp
            else:
                sig[c : c + burst_len] += burst
    sig = peak_norm(sig, -6.0)
    out, _ = roundtrip(vae, np.stack([sig, sig]), device, dtype)
    y_al, lag = align_by_xcorr(sig, out[0], max_lag=1600)

    peak_losses, prering_dbs, postring_dbs, phase_mods = [], [], [], []
    for c in centers:
        win_in = sig[c - 160 : c + 320]
        win_out = y_al[c - 160 : c + 320]
        pk_in = float(np.max(np.abs(win_in)))
        pk_out = float(np.max(np.abs(win_out)))
        peak_losses.append(db(pk_out / max(pk_in, 1e-12)))
        # Pre-ringing (-160..-40 samples = -5..-1.25ms before peak) vs peak
        pre_rms = float(np.sqrt(np.mean(y_al[c - 160 : c - 40] ** 2)))
        post_rms = float(np.sqrt(np.mean(y_al[c + 80 : c + 320] ** 2)))
        prering_dbs.append(db(pre_rms / max(pk_out, 1e-12)))
        postring_dbs.append(db(post_rms / max(pk_out, 1e-12)))
        phase_mods.append(int(c % HOP))

    return {
        "align_lag_samples": lag,
        "mean_peak_err_db": round(float(np.mean(peak_losses)), 3),
        "peak_err_spread_across_40hz_phase_db": round(float(np.max(peak_losses) - np.min(peak_losses)), 3),
        "mean_prering_vs_peak_db": round(float(np.mean(prering_dbs)), 2),
        "mean_postring_vs_peak_db": round(float(np.mean(postring_dbs)), 2),
        "si_sdr_db": round(si_sdr(sig, y_al), 2),
        "click_ratio_40hz": round(compute_40hz_click_ratio(out[0]), 4),
    }


def eval_s7_stereo_phase(vae, device, dtype) -> dict:
    """S7: Stereo L->R crosstalk, 180-deg mono-sum cancellation, ITD (0.5ms) & ILD (6dB)."""
    n = 3 * FS
    t = np.arange(n, dtype=np.float64) / FS
    sl = slice(int(0.5 * FS), int(2.5 * FS))

    # 1. L-only 1kHz + pink-like burst, R = exact zeros -> crosstalk check
    tone = peak_norm(np.sin(2 * np.pi * 1000.0 * t), -6.0)
    wav_lonly = np.stack([tone, np.zeros_like(tone)], axis=0)
    out_l, _ = roundtrip(vae, wav_lonly, device, dtype)
    l_rms = float(np.sqrt(np.mean(out_l[0, sl] ** 2)))
    r_bleed_rms = float(np.sqrt(np.mean(out_l[1, sl] ** 2)))

    # 2. Anti-phase 180-deg broadband multitone -> mono-sum null depth
    rng = np.random.default_rng(42)
    white = rng.standard_normal(n)
    # Band-limit 200Hz - 8kHz
    W = np.fft.rfft(white)
    fr = np.fft.rfftfreq(n, 1.0 / FS)
    W[(fr < 200) | (fr > 8000)] = 0.0
    bp_noise = peak_norm(np.fft.irfft(W, n), -6.0)
    wav_anti = np.stack([bp_noise, -bp_noise], axis=0)
    out_anti, _ = roundtrip(vae, wav_anti, device, dtype)
    mono_sum = 0.5 * (out_anti[0, sl] + out_anti[1, sl])
    mono_diff = 0.5 * (out_anti[0, sl] - out_anti[1, sl])
    st_corr_anti = float(np.corrcoef(out_anti[0, sl], out_anti[1, sl])[0, 1])

    # 3. ITD = 16 samples (500 us) & ILD = 6.0 dB
    itd_samp = 16
    ild_gain = 10.0 ** (-6.0 / 20.0)
    r_delayed = np.pad(bp_noise[:-itd_samp], (itd_samp, 0)) * ild_gain
    wav_spat = np.stack([bp_noise, r_delayed], axis=0)
    out_spat, _ = roundtrip(vae, wav_spat, device, dtype)
    _, est_lag = align_by_xcorr(out_spat[0, sl], out_spat[1, sl], max_lag=64)
    est_ild = db(
        float(np.sqrt(np.mean(out_spat[0, sl] ** 2)))
        / max(float(np.sqrt(np.mean(out_spat[1, sl] ** 2))), 1e-12)
    )

    return {
        "lr_isolation_db": round(db(l_rms / max(r_bleed_rms, 1e-12)), 2),
        "r_silence_floor_dbfs": round(db(r_bleed_rms), 2),
        "antiphase_stcorr": round(st_corr_anti, 5),
        "antiphase_mono_null_db": round(db(float(np.sqrt(np.mean(mono_sum ** 2))) / max(float(np.sqrt(np.mean(mono_diff ** 2))), 1e-12)), 2),
        "itd_target_us": round(itd_samp / FS * 1e6, 1),
        "itd_measured_us": round(est_lag / FS * 1e6, 1),
        "itd_err_us": round((est_lag - itd_samp) / FS * 1e6, 1),
        "ild_target_db": 6.0,
        "ild_measured_db": round(est_ild, 3),
        "ild_err_db": round(est_ild - 6.0, 3),
    }


def eval_s8_mtf_sti(vae, device, dtype) -> dict:
    """S8: Speech-Modulated Noise MTF preservation across 4 Hz & 10 Hz envelopes."""
    rng = np.random.default_rng(123)
    n = 4 * FS
    t = np.arange(n, dtype=np.float64) / FS
    sl = slice(int(0.5 * FS), int(3.5 * FS))
    out_mtf = {}
    for fm in (2.0, 4.0, 10.0):
        carrier = rng.standard_normal(n)
        # Speech band 300-4000 Hz
        C = np.fft.rfft(carrier)
        fr = np.fft.rfftfreq(n, 1.0 / FS)
        C[(fr < 300) | (fr > 4000)] = 0.0
        carrier = np.fft.irfft(C, n)
        env = np.sqrt(0.5 * (1.0 + 0.9 * np.cos(2.0 * np.pi * fm * t)))
        sig = peak_norm(carrier * env, -6.0)
        out, _ = roundtrip(vae, np.stack([sig, sig]), device, dtype)

        def mod_index(x: np.ndarray) -> float:
            p = x[sl] ** 2
            c_cos = float(np.mean(p * np.cos(2 * np.pi * fm * t[sl])))
            c_sin = float(np.mean(p * np.sin(2 * np.pi * fm * t[sl])))
            return 2.0 * math.hypot(c_cos, c_sin) / max(float(np.mean(p)), 1e-18)

        m_in = mod_index(sig)
        m_out = mod_index(out[0])
        out_mtf[f"fm_{int(fm)}Hz"] = {
            "m_in": round(m_in, 4),
            "m_out": round(m_out, 4),
            "mtf_ratio": round(m_out / max(m_in, 1e-12), 4),
        }
    return out_mtf


def eval_s10_and_h64a(vae, device, dtype) -> dict:
    """S10 + H64a: Digital silence, -70dBFS dither, t~20ms edge step & pre-roll/reflect fixes."""
    n = 3 * FS
    rng = np.random.default_rng(7)
    silence = np.zeros((2, n), dtype=np.float64)
    dither_1d = (rng.uniform(-1, 1, n) + rng.uniform(-1, 1, n)) * (10.0 ** (-70.0 / 20.0))
    dither = np.stack([dither_1d, dither_1d], axis=0)
    # Also test a quiet -40 dBFS pink room tone to inspect t=0..50ms edge step directly!
    pink = rng.standard_normal(n)
    P = np.fft.rfft(pink)
    fr = np.fft.rfftfreq(n, 1.0 / FS)
    P[1:] /= np.sqrt(fr[1:])
    P[0] = 0.0
    room = peak_norm(np.fft.irfft(P, n), -30.0)
    room_st = np.stack([room, room], axis=0)

    def measure_edge_profile(out: np.ndarray) -> dict:
        x = out[0]
        # 10ms RMS windows from t=0 to t=100ms, plus steady interior (0.5s..2.5s)
        win10 = int(0.010 * FS)  # 320 samples
        w_db = [round(db(float(np.sqrt(np.mean(x[i * win10 : (i + 1) * win10] ** 2)))), 2) for i in range(10)]
        steady_db = round(db(float(np.sqrt(np.mean(x[int(0.5 * FS) : int(2.5 * FS)] ** 2)))), 2)
        first_20ms_db = round(db(float(np.sqrt(np.mean(x[: int(0.020 * FS)] ** 2)))), 2)
        next_20_100ms_db = round(db(float(np.sqrt(np.mean(x[int(0.020 * FS) : int(0.100 * FS)] ** 2)))), 2)
        tail_20ms_db = round(db(float(np.sqrt(np.mean(x[-int(0.020 * FS) :] ** 2)))), 2)
        return {
            "dc_offset_dbfs": round(db(float(np.mean(x[int(0.5 * FS) : int(2.5 * FS)]))), 2),
            "first_20ms_rms_dbfs": first_20ms_db,
            "t_20_100ms_rms_dbfs": next_20_100ms_db,
            "steady_rms_dbfs": steady_db,
            "tail_20ms_rms_dbfs": tail_20ms_db,
            "edge_step_0_20ms_vs_steady_db": round(first_20ms_db - steady_db, 2),
            "edge_step_20_100ms_vs_0_20ms_db": round(next_20_100ms_db - first_20ms_db, 2),
            "windows_10ms_dbfs": w_db,
            "click_ratio_40hz": round(compute_40hz_click_ratio(x), 4),
        }

    modes = [
        ("raw", "raw", 0),
        ("latent_reflect_2f_50ms", "latent_reflect", 2),
        ("latent_reflect_4f_100ms", "latent_reflect", 4),
        ("preroll_zero_2f_50ms", "preroll_zero", 2),
        ("preroll_zero_4f_100ms", "preroll_zero", 4),
        ("preroll_reflect_4f_100ms", "preroll_reflect", 4),
    ]
    res = {"digital_silence": {}, "dither_minus70dbfs": {}, "room_tone_minus30dbfs": {}}
    for label, m, pf in modes:
        out_sil, _ = roundtrip(vae, silence, device, dtype, mode=m, pad_frames=pf)
        out_dit, _ = roundtrip(vae, dither, device, dtype, mode=m, pad_frames=pf)
        out_rm, _ = roundtrip(vae, room_st, device, dtype, mode=m, pad_frames=pf)
        res["digital_silence"][label] = measure_edge_profile(out_sil)
        res["dither_minus70dbfs"][label] = measure_edge_profile(out_dit)
        res["room_tone_minus30dbfs"][label] = measure_edge_profile(out_rm)
    return res


def format_markdown(payload: dict) -> str:
    fp32 = payload["precisions"]["fp32"]
    bf16 = payload["precisions"]["bf16"]
    lines = [
        "# Stage-0 `H17` + `H64a` — Zero-DiT MiniMax-H3 Audio-VAE Electroacoustic Ceiling Report",
        "",
        f"> **Checkpoint:** `{payload['vae_path']}` · **Device:** `{payload['device_name']}` · **Sample Rate:** `32,000 Hz` stereo (`40 Hz` latent stride `800`) · **Wall Time:** `{payload['elapsed_s']:.1f} s`",
        "> **Raw JSON:** [`h17_h64a_audio_vae_ceiling.json`](h17_h64a_audio_vae_ceiling.json)",
        "",
        "---",
        "",
        "## 1. S1 — Pure Sine Ladder (`-6 dBFS`): Codec THD, SINAD & 40 Hz Stride Sidebands (`FP32` vs `BF16`)",
        "",
        "| Freq | `FP32` THD% (`dB`) | `FP32` H2 / H3 (`dB`) | `FP32` SINAD (`dB`) | `FP32` 40 Hz SB (`dB`) | `BF16` THD% (`dB`) | `BF16` SINAD (`dB`) | `BF16` 40 Hz SB (`dB`) |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for f in ("100Hz", "440Hz", "1000Hz", "4000Hz", "10000Hz"):
        a = fp32["S1_sine"]["freq_sweep_minus6dbfs"][f]
        b = bf16["S1_sine"]["freq_sweep_minus6dbfs"][f]
        lines.append(
            f"| **{f}** | `{a['thd_pct']:.3f}%` (`{a['thd_db']}`) | `{a['h2_db']}` / `{a['h3_db']}` | **`{a['sinad_db']} dB`** | `{a['sideband_40hz_db']}` | `{b['thd_pct']:.3f}%` (`{b['thd_db']}`) | `{b['sinad_db']} dB` | `{b['sideband_40hz_db']}` |"
        )

    lines += [
        "",
        "### S1 Level Linearity Sweep (`1 kHz`: `-24 → -1 dBFS`)",
        "",
        "| Input Level | `FP32` Gain Err (`dB`) | `FP32` THD (`dB`) | `FP32` SINAD (`dB`) | `BF16` Gain Err (`dB`) | `BF16` SINAD (`dB`) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for lvl in ("-24dBFS", "-12dBFS", "-6dBFS", "-1dBFS"):
        a = fp32["S1_sine"]["level_sweep_1khz"][lvl]
        b = bf16["S1_sine"]["level_sweep_1khz"][lvl]
        lines.append(
            f"| **{lvl}** | `{a['gain_err_db']:+.3f}` | `{a['thd_db']}` | `{a['sinad_db']} dB` | `{b['gain_err_db']:+.3f}` | `{b['sinad_db']} dB` |"
        )

    lines += [
        "",
        "---",
        "",
        "## 2. S2/S3/S4 — Intermodulation Distortion (SMPTE, 32k-CCIF, 32-Tone Multitone MTDR)",
        "",
        "| Test | Metric | `FP32` | `BF16` |",
        "|---|---|---:|---:|",
        f"| **S2 SMPTE IMD** (`60 Hz + 7 kHz`, 4:1) | IMD% (`dB`) | **`{fp32['S2_smpte_imd']['smpte_imd_pct']:.3f}%` (`{fp32['S2_smpte_imd']['smpte_imd_db']} dB`)** | `{bf16['S2_smpte_imd']['smpte_imd_pct']:.3f}%` (`{bf16['S2_smpte_imd']['smpte_imd_db']} dB`) |",
        f"| **S3 CCIF (`6.5 + 7.5 kHz`)** | Total IMD% (`dB`) / `1 kHz` D2 | **`{fp32['S3_ccif_imd']['6.5k_7.5k']['ccif_total_imd_pct']:.3f}%` (`{fp32['S3_ccif_imd']['6.5k_7.5k']['ccif_total_imd_db']} dB`)** / `{fp32['S3_ccif_imd']['6.5k_7.5k']['ccif_d2_1khz_db']} dB` | `{bf16['S3_ccif_imd']['6.5k_7.5k']['ccif_total_imd_pct']:.3f}%` (`{bf16['S3_ccif_imd']['6.5k_7.5k']['ccif_total_imd_db']} dB`) / `{bf16['S3_ccif_imd']['6.5k_7.5k']['ccif_d2_1khz_db']} dB` |",
        f"| **S3 CCIF (`11 + 12 kHz`)** | Total IMD% (`dB`) / `1 kHz` D2 | **`{fp32['S3_ccif_imd']['11k_12k']['ccif_total_imd_pct']:.3f}%` (`{fp32['S3_ccif_imd']['11k_12k']['ccif_total_imd_db']} dB`)** / `{fp32['S3_ccif_imd']['11k_12k']['ccif_d2_1khz_db']} dB` | `{bf16['S3_ccif_imd']['11k_12k']['ccif_total_imd_pct']:.3f}%` (`{bf16['S3_ccif_imd']['11k_12k']['ccif_total_imd_db']} dB`) / `{bf16['S3_ccif_imd']['11k_12k']['ccif_d2_1khz_db']} dB` |",
        f"| **S4 32-Tone Multitone** (`40 Hz–14 kHz`) | Broadband **MTDR (`dB`)** | **`{fp32['S4_multitone']['mtdr_db']} dB`** | `{bf16['S4_multitone']['mtdr_db']} dB` |",
        f"| **S4 Sub-Band MTDR** (`LF / Mid / HF`) | `dB` | `{fp32['S4_multitone']['subband_mtdr_db']['LF_30_300']} / {fp32['S4_multitone']['subband_mtdr_db']['Mid_300_4k']} / {fp32['S4_multitone']['subband_mtdr_db']['HF_4k_15k']}` | `{bf16['S4_multitone']['subband_mtdr_db']['LF_30_300']} / {bf16['S4_multitone']['subband_mtdr_db']['Mid_300_4k']} / {bf16['S4_multitone']['subband_mtdr_db']['HF_4k_15k']}` |",
        "",
        "---",
        "",
        "## 3. S5/S6/S7/S8 — Frequency Response, Transients, Stereo Phase & MTF",
        "",
        "| Test | Metric | `FP32` | `BF16` |",
        "|---|---|---:|---:|",
        f"| **S5 Farina ESS** (`30 Hz–15 kHz`) | `SI-SDR` / `MR-STFT` | `{fp32['S5_farina_ess']['si_sdr_db']} dB` / `{fp32['S5_farina_ess']['mr_stft_loss']}` | `{bf16['S5_farina_ess']['si_sdr_db']} dB` / `{bf16['S5_farina_ess']['mr_stft_loss']}` |",
        f"| **S5 Frequency Flatness** | `100 Hz–12 kHz` p-p / `14 kHz` / `15 kHz` | `{fp32['S5_farina_ess']['flatness_100hz_12khz_pp_db']} dB` / `{fp32['S5_farina_ess']['rolloff_14khz_db']} dB` / `{fp32['S5_farina_ess']['rolloff_15khz_db']} dB` | `{bf16['S5_farina_ess']['flatness_100hz_12khz_pp_db']} dB` / `{bf16['S5_farina_ess']['rolloff_14khz_db']} dB` / `{bf16['S5_farina_ess']['rolloff_15khz_db']} dB` |",
        f"| **S6 Transients** (`313 ms` walk) | Peak Err / 40 Hz Phase Spread / Pre-Ring | `{fp32['S6_transients']['mean_peak_err_db']:+.2f} dB` / `{fp32['S6_transients']['peak_err_spread_across_40hz_phase_db']:.2f} dB` / `{fp32['S6_transients']['mean_prering_vs_peak_db']} dB` | `{bf16['S6_transients']['mean_peak_err_db']:+.2f} dB` / `{bf16['S6_transients']['peak_err_spread_across_40hz_phase_db']:.2f} dB` / `{bf16['S6_transients']['mean_prering_vs_peak_db']} dB` |",
        f"| **S7 Stereo Isolation & Phase** | `L→R` Isol / Anti-Phase Null / `StCorr` | `{fp32['S7_stereo']['lr_isolation_db']} dB` / `{fp32['S7_stereo']['antiphase_mono_null_db']} dB` / `{fp32['S7_stereo']['antiphase_stcorr']}` | `{bf16['S7_stereo']['lr_isolation_db']} dB` / `{bf16['S7_stereo']['antiphase_mono_null_db']} dB` / `{bf16['S7_stereo']['antiphase_stcorr']}` |",
        f"| **S7 Spatial `ITD` / `ILD`** | `ITD` err (`μs`) / `ILD` err (`dB`) | `{fp32['S7_stereo']['itd_err_us']:+.1f} μs` / `{fp32['S7_stereo']['ild_err_db']:+.3f} dB` | `{bf16['S7_stereo']['itd_err_us']:+.1f} μs` / `{bf16['S7_stereo']['ild_err_db']:+.3f} dB` |",
        f"| **S8 MTF Ratio** (`2 / 4 / 10 Hz`) | Modulation preservation (`1.0` = ideal) | `{fp32['S8_mtf']['fm_2Hz']['mtf_ratio']} / {fp32['S8_mtf']['fm_4Hz']['mtf_ratio']} / {fp32['S8_mtf']['fm_10Hz']['mtf_ratio']}` | `{bf16['S8_mtf']['fm_2Hz']['mtf_ratio']} / {bf16['S8_mtf']['fm_4Hz']['mtf_ratio']} / {bf16['S8_mtf']['fm_10Hz']['mtf_ratio']}` |",
        "",
        "---",
        "",
        "## 4. S10 + `H64a` — Self-Noise Floor, `t ≈ 20 ms` Edge Step & Pre-Roll / Reflect-Pad Mitigations (`FP32`)",
        "",
        "| Signal & Mode | `0–20 ms` (`dBFS`) | `20–100 ms` (`dBFS`) | Steady (`dBFS`) | **Edge Step (`0–20` vs Steady)** | **Step (`20–100` vs `0–20`)** | `40 Hz` Click Ratio |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for sig_key in ("digital_silence", "dither_minus70dbfs", "room_tone_minus30dbfs"):
        for mode_key, m in fp32["S10_H64a_edge_and_silence"][sig_key].items():
            lines.append(
                f"| `{sig_key}` / **`{mode_key}`** | `{m['first_20ms_rms_dbfs']}` | `{m['t_20_100ms_rms_dbfs']}` | `{m['steady_rms_dbfs']}` | **`{m['edge_step_0_20ms_vs_steady_db']:+.2f} dB`** | `{m['edge_step_20_100ms_vs_0_20ms_db']:+.2f} dB` | `{m['click_ratio_40hz']}` |"
            )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vae", type=Path, default=DEFAULT_VAE_PATH)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    ap.add_argument("--out-md", type=Path, default=DEFAULT_OUT_MD)
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    dev_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(f"[H17+H64a] Running on {device} ({dev_name}) with VAE {args.vae}")

    precisions = {}
    for pname, dt in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
        print(f"--- Loading AudioVAE in {pname.upper()} ---")
        vae = load_audio_vae(args.vae, device=device, dtype=dt)
        res = {}
        res["S1_sine"] = eval_s1_sine_ladder(vae, device, dt)
        print(f"  [{pname}] S1 1kHz SINAD={res['S1_sine']['freq_sweep_minus6dbfs']['1000Hz']['sinad_db']} dB, THD={res['S1_sine']['freq_sweep_minus6dbfs']['1000Hz']['thd_pct']}%, 40HzSB={res['S1_sine']['freq_sweep_minus6dbfs']['1000Hz']['sideband_40hz_db']} dB")
        res["S2_smpte_imd"] = eval_s2_smpte_imd(vae, device, dt)
        res["S3_ccif_imd"] = eval_s3_ccif_imd(vae, device, dt)
        res["S4_multitone"] = eval_s4_multitone(vae, device, dt)
        print(f"  [{pname}] S2 SMPTE={res['S2_smpte_imd']['smpte_imd_pct']}% | S3 CCIF(11+12k)={res['S3_ccif_imd']['11k_12k']['ccif_total_imd_pct']}% | S4 MTDR={res['S4_multitone']['mtdr_db']} dB")
        res["S5_farina_ess"] = eval_s5_farina_ess(vae, device, dt)
        res["S6_transients"] = eval_s6_transients(vae, device, dt)
        res["S7_stereo"] = eval_s7_stereo_phase(vae, device, dt)
        res["S8_mtf"] = eval_s8_mtf_sti(vae, device, dt)
        res["S10_H64a_edge_and_silence"] = eval_s10_and_h64a(vae, device, dt)
        sil_raw = res["S10_H64a_edge_and_silence"]["digital_silence"]["raw"]
        sil_ref = res["S10_H64a_edge_and_silence"]["digital_silence"]["latent_reflect_4f_100ms"]
        sil_pre = res["S10_H64a_edge_and_silence"]["digital_silence"]["preroll_zero_4f_100ms"]
        print(
            f"  [{pname}] S10 Silence edge(0-20ms vs steady): raw={sil_raw['edge_step_0_20ms_vs_steady_db']:+.2f} dB "
            f"| latent_reflect_4f={sil_ref['edge_step_0_20ms_vs_steady_db']:+.2f} dB "
            f"| preroll_zero_4f={sil_pre['edge_step_0_20ms_vs_steady_db']:+.2f} dB"
        )
        precisions[pname] = res
        del vae
        if device.type == "cuda":
            torch.cuda.empty_cache()

    elapsed = time.time() - t0
    payload = {
        "benchmark": "H17 + H64a Zero-DiT MiniMax-H3 Audio-VAE Electroacoustic Ceiling",
        "vae_path": str(args.vae),
        "device_name": dev_name,
        "sample_rate": FS,
        "hop_length": HOP,
        "elapsed_s": round(elapsed, 2),
        "precisions": precisions,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    args.out_md.write_text(format_markdown(payload), encoding="utf-8")
    print(f"[H17+H64a] Done in {elapsed:.1f}s -> {args.out_json} & {args.out_md}")


if __name__ == "__main__":
    main()
