#!/usr/bin/env python3
"""audio_meter_v2.py — Scientifically calibrated mastering + perceptual audio quality meter.

Fixes every flaw found in the Dec 2 peer review:
  1. Scores lossless pre-AAC stereo float32 WAV/FLAC directly (never AAC 128k MP4 when WAV is present).
  2. Loudness-normalizes to -23.0 LUFS (ITU-R BS.1770) before all spectral/perceptual scoring.
  3. Preserves native stereo (band-wise L/R phase coherence + Mid/Side balance).
  4. Replaces broken argmax HNR / quantized F0 / mislabeled thd_purity with:
       - Meta Audiobox Aesthetics (PQ, CE, PC, CU) via direct tensor feeding
       - Praat (parselmouth) Boersma HNR + sub-cent parabolic F0 jitter
       - Real IEEE THD% (strictly gated on tone_snr_db >= 10 dB; None otherwise)
       - Properly named harmonicity_ratio
       - Diffusion-distillation specific signatures: 4-16 Hz modulation spectrum,
         inter-bin phase-locking (metallic comb ring), 2-5 kHz harshness, 6-16 kHz fizz,
         95% bandwidth rolloff, PSR transient punch, and discontinuity/click index.
  5. Built-in Gate 1 synthetic perturbation sanity suite (`--gate1`) that MUST pass 100%.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import librosa
import numpy as np
import parselmouth
import pyloudnorm as pyln
import scipy.signal as spsig
import soundfile as sf

_AB_PRED = None


def _get_audiobox():
    global _AB_PRED
    if _AB_PRED is None:
        from audiobox_aesthetics.infer import initialize_predictor
        _AB_PRED = initialize_predictor()
    return _AB_PRED


def load_stereo_f32(path: Path, target_sr: int = 48000) -> tuple[np.ndarray, int]:
    """Load lossless WAV/FLAC directly via soundfile, falling back to ffmpeg PCM for MP4."""
    path = Path(path)
    if path.suffix.lower() in (".wav", ".flac", ".aiff", ".ogg"):
        y, sr = sf.read(str(path), dtype="float32", always_2d=True)
        if y.shape[1] == 1:
            y = np.repeat(y, 2, axis=1)
        elif y.shape[1] > 2:
            y = y[:, :2]
        if sr != target_sr:
            y = np.stack([librosa.resample(y[:, c], orig_sr=sr, target_sr=target_sr) for c in range(2)], axis=1)
            sr = target_sr
        return y.astype(np.float32), sr

    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", str(path),
        "-f", "f32le", "-acodec", "pcm_f32le", "-ac", "2", "-ar", str(target_sr), "-",
    ])
    if not raw:
        return np.zeros((target_sr, 2), dtype=np.float32), target_sr
    return np.frombuffer(raw, dtype=np.float32).reshape(-1, 2).copy(), target_sr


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
    """True IEEE THD% = 100 * sqrt(sum_{k=2..8} P_k / P_1), strictly gated on ToneSNR >= 10 dB."""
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
    # Check stability across 4 sub-windows so melodies/chords don't masquerade as steady tones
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


def score_audio_v2(path: Path, *, use_neural: bool = True, target_lufs: float = -23.0) -> dict:
    y_raw, sr = load_stereo_f32(path, target_sr=48000)
    # 1. Pre-normalization loudness & mastering dynamics (ITU-R BS.1770)
    meter = pyln.Meter(sr)
    if len(y_raw) < int(0.5 * sr):
        y_raw = np.pad(y_raw, ((0, int(0.5 * sr) - len(y_raw)), (0, 0)))
    try:
        lufs = float(meter.integrated_loudness(y_raw))
        if not math.isfinite(lufs) or lufs < -70.0:
            lufs = -70.0
    except Exception:
        lufs = -70.0

    # 4x oversampled true peak
    y_up = spsig.resample_poly(y_raw, 4, 1, axis=0)
    tp_lin = float(np.max(np.abs(y_up)) + 1e-9)
    true_peak_dbtp = 20.0 * math.log10(tp_lin)
    clip_frac = float(np.mean(np.abs(y_raw) >= 0.995))

    # Loudness-normalize to target_lufs (-23 LUFS) so EVERY downstream metric is gain-invariant
    if lufs > -65.0:
        y = pyln.normalize.loudness(y_raw, lufs, target_lufs).astype(np.float32)
    else:
        y = y_raw.copy()
    # Prevent post-norm clipping on extreme crest signals
    peak_after = float(np.max(np.abs(y)))
    if peak_after > 0.99:
        y = (y * (0.99 / peak_after)).astype(np.float32)

    l_ch, r_ch = y[:, 0], y[:, 1]
    mono = 0.5 * (l_ch + r_ch)
    side = 0.5 * (l_ch - r_ch)

    # Short-term PSR (Peak-to-Short-Term-RMS in 3s windows) & Crest Factor
    win_st = min(len(mono), int(1.0 * sr))
    rms_all = float(np.sqrt(np.mean(mono * mono) + 1e-12))
    crest_db = 20.0 * math.log10((float(np.max(np.abs(mono))) + 1e-9) / rms_all)
    st_rms = []
    hop_st = max(1, win_st // 4)
    for i in range(0, max(1, len(mono) - win_st + 1), hop_st):
        seg = mono[i : i + win_st]
        st_rms.append(float(np.sqrt(np.mean(seg * seg) + 1e-12)))
    st_ref = float(np.percentile(st_rms, 90)) if st_rms else rms_all
    psr_db = 20.0 * math.log10((float(np.max(np.abs(mono))) + 1e-9) / max(st_ref, 1e-9))

    # 2. Stereo Phase Coherence & Mid/Side Width
    corr_low = _band_corr(l_ch, r_ch, sr, 0.0, 200.0)
    corr_mid = _band_corr(l_ch, r_ch, sr, 200.0, 4000.0)
    corr_high = _band_corr(l_ch, r_ch, sr, 4000.0, 16000.0)
    side_mid_db = 10.0 * math.log10((float(np.mean(side * side)) + 1e-12) / (float(np.mean(mono * mono)) + 1e-12))

    # 3. Praat (parselmouth) HNR + Sub-Cent Parabolic F0 & Jitter (fixes 1102.5 Hz & 17c bugs!)
    snd = parselmouth.Sound(mono.astype(np.float64), sampling_frequency=float(sr))
    harm = snd.to_harmonicity_cc(time_step=0.01, minimum_pitch=60.0, silence_threshold=0.05, periods_per_window=4.5)
    h_vals = harm.values[0]
    h_valid = h_vals[h_vals > -100.0]
    praat_hnr_db = float(np.median(h_valid)) if len(h_valid) > 0 else 0.0

    pitch = snd.to_pitch_cc(time_step=0.01, pitch_floor=60.0, pitch_ceiling=1400.0)
    f0_vals = pitch.selected_array["frequency"]
    voiced_f0 = f0_vals[f0_vals > 0.0]
    if len(voiced_f0) > 3:
        cents_step = np.abs(1200.0 * np.log2(voiced_f0[1:] / voiced_f0[:-1]))
        cents_step = cents_step[cents_step < 250.0]
        f0_jit_cents = float(np.median(cents_step)) if len(cents_step) > 0 else 0.0
        f0_med_hz = float(np.median(voiced_f0))
    else:
        f0_jit_cents = 0.0
        f0_med_hz = 0.0

    # 4. STFT Spectral, Harshness, Fizz, Bandwidth, Modulation Spectrum, Phase Coherence, Discontinuity
    n_fft, hop = 2048, 512
    Z = librosa.stft(mono, n_fft=n_fft, hop_length=hop, window="hann")
    mag = np.abs(Z)
    pwr = mag * mag
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

    # Frame energy gating (-35 dB below median active frame)
    fr_e = pwr.sum(axis=0)
    e_thr = max(float(np.percentile(fr_e, 90)) * 1e-3, 1e-12)
    act = fr_e > e_thr
    pwr_a = pwr[:, act] if np.any(act) else pwr
    mag_a = mag[:, act] if np.any(act) else mag
    Z_a = Z[:, act] if np.any(act) else Z

    core_m = (freqs >= 200.0) & (freqs <= 2000.0)
    harsh_m = (freqs >= 2000.0) & (freqs <= 5000.0)
    fizz_m = (freqs >= 6000.0) & (freqs <= 16000.0)
    inb_m = (freqs >= 60.0) & (freqs <= 16000.0)

    core_e = pwr_a[core_m].sum(axis=0) + 1e-12
    harsh_2_5k_db = float(np.median(10.0 * np.log10((pwr_a[harsh_m].sum(axis=0) + 1e-12) / core_e)))
    fizz_6_16k_db = float(np.median(10.0 * np.log10((pwr_a[fizz_m].sum(axis=0) + 1e-12) / core_e)))

    # 95% cumulative spectral bandwidth rolloff (Hz)
    mean_spec = pwr_a.mean(axis=1)
    csum = np.cumsum(mean_spec)
    bw95_idx = int(np.searchsorted(csum, 0.95 * csum[-1])) if csum[-1] > 0 else 0
    bw_rolloff95_hz = float(freqs[min(bw95_idx, len(freqs) - 1)])

    # Spectral flatness (Wiener entropy, dB) in 200..12k Hz
    sf_band = pwr_a[(freqs >= 200.0) & (freqs <= 12000.0)] + 1e-12
    geo = np.exp(np.mean(np.log(sf_band), axis=0))
    ari = np.mean(sf_band, axis=0)
    spec_flatness_db = float(np.median(10.0 * np.log10(geo / ari)))

    # Harmonicity ratio (properly named!) using Praat's true sub-bin F0 on voiced frames
    harm_ratios = []
    if len(f0_vals) > 0:
        times_stft = librosa.frames_to_time(np.arange(pwr.shape[1]), sr=sr, hop_length=hop)
        df = sr / float(n_fft)
        for fi, t_s in enumerate(times_stft):
            if not act[fi]:
                continue
            f0_t = float(pitch.get_value_at_time(float(t_s)))
            if not math.isfinite(f0_t) or f0_t < 60.0:
                continue
            tot_e = float(pwr[inb_m, fi].sum() + 1e-12)
            he = 0.0
            for k in range(1, 9):
                fk = k * f0_t
                if fk > 12000.0:
                    break
                b = int(round(fk / df))
                he += float(pwr[max(0, b - 1) : min(len(freqs), b + 2), fi].sum())
            harm_ratios.append(min(1.0, he / tot_e))
    harmonicity = float(np.median(harm_ratios)) if harm_ratios else 0.0

    # Temporal Modulation Spectrum (4-16 Hz envelope energy across 32 log-mel bands)
    mel = librosa.feature.melspectrogram(S=pwr, sr=sr, n_mels=32, fmin=80.0, fmax=14000.0)
    log_mel = np.log1p(mel * 100.0)
    fps_stft = sr / float(hop)  # ~93.75 Hz
    if log_mel.shape[1] >= 32:
        lm_dc = log_mel - log_mel.mean(axis=1, keepdims=True)
        mod_spec = np.abs(np.fft.rfft(lm_dc, axis=1)) ** 2
        mod_f = np.fft.rfftfreq(lm_dc.shape[1], d=1.0 / fps_stft)
        m_4_16 = float(mod_spec[:, (mod_f >= 4.0) & (mod_f <= 16.0)].sum())
        m_all = float(mod_spec[:, (mod_f >= 0.5) & (mod_f <= 35.0)].sum() + 1e-12)
        mod_4_16_ratio = m_4_16 / m_all
    else:
        mod_4_16_ratio = 0.0

    # Inter-bin phase coherence / comb-ringing detector (2-12 kHz adjacent-bin phase diff variance)
    hf_idx = (freqs >= 2000.0) & (freqs <= 12000.0)
    ph = np.angle(Z_a[hf_idx])
    if ph.shape[0] > 4 and ph.shape[1] > 2:
        # Circular resultant length across frequency bins of group delay (dphi/df);
        # periodic comb filtering creates strong periodicity in |Z| and clustered group delay
        dphi_f = np.diff(ph, axis=0)
        # Complex coherence across time for each bin's group delay
        phase_lock_hf = float(np.mean(np.abs(np.mean(np.exp(1j * dphi_f), axis=1))))
    else:
        phase_lock_hf = 0.0

    # Comb-filter spectral ripple detector in 1-10 kHz (normalized high-freq log-magnitude cepstrum
    # with ALL pitch harmonics 1..6 notched out so clean voiced harmonics never false-trigger)
    comb_band = (freqs >= 1000.0) & (freqs <= 10000.0)
    log_mag_cb = np.log(mag_a[comb_band] + 1e-7)
    log_mag_cb = log_mag_cb - log_mag_cb.mean(axis=0, keepdims=True)
    cep_cb = np.abs(np.fft.rfft(log_mag_cb, axis=0))
    span_hz = float(freqs[comb_band][-1] - freqs[comb_band][0])
    # Delay range 1.0..10.0 ms -> cepstral bins = delay_s * span_hz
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

    # Discontinuity / click / stutter detector (max 2nd-diff outlier ratio catches even a single click!)
    d2 = np.abs(np.diff(mono, n=2))
    p95_d2 = float(np.percentile(d2, 95) + 1e-8)
    click_spike_ratio = float(np.max(d2) / p95_d2)

    # Real IEEE THD% (strictly gated on ToneSNR >= 10 dB)
    real_thd_pct, tone_f0_hz, tone_snr_db = _measure_real_thd(mono, sr)

    # 5. Layer A — Meta Audiobox Aesthetics (PQ, CE, PC, CU) via direct tensor dict
    ab_scores = {"ab_pq": None, "ab_ce": None, "ab_pc": None, "ab_cu": None}
    if use_neural:
        try:
            import torch
            pred = _get_audiobox()
            wav_t = torch.from_numpy(y.T.copy())  # [2, T]
            out = pred.forward([{"path": wav_t, "sample_rate": sr}])[0]
            ab_scores = {
                "ab_pq": round(float(out["PQ"]), 4),
                "ab_ce": round(float(out["CE"]), 4),
                "ab_pc": round(float(out["PC"]), 4),
                "ab_cu": round(float(out["CU"]), 4),
            }
        except Exception as exc:
            ab_scores["ab_err"] = str(exc)

    return {
        **ab_scores,
        "lufs_raw": round(lufs, 2),
        "true_peak_dbtp": round(true_peak_dbtp, 2),
        "clip_frac": round(clip_frac, 6),
        "psr_db": round(psr_db, 2),
        "crest_db": round(crest_db, 2),
        "stereo_corr_low": round(corr_low, 4),
        "stereo_corr_mid": round(corr_mid, 4),
        "stereo_corr_high": round(corr_high, 4),
        "side_mid_db": round(side_mid_db, 2),
        "praat_hnr_db": round(praat_hnr_db, 2),
        "harmonicity": round(harmonicity, 4),
        "f0_med_hz": round(f0_med_hz, 1),
        "f0_jit_cents": round(f0_jit_cents, 2),
        "real_thd_pct": real_thd_pct,
        "tone_f0_hz": tone_f0_hz,
        "tone_snr_db": tone_snr_db,
        "harsh_2_5k_db": round(harsh_2_5k_db, 2),
        "fizz_6_16k_db": round(fizz_6_16k_db, 2),
        "bw_rolloff95_hz": round(bw_rolloff95_hz, 1),
        "spec_flatness_db": round(spec_flatness_db, 2),
        "mod_4_16_ratio": round(mod_4_16_ratio, 4),
        "phase_lock_hf": round(phase_lock_hf, 4),
        "comb_peak": round(comb_peak, 4),
        "click_spike_ratio": round(click_spike_ratio, 2),
    }


def run_gate1_synthetic_sanity(use_neural: bool = True) -> bool:
    """Gate 1: Verify every axis responds monotonically to known synthetic degradations
    and stays invariant to pitch & gain. Fails loudly if any check breaks!
    """
    import tempfile
    sr = 48000
    dur = 3.0
    t = np.linspace(0, dur, int(sr * dur), endpoint=False, dtype=np.float64)
    rng = np.random.default_rng(42)

    def _save_and_score(td: Path, name: str, stereo: np.ndarray) -> dict:
        p = td / f"{name}.wav"
        sf.write(p, stereo.astype(np.float32), sr, subtype="FLOAT")
        return score_audio_v2(p, use_neural=use_neural)

    def _st(mono: np.ndarray) -> np.ndarray:
        return np.stack([mono, mono], axis=1)

    with tempfile.TemporaryDirectory() as td_s:
        td = Path(td_s)
        # 1. Pure sines across pitch (100, 440, 1000 Hz) + gain invariance (-20 dB vs -3 dB)
        s100 = _save_and_score(td, "sine_100", _st(0.25 * np.sin(2 * np.pi * 100.0 * t)))
        s440 = _save_and_score(td, "sine_440", _st(0.25 * np.sin(2 * np.pi * 440.0 * t)))
        s440_quiet = _save_and_score(td, "sine_440_quiet", _st(0.03 * np.sin(2 * np.pi * 440.0 * t)))
        s1000 = _save_and_score(td, "sine_1000", _st(0.25 * np.sin(2 * np.pi * 1000.0 * t)))

        # 2. Distortion ladder: 0% THD -> 22% THD -> 48% THD square wave
        d22 = _save_and_score(td, "thd_22", _st(0.25 * (np.sin(2*np.pi*440*t) + 0.2*np.sin(2*np.pi*880*t) + 0.1*np.sin(2*np.pi*1320*t))))
        dsq = _save_and_score(td, "thd_square", _st(0.25 * np.sign(np.sin(2 * np.pi * 440.0 * t))))

        # 3. Rich voice-like harmonic series + vibrato (20c) + noise ladder (clean / 20dB / 8dB) + low-pass + comb + phase flip + clicks
        vib_f = 220.0 * (2.0 ** ((20.0 * np.sin(2 * np.pi * 5.5 * t)) / 1200.0))
        vib_ph = 2 * np.pi * np.cumsum(vib_f) / sr
        env = 0.5 + 0.5 * np.sin(2 * np.pi * 6.0 * t)  # 6 Hz syllable envelope
        voice_clean = np.zeros_like(t)
        for k in range(1, 20):
            voice_clean += (1.0 / (k ** 1.1)) * np.sin(k * vib_ph)
        voice_clean = 0.2 * env * voice_clean / np.max(np.abs(voice_clean))

        v_clean = _save_and_score(td, "voice_clean", _st(voice_clean))
        noise = rng.standard_normal(len(t))
        noise = noise / np.sqrt(np.mean(noise ** 2)) * np.sqrt(np.mean(voice_clean ** 2))
        v_n20 = _save_and_score(td, "voice_snr20", _st(voice_clean + 0.1 * noise))
        v_n8 = _save_and_score(td, "voice_snr8", _st(voice_clean + 0.4 * noise))

        # Low-pass 2.5 kHz bandwidth collapse
        sos_lp = spsig.butter(6, 2500.0 / (0.5 * sr), btype="low", output="sos")
        v_lp = _save_and_score(td, "voice_lp2500", _st(spsig.sosfiltfilt(sos_lp, voice_clean)))

        # Metallic comb filter on realistic voiced+breath signal (delay 3.2 ms)
        breath = rng.standard_normal(len(t))
        breath = 0.025 * breath / np.sqrt(np.mean(breath ** 2)) * np.sqrt(np.mean(voice_clean ** 2))
        v_nat = voice_clean + breath
        v_nat_sc = _save_and_score(td, "voice_natural", _st(v_nat))
        d_s = int(0.0032 * sr)
        comb_sig = v_nat.copy()
        comb_sig[d_s:] += 0.80 * v_nat[:-d_s]
        v_comb = _save_and_score(td, "voice_comb", _st(comb_sig))

        # Stereo phase inversion (hollow mono cancellation)
        v_inv = _save_and_score(td, "voice_phase_inv", np.stack([voice_clean, -voice_clean], axis=1))

        # Micro-click / discontinuity glitches
        click_sig = voice_clean.copy()
        for idx in range(5000, len(click_sig), 12000):
            click_sig[idx] += 0.65
        v_click = _save_and_score(td, "voice_click", _st(click_sig))

        checks = [
            ("Gain invariance (440Hz quiet vs loud HNR)", abs(s440["praat_hnr_db"] - s440_quiet["praat_hnr_db"]) < 0.2,
             f"{s440['praat_hnr_db']} vs {s440_quiet['praat_hnr_db']}"),
            ("Pitch accuracy 100 Hz (no 1102.5 Hz edge bug!)", abs(s100["f0_med_hz"] - 100.0) < 1.0,
             f"f0={s100['f0_med_hz']} Hz, hnr={s100['praat_hnr_db']} dB"),
            ("Pitch accuracy 1000 Hz", abs(s1000["f0_med_hz"] - 1000.0) < 2.0,
             f"f0={s1000['f0_med_hz']} Hz"),
            ("Real THD monotonic: 0% < ~22% < ~48% square",
             (s440["real_thd_pct"] is not None and d22["real_thd_pct"] is not None and dsq["real_thd_pct"] is not None
              and s440["real_thd_pct"] < 2.0 and 18.0 < d22["real_thd_pct"] < 26.0 and dsq["real_thd_pct"] > 40.0),
             f"sine={s440['real_thd_pct']}%, d22={d22['real_thd_pct']}%, sq={dsq['real_thd_pct']}%"),
            ("Sub-cent F0 detects 20c vibrato (> 2c, not 0.0c!)", v_clean["f0_jit_cents"] > 2.0,
             f"vib_jit={v_clean['f0_jit_cents']}c"),
            ("Noise ladder HNR monotonic (clean > SNR20 > SNR8)",
             v_clean["praat_hnr_db"] > v_n20["praat_hnr_db"] > v_n8["praat_hnr_db"],
             f"{v_clean['praat_hnr_db']} > {v_n20['praat_hnr_db']} > {v_n8['praat_hnr_db']}"),
            ("Noise ladder Audiobox PQ monotonic (clean > SNR8)",
             (not use_neural) or (v_clean["ab_pq"] is not None and v_clean["ab_pq"] > v_n8["ab_pq"]),
             f"PQ: clean={v_clean.get('ab_pq')}, snr20={v_n20.get('ab_pq')}, snr8={v_n8.get('ab_pq')}"),
            ("Low-pass collapses 95% bandwidth rolloff", v_lp["bw_rolloff95_hz"] < v_clean["bw_rolloff95_hz"] * 0.85,
             f"lp={v_lp['bw_rolloff95_hz']} Hz vs clean={v_clean['bw_rolloff95_hz']} Hz"),
            ("Comb filter raises cepstral comb_peak", v_comb["comb_peak"] > v_nat_sc["comb_peak"] * 1.3,
             f"comb={v_comb['comb_peak']} vs natural={v_nat_sc['comb_peak']}"),
            ("Stereo phase inversion caught (corr_mid < -0.9)", v_inv["stereo_corr_mid"] < -0.9 and v_clean["stereo_corr_mid"] > 0.9,
             f"inv={v_inv['stereo_corr_mid']} vs clean={v_clean['stereo_corr_mid']}"),
            ("Clicks caught by click_spike_ratio", v_click["click_spike_ratio"] > v_clean["click_spike_ratio"] * 2.0,
             f"click={v_click['click_spike_ratio']} vs clean={v_clean['click_spike_ratio']}"),
        ]

        all_ok = True
        print("=== GATE 1: SYNTHETIC PERTURBATION SANITY SUITE ===")
        for label, ok, detail in checks:
            tag = "PASS" if ok else "FAIL"
            print(f"  [{tag}] {label}: {detail}")
            if not ok:
                all_ok = False
        return all_ok


if __name__ == "__main__":
    if "--gate1" in sys.argv:
        ok = run_gate1_synthetic_sanity(use_neural="--no-neural" not in sys.argv)
        sys.exit(0 if ok else 1)
    if len(sys.argv) > 1:
        print(json.dumps(score_audio_v2(Path(sys.argv[1])), indent=2))
