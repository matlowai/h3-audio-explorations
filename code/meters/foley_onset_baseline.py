#!/usr/bin/env python3
"""Foley-as-baseline: the co-generated audio's onset curve, on the video clock.

ATOS paper plan item A4 (paper-atos-plan.md, interpretability-crossover
2026-08-10 A4): H3 co-generates audio, so the model already ships its own
account of where the action beats are. Before the latent jerk oracle earns a
section it has to beat that free signal. This script is the cheap-baseline
half: pure DSP on an already-rendered mp4, no GPU, no model.

THE TWO CLOCKS (this is the whole reason the script is not three lines):
  - audio latent runs a 40 Hz clock, video runs 24 fps;
  - the video latent groups frames (1,4,4,4,4), so the jerk oracle's native
    clock is neither of those - it is ~22 tokens for a 73-frame clip.
  Everything here is computed on an exact sub-multiple of 40 Hz (default
  80 Hz, 12.5 ms, sr/400 at 32 kHz) and then resampled ONTO video frames,
  and the oracle side is expanded from tokens onto the same video frames via
  the shipped _token_frame_spans. All comparisons happen in frame space.

Usage:
  foley_onset_baseline.py VIDEO.mp4 [--latent X.latent] [--json out.json]
  foley_onset_baseline.py --scene dogdock      (uses the built-in pairs)

Only stdlib + numpy/scipy + safetensors (the comfyui-cu132 venv has no
librosa and no soundfile; ffmpeg does the decode). The oracle side imports
the SHIPPED functions out of ComfyUI-MAINodes/motion.py without modifying or
registering anything, so the profile compared here is the profile the node
produces, not a re-implementation of it.
"""
import argparse
import importlib.util
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
from scipy.io import wavfile
from scipy.ndimage import median_filter, uniform_filter1d

MOTION_PY = ("/mnt/work/ai/apps/ComfyUI/custom_nodes/ComfyUI-MAINodes/"
             "motion.py")
VIDEO_DIR = "/mnt/work/ai/comfyui/output/video"
LATENT_DIR = "/mnt/work/ai/comfyui/output/oraclelab"

# Scene pairs where the SAME render is available as both an mp4 (carrying the
# co-generated audio) and a saved latent. The latents were made by the
# oraclelab_*_latent_v001.api.json workflows, which VAEEncode the decoded
# baseline mp4 - see the caveat in the report: this is a roundtrip proxy for
# the sampler latent the node actually reads in-graph.
SCENES = {
    "dogdock":     ("p5b_dogdock_baseline_00001_.mp4",     "dogdock_00001_.latent"),
    "windowcrash": ("p5b_windowcrash_baseline_00001_.mp4", "windowcrash_00001_.latent"),
    "wolflunge":   ("p5b_wolflunge_baseline_00001_.mp4",   "wolflunge_00001_.latent"),
    "harbour":     ("p5pilot_harbourpan_cheap_00001_.mp4", "harbour_00001_.latent"),
    "b63":         ("b63_0404_recovered_00001_.mp4",       "b63_00001_.latent"),
}


def load_motion():
    """Import the shipped MAINodes motion module without registering nodes."""
    spec = importlib.util.spec_from_file_location("mai_motion", MOTION_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------
# audio
# --------------------------------------------------------------------------
def probe(video):
    """(fps, n_video_frames, duration_s) from one ffprobe call."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=avg_frame_rate,nb_frames,duration",
         "-of", "json", video],
        capture_output=True, text=True, check=True).stdout
    st = json.loads(out)["streams"][0]
    num, den = (int(x) for x in st["avg_frame_rate"].split("/"))
    fps = num / max(den, 1)
    return fps, int(st.get("nb_frames", 0)), float(st.get("duration", 0.0))


def extract_audio(video, sr=None):
    """Decode the mp4's audio to mono float32. ONE ffmpeg input, -threads 4,
    nice -n 10 (house rule: an unbounded encode once starved 128 cores).

    No resampling by default: H3 emits 32 kHz and 32000 divides evenly by the
    40 Hz audio-latent clock, so the analysis grid stays exact. (The 48 kHz
    house rule is about ASSEMBLED deliverables; nothing is assembled here.)
    """
    fd, wav = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    cmd = ["nice", "-n", "10", "ffmpeg", "-y", "-v", "error", "-threads", "4",
           "-i", video, "-vn", "-ac", "1"]
    if sr:
        cmd += ["-ar", str(sr)]
    cmd += ["-c:a", "pcm_s16le", wav]
    try:
        subprocess.run(cmd, check=True, capture_output=True)
        rate, x = wavfile.read(wav)
    finally:
        os.unlink(wav)
    scale = 32768.0 if np.issubdtype(x.dtype, np.integer) else 1.0
    x = x.astype(np.float64) / scale
    if x.ndim > 1:
        x = x.mean(axis=1)
    return rate, x


def onset_strength(x, sr, hop_hz=80.0, n_fft=1024, gamma=1000.0,
                   detrend_s=0.4):
    """Log-compressed half-wave-rectified spectral flux, local-median detrended.

    hop_hz defaults to 80 Hz = exactly 2x the audio-latent clock and an exact
    divisor of 32 kHz (hop = 400 samples), so no clock is approximated on the
    audio side. Returns (times_s, flux) with flux >= 0.
    """
    hop = int(round(sr / hop_hz))
    if len(x) < n_fft:
        x = np.pad(x, (0, n_fft - len(x)))
    n_frames = 1 + (len(x) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n_frames)[:, None]
    win = np.hanning(n_fft)
    S = np.abs(np.fft.rfft(x[idx] * win, axis=1))
    S = np.log1p(gamma * S)                       # Boeck-style log compression
    d = np.diff(S, axis=0)
    flux = np.maximum(d, 0.0).sum(axis=1)
    flux = np.concatenate([[0.0], flux])          # align to window index
    k = max(3, int(round(detrend_s * hop_hz)) | 1)
    flux = np.maximum(flux - median_filter(flux, size=k, mode="nearest"), 0.0)
    # TIMESTAMPING. flux[k] compares window k with window k-1, so the change
    # it reports is localized to the samples that ENTERED window k, i.e.
    # [k*hop + n_fft - hop, k*hop + n_fft). Timestamp at that interval's
    # midpoint. Window-CENTRE timestamping (the naive choice) fires ~n_fft/2
    # early and measured a consistent -1 video frame bias on a synthetic
    # click train; this convention measures 0 frames of bias on the same test.
    times = (np.arange(n_frames) * hop + n_fft - hop / 2.0) / sr
    return times, flux


def to_video_frames(times, curve, n_frames, fps, how="max"):
    """Resample an audio-clock curve onto video frame slots.

    Frame f owns [f/fps, (f+1)/fps). max() is the default because onsets are
    impulsive: linear interpolation across a 41.7 ms video frame from a
    12.5 ms grid would smear a transient off its own frame.
    """
    out = np.zeros(n_frames)
    edges = np.arange(n_frames + 1) / fps
    slot = np.clip(np.searchsorted(edges, times, side="right") - 1,
                   0, n_frames - 1)
    for f in range(n_frames):
        v = curve[slot == f]
        if len(v):
            out[f] = v.max() if how == "max" else v.mean()
    return out


# --------------------------------------------------------------------------
# oracle side (shipped code, imported)
# --------------------------------------------------------------------------
def oracle_frame_profile(M, latent_path, n_frames, mode="value |d3| (default)"):
    """Per-VIDEO-FRAME oracle profile from a saved latent, using the shipped
    _jerk_profile and _token_frame_spans. Token t's value is held across the
    frames that token covers, which is exactly how the node's hold compiler
    reads it."""
    from safetensors.torch import load_file
    d = load_file(latent_path)
    z = d["latent_tensor"].float()
    if z.dim() == 5 and z.shape[1] != 24 and z.shape[2] == 24:
        z = z.transpose(1, 2)
    prof = np.asarray(M._jerk_profile(z, mode), dtype=np.float64)
    spans = M._token_frame_spans(len(prof))
    frame = np.zeros(n_frames)
    for t, (a, b) in enumerate(spans):
        a2, b2 = min(a, n_frames - 1), min(b, n_frames - 1)
        frame[a2:b2 + 1] = prof[t]
    if spans[-1][1] < n_frames - 1:
        frame[spans[-1][1] + 1:] = prof[-1]
    return prof, frame, spans


def profile_to_tokens(frame_curve, spans, how="max"):
    """Video-frame curve -> per-token profile, so a non-latent signal can be
    fed through the SHIPPED hold compiler unchanged."""
    n = len(frame_curve)
    out = np.zeros(len(spans))
    for t, (a, b) in enumerate(spans):
        seg = frame_curve[min(a, n - 1):min(b, n - 1) + 1]
        out[t] = (seg.max() if how == "max" else seg.mean()) if len(seg) else 0.0
    return out


# --------------------------------------------------------------------------
# stats
# --------------------------------------------------------------------------
def pearson(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def spearman(a, b):
    def rank(v):
        o = np.argsort(np.argsort(v))
        return o.astype(float)
    return pearson(rank(np.asarray(a, float)), rank(np.asarray(b, float)))


def circshift_null(a, b, n=2000, seed=0):
    """Empirical null for r under circular shifts of b. Both curves are
    strongly autocorrelated, so the textbook p-value is meaningless here."""
    rng = np.random.default_rng(seed)
    r0 = pearson(a, b)
    shifts = rng.integers(1, len(b), size=n)
    null = np.array([pearson(a, np.roll(b, int(s))) for s in shifts])
    return r0, float(null.mean()), float(null.std()), float((null >= r0).mean())


def best_lag(a, b, max_lag=6):
    """Correlation as a function of integer frame lag (b shifted by L)."""
    out = {}
    for L in range(-max_lag, max_lag + 1):
        out[L] = pearson(a, np.roll(b, L))
    L = max(out, key=lambda k: (out[k] if out[k] == out[k] else -9))
    return L, out[L], out


def pick_peaks(curve, pre=4, post=4, delta_frac=0.10, min_gap=3):
    """Boeck-style peak picking on a frame-rate curve. delta is a fraction of
    the curve's own max, so it travels across clips of different loudness."""
    c = np.asarray(curve, float)
    if c.max() <= 0:
        return []
    delta = delta_frac * c.max()
    peaks, last = [], -10 ** 9
    for i in range(len(c)):
        lo, hi = max(0, i - pre), min(len(c), i + post + 1)
        if c[i] < c[lo:hi].max() or c[i] <= 0:
            continue
        if c[i] < c[max(0, i - pre):i + 1].mean() + delta:
            continue
        if i - last < min_gap:
            if peaks and c[i] > c[peaks[-1]]:
                peaks[-1], last = i, i
            continue
        peaks.append(i)
        last = i
    return peaks


def event_agreement(pa, pb, tol=2):
    """Greedy one-to-one match of two peak lists within +-tol frames."""
    pa, pb = list(pa), list(pb)
    used, matches = set(), []
    for i in pa:
        cand = [(abs(i - j), j) for j in pb if j not in used and abs(i - j) <= tol]
        if cand:
            d, j = min(cand)
            used.add(j)
            matches.append((i, j, j - i))
    tp = len(matches)
    prec = tp / len(pa) if pa else float("nan")
    rec = tp / len(pb) if pb else float("nan")
    f1 = (2 * prec * rec / (prec + rec)) if tp else 0.0
    lags = [m[2] for m in matches]
    return dict(tp=tp, n_a=len(pa), n_b=len(pb), precision=prec, recall=rec,
                f1=f1, median_lag=float(np.median(lags)) if lags else float("nan"),
                matches=matches)


def top_q_iou(a, b, q=0.75):
    ha = np.asarray(a) >= np.quantile(a, q)
    hb = np.asarray(b) >= np.quantile(b, q)
    u = (ha | hb).sum()
    return float((ha & hb).sum() / u) if u else float("nan")


def bar(x, w=60, chars=" .:-=+*#%@"):
    x = np.asarray(x, float)
    m = x.max() if x.max() > 0 else 1.0
    xs = np.interp(np.linspace(0, len(x) - 1, w), np.arange(len(x)), x / m)
    return "".join(chars[min(len(chars) - 1, int(v * (len(chars) - 0.001)))]
                   for v in xs)


def peak_ruler(peaks, n, w=60):
    row = [" "] * w
    for p in peaks:
        row[min(w - 1, int(round(p / max(n - 1, 1) * (w - 1))))] = "^"
    return "".join(row)


# --------------------------------------------------------------------------
def analyse(video, latent=None, hop_hz=80.0, mode="value |d3| (default)",
            q=0.75, d_max=4, bridge=8, dens_win=9):
    fps, nfv, dur = probe(video)
    sr, x = extract_audio(video)
    times, flux = onset_strength(x, sr, hop_hz=hop_hz)
    n_frames = nfv or int(round(dur * fps))
    onset = to_video_frames(times, flux, n_frames, fps)
    # ONSET DENSITY: the crossover doc's actual formulation ("correlate onset
    # density against the video jerk profile over the same spans"). Raw flux is
    # impulsive and the oracle is an envelope over 3-4 frame tokens, so the
    # pointwise correlation of the two is a resolution mismatch, not a result.
    dens = uniform_filter1d(onset, size=dens_win, mode="nearest")
    res = dict(video=video, fps=fps, n_frames=n_frames, sr=sr,
               audio_s=len(x) / sr, video_s=n_frames / fps,
               hop_hz=hop_hz, hop_samples=int(round(sr / hop_hz)),
               dens_win=dens_win,
               rms_dbfs=float(20 * np.log10(max(np.sqrt((x ** 2).mean()), 1e-12))),
               peak_dbfs=float(20 * np.log10(max(np.abs(x).max(), 1e-12))),
               flux_nonzero_frac=float((onset > 0).mean()),
               onset_frames=onset.tolist(), onset_density=dens.tolist(),
               onset_peaks=pick_peaks(onset))
    if not latent:
        return res, onset, None, None

    M = load_motion()
    prof_tok, oracle, spans = oracle_frame_profile(M, latent, n_frames, mode)
    d1_tok, oracle_d1, _ = oracle_frame_profile(
        M, latent, n_frames, "value |d1| (energy baseline)")
    onset_tok = profile_to_tokens(onset, spans)

    # Oracle peaks are picked in the oracle's OWN clock (~1 token per 3.3
    # frames): a token-held curve is a staircase in frame space, and a
    # frame-space local-max test reads a plateau as no peak at all.
    o_tok_peaks = pick_peaks(prof_tok, pre=2, post=2, min_gap=2)
    ctr = [int(round((spans[t][0] + spans[t][1]) / 2)) for t in o_tok_peaks]
    o_peaks = [min(c, n_frames - 1) for c in ctr]
    r, nm, ns, p = circshift_null(onset, oracle)
    L, rL, lags = best_lag(onset, oracle)
    ev = event_agreement(res["onset_peaks"], o_peaks, tol=2)
    ev3 = event_agreement(res["onset_peaks"], o_peaks, tol=4)

    # Token domain: the resolution the compiler actually consumes.
    r_tok, nm_t, ns_t, p_tok = circshift_null(onset_tok, prof_tok)
    dens_tok = profile_to_tokens(dens, spans, how="mean")
    r_d, nmd, nsd, p_d = circshift_null(dens, oracle)
    r_dt, nmdt, nsdt, p_dt = circshift_null(dens_tok, prof_tok)
    res.update(
        pearson_dens=r_d, p_circshift_dens=p_d,
        null_mean_dens=nmd, null_std_dens=nsd,
        spearman_dens=spearman(dens, oracle),
        pearson_dens_tok=r_dt, p_circshift_dens_tok=p_dt,
        null_mean_dens_tok=nmdt, null_std_dens_tok=nsdt,
        spearman_dens_tok=spearman(dens_tok, prof_tok),
        pearson_dens_tok_d1=pearson(dens_tok, d1_tok),
        top_q_iou_dens=top_q_iou(dens, oracle, q),
        onset_density_tokens=dens_tok.tolist(),
    )
    res.update(
        onset_tokens=onset_tok.tolist(), oracle_tokens=prof_tok.tolist(),
        pearson_tok=r_tok, spearman_tok=spearman(onset_tok, prof_tok),
        null_mean_tok=nm_t, null_std_tok=ns_t, p_circshift_tok=p_tok,
        pearson_tok_d1=pearson(onset_tok, d1_tok),
        oracle_tok_peaks=o_tok_peaks,
    )

    # Same compiler, two signals: what the ablation table actually needs.
    hj = M._profile_to_plan(prof_tok.copy(), n_frames, q, d_max, True, bridge)[0]
    ho = M._profile_to_plan(onset_tok.copy(), n_frames, q, d_max, True, bridge)[0]
    hj, ho = np.array(hj), np.array(ho)
    held_j, held_o = hj > 1, ho > 1
    res.update(
        latent=latent, t_lat=len(prof_tok), profile_mode=mode,
        oracle_frames=oracle.tolist(), oracle_peaks=o_peaks,
        pearson=r, spearman=spearman(onset, oracle),
        null_mean=nm, null_std=ns, p_circshift=p,
        pearson_d1=pearson(onset, oracle_d1),
        corr_d3_d1=pearson(oracle, oracle_d1),
        best_lag=L, r_at_best_lag=rL, lag_curve={str(k): v for k, v in lags.items()},
        top_q_iou=top_q_iou(onset, oracle, q),
        events_tol2=ev, events_tol3=ev3,
        holds_jerk_sum=int(hj.sum()), holds_onset_sum=int(ho.sum()),
        holds_iou=float((held_j & held_o).sum() / max((held_j | held_o).sum(), 1)),
        holds_corr=pearson(hj, ho),
        holds_jerk=hj.tolist(), holds_onset=ho.tolist(),
    )
    return res, onset, oracle, (hj, ho)


def selftest(fps=24.0, sr=32000, n_frames=73, seed=0):
    """Ground-truth check of the detector: a synthetic click train at KNOWN
    video frames must come back at those frames. This is the only thing in
    here with an answer key, so run it before believing any clip number."""
    truth = [5, 12, 31, 44, 60]
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 0.002, int(sr * n_frames / fps))
    env = np.exp(-np.arange(1600) / 120.0)
    tone = np.sin(2 * np.pi * np.linspace(0, 1600 / sr, 1600) * 900)
    for f in truth:
        s = int(round(f / fps * sr))
        x[s:s + 1600] += 0.5 * env * tone
    t, fl = onset_strength(x, sr)
    o = to_video_frames(t, fl, n_frames, fps)
    pk = pick_peaks(o)
    err = [min(abs(p - q) for q in truth) for p in pk]
    print(f"   truth    {truth}\n   detected {pk}\n   |err| frames {err}")
    print(f"   {bar(o)}")
    ok = pk == truth
    print("   SELFTEST " + ("PASS" if ok else "FAIL"))
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", nargs="?", help="rendered mp4 (absolute path)")
    ap.add_argument("--scene", help="built-in pair: " + ", ".join(SCENES))
    ap.add_argument("--latent", help="saved .latent for the same render")
    ap.add_argument("--hop-hz", type=float, default=80.0)
    ap.add_argument("--mode", default="value |d3| (default)")
    ap.add_argument("--q", type=float, default=0.75)
    ap.add_argument("--d-max", type=int, default=4)
    ap.add_argument("--json", help="write the full record here")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--selftest", action="store_true",
                    help="synthetic click train with a known answer key")
    a = ap.parse_args()

    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if a.scene:
        v, l = SCENES[a.scene]
        a.video = a.video or os.path.join(VIDEO_DIR, v)
        a.latent = a.latent or os.path.join(LATENT_DIR, l)
    if not a.video:
        ap.error("need a video or --scene")

    res, onset, oracle, holds = analyse(a.video, a.latent, a.hop_hz, a.mode,
                                        a.q, a.d_max)
    if not a.quiet:
        n = res["n_frames"]
        print(f"\n== {os.path.basename(res['video'])}")
        print(f"   {n} frames @ {res['fps']:.3f} fps = {res['video_s']:.3f} s video, "
              f"{res['audio_s']:.3f} s audio @ {res['sr']} Hz "
              f"(drift {1000*(res['audio_s']-res['video_s']):+.1f} ms); "
              f"onset grid {res['hop_hz']:g} Hz (hop {res['hop_samples']} samples)")
        print(f"   audio rms {res['rms_dbfs']:.1f} dBFS, peak {res['peak_dbfs']:.1f} dBFS, "
              f"{100*res['flux_nonzero_frac']:.0f}% of frames carry flux")
        print(f"   onset   {bar(onset)}")
        print(f"           {peak_ruler(res['onset_peaks'], n)}  peaks {res['onset_peaks']}")
        print(f"   density {bar(res['onset_density'])}   (boxcar {res['dens_win']} frames)")
        if oracle is not None:
            print(f"   oracle  {bar(oracle)}")
            print(f"           {peak_ruler(res['oracle_peaks'], n)}  peaks {res['oracle_peaks']}")
            print(f"   t_lat={res['t_lat']}  frame-domain r={res['pearson']:+.3f} "
                  f"(null {res['null_mean']:+.3f}+-{res['null_std']:.3f}, "
                  f"p_shift={res['p_circshift']:.3f})  rho={res['spearman']:+.3f}  "
                  f"IoU(top {int(a.q*100)}%)={res['top_q_iou']:.2f}")
            print(f"   token-domain r={res['pearson_tok']:+.3f} "
                  f"(null {res['null_mean_tok']:+.3f}+-{res['null_std_tok']:.3f}, "
                  f"p_shift={res['p_circshift_tok']:.3f})  rho={res['spearman_tok']:+.3f}  "
                  f"r(onset,|d1|)={res['pearson_tok_d1']:+.3f}  "
                  f"r(|d3|,|d1|)frame={res['corr_d3_d1']:+.3f}")
            print(f"   DENSITY vs oracle: frame r={res['pearson_dens']:+.3f} "
                  f"(null {res['null_mean_dens']:+.3f}+-{res['null_std_dens']:.3f}, "
                  f"p_shift={res['p_circshift_dens']:.3f})  "
                  f"token r={res['pearson_dens_tok']:+.3f} "
                  f"(p_shift={res['p_circshift_dens_tok']:.3f})  "
                  f"rho_tok={res['spearman_dens_tok']:+.3f}  "
                  f"IoU(top {int(a.q*100)}%)={res['top_q_iou_dens']:.2f}  "
                  f"r(dens,|d1|)tok={res['pearson_dens_tok_d1']:+.3f}")
            print(f"   best lag {res['best_lag']:+d} frames (r={res['r_at_best_lag']:+.3f}); "
                  f"events F1={res['events_tol2']['f1']:.2f} @±2f "
                  f"({res['events_tol2']['tp']}/{res['events_tol2']['n_a']} onset peaks matched), "
                  f"F1={res['events_tol3']['f1']:.2f} @±4f")
            print(f"   same compiler: jerk holds {res['holds_jerk_sum']} frames, "
                  f"onset holds {res['holds_onset_sum']}, held-frame IoU "
                  f"{res['holds_iou']:.2f}, r(holds)={res['holds_corr']:+.3f}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1)
        print(f"   wrote {a.json}")


if __name__ == "__main__":
    main()
