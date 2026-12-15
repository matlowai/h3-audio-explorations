"""Drift meter for chained audio generation.

Two instruments, both pure numpy, both GPU-free.

1. seam(): given the previous clip's tail and the next clip's head, which
   are supposed to cover the SAME span of time, decide whether the second
   is genuinely phase-locked to the first, is locked but sliding, or is
   merely an imitation that happens to sound similar.

2. chain(): given every chunk of a long run in order, measure how far
   each has moved from the first one. High-frequency energy ratio is the
   headline feature, because losing high-frequency detail over long
   chains is the specific degradation the field reports describe.
"""
from __future__ import annotations

import subprocess

import numpy as np

__all__ = ["load_mono", "seam", "chain", "SeamReport", "breath_events"]


# ---------------------------------------------------------------- loading

def load_mono(path: str, sr: int = 32000) -> np.ndarray:
    """Decode any audio/video file to mono float32 at `sr` via ffmpeg."""
    out = subprocess.run(
        ["nice", "-n", "15", "ffmpeg", "-v", "error", "-threads", "2",
         "-i", path, "-vn", "-ac", "1", "-ar", str(sr),
         "-f", "f32le", "pipe:1"],
        capture_output=True, check=True).stdout
    return np.frombuffer(out, np.float32).copy()


# ------------------------------------------------------------------ seam

class SeamReport(dict):
    """dict with a readable one-liner."""

    def __str__(self) -> str:
        return (f"{self['diagnosis']}: mean corr {self['mean_corr']:.3f}, "
                f"total lag {self['total_lag_ms']:+.2f} ms, "
                f"residual {self['residual_rms_ms']:.2f} ms "
                f"({self['windows_used']}/{self['windows_total']} windows)")


def _ncc(win: np.ndarray, ref: np.ndarray, start: int,
         lags: np.ndarray) -> np.ndarray:
    """Normalised cross-correlation of `win` against `ref` at each lag.

    Mean removed from both sides and energy normalised per shifted
    segment, so the score is amplitude-blind and cannot be won by a loud
    passage.
    """
    n = len(win)
    w = win - win.mean()
    wn = float(np.linalg.norm(w)) + 1e-12
    out = np.full(len(lags), -np.inf)
    for k, lag in enumerate(lags):
        a = start + int(lag)
        if a < 0 or a + n > len(ref):
            continue
        seg = ref[a:a + n]
        seg = seg - seg.mean()
        sn = float(np.linalg.norm(seg)) + 1e-12
        out[k] = float(np.dot(w, seg) / (wn * sn))
    return out


def _tracked_peak(corr: np.ndarray, lags: np.ndarray,
                  prev: float | None, rel: float = 0.9):
    """Pick a local maximum within `rel` of the best, preferring the one
    nearest the previous window's lag.

    Taking the global argmax is wrong on anything periodic: a repeating
    bassline gives equally good matches one period apart, and the chosen
    lag then hops between them and destroys the trend fit. Continuity of
    the lag track is the tie-breaker.
    """
    finite = np.isfinite(corr)
    if not finite.any():
        return None, -1.0
    peak = float(corr[finite].max())
    cand = [i for i in range(1, len(corr) - 1)
            if finite[i] and corr[i] >= corr[i - 1] and corr[i] >= corr[i + 1]
            and corr[i] >= rel * peak]
    if not cand:
        cand = [int(np.nanargmax(np.where(finite, corr, -np.inf)))]
    if prev is None:
        i = max(cand, key=lambda k: corr[k])
    else:
        i = min(cand, key=lambda k: abs(float(lags[k]) - prev))
    return float(lags[i]), float(corr[i])


def seam(reference: np.ndarray, test: np.ndarray, sr: int = 32000,
         win_ms: float = 40.0, hop_ms: float = 10.0, search_ms: float = 8.0,
         min_corr: float = 0.6, lock_ms: float = 2.0,
         confident_corr: float = 0.75) -> SeamReport:
    """Compare two signals that should cover the same span of time.

    Returns a SeamReport with a three-way `diagnosis`:
      "locked"    - phase-matched and staying matched. Do not post-process
                    this join; normalising or crossfading it destroys the
                    match the model worked to produce.
      "drift"     - phase-matched but sliding at a steady rate. The slope
                    is the accumulating error; worth fixing at the source
                    rather than masking with a crossfade.
      "imitation" - not a continuation at all. The second signal sounds
                    like the first without continuing it. No window
                    length or crossfade fixes this.
    """
    win = max(8, int(round(win_ms * sr / 1000.0)))
    hop = max(1, int(round(hop_ms * sr / 1000.0)))
    search = max(1, int(round(search_ms * sr / 1000.0)))
    lags = np.arange(-search, search + 1)

    n = min(len(reference), len(test))
    lag_track, corr_track, idx = [], [], []
    prev = None
    j = 0
    while j * hop + win <= n:
        t = j * hop
        c = _ncc(test[t:t + win], reference, t, lags)
        lag, corr = _tracked_peak(c, lags, prev)
        if lag is not None:
            prev = lag
            lag_track.append(lag)
            corr_track.append(corr)
            idx.append(j)
        j += 1

    total = len(lag_track)
    if total < 3:
        return SeamReport(diagnosis="imitation", mean_corr=0.0,
                          total_lag_ms=0.0, residual_rms_ms=float("inf"),
                          windows_used=0, windows_total=total,
                          slope_ms_per_s=0.0)

    lag_track = np.array(lag_track, float)
    corr_track = np.array(corr_track, float)
    idx = np.array(idx, float)

    # keep only windows that matched at all, and that did not hit the
    # edge of the search band (a pinned lag means the true lag is outside)
    keep = (corr_track > min_corr) & (np.abs(lag_track) < search - 0.5)
    used = int(keep.sum())
    if used < 3:
        return SeamReport(diagnosis="imitation",
                          mean_corr=float(corr_track.mean()),
                          total_lag_ms=0.0, residual_rms_ms=float("inf"),
                          windows_used=used, windows_total=total,
                          slope_ms_per_s=0.0)

    x, y = idx[keep], lag_track[keep]
    a, b = np.polyfit(x, y, 1)                     # samples per window
    resid = y - (a * x + b)
    resid_ms = float(np.sqrt((resid ** 2).mean())) * 1000.0 / sr
    total_ms = float(a * (x[-1] - x[0])) * 1000.0 / sr
    slope_ms_per_s = float(a) * (1000.0 / sr) / (hop_ms / 1000.0)
    mean_corr = float(corr_track[keep].mean())

    if mean_corr > confident_corr and resid_ms < lock_ms:
        diagnosis = "drift" if abs(total_ms) > lock_ms else "locked"
    else:
        diagnosis = "imitation"

    return SeamReport(diagnosis=diagnosis, mean_corr=mean_corr,
                      total_lag_ms=total_ms, residual_rms_ms=resid_ms,
                      windows_used=used, windows_total=total,
                      slope_ms_per_s=slope_ms_per_s)


# ----------------------------------------------------------------- chain

def _features(x: np.ndarray, sr: int, hf_hz: float = 4000.0) -> dict:
    if len(x) < 64:
        return {"rms_db": -120.0, "centroid_hz": 0.0, "hf_ratio": 0.0}
    n = 1 << int(np.ceil(np.log2(min(len(x), 1 << 16))))
    seg = x[:n] if len(x) >= n else np.pad(x, (0, n - len(x)))
    w = np.hanning(len(seg))
    spec = np.abs(np.fft.rfft(seg * w)) ** 2
    freqs = np.fft.rfftfreq(len(seg), 1.0 / sr)
    total = float(spec.sum()) + 1e-20
    rms = float(np.sqrt((x ** 2).mean())) + 1e-12
    return {
        "rms_db": float(20.0 * np.log10(rms)),
        "centroid_hz": float((spec * freqs).sum() / total),
        "hf_ratio": float(spec[freqs >= hf_hz].sum() / total),
    }


def chain(chunks: list[np.ndarray], sr: int = 32000,
          hf_hz: float = 4000.0) -> dict:
    """Per-chunk features and their trend across a long run.

    The headline number is `hf_ratio_slope_per_link`. A clearly negative
    slope is the "loses high-frequency detail over long chains"
    degradation, quantified. Everything is reported relative to chunk 0,
    because absolute values depend on content and only the trend is
    evidence of accumulation.
    """
    feats = [_features(c, sr, hf_hz) for c in chunks]
    if not feats:
        return {"chunks": [], "hf_ratio_slope_per_link": 0.0,
                "hf_ratio_total_change": 0.0, "verdict": "no data"}
    base = feats[0]
    denom = base["hf_ratio"] if base["hf_ratio"] > 1e-12 else 1e-12
    rows = []
    for i, f in enumerate(feats):
        rows.append({
            "index": i,
            **f,
            "d_rms_db": f["rms_db"] - base["rms_db"],
            "d_centroid_hz": f["centroid_hz"] - base["centroid_hz"],
            "hf_ratio_rel": f["hf_ratio"] / denom,
        })
    hf = np.array([f["hf_ratio"] for f in feats], float)
    if len(hf) >= 3:
        slope = float(np.polyfit(np.arange(len(hf)), hf, 1)[0])
    else:
        slope = 0.0
    rel_total = float(hf[-1] / denom) if len(hf) > 1 else 1.0
    if len(hf) < 3:
        verdict = "too few links to call a trend"
    elif slope < 0 and rel_total < 0.85:
        verdict = ("high-frequency detail is accumulating loss across links "
                   f"(link {len(hf)-1} retains {rel_total:.0%} of link 0)")
    elif slope > 0 and rel_total > 1.18:
        verdict = "high-frequency energy is rising across links"
    else:
        verdict = "no clear high-frequency trend across links"
    return {"chunks": rows, "hf_ratio_slope_per_link": slope,
            "hf_ratio_total_change": rel_total, "verdict": verdict}


# ------------------------------------------------------------- breathing

def breath_events(x: np.ndarray, sr: int = 32000, min_ms: float = 110.0,
                  noise_db: float = -12.0, voiced_max: float = 0.35,
                  floor: float = 0.004) -> list[float]:
    """Detect actual BREATHS, in milliseconds, one entry per event.

    The obvious measure, a high-frequency to low-frequency energy ratio,
    does not work: fricatives are unvoiced broadband noise too, so "th",
    "s" and "h" all score as breathing and a line with no breath in it
    can look breathy. Three conditions together separate them:

      unvoiced   - autocorrelation periodicity below `voiced_max`
      broadband  - 3.5-9 kHz over 150-1000 Hz above `noise_db`
      SUSTAINED  - lasting past `min_ms`, since a fricative runs 40-90 ms
                   and a breath runs 150 ms and up

    The third condition is the one that matters. Verified against human
    labelling: a clip a listener described as having "no actual huffing"
    returns only 120-150 ms events, while one built around a long sigh
    returns a single 740 ms event.

    Shape carries meaning as well as total. Contempt in our samples is a
    FEW LONG events (a scoff), exhaustion is MANY spread through the
    line. Report both count and durations, never just the sum.
    """
    nf, ho = 1024, int(round(sr * 0.010))
    w = np.hanning(nf)
    f = np.fft.rfftfreq(nf, 1.0 / sr)
    hi, lo = (f >= 3500) & (f < 9000), (f >= 150) & (f < 1000)
    pk = float(np.abs(x).max()) + 1e-12
    runs, cur = [], 0
    for i in range(max(0, (len(x) - nf) // ho)):
        s = x[i * ho:i * ho + nf]
        if np.sqrt((s ** 2).mean()) < floor * pk:
            noisy = False
        else:
            X = np.abs(np.fft.rfft(s * w)) ** 2
            ratio = 10 * np.log10((X[hi].sum() + 1e-20) / (X[lo].sum() + 1e-20))
            d = s - s.mean()
            ac = np.correlate(d, d, "full")[nf - 1:]
            a, b = sr // 350, sr // 70
            per = float(ac[a:b].max() / (ac[0] + 1e-12)) if ac[0] > 0 else 0.0
            noisy = ratio > noise_db and per < voiced_max
        if noisy:
            cur += 1
        else:
            if cur * 10 >= min_ms:
                runs.append(float(cur * 10))
            cur = 0
    if cur * 10 >= min_ms:
        runs.append(float(cur * 10))
    return runs
