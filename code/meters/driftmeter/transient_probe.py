"""How much does our audio recovery blunt transients?

H3AudioRecover compresses each held span with a phase vocoder. Phase
vocoders are known to smear impulses, because they propagate phase across
overlapping STFT frames and an impulse's sharpness lives precisely in the
phase relationship between bins. TUNING already carries the user-facing
symptom ("audio impacts feel soft").

This measures it on synthetic foley: an impulse train with decaying tails,
the shape of footsteps and hits. Then compares against WSOLA, a
time-domain overlap-add that splices at the lag of best waveform
similarity and so keeps an impulse intact instead of averaging it with
its neighbours.

Metrics, all on the compressed signal:
  crest      - peak / rms. Blunting a transient lowers it.
  attack_ms  - mean 10-90% rise time of detected onsets. Smearing raises it.
  count      - onsets still detectable. Losing some is the worst outcome.
"""
import math
import sys

import numpy as np
import torch
import torchaudio

SR = 32000


def foley(n_hits=10, sr=SR, dur=2.0, seed=0):
    """Impulse train with exponential tails: footsteps, hits, clicks."""
    rng = np.random.RandomState(seed)
    n = int(sr * dur)
    x = np.zeros(n, np.float32)
    for i in range(n_hits):
        t0 = int((i + 0.5) * n / n_hits)
        L = min(int(0.09 * sr), n - t0)
        t = np.arange(L) / sr
        tail = np.exp(-t * 55.0) * np.sin(2 * np.pi * rng.uniform(90, 260) * t)
        noise = np.exp(-t * 180.0) * rng.randn(L) * 0.7
        x[t0:t0 + L] += (tail + noise).astype(np.float32)
    return x / (np.abs(x).max() + 1e-9)


def phase_vocoder_compress(x, rate, sr=SR):
    """Exactly what H3AudioRecover does today."""
    n_fft, hop = 2048, 512
    win = torch.hann_window(n_fft)
    adv = torch.linspace(0, math.pi * hop, n_fft // 2 + 1)[..., None]
    spec = torch.stft(torch.from_numpy(x)[None], n_fft, hop, window=win,
                      return_complex=True)
    spec = torchaudio.functional.phase_vocoder(spec, float(rate), adv)
    return torch.istft(spec, n_fft, hop, window=win)[0].numpy()


def wsola_compress(x, rate, sr=SR, win_ms=30.0, seek_ms=10.0):
    """Time-domain overlap-add, splicing at best waveform similarity.

    Each output frame is taken from the input near its ideal position, but
    shifted by up to +/- seek to the offset whose waveform best continues
    what has already been written. Impulses survive because they are
    copied, never averaged across a frame boundary.
    """
    win = int(win_ms * sr / 1000) // 2 * 2
    half, seek = win // 2, int(seek_ms * sr / 1000)
    w = np.hanning(win).astype(np.float32)
    hop_out = half
    hop_in = int(round(half * rate))
    out = np.zeros(int(len(x) / rate) + win * 2, np.float32)
    norm = np.zeros_like(out)
    tail = np.zeros(half, np.float32)      # what we must continue
    pos_in, pos_out = 0, 0
    while pos_in + win + seek < len(x) and pos_out + win < len(out):
        lo = max(0, pos_in - seek)
        hi = min(len(x) - win, pos_in + seek)
        if hi <= lo:
            best = pos_in
        else:
            cand = np.arange(lo, hi + 1, 8)
            segs = np.stack([x[c:c + half] for c in cand])
            t = tail - tail.mean()
            tn = np.linalg.norm(t) + 1e-9
            sc = ((segs - segs.mean(1, keepdims=True)) @ t) / (
                np.linalg.norm(segs - segs.mean(1, keepdims=True), axis=1) * tn + 1e-9)
            best = int(cand[int(np.argmax(sc))])
        seg = x[best:best + win] * w
        out[pos_out:pos_out + win] += seg
        norm[pos_out:pos_out + win] += w
        tail = x[best + half:best + win].copy()
        pos_in = best + hop_in
        pos_out += hop_out
    out = out[:pos_out + win]
    norm = norm[:len(out)]
    return (out / np.maximum(norm, 1e-6)).astype(np.float32)


def onsets(x, sr=SR, thresh=0.25):
    env = np.abs(x)
    k = int(0.002 * sr) | 1
    env = np.convolve(env, np.ones(k) / k, mode="same")
    peak = env.max() + 1e-9
    hits, i, guard = [], 1, int(0.03 * sr)
    while i < len(env) - 1:
        if env[i] > thresh * peak and env[i] >= env[i - 1] and env[i] >= env[i + 1]:
            hits.append(i)
            i += guard
        else:
            i += 1
    return hits, env


def metrics(x, sr=SR):
    hits, env = onsets(x, sr)
    rises = []
    for h in hits:
        a = max(0, h - int(0.02 * sr))
        seg = env[a:h + 1]
        if len(seg) < 4:
            continue
        pk = seg.max()
        lo = np.argmax(seg >= 0.1 * pk)
        hi = np.argmax(seg >= 0.9 * pk)
        if hi > lo:
            rises.append((hi - lo) * 1000.0 / sr)
    rms = float(np.sqrt((x ** 2).mean())) + 1e-12
    return {"crest": float(np.abs(x).max() / rms),
            "attack_ms": float(np.mean(rises)) if rises else float("nan"),
            "count": len(hits)}


if __name__ == "__main__":
    src = foley()
    m0 = metrics(src)
    print(f"source            crest {m0['crest']:5.2f}  attack "
          f"{m0['attack_ms']:5.2f} ms  onsets {m0['count']}")
    print()
    rows = {}
    for rate in (2.0, 4.0):
        pv = phase_vocoder_compress(src, rate)
        ws = wsola_compress(src, rate)
        for nm, y in (("phase vocoder", pv), ("WSOLA", ws)):
            m = metrics(y)
            rows[(nm, rate)] = m
            print(f"rate {rate:.0f}x  {nm:14} crest {m['crest']:5.2f}  "
                  f"attack {m['attack_ms']:5.2f} ms  onsets {m['count']}  "
                  f"len {len(y)/SR:.2f}s")
        print()

    print("READ")
    for rate in (2.0, 4.0):
        pv, ws = rows[("phase vocoder", rate)], rows[("WSOLA", rate)]
        dc = (ws["crest"] - pv["crest"]) / pv["crest"] * 100
        da = (pv["attack_ms"] - ws["attack_ms"])
        print(f"  at {rate:.0f}x compression WSOLA keeps {dc:+.0f}% more crest "
              f"and attacks {da:+.2f} ms sharper "
              f"(onsets kept {ws['count']} vs {pv['count']}, source {m0['count']})")
