"""Does the VIDEO hold map point at the right places for AUDIO?

H3AudioRecover compresses audio using the hold map derived from video
jerk. That is only correct if audio transients fall where video motion
is hot. If they do not, we blunt impacts that never needed touching and
leave alone the ones that did.

Test on clips we already rendered. For each:
  video signal - per-frame high-order difference of the frames, the
                 proxy for what the latent oracle reacts to
  audio signal - per-frame spectral flux, the standard onset measure
Then ask the only question that matters for the hold map: do the two
agree on WHERE the hot quarter of the clip is?

Chance overlap for two independent top-quartile sets is 25%. Well above
that means one map can serve both. Near it means audio needs its own.
"""
import subprocess
import sys

import numpy as np

VID = "/mnt/work/ai/comfyui/output/video"
FPS, SR = 24, 32000
W, H = 192, 108


def frames_gray(path):
    out = subprocess.run(
        ["nice", "-n", "15", "ffmpeg", "-v", "error", "-threads", "4",
         "-i", path, "-vf", f"scale={W}:{H},format=gray",
         "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"],
        capture_output=True, check=True).stdout
    return np.frombuffer(out, np.uint8).reshape(-1, H, W).astype(np.float32) / 255.0


def audio_mono(path):
    out = subprocess.run(
        ["nice", "-n", "15", "ffmpeg", "-v", "error", "-threads", "4",
         "-i", path, "-vn", "-ac", "1", "-ar", str(SR),
         "-f", "f32le", "pipe:1"],
        capture_output=True, check=True).stdout
    return np.frombuffer(out, np.float32).copy()


def video_jerk_per_frame(g):
    j = np.abs(np.diff(g, n=3, axis=0)).mean(axis=(1, 2))
    return np.pad(j, (2, 1), mode="edge")


def audio_flux_per_frame(x, n_frames):
    """Spectral flux, summed into video-frame bins. Half-wave rectified
    so only ENERGY RISES count, which is what an onset is."""
    n_fft, hop = 1024, 256
    win = np.hanning(n_fft)
    n_hops = max(1, (len(x) - n_fft) // hop)
    mags = np.empty((n_hops, n_fft // 2 + 1), np.float32)
    for i in range(n_hops):
        seg = x[i * hop:i * hop + n_fft] * win
        mags[i] = np.abs(np.fft.rfft(seg))
    d = np.diff(mags, axis=0)
    flux = np.maximum(d, 0).sum(axis=1)
    flux = np.pad(flux, (1, 0), mode="edge")
    # hop times -> video frame index
    t = (np.arange(len(flux)) * hop + n_fft / 2) / SR
    idx = np.clip((t * FPS).astype(int), 0, n_frames - 1)
    per = np.zeros(n_frames, np.float32)
    cnt = np.zeros(n_frames, np.float32)
    np.add.at(per, idx, flux)
    np.add.at(cnt, idx, 1.0)
    return per / np.maximum(cnt, 1.0)


def top_set(x, q=0.75):
    return set(np.where(x >= np.quantile(x, q))[0].tolist())


CLIPS = {
    "launch (4 impacts)":       f"{VID}/jerkset_launch_baseline_00001_.mp4",
    "landing (1 impact)":       f"{VID}/livesmear_landing_baseline_00001_.mp4",
    "flurry (6 punches)":       f"{VID}/livesmear_flurry_baseline_00001_.mp4",
    "impactframe (3 blows)":    f"{VID}/animalive_impactframe_baseline_00001_.mp4",
    "powerup (continuous)":     f"{VID}/animalive_powerup_baseline_00001_.mp4",
}


def spark(x):
    chars = " .:-=+*#@"
    x = (x - x.min()) / (x.max() - x.min() + 1e-9)
    return "".join(chars[min(int(v * 8 + 0.5), 8)] for v in x)


print(f"{'clip':26} {'corr':>6} {'overlap':>8} {'lead/lag':>9}")
rows = []
for name, path in CLIPS.items():
    try:
        g = frames_gray(path)
        a = audio_mono(path)
    except subprocess.CalledProcessError:
        print(f"{name:26}  MISSING")
        continue
    n = g.shape[0]
    v = video_jerk_per_frame(g)[:n]
    f = audio_flux_per_frame(a, n)
    r = float(np.corrcoef(v, f)[0, 1])
    ov = len(top_set(v) & top_set(f)) / max(1, len(top_set(v)))
    # does audio lead or lag the video signal?
    best, bl = -2.0, 0
    for lag in range(-6, 7):
        vv = v[max(0, lag):len(v) + min(0, lag)]
        ff = f[max(0, -lag):len(f) + min(0, -lag)]
        m = min(len(vv), len(ff))
        if m < 16:
            continue
        c = float(np.corrcoef(vv[:m], ff[:m])[0, 1])
        if c > best:
            best, bl = c, lag
    rows.append((name, r, ov, bl, v, f))
    print(f"{name:26} {r:>6.2f} {ov:>7.0%} {bl:>+8d}f")

print()
for name, r, ov, bl, v, f in rows:
    print(f"{name}")
    print(f"  video |d3| : {spark(v)}")
    print(f"  audio flux : {spark(f)}")

if rows:
    mo = float(np.mean([x[2] for x in rows]))
    mc = float(np.mean([x[1] for x in rows]))
    print()
    print("FINDINGS")
    print(f"  mean correlation {mc:+.2f}, mean top-quartile overlap {mo:.0%} "
          f"(chance is 25%)")
    if mo < 0.40:
        print("  -> the video hold map is NOT a good retiming map for audio.")
        print("     Compressing audio on it blunts the wrong moments.")
    elif mo < 0.65:
        print("  -> partial agreement. The video map is better than nothing")
        print("     but an audio-aware map would target meaningfully better.")
    else:
        print("  -> they largely agree; one map can serve both.")
    print("  NOTE: video signal here is a pixel-domain proxy for the latent")
    print("  oracle, which we measured earlier to be closer to motion energy")
    print("  than to jerk. Treat as indicative of where the oracle goes hot.")
