"""Tests for the drift meter. No GPU, no audio files, no network:
every signal is synthesised so the ground truth is known exactly.

Run:  python3 driftmeter/test_meter.py
"""
import sys

import numpy as np

sys.path.insert(0, "/mnt/work/ai/apps/h3-longform")
from driftmeter.meter import chain, seam  # noqa: E402

SR = 32000
ok = 0


def check(name, cond, extra=""):
    global ok
    if not cond:
        raise AssertionError(f"FAIL: {name}  {extra}")
    ok += 1
    print(f"  ok: {name}  {extra}")


def voiceish(n, sr=SR, f0=110.0, seed=0, vib_hz=5.0, env_hz=2.3):
    """A harmonic-rich signal with vibrato and an envelope: periodic
    enough to be a real aliasing hazard for the lag tracker.

    Note the harmonic part is deterministic, so two calls that differ
    only in `seed` are near-identical. To get a genuinely different
    performance, change f0 / vib_hz / env_hz as well.
    """
    rng = np.random.RandomState(seed)
    t = np.arange(n) / sr
    vib = 1.0 + 0.004 * np.sin(2 * np.pi * vib_hz * t + seed)
    phase = 2 * np.pi * f0 * np.cumsum(vib) / sr
    x = sum(np.sin(k * phase) / k for k in range(1, 40))
    env = 0.6 + 0.4 * np.sin(2 * np.pi * env_hz * t + seed) ** 2
    # breath/room noise, so there is genuine energy above 4 kHz for the
    # high-frequency feature to have anything to measure
    return (x * env + 0.05 * rng.randn(n)).astype(np.float32)


def lowpass(x, sr, cutoff):
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1.0 / sr)
    X[f > cutoff] *= 0.02
    return np.fft.irfft(X, n=len(x)).astype(np.float32)


print("== seam: a true continuation ==")
a = voiceish(SR)                      # 1 s reference
b = a.copy()                          # perfectly phase-matched
r = seam(a, b, SR)
print("   ", r)
check("identical signals read as locked", r["diagnosis"] == "locked")
check("correlation is near 1", r["mean_corr"] > 0.99, f"{r['mean_corr']:.4f}")
check("no measured drift", abs(r["total_lag_ms"]) < 0.5,
      f"{r['total_lag_ms']:+.3f} ms")

print("\n== seam: locked but sliding (a steady phase drift) ==")
# resample b very slightly so it slides ~6 ms across the second
idx = np.arange(SR) * (1.0 + 6e-3)
idx = np.clip(idx, 0, SR - 2)
lo = idx.astype(int)
frac = idx - lo
b_drift = ((1 - frac) * a[lo] + frac * a[lo + 1]).astype(np.float32)
r = seam(a, b_drift, SR)
print("   ", r)
check("sliding signal reads as drift", r["diagnosis"] == "drift")
check("drift magnitude is a few ms", 2.0 < abs(r["total_lag_ms"]) < 12.0,
      f"{r['total_lag_ms']:+.2f} ms")
check("still well correlated", r["mean_corr"] > 0.7, f"{r['mean_corr']:.3f}")

print("\n== seam: imitation, not continuation ==")
# same instrument and character, different performance: a different note,
# different vibrato rate and a different envelope phase
b_imit = voiceish(SR, f0=147.0, seed=7, vib_hz=6.4, env_hz=3.1)
r = seam(a, b_imit, SR)
print("   ", r)
check("unrelated-but-similar reads as imitation",
      r["diagnosis"] == "imitation")

print("\n== seam: the periodicity trap ==")
# a strictly periodic drone: every lag one period apart matches equally.
t = np.arange(SR) / SR
drone = (np.sin(2 * np.pi * 200 * t) + 0.5 * np.sin(2 * np.pi * 400 * t)
         ).astype(np.float32)
shift = 32                                   # 1 ms, well inside one period
b_shift = np.concatenate([np.zeros(shift, np.float32), drone])[:SR]
r = seam(drone, b_shift, SR)
print("   ", r)
check("periodic signal still tracked coherently",
      r["residual_rms_ms"] < 1.0, f"residual {r['residual_rms_ms']:.3f} ms")
check("a constant offset is not reported as drift",
      r["diagnosis"] == "locked", r["diagnosis"])

print("\n== seam: degrades gracefully on junk ==")
r = seam(a, np.zeros(SR, np.float32), SR)
check("silence does not crash and is not called locked",
      r["diagnosis"] == "imitation")
r = seam(a[:100], a[:100], SR)
check("too-short input is handled", r["windows_total"] >= 0)

print("\n== chain: high-frequency loss across links ==")
# each link loses a little top end, exactly the reported degradation
decay = [lowpass(voiceish(SR // 2, seed=i), SR, 12000 * (0.82 ** i))
         for i in range(8)]
c = chain(decay, SR)
print("    verdict:", c["verdict"])
print(f"    hf ratio link0 {c['chunks'][0]['hf_ratio']:.4f} -> "
      f"link7 {c['chunks'][-1]['hf_ratio']:.4f} "
      f"({c['hf_ratio_total_change']:.0%} retained)")
check("accumulating loss is detected", "accumulating loss" in c["verdict"])
check("slope is negative", c["hf_ratio_slope_per_link"] < 0)
check("relative retention is reported below 1",
      c["hf_ratio_total_change"] < 0.85)

print("\n== chain: a healthy chain is not flagged ==")
steady = [voiceish(SR // 2, seed=i) for i in range(8)]
c = chain(steady, SR)
print("    verdict:", c["verdict"])
check("steady chain reports no trend", "no clear" in c["verdict"],
      f"{c['hf_ratio_total_change']:.2f}")
check("per-chunk rows are complete", len(c["chunks"]) == 8)
check("chunk 0 is its own baseline",
      abs(c["chunks"][0]["hf_ratio_rel"] - 1.0) < 1e-9)

print(f"\nALL {ok} CHECKS PASSED")
