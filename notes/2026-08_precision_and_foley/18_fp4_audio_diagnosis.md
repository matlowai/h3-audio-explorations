# Why kvfp4s distorts audio, and the fix — 2026-08-20

Operator verdict from gate playback: kvfp4s shows **slight video ghosting but
clearly audible audio distortion**; the speedup (1.56-1.64x) is worth keeping
if the audio can be fixed. This is the diagnosis, run offline on the REAL
captured H3 tensors (`docs/measurements/sol_routing/captures/`, 8 of 56 heads,
S=28,931, segments text 0-767 / audio 767-1067 / video 1067-28931), zero GPU
renders. Probe: `reports/sol_sa3/probe_fp4_audio_segments.py`.

## My hypothesis LOST, and that is the useful part

Pre-registered before running: the store centres K on a per-head mean taken
over the whole span, which is 96% video, so audio keys should sit off-centre
and quantise badly.

**Wrong on both counts.** The audio segment's offset from the K mean is
**0.001 sigma** (negligible), and audio's per-token error is not worse than
video's — at block 24 it is the *lowest* of the three segments:

| segment | tokens | K round-trip rel-rms | V round-trip | attention OUT rel-rms |
|---|---|---|---|---|
| text | 767 | 8.99e-02 | 9.52e-02 | 6.13e-02 |
| audio | 300 | 8.32e-02 | 9.54e-02 | **3.97e-02** |
| video | 27,864 | 7.60e-02 | 9.52e-02 | 4.21e-02 |

So the store does not treat audio unfairly. **Audio is simply the modality
where a ~4% error is audible**: 300 tokens carry the entire soundtrack (one
token ~= 20 ms), while 27,864 tokens carry the picture with enormous spatial
redundancy for the same error to average into. Equal error, unequal
perceptual cost. That reframes the fix: nothing about the quantiser needs
correcting, the audio path needs to stop going through it.

## Which half of the store does the damage (3 blocks, attention-out rel-rms)

| arm | b2 audio | b24 audio | b47 audio | reading |
|---|---|---|---|---|
| both quantised (shipped) | 9.14e-02 | 3.97e-02 | 1.01e-01 | — |
| K quantised, **V exact** | 8.51e-02 | 3.31e-02 | 8.18e-02 | V is the minor half (7-19% better) |
| **K exact**, V quantised | 3.51e-02 | 2.17e-02 | 5.91e-02 | **K carries most of it (41-62% better)** |
| K quantised, V rotated+quant | 9.20e-02 | 3.85e-02 | 1.00e-01 | **rotating V is worthless** (0-3%, hurts text at b2) |

Two things die here cheaply: "keep V in bf16" is not a fix (buys under 20%),
and Hadamard-rotating V — the obvious symmetry with K, which was never tried
because V needs no un-rotation — buys nothing at all. Also visible: error is
2-3x larger at the shallow and deep ends (b2, b47) than mid-stack (b24), and
audio is the WORST segment at b47 while it is the best at b24.

## The fix: route query rows by modality

Text+audio query rows are **1,067 of 28,931 = 3.69%** of the sequence. Send
those rows down an exact bf16 path over the retained bf16 K/V; leave the other
96.31% — where the entire speed win lives — on the FP4 store.

| segment | rows | path | attention out rel-rms |
|---|---|---|---|
| text | 767 | EXACT bf16 | **0.0** |
| audio | 300 | EXACT bf16 | **0.0** |
| video | 27,864 | fp4 store | 4.21e-02 |

**Cost**: moving 3.69% of rows off the fp4 path onto a path ~2.4x slower costs
about **5.2% more attention time**. Attention is 72.9% of an R1 forward
(`docs/P0_AMDAHL_2026-08-20.md`), so roughly **+3.8% render wall** — the
1.64x arm becomes ~1.58x. Cheap for exact audio.

**Implementability is good**: `_Sage3FP4KV` already buffers K/V in bf16 during
phase 1 and drops them at `finalize()`. Retaining them is the change. Memory
cost is the bf16 K/V — ~0.78 GiB at R1's 29k tokens (irrelevant on a 96 GB
card where the gate peaked at 40 GiB), 5.79 GiB at R2's 216k, where the
memory purpose is real and this trade needs its own decision.

**Honest limit on "exact"**: audio rows become exact *within a block*. Across
the stack the audio stream still drifts second-order, because video hidden
states are computed approximately and audio rows read them in later blocks.
Expect a large improvement, not bit-equality. A render decides.

## If R2 memory ever makes retaining bf16 K/V unacceptable

Audio rows could attend exactly over just the text+audio KEY span (1,067 keys,
0.21 GiB) and via FP4 over the video span, combined by online softmax. That
needs a correct LSE, which SA3's kernel does not have (its epilogue store is
commented out upstream — the reason this store is one contiguous span). The
overnight found **cuDNN BSA's LSE is real** (1.4e-06 vs logsumexp), so that
kernel is the vehicle if this is ever needed.

## Not tested here

Per-block exemption (skip FP4 on the 2-3 blocks at each end where error is
2-3x higher) is a cheaper partial fix that would also help video ghosting;
unmeasured. And the operator's iso-time idea — render kvfp4s at higher
resolution so wall time matches the baseline, then compare image quality — is
the right way to price the ghosting, and is not answered by any run we have.

## VERDICT 2026-08-20 (operator, playback): the audio fix PASSES

Operator on the bakery pair (`#listen-audiofix`, fixed vs unfixed): **"audio fix
is perfect"**. So `exact_av_rows` ships on for kvfp4s, at its measured 8% wall
(bakery 223.1 -> 241.3 s, 1.64x -> 1.51x). Note the ambiguity in the offline
metrics did NOT survive contact with ears — the sibling-take scatter in RMS and
mel was masking a real improvement that the waveform correlation (0.29 -> 0.50)
and the high-mid band (+4.7 -> +2.6 dB) were both pointing at. One more entry
for the "sensors rank, eyes ratify" ledger.

**Remaining blocker for kvfp4s, operator same session: motion ghosting.**
That is the video half, which by design still rides the fp4 store.
