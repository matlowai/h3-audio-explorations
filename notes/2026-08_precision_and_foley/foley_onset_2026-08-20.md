# Foley as the cheap baseline (ATOS A4) — onset half built, comparison run

2026-08-20, overnight DSP pass, zero GPU. Task: build the audio-onset metric
the paper plan wants promoted from appendix trick to the CHEAP BASELINE the
jerk oracle must beat (`/mnt/work/ai/Training/Minimax/h3/paper-atos-plan.md`
status item "Foley-as-baseline"; reasoning in
`/mnt/work/ai/Training/Minimax/h3/interpretability-crossover-2026-08-10.md`
A4 and B3). Nothing in the h3 repo was written.

Script (uncommitted, as instructed):
`/mnt/work/ai/apps/ComfyUI-ModelCatalog/benchmarks/scripts/foley_onset_baseline.py`

## Verdict in one paragraph

The onset half works and is verified against an answer key. The comparison
also ran: per-frame oracle curves are NOT saved anywhere on disk, but the
saved latents are, so the shipped `_jerk_profile` was recomputed offline and
compared on 5 clips. **On no clip does the jerk oracle agree with the foley
above the circular-shift null.** The three action clips give onset-density vs
oracle token correlations of +0.32, +0.27, -0.06 against a null spread of
+-0.22 to +-0.36; the one camera-pan clip is the only clip whose statistic
lands anywhere near significance and it is ANTI-correlated (r = -0.40,
p_shift = 0.956, i.e. 96% of random circular shifts beat the true alignment).
That is the B3 prediction — the pan is video-hot and audio-quiet — arriving
as a measurement rather than an argument. Two structural findings fall out:
the oracle emits an ENVELOPE, not events (peak-to-mean contrast 1.10 to 1.51,
0 or 1 pickable peak per clip, so an event-timing table cannot be filled from
the oracle side as it stands), while the foley emits EVENTS (contrast 13 to
23, 1 to 6 peaks per clip). They are not the same kind of signal, and the
ablation table has to compare them through the hold compiler, not pointwise.
Sample is 5 clips and 22 tokens each; nothing here is a result yet, it is an
instrument plus a first reading.

## 1. Method

**Extraction.** One ffmpeg input, `-threads 4`, `nice -n 10`, decode to mono
pcm_s16le in a temp file, read with `scipy.io.wavfile`. No resample: H3 emits
32 kHz and 32000 divides evenly by the 40 Hz audio-latent clock, so keeping
native rate makes every analysis grid exact. (The 48 kHz house rule is about
ASSEMBLED deliverables; this script assembles nothing.) The comfyui-cu132 venv
has numpy 2.5.2, scipy 1.18.0, torch 2.14.0.dev, av 18.1.0 and **no librosa,
no soundfile** — checked, not assumed:

```
$ /mnt/work/ai/venvs/comfyui-cu132/bin/python -c "import librosa"
librosa MISSING ModuleNotFoundError
```

**Onset strength.** Log-compressed (`log1p(1000*|X|)`, Boeck-style)
half-wave-rectified spectral flux, n_fft 1024, hop 400 samples = **exactly
80 Hz = 2x the audio-latent clock and an exact divisor of 32 kHz**, Hann
window, then local-median detrend over 0.4 s and rectify. No clock is
approximated on the audio side.

**The two clocks.** Audio latent 40 Hz, video 24 fps, and the video latent's
own clock is neither: the (1,4,4,4,4) grouping gives 22 tokens for a 73-frame
clip (~3.3 frames per token). Everything is resampled onto VIDEO FRAMES and
compared there, and also pooled onto TOKENS for the compiler-level comparison:

- audio 80 Hz -> video frames: frame f owns [f/fps, (f+1)/fps), take the MAX
  of the flux in that window. Linear interpolation across a 41.7 ms video
  frame from a 12.5 ms grid smears a transient off its own frame.
- oracle tokens -> video frames: the shipped `_token_frame_spans`, value held
  across the token's frames (exactly how the node's hold compiler reads it).
- video frames -> tokens: max (onset) / mean (density) within each span.

**Timestamping, and a bias I had to remove.** `flux[k]` compares window k with
window k-1, so the change it reports belongs to the samples that ENTERED
window k. Timestamping at the window CENTRE (the naive choice) fires ~n_fft/2
early and measured a consistent **-1 video frame** bias on the click train.
The shipped convention timestamps at the midpoint of the entering interval,
`(k*hop + n_fft - hop/2)/sr`, which measures **0 frames** of bias:

```
$ foley_onset_baseline.py --selftest
   truth    [5, 12, 31, 44, 60]
   detected [5, 12, 31, 44, 60]
   |err| frames [0, 0, 0, 0, 0]
   SELFTEST PASS
```

That self-test is the only thing in this pass with an answer key, so it is
baked into the script (`--selftest`) rather than left in a scratch file.

**Second sanity check on real audio.** On windowcrash the onset curve tracks
the positive derivative of the per-frame RMS envelope at r = +0.57, and the
loudest frame (RMS argmax 45) sits 1 frame from the largest onset peak (44).

**Oracle side.** The shipped functions are imported out of
`/mnt/work/ai/apps/ComfyUI/custom_nodes/ComfyUI-MAINodes/motion.py` with
`importlib` and used unmodified (`_jerk_profile`, `_token_frame_spans`,
`_profile_to_plan`). motion.py imports cleanly with only numpy/torch/stdlib,
so no ComfyUI needs to be running and no node is registered. The profile
compared here is the profile the node produces, not a re-implementation.

**Statistics.** Both curves are heavily autocorrelated and the token series is
22 long, so the textbook p-value is meaningless. Every correlation is reported
against a **2000-draw circular-shift null** (mean, sd, and the fraction of
shifts that beat the true alignment). Also: Spearman, best integer frame lag
over +-6, top-quartile IoU, Boeck-style peak picking on both sides with greedy
one-to-one event matching at +-2 and +-4 frames (+-4 = about one token span).

## 2. What exists on disk (the answer to "do oracle curves exist")

**No per-frame oracle curve is persisted anywhere.** The check, not the
assertion: `grep -rn "np.save\|savez\|savetxt\|\.npy" --include=*.py` returns
nothing in either the installed pack
(`/mnt/work/ai/apps/ComfyUI/custom_nodes/ComfyUI-MAINodes`) or the read-only
worktree (`/mnt/work/ai/mainodes-pages-worktree`, branch main @ 86bada1), and
`diff` of `git show HEAD:motion.py` against the installed file is empty, so
the two trees are the same code and one grep covers both. `H3JerkOracle`
returns the profile as a STRING output (`motion.py:757`,
`profile = " ".join(f"{v:.2f}" for v in prof)`; `H3IndecisionOracle` does the
same at `motion.py:1316` at 4 decimals) which lands in the UI and dies with
the prompt. The p5b generation workflows wire the
oracle's hold_map onward but save neither the profile string nor the latent
it was read from — e.g. `workflows/p5b_dogdock_v001.api.json` node 200 reads
node 125 (the sampler's own latent) and node 125 is never SaveLatent'd. The
`oraclemap` mp4s under `/mnt/work/ai/comfyui/output/video/` and the
`readings/*_latent_jerk.mp4` files are RENDERED VISUALISATIONS of the curve,
not the curve.

**What does exist, and is enough:** saved latents in
`/mnt/work/ai/comfyui/output/oraclelab/*.latent`, plus the precedent script
`benchmarks/scripts/oraclelab/oracle_lab.py`, which already recomputes the
shipped jerk profile offline from those latents. So the comparison was
runnable after all, with one caveat that has to travel with every number
below (section 5): those latents are VAE re-encodes of the DECODED baseline
mp4 (`oraclelab_dogdock_latent_v001.api.json` = LoadVideo
`p5b_dogdock_baseline_00001_.mp4` -> H3VideoFit -> VAEEncode -> SaveLatent),
not the sampler latent the node reads in-graph.

### Suggested dump point (no code was changed)

One line, inside `H3JerkOracle.read`, immediately after
`prof = _jerk_profile(z, profile_mode)` at **motion.py:739** and before the
abstain branch at :744 — an optional `dump_prefix` widget writing
`np.savez(prefix + ".oracle.npz", profile=prof, t_lat=len(prof),
length=length, mode=profile_mode, q=q, d_max=d_max, bridge=bridge,
holds=holds)`. Rationale for that exact spot: it is upstream of both exits
(abstain and normal), so an abstaining clip still records why, and `prof` at
that point is the phase-normalised per-token array the compiler consumes.
Writing `holds` too costs nothing and makes the ablation table a join on one
file. Second-best point if a widget is unwelcome: `_profile_to_plan`
(motion.py:766) already receives the profile and every knob, and is the shared
entry both oracles compile through, so a dump there covers
`H3IndecisionOracle` as well — but it does not see the abstain case.

**What the oracle side must emit for the ablation table**, stated precisely:
per-token float array `profile` (length t_lat, phase-normalised, the same
array `_profile_to_plan` gets), plus `t_lat`, the world `length`, the
`profile_mode` string, and the compiled `holds` list. Everything else in this
report can be recomputed from the mp4. Without `t_lat` and `length` the token
-> frame expansion is guesswork; without `profile_mode` the |d1|/|d3|/traj
ablation rows cannot be told apart.

## 3. Clips

Five pairs, each an mp4 carrying the co-generated audio plus a latent of the
same render. Three action clips, one camera-pan control (the confound B3
predicts), one long clip.

| clip | mp4 | latent | frames | t_lat | audio |
|---|---|---|---|---|---|
| dogdock | `/mnt/work/ai/comfyui/output/video/p5b_dogdock_baseline_00001_.mp4` | `/mnt/work/ai/comfyui/output/oraclelab/dogdock_00001_.latent` | 73 | 22 | -33.7 dBFS rms |
| windowcrash | `.../video/p5b_windowcrash_baseline_00001_.mp4` | `.../oraclelab/windowcrash_00001_.latent` | 73 | 22 | -25.1 dBFS |
| wolflunge | `.../video/p5b_wolflunge_baseline_00001_.mp4` | `.../oraclelab/wolflunge_00001_.latent` | 73 | 22 | -23.7 dBFS |
| harbour (pan control) | `.../video/p5pilot_harbourpan_cheap_00001_.mp4` | `.../oraclelab/harbour_00001_.latent` | 73 | 22 | -44.6 dBFS |
| b63 (long, post-recover) | `.../video/b63_0404_recovered_00001_.mp4` | `.../oraclelab/b63_00001_.latent` | 124 | 37 | -14.6 dBFS |

Every clip shows the same A/V length mismatch the house rule warns about:
3.042 s of video against 3.072 s of audio (+30.3 ms) on the 73-frame clips,
and -46.7 ms on the 124-frame clip. 73 and 124 are both off the exact list
(39/90/141/192), so this is the expected 40 Hz-clock residue, measured here
rather than assumed.

## 4. Numbers

### 4.1 The curves (60-column ascii, full clip width, normalised per row)

```
dogdock      onset   .   :     + .            *:= . .         .
                     ^     ^              ^                          peaks 5,12,31
             density =+=---=*++++++::.... .+*%%@@@#=-:...........
             oracle  +***#######***####%%%%%%%####**********####*********####%@@@

windowcrash  onset        = =:                           @+            .
                          ^                            ^             peaks 9,44
             density ..-=%%%@@**=..........  .        #@@@@@@+.....::::::....:::-
             oracle  +***####%%%%%%%%%%####%%%%%%%@@@@@@@@@@@@@%###++++===+++*###

wolflunge    onset                                *+
                                                  ^                  peak 48
             density ......    ......:....:...........::.*@@@@@@#:............::-
             oracle  +**********####*********########%%%#######@@@@@@@@@@@%%%@@@@

harbour      onset                       .     . :  .   +          . *-      ..
                     ^        ^       ^      ^            ^        ^ peaks 14,24,34,43,59,69
             density ----:::.::....:..::::..-:---==--*+*++++-...::%@@@@%%+:---===
             oracle  %@@@@@@@@@@@@@@%%%@@@@@@@@@@@%%%%%%%%%%@@@%%%%%%%%%%%%%%@@@@

b63          onset                    =         :              .
                                      ^         ^         ^    ^   ^ peaks 36,56,78,87,122
             density            .::-=@@@@.....-==+=:::.:.--:-==++:.... .....  ===
             oracle  =++==++++++++**+***##%%##++++++++++****###%%%##%%@%%##***###
```

Read the harbour row twice: the oracle is at or near its own ceiling across
the entire clip (`@`/`%` everywhere) while the audio is 20 dB quieter than any
action clip and its only loud passage sits at frames 55-65 where the oracle
is at a local LOW. That single row is the whole B3 argument.

### 4.2 Agreement, onset DENSITY vs oracle (the crossover doc's formulation)

Density = 9-frame boxcar of the onset curve. Raw flux is impulsive and the
oracle is an envelope over 3-4 frame tokens, so a pointwise correlation of the
two is a resolution mismatch rather than a result; both are reported.

| clip | r frame | r token | p_shift (token) | null sd | rho token | IoU top-25% | r(dens,\|d1\|) token |
|---|---|---|---|---|---|---|---|
| dogdock | -0.037 | **-0.056** | 0.567 | 0.218 | -0.041 | 0.27 | +0.090 |
| windowcrash | +0.340 | **+0.319** | 0.095 | 0.273 | +0.023 | 0.36 | +0.349 |
| wolflunge | +0.165 | **+0.268** | 0.297 | 0.362 | +0.328 | 0.21 | +0.282 |
| harbour (pan) | -0.401 | **-0.397** | 0.956 | 0.261 | -0.406 | 0.03 | -0.583 |
| b63 | +0.085 | **+0.099** | 0.371 | 0.247 | +0.280 | 0.19 | +0.060 |

`p_shift` = fraction of 2000 circular shifts that scored at least the true
alignment. Nothing clears 0.05. windowcrash at 0.095 is the best the oracle
does; harbour at 0.956 is the informative tail.

### 4.3 Agreement, raw onset vs oracle, plus the |d1| control

| clip | r frame | r token | p_shift | rho token | r(onset,\|d1\|) token | r(\|d3\|,\|d1\|) frame | best lag | r at best lag |
|---|---|---|---|---|---|---|---|---|
| dogdock | -0.024 | -0.033 | 0.525 | -0.216 | -0.015 | +0.907 | +6 | +0.268 |
| windowcrash | +0.151 | +0.200 | 0.190 | -0.143 | +0.237 | +0.975 | 0 | +0.151 |
| wolflunge | +0.019 | +0.030 | 0.346 | +0.255 | +0.025 | +0.944 | -6 | +0.198 |
| harbour | -0.081 | -0.123 | 0.803 | +0.019 | -0.289 | +0.841 | -2 | -0.072 |
| b63 | +0.063 | +0.112 | 0.202 | +0.206 | +0.050 | +0.972 | -1 | +0.072 |

The `r(|d3|,|d1|)` column reproduces the 08-09 oracle crisis on new clips
without being asked to: 0.841 to 0.975, i.e. the shipped |d3| score is still
mostly motion energy. Note it is the |d1| column that carries the pan
anti-correlation most strongly (harbour -0.583 against the density), which is
consistent with the pan being an ENERGY event with no audio event.

### 4.4 Contrast and event count — the structural finding

| clip | oracle peak/mean | density peak/mean | onset peak/mean | audio peaks | oracle peaks | events F1 +-2f | +-4f |
|---|---|---|---|---|---|---|---|
| dogdock | 1.38 | 3.01 | 14.30 | 3 | 1 | 0.00 | 0.00 |
| windowcrash | 1.29 | 3.22 | 14.76 | 2 | 1 | 0.00 | 0.00 |
| wolflunge | 1.28 | 3.63 | 19.52 | 1 | 0 | 0.00 | 0.00 |
| harbour | 1.10 | 2.63 | 13.28 | 6 | 0 | 0.00 | 0.00 |
| b63 | 1.51 | 3.42 | 23.32 | 5 | 1 | 0.00 | 0.00 |

Event F1 is 0.00 across the board, and the reason is not disagreement about
WHERE the beats are — it is that the oracle produces at most one pickable peak
per clip. A signal with peak-to-mean 1.1-1.5 is an envelope. The foley, at
13-23, is an event detector. The event-timing half of the ablation table
cannot be filled until the oracle side is given an event definition (see
"what to do next"). Also note the oracle contrast column doubles as the
`abstain_below` statistic: harbour at 1.10 would abstain at any threshold in
the tooltip's suggested 1.5-2.5 range, and every other clip here would too.
The shipped abstain default (0.0, off) is therefore the only reason these
clips get dilated at all.

### 4.5 Same compiler, two signals (the ablation-table row that matters)

Both profiles pushed through the shipped `_profile_to_plan` at the production
knobs (q=0.75, d_max=4, ramp on, bridge=8). This is the honest comparison: an
A/B between two signals must differ in the signal, not in the compiler.

| clip | jerk holds (frames) | onset holds | held-frame IoU | r(holds) |
|---|---|---|---|---|
| dogdock | 160 | 202 | 0.43 | +0.173 |
| windowcrash | 151 | 199 | 0.41 | +0.158 |
| wolflunge | 151 | 265 | 0.44 | +0.335 |
| harbour | 211 | 214 | 0.47 | -0.560 |
| b63 | 286 | 358 | 0.44 | -0.159 |

Two things worth saying out loud. (a) The foley-compiled plans are 25-75%
MORE expensive than the jerk-compiled ones on the action clips: an onset curve
is spiky, and the quantile+bridge compiler turns a spiky profile into wide
plateaus. If foley is ever used as an allocator rather than a baseline it
needs its own compiler settings. (b) On harbour the two plans hold nearly the
same NUMBER of frames (211 vs 214) while being anti-correlated in time
(-0.560) — same budget, opposite opinion about where to spend it. That is the
cleanest single demonstration on file that the quantile compiler cannot
abstain: it spends a fixed fraction no matter what the signal says.

## 5. Caveats (each of these can move the numbers)

1. **The latents are roundtrip, not sampler.** The oraclelab latents are
   VAEEncode(decode(mp4)), so per the house rule about mp4-derived latent
   targets they are a biased proxy for the latent the node reads in-graph
   (rms/std shrink on the roundtrip). Temporal structure should survive, but
   `|d3|` is a third difference and that is exactly the quantity a roundtrip
   is least trusted to preserve. Every number in section 4 is
   envelope-stated on this. The dump point in section 2 removes the caveat
   entirely for future runs, and is the reason to add it.
2. **n = 5 clips, 22-37 tokens each.** The circular-shift null sd is +-0.22
   to +-0.36 at token resolution. Any |r| below ~0.5 on a single clip is
   inside the noise, including the +0.32 that looks encouraging.
3. **b63 is a recovered (post-ATOS) render**, so its audio has been through
   `H3AudioRecover`'s phase vocoder and its timeline is the recovered clock.
   It is included as a long-clip smoke test, not as evidence.
4. **The audio is co-generated, not ground truth.** If H3's foley is itself
   wrong about where the impacts land, this baseline inherits that. The
   crossover doc's framing survives it (the claim is about the model's own
   account of the beats), but a paper sentence claiming the foley is a
   REFERENCE would not.
5. **No clip was watched.** Stills lie and so do ascii bars; the peak
   positions are consistent with the audio envelope but nobody has confirmed
   that windowcrash frame 44 is the glass breaking.

## 6. What to do next (not done, not asked for — listed so it is not re-derived)

- Add the `dump_prefix` at motion.py:739 and re-run this script on
  sampler-latent profiles; that alone retires caveat 1.
- Give the oracle an event definition before filling the event-timing half of
  the table: peak-picking a 1.3-contrast envelope is hopeless, but the
  compiler's own hold RUNS (`_hold_runs`) are a natural event unit and are
  already computed.
- The harbour anti-correlation is the paper-usable finding in this pass and it
  rests on one clip. Three more pan/track clips with quiet audio would make it
  a row rather than an anecdote, and they are free (they only need mp4s with a
  saved latent).
- `r(|d3|,|d1|) = 0.84-0.98` reproduced here on 5 new clips; the
  camera-compensated jerk in oracle_lab.py (`cjerk`) is the existing candidate
  fix and this script's harbour row is a ready-made test for it.

## Files

- `/mnt/work/ai/apps/ComfyUI-ModelCatalog/benchmarks/scripts/foley_onset_baseline.py`
  — the script (uncommitted). `--selftest`, `--scene NAME`, or a bare mp4 path;
  `--json` writes the full per-frame record.
- `/mnt/work/ai/apps/ComfyUI-ModelCatalog/reports/overnight_2026-08-20/foley.md`
  — this report.
- Per-clip JSON records (scratchpad, tmpfs — regenerate with `--json` if
  wanted in a repo):
  `/tmp/claude-1000/-mnt-work-ai-apps-ComfyUI-ModelCatalog/e85f16e2-1201-4e2b-bf2a-38089d087f65/scratchpad/foley/{dogdock,windowcrash,wolflunge,harbour,b63}.json`
- Read-only inputs: `/mnt/work/ai/comfyui/output/video/*.mp4`,
  `/mnt/work/ai/comfyui/output/oraclelab/*.latent`,
  `/mnt/work/ai/apps/ComfyUI/custom_nodes/ComfyUI-MAINodes/motion.py`,
  `/mnt/work/ai/apps/ComfyUI-ModelCatalog/benchmarks/scripts/oraclelab/oracle_lab.py`.
