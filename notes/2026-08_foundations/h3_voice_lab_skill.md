---
name: h3-voice-lab
description: Generate SPEECH and voice performances with MiniMax-H3 on a tiny canvas, where the audio is the product and the picture is thrown away. Use when producing spoken lines, dialogue or emotional delivery, sizing clip duration to a line, stopping the model inventing words, choosing turbo settings for audio, or building anything live or streaming. Complements minimax-h3-prompting (general prompt contract) and h3-radio-drama (casting and voice doctrine).
---

# H3 voice lab

Everything here was measured on 2026-08-09 on an RTX PRO 6000, at 32x32,
with the LightX2V turbo LoRA unless stated. Numbers are from real runs;
where something is one observation rather than a rate, it says so.

## The trick that makes this cheap

Generate at **32x32** with a dark frame and take the audio. The video
latent grid is width/16 x height/16, so 32x32 is 2x2 = 4 spatial cells
against 64x64 = 4096 at 1 MP. A five second clip becomes ~562 tokens
instead of ~100,000. The picture is worthless and that is the point.

**Measured speed, warm, one GPU:**

| config | wall | RTF |
|---|---|---|
| 25 steps | 2.49 s for 5.17 s audio | 0.48, 2.1x real time |
| 4-step turbo | 0.70 s for 5.17 s audio | 0.14, **7.4x real time** |
| cold (20 GB model load) | ~17 s | never unload a live service |

Two GPUs help only across **independent lines**; a chained context is
sequential and does not parallelise inside one utterance.

## Turbo settings for audio, swept

The turbo LoRA is a **video** distillation (`fl2v`). It was never
optimised for the audio rows, so audio damage is collateral and the
dials matter. Swept steps 4-8 x strength 0.5-1.0, scored against the
25-step base.

- **Use 5 steps at strength 0.5.** Mid band (300-3000 Hz) lands at
  -1.4 dB against base with the upper band neutral at -0.2 dB.
- **4 steps at 0.8 is the tinny one**: mid -4.1 dB with upper +1.5 dB.
  That scooped-mid, lifted-top combination *is* the tinniness.
- **Do not add steps for safety.** 7 and 8 steps collapse the midrange
  to -8 to -10 dB. The LoRA has a narrow step window it was distilled
  for and 7-8 lands outside it.
- Lower strength helps monotonically at every step count.

## Duration is the single most important dial

The model has **no internal duration budget**. It does not pace itself
to the clip. It starts when it feels like it and stops when it stops.

**Babble rate, 4 seeds per duration, same line and prompt:**

| clip | invented content |
|---|---|
| 2.33 s | 0/4 |
| 3.75 s | 0/4 |
| 5.17 s | 1/4 |
| 6.58 s | 2/4 |

Under ~4 s, voiced time sits in a tight 1.10-1.42 s band across every
seed. Past that the spare air gets filled with invented speech.

**So: size the clip close to the line.** For a short line (roughly 8
words) **90 frames / 3.75 s is the sweet spot**, confirmed by ear.
56 frames also stays clean. Never reach for a long clip "to be safe";
that is what causes babble. Too short truncates, which is recoverable;
too long invents dialogue, which is not.

**Over-length has two failure modes, not one.** Invented words is the
loud one, but the quieter and more common one is **over-pausing**: at
124 frames the same line comes back stretched, with gaps inserted to
fill the space, sounding like the speaker wants to keep going. Pause
count scaled 2 -> 3 -> 5 as the clip grew 2.33 -> 3.75 -> 5.17 s.
So a clip can be free of invented words and still be wrong.

For longer text, **split it and generate several clips** rather than
asking for a long one. The voice-api chunks at 18-24 words and clamps
duration hard, which now reads as someone who hit this same wall.

Legal lengths are 17k+5 frames at 24 fps: 22 = 0.92 s, 39 = 1.63,
56 = 2.33, 73 = 3.04, 90 = 3.75, 107 = 4.46, 124 = 5.17, 158 = 6.58.

**Duration is also a performance dial, not just a container.** The same
emotion at different clip lengths delivers differently: pause count
scaled 2 -> 3 -> 5 as room grew from 2.33 to 5.17 s while the emotion's
identity held. Give slow emotions room; give urgent ones less.

## Stopping invented words

Duration is the primary control. These clauses are the secondary guard
and cut invented speech about 3x on their own (2.96 s voiced -> 0.92 s
in an identical 5.17 s clip):

1. **Mark the scene unspeakable.** `Scene and acting direction only,
   never spoken aloud: ...` Without this, a scene naming other people
   and their actions is an invitation to voice them.
2. **Delimit with tags**, `<d>[English] the line </d>`, not a
   `dialogue:` label. A tag is a boundary; a label is a hint.
3. **State exclusivity and close the mouth.** "The only audible words in
   the entire target are inside the following single dialogue block.
   Speaker 1 (S1) says exactly and only: ... After the final word,
   Speaker 1 closes their mouth. No scene description, acting note,
   instruction, label or name is spoken before or after this dialogue."
4. **Repeat the ban in the soundscape.** "No other voices, and no speech
   of any kind outside the marked dialogue block."

## Emotion: what actually works

**Describe the situation, not the technique.** Acting notes ("space the
words out", "land each consonant") produce delivery acoustically
identical to neutral. A vivid scene with the feeling named outright
("she loathes him", "her only child died an hour ago") is what moves it.

**Write in an involuntary sound.** This is the lever that separated the
successes from the failures. Every emotion that landed had a non-verbal
act in it: a scoff, a breath of laughter, a sneer, a long sigh. Cold
low-arousal emotions especially (contempt, exhaustion) stay flat when
described only as feelings, and land the moment the scene gives them a
noise to make. Exhaustion went from -22 dB breath to -2 dB purely from
adding "lets out a long exhausted sigh before she can speak at all".

**Ham it up.** Understated direction flattens. Strong emotions need
scene material that would be over the top on the page.

### Measured acoustic signatures

Against a neutral read of the same line. Pitch and level move for the
high-arousal emotions:

| emotion | pitch | pitch range | level | tilt | notes |
|---|---|---|---|---|---|
| rage | +118 Hz | **+126 Hz** | +2.1 dB | +3.4 | widest pitch range by far |
| terror | +115 Hz | +32 Hz | **-6.0 dB** | **+17.5** | quiet AND bright |
| grief | +109 Hz | +24 Hz | -3.2 dB | -3.5 | |
| joy | +103 Hz | +27 Hz | -1.6 dB | -3.9 | stretches: 2.9 s voiced vs 1.4 |
| tender | +61 Hz | +50 Hz | -2.3 dB | +9.1 | |

**Low-arousal emotions do not move any of those columns.** Contempt and
exhaustion sit within a decibel and a hertz of neutral on pitch, range
and level. What separates them is **breathing**, and it needs a real
detector (see below), not a spectral ratio.

### Breath is the low-arousal signal, and shape matters more than amount

Using `driftmeter.breath_events` (unvoiced + broadband + sustained past
110 ms):

| clip | events | note |
|---|---|---|
| neutral | **0** | |
| contempt "precise" (failed) | 0-2 short | |
| contempt "laugh" (works) | 2, longest **300 ms** | the scoff |
| contempt "sneer" (works) | few, long | |
| exhaustion, no breath written in | **0** | |
| exhaustion, one sigh written in | 1 long event dominating | |
| exhaustion, breathing hammed hard | most events, spread through | |

**Two different shapes, not one dial.** Contempt is a normal voice with
**one or two long deliberate breath events** in it. Exhaustion is breath
**raised across the whole line**, many events. So the emotion map wants
breath *count and distribution*, not just total.

**And it does scale.** Laddering the breathing description from nothing
to a full paragraph produced monotonically more breath, confirmed by
ear as "different degrees". An earlier claim in this file that the
effect was binary was an artifact of a broken metric.

## Measuring this without fooling yourself

Three mistakes made in one afternoon, each caught by a human listening,
each of which would have shipped a wrong conclusion:

1. **Do not measure one window at the onset.** A single 0.5 s window at
   the start of speech sees an opening sigh and misses breathiness
   spread through the line. It ranked the second-breathiest clip as the
   flattest. Measure frame-wise across the whole utterance.
2. **A high-frequency ratio is not a breath detector.** Fricatives are
   unvoiced broadband noise, so "th", "s" and "h" all score as
   breathing, and a line with no breathing in it looks breathy. Require
   unvoiced AND broadband AND **sustained past 110 ms**; consonants run
   40-90 ms, breaths run 150 ms and up.
3. **Never build the metric to fit the theory.** A hunch that contempt
   meant crisp consonants produced a metric that ranked the *worst*
   candidate first. The variants a human confirmed were the breathy,
   pause-heavy ones. Listen first, then find the number that agrees.

The working order: generate a small labelled set, have a human sort it,
then find the measurement that reproduces their sort. A metric that has
never been checked against ears is a hypothesis, not an instrument.

## Audio references (ref2va) — PROVISIONAL, NEEDS ANALYSIS

`MiniMaxH3ReferenceToVideo` accepts up to **three standalone audio
references** (`ref_audios.ref_audio_0..2`) alongside the ref2va
checkpoint (`minimax_h3_ref2va_pruned_int8_convrot`). So an emotion or
voice *library* is mechanically possible. What is not yet established is
whether **emotion** transfers or only **identity**.

**Framing that matters:** prompting is how you AUTHOR a palette;
references are how you REUSE it. References do not remove the need for
prompt engineering, they let a palette you worked to build be recalled
across many lines, and may be steerable on top for an extra dimension.

Findings so far, all provisional:

- **You must DECLARE the reference in the prompt.** Passing `ref_audio_0`
  without naming `<Audio 1>` in `subject_definitions` and
  `retention_analysis` produced continuous noise, not speech: 3.7 s
  "voiced" in a 3.78 s clip on every cell. Declare it the way the
  reference implementation does, with a subject definition, a summary
  line about reuse, and a retention entry.
- **"Preserve the performance" nearly silences it.** With a retention of
  *voice_timbre_and_performance*, output collapsed to 0.06-0.08 s of
  voiced audio. Suspected cause: demanding the reference's delivery while
  also demanding different words puts the model in conflict. Note the
  reference implementation says "Do not repeat its words" in **both**
  modes, which reads like a scar from this exact failure.
- **"Identity only" behaves.** *voice_identity_only*, the mode written to
  let acting direction override reference cadence, produced healthy
  1.58 s reads.
- **Reference plus prompt steering is the promising cell.** Healthy
  duration (1.56 s) with both a reference and an acting direction.
  Operator flagged it as the one worth pursuing.

**Open, needs a listening pass:** whether identity-only transfer carries
any emotional colour or only timbre. If only timbre, this is a *voice*
library and every palette still has to be prompted. Artifacts were
audible in the batch and have not been characterised.

**A measured way to answer it (2026-08-10).** This is a derivative
question, not only a listening question: hold identity fixed, vary the
REFERENCE's emotion across a small ladder, keep the prompt identical,
and measure whether the output's emotional acoustics move. We already
have the output-side instrument in `driftmeter.breath_events` (contempt
reads as few long breaths, exhaustion as many spread ones). If breath
structure tracks the reference, emotion transfers; if it stays pinned to
the prompt while only timbre follows, it is a voice library. Run it
inside the one cell that behaves (reference plus prompt steering), since
undeclared references produce noise and performance-preservation
collapses the output. Ears then confirm rather than adjudicate.
Reasoning in
`/mnt/work/ai/Training/Minimax/h3/interpretability-crossover-2026-08-10.md`
(B1).

## Known artifacts

- **Lead-in idling.** Speech often starts 1.0-1.9 s in with room tone
  before it. It is not a fixed cost: emotional urgency removes it
  (joy started at 280 ms, grief 680 ms, flat reads 1420 ms). Prompting
  "start immediately" barely helps (1920 -> 1500 ms).
  **Do not fight the lead-in with prose.** One render each, same seed
  and line, so treat as a direction rather than a rate:

  | prompt tail | speech starts | dead air | mid band | speech RMS |
  |---|---|---|---|---|
  | (nothing) | 1920 ms | 37% | +5.9 dB | 0.051 |
  | "begins speaking immediately, no pause, no silence" | 1500 ms | 29% | +6.2 dB | 0.055 |
  | "a brief half second of quiet room tone, then she speaks" | 1920 ms | 37% | **+8.9 dB** | **0.074** |

  Demanding an immediate start bought 420 ms of a ~1900 ms lead and
  changed nothing else. **Describing** a run-up did not shorten the lead
  at all but came back +3 dB in the midrange and noticeably hotter, i.e.
  a better-supported voice. So the lead-in is structural, and naming it
  in the prompt appears to buy quality rather than waste. Trim it at
  playback if it bothers you; do not prompt it away. (Caveat: this A/B
  predates the containment format below, and mid-band level is a crude
  stand-in for "sounds good" — louder and fuller can still be worse.)
- **A level step at ~20 ms.** Every clip opens with ~20 ms of near
  silence then the noise floor arrives with a +10 to +17 dB step, a VAE
  edge artifact at t=0. Measurable, and in practice inaudible in mpv;
  it was VLC that made it sound like a hiccup. Fade the first 20 ms if
  it ever matters.
- **Truncation.** Below ~3.8 s clips frequently end with speech running
  into the final frame. Check whether the tail is under 0.1 s.

## Practical

- Launch through `benchmarks/scripts/queue_scene.py` with a minted
  per-utterance graph, never a hand-posted payload.
- Same graph and seed returns a **cached** result and reports
  "Prompt executed in 0.00 seconds". Change the seed to force a real run.
- `queue_scene` polls on a ~20 s interval, which dwarfs a 0.7 s
  generation. Use `--no-wait` and drain the queue for batches; 30 cells
  render in about 50 seconds.
- Working template: `workflows/sweep/sweep_s5_l05.api.json`.
- **The live surface is chatlab**,
  `/mnt/work/ai/apps/h3-longform/chatlab/server.py` (stdlib only,
  `python3 chatlab/server.py`, http://127.0.0.1:8791). Type a line, H3
  speaks it back as an inline 88px video with audio-seconds, gen-seconds
  and RTF shown per reply. It mints a per-utterance graph and launches
  through `queue_scene.py`, sizes clips to 90 frames capped at 107, and
  uses the containment format. Echo mode by default; set `CHAT_URL` /
  `CHAT_MODEL` to any OpenAI-shaped endpoint for
  real chat. The mic button records and posts but **no ASR is wired** —
  the interesting version of that path is feeding the clip back in as a
  conditioning reference, not transcribing it.
- A/B by ear with
  `mpv --keep-open=yes --force-window=yes --osd-playing-msg='${filename}' file...`
  and `<` / `>` to step between takes.
