# Does audio have to degrade as a chain extends? First read, 2026-08-09

Question from the operator: field reports say audio quality decays as a
context loop keeps extending, and that feels avoidable if the chain never
leaves latent space.

**Short answer: mostly yes, and two independent projects already do it.
The remaining decay has three other causes, only one of which is about
latents.** Nothing below was measured by us yet; it is all code reading.

## The four candidate causes

**1. Audio VAE round trip per link — already solved upstream.**
`ComfyUI-MiniMaxH3-Contex-Loop` has `_audio_tail_from_latent`
(`reference/ComfyUI-MiniMaxH3-Contex-Loop/nodes.py:181`) whose docstring
says outright that it slices the audio tail out of the previous latent
"skipping the decode -> re-encode round trip". It even compensates the
signed sub-step overhang between the 40 Hz audio grid and the 24 fps
video grid (124 frames want 206.67 audio steps and get 207, +0.33; 260
frames want 433.33 and get 433, -0.33). So the latent path exists and is
grid-correct. A user who wires the waveform input instead of
`context_latent` pays generation loss on every link; that is a wiring
and defaults problem, not a missing capability.

**2. Post-processing the seam — the sharpest finding, and it is not
about latents at all.** `minimax-h3-voice-api` (MIT) carries this
comment verbatim in `engine.py`: *"FLAC-to-FLAC copy preserves the exact
decoded H3 waveform. Do not loudness-normalize, silence-strip, or
crossfade a latent-matched seam; those operations were part of the
flatter Ref2VA sound."* If the join was matched in latent space, then
normalising, trimming silence, or crossfading across it actively
destroys the match. A chain that sounds worse every link may be losing
it in ffmpeg, not in the model.

**3. Video context still round-trips through pixels, every link.** In
`Contex-Loop`, the video tail arrives as decoded IMAGE frames and is
re-encoded with `vae.encode(tail)`
(`reference/ComfyUI-MiniMaxH3-Contex-Loop/nodes.py:370`, and a per-frame
variant at :394). There is no latent path for video context the way
there is for audio. Since H3 generates audio and video jointly,
degrading the video context plausibly drags the audio with it. This is
the obvious asymmetry to fix and the first thing worth measuring.

**4. Pure autoregression has no anchor.** Every link conditions on the
previous link's own output, so error compounds by construction. Our
prior-art note
(`/mnt/work/ai/Training/Minimax/h3/long-form-continuation-and-incontext-regeneration.md`)
already argues the general case: **anchored** in-context regeneration,
where each chunk is also pulled back toward a ground-truth source, does
not compound the way pure continuation does, and MiniMax's own 2K path
is exactly that. This is the real structural difference between this
repo's direction and ours, and no amount of staying in latent space
fixes it on its own.

## Context length: asymmetry is legal and underused

`audio_context_length` is a separate input from the video
`context_length`, converted with `rt = round(a_frames / FPS * AUDIO_HZ)`,
so it is expressed in video frames purely as a unit convention. Nothing
stops you asking for far more audio history than video history. The
voice-api project pushes this to about **240 frames, roughly 10 seconds
of "direct latent voice memory"**, with `anchor_mode: head` and only 22
frames of video context. That is a strong hint that the useful setting
is deeply asymmetric, and it matches what our own prior-art note
predicted before either repo was read.

## What this hands back to our own pipeline

**LanPaint's H3 audio schedule correction is the item to chase.** It runs
the audio rows of the AV pack on a *shifted* sigma schedule
(`sigma_audio = time_shift_sigma(sigma_video, shift_v, shift_a)`) and
then applies a velocity correction because the flat-grid output
overshoots on audio rows: `x0_true = x + c * (x0_flat - x)` with
`c = Flow_a / (Flow_t * slope_a)`.

Open question for ComfyUI-MAINodes was: `H3InjectSchedule` computes one
sigma array and hands a **truncated** slice to a nested AV latent, so
does the audio get shifted wrongly at the injection point?

**CHECKED 2026-08-09, and the answer is no. Our injection is safe.**
ComfyUI does not give audio its own schedule at all; it takes the other
road. `ModelSamplingAV` exposes `audio_scale = shift / audio_shift`
(12.0 / 3.0 = 4.0 at H3 defaults) and `comfy/model_base.py` scales the
audio slice by it in `process_latent_in` (:2132) and divides it back out
in `process_latent_out` (:2135). Its own docstring: "Carrying the audio
latent scaled onto the video schedule makes the pack an ordinary
single-schedule flow latent whose audio target is scaled by
audio_scale."

The load-bearing property is that `audio_scale` is **a ratio of two
constants**. It does not depend on the sigma schedule, the step index or
the step count, so slicing the schedule cannot desynchronise it. Any
contiguous piece of the schedule stays correct for both streams. This
also explains why LanPaint needs explicit shift math where we need none:
it runs its own sampler loop over the flat pack and therefore has to
reconstruct by hand what `ModelSamplingAV` does by scaling the latent.
Same physics, two implementations. No action for us.

**Two independent votes for hard latent masks.** LanPaint binarizes its
latent mask at 0.5 inside the sampler and only reintroduces softness
after decode, in pixel space. We reached the same conclusion separately
when the V2V freeze default was changed to hard latent cells. Two
projects converging on "latent masks want to be hard, feathering belongs
in pixel space" is the strongest evidence we have for that rule.

**Temporal mask pooling should be union, not average.** LanPaint
max-pools a mask over each 4-frame token window, on the stated grounds
that averaging "can erase sparse temporal strokes entirely". Our hold
map already takes the max over each token's frames, so we agree; worth
keeping that explicit when the editor's per-frame masks eventually meet
the token grid.

**Keyframed masks should morph by signed distance field, not lerp.**
LanPaint interpolates between keyframed masks through an SDF level set
with centroid translation compensation, which keeps edges sharp under
motion instead of cross-fading two shapes. That is a better answer than
the naive interpolation we sketched for the editor's future keyframe
mode.

## Where we think these approaches actually break

Stated as predictions, so they can be wrong in public.

1. **No anchor is the real ceiling.** Everything else on this page is a
   constant-factor loss per link; the missing anchor is a compounding
   one. A chain can be perfectly latent-pure and still drift, because
   nothing ever pulls it back toward a ground truth. Prediction: quality
   versus link count falls roughly geometrically without an anchor and
   roughly flat with one.
2. **Continuity is carried by a tail, and a tail is not memory.** State
   outside the context window is simply gone (the red-key problem). Any
   fix built only from longer tails buys linear cost for sublinear
   memory. The interesting design space is what to carry *besides* a
   tail.
3. **The video path is the weak stream, not the audio one.** Audio has a
   latent route and video does not, so per link the video context eats a
   full VAE round trip. If a chain's audio degrades, suspect the video
   context dragging the joint generation before suspecting the audio.
4. **Seam post-processing is self-inflicted** and probably explains a
   share of the field reports on its own.

## Next, cheap first

1. ~~Verify the audio schedule question in the stock H3 nodes.~~ DONE,
   2026-08-09: no problem, see above.
2. Chain three links with `context_latent` wired versus the waveform
   path, same seed, and listen to link 3. Isolates cause 1.
3. Same chain, then repeat with a normalise/crossfade pass over the
   joins. Isolates cause 2, which costs nothing to avoid if true.
4. Measure quality against link count out to 6-8 links, with and without
   an anchor. This is prediction 1 and it is the one worth being right
   about, because it decides whether our approach differs from theirs by
   a tweak or by a generation.
