# Crossover: LLM interpretability methods applied to H3, the drama, and the audio work

2026-08-10. Written after judging the Balanced Circuit Distillation v2 spec
(now parked in `/mnt/work/ai/Training/distillation`). That project is on hold
until the drama and the frame-level work advance, but its METHODS are free
and several of them land directly on problems we already have open.

One file rather than three, tiered by how much I believe it:

- **AH HA** — I think this is right, we can run it soon, and it attacks a
  problem that is currently stuck.
- **OH MY MAYBE** — genuinely exciting, plausibly right, needs a real test
  before anyone builds on it.
- **HMMM** — interesting, unresolved, or a caution. Includes the ones I
  talked myself partway out of.

Standing constraint that shapes every transfer: **their methods assume cheap
forward passes.** A text model runs in milliseconds; our forward pass is 25
steps over minutes. Any method that needs many runs costs 100x more here.
So the transfers that survive are the ones that reuse ONE run, which is why
`H3TrajectoryBank` turns out to be the enabling instrument for most of this.

---

# AH HA

## A1. Invariance triangulation, and we already own the ladder

**Their idea:** BF16, QAT-unquantized and Q4 checkpoints are not new
knowledge, they are controlled perturbations of the same capability.
Whatever survives all of them is a stable functional abstraction; whatever
moves is a brittle implementation detail.

**Ours for free:** we already have the perturbation ladder on disk and
measured. int8 convrot, W4A8, BF16, MXFP8 (dead), plus the turbo LoRA at
various step counts. We have been treating these purely as a
speed-versus-quality tradeoff. They are also an **instrument**.

**The claim:** run the same seed and prompt through two or three
quantizations and diff the outputs. Content that survives quantization is
something the model committed to. Content that changes is underdetermined.
That gives an artifact detector with no human in the loop, which is exactly
what the playback bottleneck needs.

**Why I believe it:** it explains a thing we already saw. Quantization
changes the weights without changing the intent; a genuine choreographic
beat should be robust to that, a smear or an invented flock should not.

**Cheapest test:** one scene, same seed, int8 versus W4A8 (both already
linked). Diff the decoded frames and the latent jerk profiles. If the
divergence map concentrates on the regions we independently call artifacts,
the instrument works. Half a day, mostly GPU-idle time.

**Payoff if true:** every set awaiting playback could be pre-sorted by
"how much of this is prior-committed versus underdetermined," and P2 stops
being a wall of undifferentiated clips.

## A2. The beat-duplication question has an invariance answer

**The open question:** two backflips become four. Is that the model's
action-density prior fighting dilation (a committed decision), or is it
instability under a longer timeline (noise)?

**The test A1 makes available:** if the extra beats appear under one
quantization and not another at the same seed, they are not a prior, they
are instability. If they appear identically under all of them, the prior
explanation is right and the anchor ladder is the correct fix.

That is a clean fork on a question we have been arguing from theory, and it
costs two renders.

## A3. Reachability times observability is the answer to "we built an allocator, not a meter"

**This is the best single idea to steal, and it lands on our worst open
problem.**

The oracle crisis from 08-09: `|d3|` correlates 0.960 to 0.977 with `|d1|`
in the value domain, so the score is closer to motion energy than to jerk,
and quantile thresholding means it cannot abstain (3.06x dilation handed to
a clip with exactly zero trajectory jerk).

**Their frame:** a mode is worth spending capacity on only if it is BOTH
*reachable* (its state actually changes when the input changes in a way we
care about) AND *observable* (its state materially affects the output we
care about). High activity with low downstream effect is bookkeeping. Keep
only the both-high modes.

Our oracle currently measures neither. It measures activity, which is the
exact cell their 2x2 tells you to discard.

**And their measurement method transfers directly.** Their section 8.2
insists reachability be measured with *paired semantic perturbations*, not
Gaussian noise: change the thing you care about, hold everything else, and
see which internal states move. For us that is trivially available: **generate
the same choreography at two speeds.** The tokens whose latent state changes
between the slow and fast version are the tokens that motion speed actually
reaches. Tokens that look hot in both are hot for some other reason, which is
precisely the textured-body-passing-a-location confound we diagnosed.

**Cheapest test:** we may already have the pairs. The livesmear and jerkset
renders vary burst type at fixed everything else, and the mirror set varies
spatial distribution at fixed choreography. Failing that, one paired render
(same scene, 1x and 0.5x content speed) plus numpy on the saved latents.
No new nodes.

**Why this matters more than the VAE MTF profiling route:** MTF profiling
gives an absolute capacity number but needs synthetic gratings and a
calibration campaign. This gives a per-token *relevance* measure from two
real renders, and it directly separates the two things the value domain
conflates. Do this one first.

## A4. The model already ships the signal we are building machinery to approximate

**The find that made this click:** Gemma's router carries a learned
`per_expert_scale`, a trained per-expert importance scalar sitting in the
checkpoint, while the spec proposes elaborate machinery to estimate expert
importance without noticing it. By the spec's own decision rule, that free
scalar is the baseline everything else must beat.

**Our exact analog:** H3 co-generates audio. The audio track is the model's
own confession of where it thinks the action beats are, produced free with
every render. We are building a jerk oracle to infer action structure from
video latents while the model is literally telling us, in another channel,
where it thinks the impacts land.

This upgrades the foley confession metric from "a clever QC trick" to
"the cheap baseline the oracle has to beat." Reframed that way it belongs
in the paper's ablation table, not the appendix.

**Cheapest test:** onset-detect the baseline audio, correlate onset density
against the video jerk profile over the same spans, on clips we already
have. Pure DSP on existing outputs, no GPU.

## A5. Diversity-aware selection is our corpus-bias rule with math

We already have "vary every axis except the one being measured," minted from
getting it wrong twice. Their version adds the objective: select for
components that *span* distinct behavior rather than duplicating each other,
and they report that diversity-aware selection is the dominant design choice
in the published baseline.

**Where it bites immediately: casting.** The Elizabeth wave produced 12
candidates and the finding was "seed dominates apparent age over age
clauses," which is a diversity failure stated in other words. Twelve
candidates that cluster are worth less than six that span. Score the
candidate set for spread before rendering more, not after.

**Also:** ATOS benchmark prompt selection, and drama shot-card variety.

---

# OH MY MAYBE

## B1. The ref2va emotion question is a Jacobian question, not a listening question

**The open question flagged in the voice lab:** does an audio reference
carry EMOTION, or only IDENTITY? Currently scheduled as a listening pass.

**Their method:** derivative matching. Do not only ask what the output is,
ask **how the output changes when the input changes**. A transfer that works
has a smooth, meaningful derivative with respect to the thing you varied; one
that ignores the input has a flat derivative; a broken one is chaotic.

**Restated for us:** hold the identity fixed and vary the reference's
EMOTION across a small ladder, keep the prompt identical, and measure whether
the output's emotional acoustics move. We already have the output-side
instrument: `driftmeter.breath_events`, the working discriminator built on
08-09 (contempt reads as few long breaths, exhaustion as many spread ones).

If breath-event structure tracks the reference's emotion, emotion transfers.
If it stays pinned to the prompt while only timbre follows the reference, it
is a voice library and every palette must still be prompted. That is a
measured answer to a question currently scheduled for ears, and the ears then
confirm rather than adjudicate.

**Why only "maybe":** the ref2va cells are still poorly characterised
(undeclared references produce noise, "preserve performance" collapses output
to 0.06 s), so the experiment has to run inside the one cell that behaves,
reference-plus-steering. Small design risk.

## B2. Base-versus-turbo agreement as a per-clip confidence signal

The turbo LoRA is itself a distillation of the base model, which makes
base-versus-turbo a distillation-invariance pair in the exact sense A1 uses.
Where the 25-step base and the 4-to-7-step turbo agree, the content is
strongly prior-committed. Where they diverge, it is underdetermined.

Turbo is cheap (RTF 0.14 on the audio path, and the scout-with-turbo doctrine
already exists), so this is the cheapest possible second opinion.

**Caution that keeps it out of AH HA:** we measured that turbo at 7-8 steps
collapses the midrange, so divergence may measure turbo's own damage rather
than the base model's uncertainty. The test needs the good turbo cell
(5 steps at LoRA 0.5) and a control on content we already agree is clean.

## B3. Our own measurement has an always-on blind spot, same shape as their error

The spec's one real failure was missing an always-on dense path that carries
27% of active computation, because every signal it defined read the routed
experts only.

**Ask the same question of ourselves and it stings:** the jerk oracle
profiles video latent tokens. The audio rows are always present, always
active, and carry the action structure, and the oracle is blind to all of
them. That is the identical error in a different costume.

The cross-modal oracle (video jerk versus audio onset density, where
video-hot-but-audio-quiet flags camera-pan inflation) stops being a nice-to-have
and becomes the fix for a known structural gap in the instrument.

## B4. Choose the knee instead of choosing a quantile

Their architecture-selection method: do not pick the student width by taste,
fit cheap local versions at several budgets and find the knee in the
quality-versus-budget curve.

**Transferred:** stop picking dilation by a fixed quantile q. Run the cheap
6-step probe at several dilation factors, build the per-clip curve, and take
the knee. This is a second independent route to absolute calibration, it
reuses the probe graph we already have, and unlike the quantile it can return
"this clip's knee is at 1.0x," which is the abstention the oracle currently
cannot express.

## B5. Failure-directed curriculum, applied to the drama

Their loop: a failure identifies a missing circuit, and that generates or
retrieves the data that exercises it.

We do a manual version already (TUNING symptom rows, the liberty ledger, cast
re-rolls). The upgrade is to treat the accumulated failures as a **standing
regression corpus** rather than a changelog: negative clauses do not bite,
the world-morph opening, seed dominating age clauses, sword cutoff on static
masks. Every new prompt contract or node default gets checked against the
whole corpus, not just the failure that motivated it.

Cheap, unglamorous, and it is the difference between notes and a test suite.

---

# HMMM

## C1. Correction toward error is a failure mode we also have

v2 confidently "corrected" a previously-right belief into a wrong one, and
the correction read as diligence. We have reversed rulings at least twice
(composite rejected then reopened under manual masks; freeze rejected then
hard-cell ruled).

**Candidate doctrine:** a ruling that REVERSES a prior ruling should require
more evidence than the original did, not less. Novelty is not evidence.
I am not certain this is worth minting as a hard rule, because our reversals
were both driven by real new information. Filing it as a question.

## C2. The transfer economics run the wrong way, and the trajectory bank is the workaround

Almost every method in their toolkit assumes you can run the model many times
cheaply: perturbation ladders, patching, disagreement mining, best-of-N.
Our forward pass is minutes.

The consequence is a selection rule for everything above: **prefer methods
that extract more from ONE run.** The trajectory bank (bank every step's
estimate once, analyse offline forever) is the instrument that makes A3, B4
and the early-oracle work affordable. It deserves to be treated as core
infrastructure rather than a measurement side-quest.

## C3. ATOS as a data engine is their loop, and now it has gates

Lateral idea I (finetune on de-roped outputs to fix natively what we repair
at test time) is exactly their "detect failure, repair at test time, distill
the repair" loop. What we lacked was experimental discipline, and their spec
supplies it: a mandatory matched-parameter control, matched training budget,
and a pre-registered negative result that still counts as an answer.

Still HMMM because the artifact-amplification risk is real and the corpus
bias rule bites hardest here.

## C4. A 5-6B reasoning student would fill a hole we already have

Parked with the project, but worth restating so it is not lost: our cost-tier
routing wants a cheap local tier for triage, prefetch and telemetry so those
never wake an expensive model, and the fabric currently offers only the 27B.
The distillation project's deliverable is exactly that shape, and it would be
one we shaped. This is the argument for un-parking it later.

## C5. What I could not make transfer

Honest negatives, so nobody re-derives them:

- **Sparse autoencoders / feature dictionaries.** Attractive, but they want
  a token stream with clean semantic boundaries and enormous sample counts.
  Our latents are 4-frame spans of continuous motion and each sample costs
  minutes. Not now.
- **Layer-local regression.** Assumes we are building a student. We are not.
- **Frozen-router probes.** H3 has no router. The nearest analog would be
  freezing a base-model jerk profile as a probe during LoRA training, which
  is a thin idea until we are actually training something.
- **Path patching for causal validation.** Correct in principle and
  prohibitively expensive at video forward-pass cost. The invariance ladder
  (A1) is the affordable substitute: it answers a weaker question much more
  cheaply.

---

# If I had to pick three

1. **A3**, paired-speed reachability on saved latents. It attacks the
   oracle crisis with two renders and numpy, and the oracle is load-bearing
   for both ATOS and any weave scheduler.
2. **A1**, the quantization invariance ladder. It is the only idea here that
   could reduce the playback backlog rather than adding to it.
3. **B1**, the Jacobian framing of the ref2va emotion question. It converts
   an open question scheduled for ears into a measurement, and the drama's
   whole voice-library plan depends on the answer.

A4 (foley as the baseline the oracle must beat) is nearly free and should
ride along with whichever of these runs first.
