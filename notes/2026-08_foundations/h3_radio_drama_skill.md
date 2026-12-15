---
name: h3-radio-drama
description: Produce the internal historical radio-drama project (voice casting, voice contact sheets, emotional direction, episode assembly) on MiniMax-H3. Use when authoring drama scenes, casting characters from historical portraits, building or extending voice sheets, directing emotional speech, or assembling multi-scene episodes. INTERNAL PROJECT - never push outputs or prompts to public repos.
---

# H3 radio drama production

Doctrine from the 2026-08-08 founding session, every rule operator-verified
in playback or listen. Companion: the `minimax-h3-prompting` skill carries
the prompt contracts (base + full-reference); this skill carries the drama
production layer on top.

## 0. Visibility

This project is INTERNAL. Workflows, prompts, voice sheets, and episodes
live in the h3 repo (local-only) and ComfyUI-ModelCatalog (private GitHub)
only. Nothing goes to ComfyUI-MAINodes, the Pages demo, or Reddit without
an explicit operator release call. Check the target repo is private before
any push.

## 1. Casting: portraits -> people

Cast historical figures FROM their actual portraiture (public domain, no
likeness risk, and the sources did the casting).

- Grab 2+ portraits per figure, different artists/decades if possible.
  Verify visually that they are different paintings; Commons filename
  redirects can hand you the same painting twice.
- **VERDICT (operator, A/B on film): DIRECT painting->period is the
  way.** With in-contract insurance ("a film of a living person, with
  nothing of a painting's surface in it") the direct jump keeps the
  paintings' austere, unsettling gravity - which CAST the character
  (operator: "she's creepy, which suits a Bloody Mary well"). The modern
  wash produced perfect cross-scene consistency but softened her into
  someone too young and pleasant; washes launder severity along with
  varnish. It remains available for figures whose portraits are too
  degraded to jump direct.
- **CROWN THE ANCHOR**: direct re-rolls the face each scene (the desk
  scene drifted older). Fix: after the first direct render the operator
  likes, that render's FRAMES become the identity refs for every later
  scene - photographic anchoring with the painting-derived face. First
  render casts them; every render after hires them back.
- Reference-use language (adapted from MiniMax's own co-op skill): use the
  refs "only for identity mapping: recognizable facial structure,
  proportions, and distinctive traits; do not inherit the source's stiff
  posing, painted surface, or flattened style."
- Name the features shared by BOTH portraits in subject_definitions; the
  prompt attributes everything else to painting style.

## 2. Voice contact sheets

The audio analog of the five-view sheet. Per character:

- **Anchor first, in costume, in period setting.** Appearance conditions
  voice when no audio ref exists (confirmed: modern dress shifted the
  voice), so the ref-free anchor MUST be generated in full period dress.
  Describe the voice concretely from sources where they exist (Mary:
  "low, rough, carrying, almost like a man's" - Michieli).
- **Registers via ref2va**: each emotion sample references the anchor's
  AUDIO as <Audio 1> (timbre) plus an anchor frame as <Picture 1>
  (face). Always include the split clause: "only the timbre is
  referenced; the delivery in the target is [X]" - in BOTH
  subject_definitions and retention_analysis.
- **Refs pin voice, look only primes it** (confirmed): downstream scenes
  may dress the character freely as long as every speaking scene carries
  the timbre ref.
- Sheet lives in train/output/voice_sheets/<name>/: labeled wavs +
  staging mp4s + a concat listen strip.

## 3. Directing emotion (the ceiling map)

- **Prosody follows NAMED direction, not staging.** Over-the-top delivery
  text beats scene-context for command and anger. This is the INVERSE of
  the visual/foley gap-filling rule. Write the delivery: "THUNDERS at the
  top of her voice, each word landing like a hammer blow."
- **Percussion forces dynamics**: a palm slam or fist hammer adjacent to
  the line drags the voice's dynamic range up with it.
- **Reactive beats an off-screen partner**: anger answered a defiant (S2)
  voice better than posed anger. Give extremes a trigger and a target.
- **Words are prosody-bounded; wails are not.** Speech carrying text
  stays in a bounded register no matter the direction; wordless
  vocalization (keening, sobs, screams without words) reaches true
  extremity. WRITING PROTOCOL: dialogue carries meaning at survivable
  registers; non-verbal beats carry the emotional peaks. Stage the line
  beside the scream, never inside it.
- Written pauses inside <d> ("When I am dead... and opened...") are
  legitimate punctuation and can be paired with per-pause delivery notes.
- **Described speech without <d> content gap-fills as invented
  pseudo-language** (the mumble). Every mention of a voice in a prompt
  must choose one of three: SCRIPT it (verbatim <d> line), DISTANCE it
  by design ("a low indistinct murmur, too distant to make out words"),
  or CUT the voice mention. Liturgy gets real fragments via
  <d>[Latin] ...</d>. Audit rule: grep the prompt for
  speaks/voice/murmur/blessing/dictating before queueing.

## 4. The staging rig

Radio-drama audio is generated WITH video at throwaway quality (0.4 MP):
H3 grounds audio in visible events, so the discarded picture buys
spatially coherent staging (footsteps that cross rooms, doors that sound
far). Spend pixels as scaffolding for sound. Final-mix scenes that need
watchable video render at 0.7+ MP instead.

## 5. Episode assembly (adapted from MiniMax's MV skill)

- **10-second test first**: one or two shots to verify character, scene,
  and audio style before committing to a full episode.
- Episodes exceed single-generation limits: storyboard into 5-8 s scenes,
  connect with tail/head frame continuation (FL2VA validated: end pins
  act as pose guidance and do not fight retiming at inject 0.70), hard
  cuts at beat boundaries, and align everything to a master audio track.
- Voice consistency across the episode = every scene refs the character's
  anchor wav. Scene-to-scene ambience continuity belongs in a shared
  overall_soundscape house style per location.
- Verbatim primary-source lines (Guildhall, Cranmer, Latimer) beat
  invented dialogue; keep a per-episode source sheet.

## 6. Production traps (all hit once already)

- H3's audio VAE emits 32 kHz; every mp4 carries 32 kHz AAC and some
  players decode it as silence. EVERY concat/grid/sheet tool resamples
  to 48 kHz AAC + faststart.
- Autogrow inputs in API-format graphs use dotted 0-based paths
  (ref_images.ref_image_0, ref_audios.ref_audio_0), not the UI's flat
  1-based names.
- LoadAudio reads from the ComfyUI input dir; extract anchor audio with
  ffmpeg -vn -acodec pcm_s16le -ar 44100 into input/ first.
- Reference conditioning needs the ref2va checkpoint (w4a8 needs
  ComfyUI 0.31+); fl2va handles T2VA/I2VA/FL2VA.
- All launches via benchmarks/scripts/queue_scene.py, as everywhere.
- Official upstream skills live in reference/MiniMax-H3-official/skills/
  (gitignored drop-in): h3-prompt-writing carries the canonical contract
  references; the style skills carry staged-approval production patterns.
