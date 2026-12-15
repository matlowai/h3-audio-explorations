# Village Zero TTS bakeoff

- run: `2026-09-06T23-40-46`
- generated from: `/mnt/work/AI/embodied-run/village-zero-tts-bakeoff/results/2026-09-06T23-40-46`
- captured at: 2026-09-06T23:57:56-0400
- host: blackforge kernel 7.0.0-30-generic
- driver: 610.43.02  CUDA toolkit: 13.3, V13.3.73
  - GPU0 NVIDIA RTX PRO 6000 Blackwell Workstation Edition (00000000:01:00.0) 97887 MiB
  - GPU1 NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (00000000:81:00.0) 97887 MiB
- repo revision: `ab2480eb826b5ba4ee6b9cd8d535c1450b8ea3d1`
- audio.cpp: `f6277c1695a83cf388a8282c1c1a8757cf626f18`
- h3 voice api: `6abe8fd3cab3affba591c4e62ce6ec6ae046dec3`

## Metric provenance

- **asr**: REAL - audio.cpp qwen3_asr 
- **speaker_similarity**: REAL - speechbrain/spkrec-ecapa-voxceleb 

## Per-family provenance and yield

| family | checkpoint | runtime | precision | GPU | rows | candidates | valid | cold load s |
|---|---|---|---|---:|---:|---:|---:|---:|
| voxcpm2 | `openbmb/VoxCPM2` | audio.cpp | bf16 | 0 | 18 | 54 | 54 | - |
| fish | `fishaudio/s2-pro` | audio.cpp | bf16 | 0 | 18 | 72 | 72 | - |
| moss | `laion/moss-tts-local-transformer-4.55b-voice-acting-v2-sft-dpo` | transformers-upstream | bf16 | 0 | 18 | 168 | 166 | 16.507 |
| h3 | `minimax_h3_ref2va_pruned_int8_convrot` | minimax-h3-voice-api | int8_convrot | 1 | 18 | 72 | 65 | - |

Wall times on different GPUs are NOT a like-for-like comparison. audio.cpp and MOSS ran on GPU0; H3 ran on GPU1 with its ComfyUI instance. Rows carry their own GPU and the affected rows carry a caveat.

## Capability and parity verdicts (spec s.9, s.28)

| family | parity | measured verdicts |
|---|---|---|
| h3 | **PASS** | supports_candidate_pool=PASS, supports_plain_tts=PASS, supports_reference_clone=PASS, supports_reference_transcript=PASS |
| voxcpm2 | **FEATURE_PARITY_FAIL** | supports_plain_tts=PASS, supports_reference_clone=PASS, supports_reference_plus_direction=FAIL, supports_reference_transcript=PASS, supports_voice_design=PASS |
| fish | **PASS** | supports_inline_span_control=PASS, supports_nonverbal_events=PASS, supports_plain_tts=PASS, supports_reference_clone=PASS, supports_reference_transcript=PASS |
| moss | **UNTESTED** |  |

- **h3**: specialized voice API is the H3 path (spec s.4). Renders bypass queue_scene.py by sanctioned exception and therefore get no render_ledger.csv row.
- **voxcpm2**: audio.cpp VoxCPM2 controllable cloning did not clear the sibling-take band, or spoke the direction aloud. Per spec s.2 A3 test upstream voxcpm and use whichever path is stronger.
- **fish**: Fish's defining feature for Village Zero is free-form inline acting direction. Verdict is from the sibling-take band plus an ASR literalness check, not from documentation.
- **moss** (smoke re-run): This entry is an INSTALL_FAIL from a RE-RUN, not a capability finding. The MOSS smoke passed earlier in this session on GPU0; the capabilities file was then overwritten by a later single-family invocation (fixed: the script now merges). The re-run OOMed because production ComfyUI :8188 (pid 207716) grew from about 1 GB to 41.8 GB on the shared GPU0 during the run, leaving 14.7 GiB free against MOSS's roughly 20 GiB need. That instance is systemd-owned and runs --gpu-only, so it never releases; /free and restart are both forbidden here, so the re-run was not retried on GPU1 either, because :8189 also runs --gpu-only and an OOM there would break a production instance.
- **moss** (durable evidence): supports_reference_clone and supports_reference_plus_direction are demonstrated by 64 successful reference-conditioned rows with a real speaker-embedding similarity to the anchor, and the empty-instruction clone baseline of spec s.15 ran on all three ripple states. [{"moss_ok_candidates": 213, "reference_conditioned_ok": 64, "empty_instruction_clone_baseline_ok": 24, "median_speaker_sim_to_reference": 0.5392}]
- **moss** error: `INSTALL_FAIL OutOfMemoryError: CUDA out of memory. Tried to allocate 48.00 MiB. GPU 0 has a total capacity of 95.01 GiB of which 61.00 MiB is free. Process 207716 has 41.79 GiB memory in use. Process 3529100 has 38.76 GiB memory in use. Including non-PyTorch memory, this process has 14.34 GiB memory`

## MOSS checkpoint calibration (spec s.27)

spec s.27: 3 cases x 4 candidates per checkpoint, direct upstream inference, one checkpoint resident at a time

| checkpoint | valid rate | median WER | median RTF | cold load s | peak VRAM MiB |
|---|---:|---:|---:|---:|---:|
| moss_v2 | 1.000 | 0.000 | 0.490 | 13.577 | 60796 |
| moss_v2-sft | 1.000 | 0.000 | 0.485 | 16.333 | 60666 |
| moss_v2-sft3 | 0.917 | 0.000 | 0.488 | 14.345 | 60666 |
| moss_v2-sft-dpo | 1.000 | 0.000 | 0.489 | 14.869 | 60666 |

- provisional promotion: **moss_v2-sft-dpo** (`laion/moss-tts-local-transformer-4.55b-voice-acting-v2-sft-dpo`)
- basis: MEASURED PROXIES ONLY, no human listened: valid-candidate rate, then median ASR WER, then worst clipping, then median RTF. Spec s.27 ranks by human listening; every calibration clip is a Stage 1 group in the dashboard so this can be overturned.

## Runtime table (warm rows only, per family)

| family | median RTF | median x realtime | median wall s | median audio s | peak VRAM MiB |
|---|---:|---:|---:|---:|---:|
| fish | 0.380 | 2.633 | 2.009 | 5.271 | 52897 |
| h3 | 4.752 | 0.210 | 26.073 | 5.801 | 53316 |
| moss | 0.492 | 2.031 | 3.541 | 7.200 | 60796 |
| voxcpm2 | 0.168 | 5.954 | 0.861 | 4.960 | 49517 |

Warm means candidate index > 0 within its row. Cold model load is reported separately above and is never folded into RTF.

## Intelligibility (external ASR WER, same judge for every clip)

| family | median WER | worst WER | rows over 0.25 |
|---|---:|---:|---:|
| fish | 0.000 | 0.500 | 8 |
| h3 | 0.000 | 0.500 | 4 |
| moss | 0.000 | 0.765 | 19 |
| voxcpm2 | 0.000 | 0.500 | 6 |

A higher WER on the creature case can still be artistically right; WER never rejects a candidate here (spec s.17.6, s.25).

## Identity (speaker embedding cosine)

| family | median vs reference | median vs own neutral | rows |
|---|---:|---:|---:|
| fish | 0.810 | 0.903 | 20 |
| h3 | 0.802 | 0.957 | 20 |
| moss | 0.539 | 0.629 | 64 |
| voxcpm2 | 0.618 | 0.704 | 15 |

One embedding model is not truth (spec s.33). These numbers order a review queue; they do not decide identity.

## Failures and rejections retained (spec s.24, s.25)

| family | failed | rejected | reasons seen |
|---|---:|---:|---|
| fish | 0 | 0 | - |
| h3 | 7 | 0 | HTTP_502 |
| moss | 0 | 3 | severe_clipping |
| voxcpm2 | 0 | 0 | - |

## Human scoring status

NO HUMAN SCORES YET. Every quality leaderboard in spec s.19 (Best Actor, Best Persistent NPC, Best Character Creator, Best Extreme Character, Best Overall Village Zero Fit) is human-scored and is deliberately left unwritten rather than filled with a proxy. Score through the blind dashboard, then rebuild this report.

## Known gaps in this run

- H3 audio_ref_keep sweep (spec s.29.1, values 1.0/0.99/0.97) is BLOCKED: the voice API's H3RefKeep node is not registered on either production ComfyUI instance and those instances are systemd-owned and must not be restarted. The adapter refuses a non-1.0 value rather than posting a graph with a missing node. Every H3 row here is audio_ref_keep=1.0.
- H3 continuous FL2VA mode (spec s.29.2) is unavailable: ComfyUI-H3-Motion-Context is not installed, so MiniMaxH3MotionContext and MiniMaxH3MotionContextTrim are unregistered. h3-check reports exactly those two as missing.
- H3 candidate_pool_size is 3, not the spec's 4: this API version's validator caps it at 3 (HTTP 422 less_than_equal le=3). Four outer candidates per row carry the rest.
- H3 renders bypass benchmarks/scripts/queue_scene.py by sanctioned exception, so they produce NO row in docs/measurements/render_ledger.csv. Their output prefix is patched to vz_tts_bakeoff/ so nothing lands in output/video/.
- VoxCPM2 reference+direction is FEATURE_PARITY_FAIL on audio.cpp and the upstream fallback cannot fix it: upstream voxcpm 2.0.3 _generate() exposes no instruction/style parameter either, only text / prompt_wav_path+prompt_text / reference_wav_path. The direction lives in the same parenthesised text prefix in both runtimes, and a no-reference control showed it does not move level or tilt. Upstream DOES separate reference_wav_path from prompt_wav_path, which audio.cpp's --voice-ref does not reach; that one cell is untested.
- Cross-card wall times: audio.cpp and MOSS ran on GPU0, H3 on GPU1 with its ComfyUI instance. Not a like-for-like RTF comparison. Every H3 row carries the caveat in its sidecar.
- The ripple identity anchor is model-created (anchor_origin voxcpm2_design_v1) because no permitted human neutral reference exists on this box yet.
- references/private/cain.wav is 1.70 s, far under the spec's 6-12 s ideal. Every row conditioned on it carries the short-reference caveat.
- No human listening yet: every spec s.19 quality leaderboard is deliberately unwritten, and the MOSS checkpoint promotion is provisional.
- Phase 6 families (Breeze, Qwen3-TTS, Higgs, OmniVoice) are routed in configs/models.yaml but not installed or smoked.
