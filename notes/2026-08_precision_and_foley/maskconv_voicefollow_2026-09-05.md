# RESULT: #15988 on a SPOKEN line, the audio-follow preset (2026-09-05)

Built because the operator could not judge the earlier pairs by ear: the pan
scene is wind and cloth, the cab scene is engine noise. Both mask the audio
change. Numbers only; the ruling is his and needs headphones.

## Why this stimulus

Measured speech-to-bed dynamic range (p90/p10 of the 20 ms RMS envelope) on
the dialogue scenes already on disk:

| scene | range | note |
|---|---|---|
| cab interior | 3.6x | continuous engine and road noise, unusable for this |
| motion-lab clip 1 | 38.7x | gulls and surf under the line |
| motion-lab clip 2 | 58.4x | rain and thunder under the line |
| internal voice clip A | 279.3x | clean, but carries project identity refs |
| internal voice clip B | 2053.4x | cleanest bed, but generated at 4 turbo steps |

So none was both clean and unentangled, and a neutral stimulus was minted:
`workflows/voicefollow_v001.api.json`, one speaker in a quiet storeroom, a
13-word line chosen to spread across fricatives, plosives and varied vowels,
written in the h3-voice-lab containment format (scene marked unspeakable,
the line tag-delimited, exclusivity stated, speech banned in the soundscape).
0.7 MP, 124 frames (5.17 s, a legal 17k+5 length near the babble floor),
25 steps res_multistep, no turbo LoRA, so the source has no distillation
damage in its audio.

## The instrument

Two passes in one graph, no de-rope: pass 1 generates the line; pass 2 is
`H3V2VInit` with `audio_mode = follow the original performance (0.5)`, the
SHIPPED preset and the exact node instance behind the 169 exposed rows, with
the pass-1 audio encoded back in as `audio_latent` (without it the node warns
that the rows stay zeros, so "follow" would mean following silence). Video
mask all ones, `BasicScheduler` denoise 0.5. The de-rope graph was rejected as
the carrier: its pass 2 dilates time 4x, which would mangle words in both arms.

Arms `workflows/voicefollow_mc_{off,on}_v001.api.json`, 8188 / GPU0, back to
back, same seeds, prompts 611ba78a (off) and 3f0313fe (on).

## Result

| stage | video PSNR / y | audio rel-rms | SNR | verdict |
|---|---|---|---|---|
| pass 1 (source, no mask) | inf / inf | 0.0000 | inf | **bit-identical A/V** |
| pass 2 (follow at 0.5) | 46.08 / 44.69 dB | **0.1019** | 19.83 dB | different |

The wrapper's record confirms the mechanism: at the pass-2 call the audio mask
is 414 rows, **all 414 fractional**, none at 0 or 1
(`docs/measurements/maskconv_voicefollow/fired_log_8188.txt`).

Two readings:

1. **The source control is perfect.** Pass 1 is bit-identical, so every
   difference below is the follow pass and nothing else.
2. **The picture barely moved and the audio did.** 46.08 dB sits ABOVE this
   session's measured x264 floor (43.9-44.9 dB on unmasked stages), so the
   picture difference is at or under the encoder noise floor. Audio rel-rms
   0.102 is far above zero but far below the pan scene's 0.66. That is the
   useful regime: the same take, audibly re-rendered, rather than two
   uncorrelated takes that cannot be ranked (sibling-take rule).

## For the ear

`/mnt/work/ai/comfyui/output/review/maskconv_2026-09-05/4_voicefollow_LISTEN_source-then-OFF-then-ON.mp4`
plays the source, then the stock follow, then the corrected follow, labelled,
one common +5.6 dB applied to all three (never per-segment normalisation), each
segment's audio trimmed to frames/fps before the concat. Side-by-side picture
pair, one file per arm's track, `4b_voicefollow_sbs_OFF-ON_audio-{off,on}.mp4`.
Built by `benchmarks/scripts/seq_listen.py` and `sbs_pair.py`.

The question for playback: which follow keeps the source's words, timing and
voice, and does either invent or slur anything the source does not have.
