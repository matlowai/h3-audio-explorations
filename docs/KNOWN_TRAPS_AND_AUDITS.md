# Known Traps, Audits & Hard-Won Negative Results

Read this before designing any new MiniMax-H3 audio experiment so we never repeat a solved mistake.

---

## 1. Measurement & Evaluation Traps

1. **Deprecated `audio_quality_meter.py` (v1) — Peer-Audited Invalid (`2026-12-02`):**
   * `thd_purity` summed harmonics 1–8 in the numerator, making 22% THD score identically to a pure sine wave.
   * F0 tracker clamped `<140 Hz` to `1102.5 Hz`, and integer autocorrelation lag quantized F0 jitter to `~17 cents`.
   * 440 Hz test-tone prompts produced musical melodies (`ToneSNR ≤ 1 dB`), not pure sines.
   * Scored compressed AAC 128 kbps without loudness normalization, mostly on 1 seed where seed variance exceeded arm deltas.
   * **Fix:** Always use `code/meters/audio_meter_v2.py` (Gate 1 `11/11`, Gate 2 `N=20`, pre-AAC lossless FLAC at `-23 LUFS`, ToneSNR-gated THD, parabolic sub-cent F0, Praat Boersma HNR).
2. **Never Measure Only One Onset Window or Use HF Ratio as a Breath Detector (`h3-voice-lab`, `2026-08-09`):**
   * Single 0.5 s onset window ranked the second-breathiest clip flattest; raw HF spectral ratio misclassified fricatives (`s`, `th`, `h`, 40–90 ms) as breath.
   * **Fix:** Frame-wise `driftmeter.breath_events` requiring unvoiced + broadband + sustained **`>110 ms`**.
3. **Never Omit Broadband Non-Harmonic SFX From Audio Benchmarks (`2026-12-05`):**
   * `H3BaseTail46Patch` slightly improved guitar & dialogue (`PQ 7.21 / 7.24`) while **destroying** `action_blade_rain` (`AB_PQ 6.68 → 5.17`, `PraatHNR -0.02 → -7.85 dB`, 3 seeds).
   * **Fix:** Every eval MUST pass the 4-stratum gate (Dialogue, Singing, Music, Broadband/Transient SFX).
4. **32 kHz → 48 kHz AAC & Audio-VAE `t=0` Edge Trap:**
   * H3 outputs `32 kHz`; transcoding to AAC or playing in VLC exposes the `~20 ms` `+10 to +17 dB` Audio-VAE edge step. Score pre-AAC lossless 32 kHz WAV/FLAC; apply a 20 ms fade-in for playback packs if needed.
5. **Velocity MSE Fails as a Prompt Judge (`h3-platos-key Exp A`, `2026-12-14`):**
   * Plain denoising MSE let blank `" "` beat `true_orig_prompt` on `6/10` clips (`orig_vs_blank` = `4/10`).
   * **Fix:** Use **`cProjCos = cos(v_pred − v_uncond, v_tgt − v_uncond)`** (`10/10` `orig_vs_blank`, `9/10` `orig_vs_irrel`).

---

## 2. Sampling, Caching, Sparsity & Quantization Traps

6. **Disabling Audio Protection Under Sparse/Quantized Attention Always Breaks Audio:**
   * `H3SLAAttention (prot_aud=F)`: Harshness `-8.7 → +13.1 dB`, Comb `2.44 → 3.06`, `StCorrM 0.89 → 0.62`.
   * `Sol-Attn (sinks=OFF)`: Stereo collapse `StCorrM -0.130 (p < 0.0001)`.
   * `Spark-Attn (rew=F)`: Katana HNR `5.7 → -5.5 dB`, Fizz `-5.4 → +1.6 dB`, Clicks `40.5 → 47.9`.
   * `kvfp4s` FP4 attention without `exact_av_rows`: Severe audio corruption (`rms_ratio 1.785`, `corr 0.566`); **exact K** cut error 41–62% while routing the 3.69% text+audio rows over BF16 K/V (`exact_av_rows`, `+8%` wall) made playback clean.
7. **Aggressive Video-Tuned Feature Caching (`LiteCa FE6/N4`) Hurts Audio Transients/HNR:**
   * Because `shift_video = 12` vs `shift_audio = 3`, audio evolves much faster at late steps. On Katana (`2026-12-14`), `LiteCa FE8/N5` preserved HNR (`5.6 dB`), while `FE6/N4` dropped HNR **`+2.7 → -3.0 dB`** and raised Comb (`2.52 → 3.10`).
8. **Scalar Mid-Block RYS Fights Audio (`Wave 8B Track 3`, `2026-12-01`):**
   * At Block 32, `cos(Δh_rys_audio, h_base_audio − h_pika_audio) = -0.4034` (only `2.3%` positive channels out of `5376`). That is why `H3TempRYS` must exclude or taper audio tokens rather than applying positive video RYS uniformly.
9. **Continuous `DifferentialDiffusion` Masks Paint Golden Runes on MiniMax-H3 (`Exp 84`, `2026-12-13`):**
   * `MiniMaxH3.denoise_mask_conds()` bakes `noise_mask` into `t_tok` once before sampling. Mutating masks mid-run via `denoise_mask_function` desyncs `t_tok`.
   * **Fix:** Strictly binary `0.0 / 1.0` `NestedTensor` masks with `H3StripNoiseMask` + `DisableNoise` clean handoff.
10. **Turbo LoRAs Have Narrow Step Windows for Audio (`h3-voice-lab`, `2026-08-09`):**
    * Running LightX2V 4-step LoRA at `7–8 steps` collapsed midrange `-8 to -10 dB` (worse than `5 steps @ 0.5`).
11. **OOD Linear Hidden Patches (`b48–49`) Fail Live Despite High Offline Cosine (`2026-12-04`):**
    * Offline channel-affine raised `B49` `cos 0.845 → 0.962`, yet live injection crashed guitar `AB_PQ 7.31 → 4.15` and `StCorrM → 0.013`. Never promote a hidden-state intervention on offline cosine alone.
12. **Low-Res (`512×288`) Base Draft → 720p `pi-H3` Fails on Quality (`2026-12-03`):**
    * Helped `sync0` (`+0.181`), but crushed visual sharpness (`29.4` vs `108–155`) and audio `AB_PQ` (`6.13` vs `7.08–7.48`).
13. **Compressing `pi-H3` `blocks.46–49` Breaks Rain/SFX (`Overnight v3 Phase 4`, `2026-12-04`):**
    * Keeping `b49` intact (`S3_r32_keepb49`, `1.21 GB`) preserved audio, whereas SVD-compressing `b46–49` caused F0 jitter blowups (`45–52c`) on rain.

---

## 3. Prompting, Reference Audio & Retiming Traps

14. **Undeclared `ref_audio_0` Produces Continuous Noise; `voice_timbre_and_performance` Collapses Speech (`h3-voice-lab`, `2026-08-09`):**
    * Passing `ref_audio_0` without naming `<Audio 1>` in `subject_definitions` + `retention_analysis` produced `3.7 s` noise in `3.78 s`.
    * `voice_timbre_and_performance` collapsed speech to `0.06–0.08 s` when prompt words differed from reference words.
    * `voice_identity_only` + prompt steering (`rx2_d_stack`) produced clean `1.56–1.58 s` reads.
15. **Over-Length Clips Cause Babble & Over-Pausing (`h3-voice-lab`, `2026-08-09`):**
    * H3 has no internal duration budget; size clips tightly (`90f = 3.75 s` for ~8 words) and use `<d>[Lang] ... </d>` containment tags.
16. **Do Not Retime Audio in Latent Space or Butt-Splice STFT Without `length=` (`2026-08-09 / 08-14`):**
    * `H3AudioRecover` missing `istft(..., length=)` caused `~73 ms` shortfall + `138×` splice clicks (fixed in `MAINodes 61c4737`). Phase vocoder `4×` blunts transient crest `14.97 → 5.12` (attack `1.56 → 10.91 ms`); WSOLA `4×` drops `6/10` onsets. Operator default (`2026-10-30`): keep original Pass-1 audio unless explicitly repairing.
17. **Video Jerk Oracle (`H3JerkOracle`) ≠ Foley Onsets (`2026-08-20`):**
    * `0/5` clips cleared `p < 0.05` against 80 Hz spectral-flux foley onsets (`event F1 = 0.00`), and camera pans were anti-correlated (`r = -0.397`). Never assume video jerk locates audio impacts.
