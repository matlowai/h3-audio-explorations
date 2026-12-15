# Audio-Engineering, Loudspeaker & Production Metrics Roadmap (`audio_meter_v3` Design)

`code/meters/audio_meter_v2.py` already gives us calibrated `audiobox_aesthetics`, Praat Boersma HNR, parabolic `f0_jit_cents`, ToneSNR-gated THD, comb cepstral peak, `StCorrM`, harsh/fizz bands, `BW95`, PSR, and `click_spike_ratio`.

To catch the subtler nonlinear, dynamic, spatial, psychoacoustic, and separation defects that professional **loudspeaker engineers, mastering engineers, and speech researchers** measure, this roadmap specifies **6 formal metric families**, explicitly adapted to MiniMax-H3's **`32,000 Hz` sample rate (`16 kHz` Nyquist)** and **`40 Hz` (`800`-sample) DAC/BigVGAN latent stride**.

---

## Family 1 — Nonlinear Distortion: Harmonic, Intermodulation & Codec Aliasing *(Loudspeaker / Electroacoustic Bench)*

> **Critical Measurement Caveat:** A generative audio model is not a conventional linear amplifier. Measuring THD or IMD against an imagined pure fundamental inside unconstrained generated music or speech is misleading (as proven in our Dec 2, 2026 v1 meter audit). Run Family 1 metrics strictly on **known reference stimuli and reference-conditioned reconstruction** (`SYNTHETIC_VAE_AND_DIT_TEST_BENCH.md`), and isolate distortion along the 5-stage chain: **Clean Reference WAV → Audio VAE Round-Trip (codec ceiling) → Base H3 → Turbo H3 → Turbo + Repair**. (See also [*Addressing tonal weaknesses in neural audio codecs*](https://www.nature.com/articles/s41598-026-66022-1), Nature Scientific Reports 2026.)

Standard THD misses the worst-sounding neural-audio artifacts because low-order harmonics (`2f`, `3f`) are often masked and warm, whereas **non-harmonic intermodulation sidebands** and **high-order impulsive grit** sound immediately metallic, congested, or robotic.

| Metric / Protocol | Reference Standard | Exact Formulation / H3 `32 kHz` Adaptation | What Failure It Catches in H3 |
| :--- | :--- | :--- | :--- |
| **Order-Resolved THD & THD+N** | IEC 60268-3 / AES17 | Separate **Low-Order (`H2, H3`)** vs. **High-Order (`H4–H10`)** harmonic power and total residual noise+distortion relative to fundamental (`ToneSNR`-gated on real clips; exact on synthetic bench). | Distinguishes warm analog-like `H2/H3` from brittle high-order vocoder/turbo harshness. |
| **SMPTE / DIN Intermodulation Distortion (IMD)** | SMPTE RP120 / DIN 45403 / IEC 60268-5 | Mix **`f_1 = 60 Hz`** (low bass) + **`f_2 = 7,000 Hz`** (high tone) at **`4 : 1` amplitude ratio** (`-12 dB` on `f_2`). Measure modulation sidebands at $f_2 \pm n f_1$ (`6880, 6940, 7060, 7120 Hz`): $\text{IMD}_{\text{SMPTE}} = \frac{\sqrt{\sum_{n=1}^{3} (A_{f_2+nf_1}^2 + A_{f_2-nf_1}^2)}}{A_{f_2}}$. | Directly measures **bass-pumping / amplitude modulation of highs** (e.g., loud sub-bass impacts ducking or warbling vocals/cymbals inside BigVGAN or turbo DiT!). |
| **32 kHz-Adapted CCIF Twin-Tone IMD** | CCIF / ITU-R O.41 / IEC 60268-3 | Standard `19+20 kHz` exceeds H3's `16 kHz` Nyquist! Adapt to **`f_1 = 11,000 Hz` + `f_2 = 12,000 Hz`** (and secondary pair `6.5 + 7.5 kHz`) at `1 : 1` ratio. Measure the unmasked **`1 kHz` difference tone** ($f_2 - f_1$) plus cubic sidebands ($2f_1 - f_2 = 10\text{ kHz}$, $2f_2 - f_1 = 13\text{ kHz}$). | Exposes **high-frequency aliasing, slew limiting, and metallic intermodulation** in `SnakeBeta` activations and low-step turbo outputs (impossible for ear masking to hide `1 kHz`!). |
| **Log-Spaced 32-Tone Multitone Distortion (MTDR / TD+N)** | IEC 60268-5 / Klippel Analyzer | Sum **32 prime-bin log-spaced sine tones** spanning **`40 Hz – 14 kHz`** with crest-factor-optimized Schroeder phases (`CF ≈ 12 dB`, music-like). Measure total distortion + noise power falling inside the **empty FFT bins between tones** relative to total tone power (`dB`). | Closest single electroacoustic proxy to complex polyphonic music/foley congestion — captures **all** THD + IMD orders simultaneously in one 3-second pass! |
| **High-Order "Rub & Buzz" Impulsive Distortion** | Klippel QC / IEC 60268-5 | High-pass filter the error residual above **`10 × f_0`** (or high-order spectral envelope crest above `4 kHz`) and measure peak-to-RMS impulsive bursts in short `5–10 ms` frames. | Catches intermittent **crackles, clicks, vocoder zipper noise, and metallic grit** that get averaged away by steady-state RMS THD! |
| **GedLee Metric ($G_m$)** | Earl Geddes & Lidia Lee (AES) | Weight nonlinear distortion transfer error $T(x)$ by curvature / harmonic order $\int \cos^2(\dots) (T''(x))^2 dx$ (or in spectral form, order-squared weighting $k^2 |H_k|^2$ outside auditory masking curves). | Much higher human annoyance correlation than flat THD — heavily penalizes high-order buzz over benign 2nd harmonic. |
| **40 Hz Latent-Stride Modulation Sidebands *(H3-Specific!)*** | Custom (H3 Audio VAE `stride=800`) | On sustained tones (`440 Hz`, `1 kHz`, `4 kHz`), measure narrowband sideband energy at **$f_0 \pm 40n\text{ Hz}$** (`n = 1..4`) relative to $f_0$. | Directly quantifies periodic **40 Hz latent frame-boundary modulation / buzz** from DAC/BigVGAN transposed convs and turbo temporal discontinuity (`Bi-2 R²` drop). |

---

## Family 2 — Linear Time-Frequency, Impulse, Phase & Intelligibility *(Loudspeaker / Room Acoustics Bench)*

| Metric / Protocol | Reference Standard | Exact Method | What Failure It Catches |
| :--- | :--- | :--- | :--- |
| **Farina Exponential Sine Sweep (ESS)** | Angelo Farina (AES 2000) | Sweep $f(t) = f_1 e^{t/L}$ (`30 Hz → 15 kHz` over `4 s`) and convolve the output with the time-reversed inverse filter. Yields the **linear Impulse Response $h(t)$** at $t=0$ AND **cleanly time-separated harmonic impulse responses** (`H2, H3, H4, H5` at negative lags $-\Delta t_k = -L \ln k$)! | Single-pass complete characterization of H3 Audio VAE / DiT frequency response, phase, AND every harmonic distortion order simultaneously! |
| **Cumulative Spectral Decay (CSD / Waterfall)** | Loudspeaker acoustic QC | Short-time sliding-window FFT of the deconvolved impulse response $h(t)$ across `t = 0 → 40 ms` post-peak. Quantify **decay time to `-30 dB` per octave band** and **pre-ringing energy (`t < 0`)**. | Exposes neural vocoder **pre-ringing, comb-filter resonant tails, and transient overhang** (smearing sword clashes, handclaps, drum snaps). |
| **Group Delay & Phase Coherence** | Electroacoustic / Filter design | $\tau_g(\omega) = -\frac{d\phi(\omega)}{d\omega}$ from unwrapped phase of $H(\omega)$; report excess group delay variation across `100 Hz – 12 kHz`. | Catches phase dispersion across frequency bands (makes transients sound hollow or smeared even with flat magnitude response). |
| **Modulation Transfer Function (MTF) & STI** | IEC 60268-16 | Measure preservation of slow envelope modulation depths (`0.63 – 12.5 Hz`) across 7 octave bands (`125 Hz – 8 kHz`) on speech-shaped noise or clean→generated pairs. | Direct physical measure of **reverb/blur-induced speech intelligibility loss** — ideal for scoring `H3.1` room-reverb separation! |

---

## Family 3 — Broadcast Dynamics, Headroom & Mastering Metering *(Production Bench)*

| Metric | Reference Standard | Exact Method | What Failure It Catches |
| :--- | :--- | :--- | :--- |
| **Integrated / Short-Term / Momentary Loudness (`LUFS`) & `LRA`** | ITU-R BS.1770-4 / EBU R128 / ATSC A/85 | K-weighted loudness (`pyloudnorm` / `ffmpeg ebur128`): integrated `-23 LUFS` normalization, `LRA` (10th–95th percentile loudness spread). | Ensures loudness-invariant comparisons and catches dynamic range collapse or runaway loudness drift on long-form chains. |
| **True Peak (`dBTP`) & Inter-Sample Peaks (ISP)** | ITU-R BS.1770-4 (`4×` oversampling) | Upsample `32 kHz → 128 kHz` via polyphase sinc filter before measuring peak amplitude (`dBTP`); target ceiling `≤ -1.0 dBTP`. | Catches **inter-sample clipping** that passes sample-level `0 dBFS` checks yet distorts D/A converters and AAC encoders! |
| **Crest Factor, PLR & PSR** | Mastering QC | `Crest = Peak_dBFS − RMS_dBFS`; `PLR = TruePeak_dBTP − Integrated_LUFS`; `PSR = min(TruePeak − ShortTerm_LUFS)` over 3 s windows. | Quantifies transient punch vs. squashed/brickwalled limiting (turbo models often crush transient PSR or over-peak on clicks). |
| **DC Offset, Subsonic Rumble (`<30 Hz`) & `t=0` Edge Step** | Broadcast QC + H3 forensics | Mean waveform DC bias; energy ratio `<30 Hz`; RMS jump across `0–20 ms` vs `20–60 ms`. | Catches Audio-VAE `t=0` `+10–17 dB` step, DC drift, and wasted subsonic headroom. |

---

## Family 4 — Spatial, Stereo & Phase Imaging *(Mixing / Loudspeaker Bench)*

| Metric | Standard / Practice | Exact Method | What Failure It Catches |
| :--- | :--- | :--- | :--- |
| **4-Band Stereo Correlation (`StCorr`)** | Mixing / Broadcast | Pearson correlation between `L` and `R` in 4 bands: Sub (`<150 Hz`), Low-Mid (`150–800 Hz`), Mid (`800–4k Hz`), Air (`4–16k Hz`). | Catches Pika mono collapse (`StCorr → 0.93+`), `Sol sinks=OFF` / `SLA prot_aud=F` phase decoherence (`StCorr → 0.60`), and out-of-phase sub-bass (`StCorr_sub < 0`). |
| **Mid/Side (`M/S`) Energy Ratio & Mono-Sum Cancellation** | Mixing QC | Compare `M = (L+R)/√2` vs `S = (L−R)/√2` spectra; measure **mono collapse loss** `LUFS(M) − LUFS(L,R)`. | Catches phase-canceling stereo artifacts that vanish or hollow out on mono speakers/phones. |
| **Stereo Channel Crosstalk & `ITD`/`ILD` Tracking** | Stereo codec bench | Feed `L`-only synthetic tone/speech into H3 Audio VAE / Ref2VA and measure bleed into `R` (`dB` isolation), plus GCC-PHAT `ITD` stability. | Tests whether H3's stereo encoding (`[32, 2, A]`) actually preserves independent L/R localization vs smearing channels together! |

---

## Family 5 — Psychoacoustic Perception & Reference Codec Models

| Metric | Reference Standard | Exact Method / Python Path | What Failure It Catches |
| :--- | :--- | :--- | :--- |
| **Zwicker Loudness (sones), Roughness (asper) & Sharpness (acum)** | ISO 532-1 / DIN 45631 / Fastl & Zwicker | Bark critical-band excitation model (`mosqito` Python library or pure-scipy Bark filterbank): Roughness captures **`15–300 Hz` AM/FM harshness**; Sharpness captures **HF sibilance / listener fatigue**! | **Huge upgrade over crude `2–5 kHz` / `6–16 kHz` band ratios** — directly quantifies why metallic comb-ringing, buzzy vocoder voices, and abrasive fizz cause ear fatigue! |
| **PEAQ (`ODG`)** | ITU-R BS.1387 | Full-reference psychoacoustic masking model (`0.0` imperceptible → `-4.0` very annoying) for synthetic VAE round-trip and Reference-Exact-Match tests. | Gold-standard codec transparency score (how close H3 Audio VAE or Ref2VA reconstruction is to the raw WAV). |
| **ViSQOL** | Google Audio Codec Eval | Full-reference NSIM neurogram similarity (`1.0–5.0` MOS-LQO) in both `speech` and `audio` modes. | Modern neural-codec-friendly full-reference fidelity score complementing PEAQ. |

---

## Family 6 — Neural Perceptual MOS, Semantic Alignment & Attribute Disentanglement

| Metric | Tool / Model | What It Measures | Primary Use Track |
| :--- | :--- | :--- | :--- |
| **Audiobox Aesthetics** | Meta `audiobox_aesthetics` (`PQ, CE, PC, CU`) | Unified speech/music/SFX production quality & enjoyment (already in `audio_meter_v2.py`). | All tracks |
| **NISQA (4-Axis Speech)** | `NISQA` (`MOS, Noisiness, Coloration, Discontinuity, Loudness`) | Separates **background noise** from **timbral coloration** from **glitches/dropouts**! | Tracks 1, 3, 4 |
| **DNSMOS P.835 (`SIG / BAK / OVRL`)** | Microsoft `DNSMOS` | Separates **foreground speech quality (`SIG`)** from **background noise cleanliness (`BAK`)**! | **Track 3 (Separation & Clean Timbre Ref!)** |
| **UTMOS** | `UTMOS` (VoiceMOS) | High-correlation synthetic speech naturalness MOS. | Tracks 1, 3, 4 |
| **ECAPA-TDNN / WavLM Speaker Cosine + ASR WER/CER** | `speechbrain` / `ComfyUI-AudioCPP` / `Qwen3-ASR` | Speaker timbre identity similarity + spoken word/character accuracy & babble detection. | **Track 3 & 4 (Exact Match vs Timbre Influence!)** |
| **F0 Jitter & Amplitude Shimmer** | Praat / Parselmouth (`audio_meter_v2` + shimmer add-on) | Cycle-to-cycle pitch instability (`f0_jit_cents`) AND amplitude instability (**shimmer**) on voiced speech/singing. | Tracks 1, 3, 4 |
| **SI-SDR, MR-STFT & `RT60 / DRR`** | Paired waveform & room-acoustics DSP (`sepaudio` null tests) | Scale-invariant source reconstruction (`SI-SDR`), multi-resolution STFT distance (`MR-STFT`), and reverberation decay / Direct-to-Reverberant Ratio (`RT60 / DRR`). | **Tracks 2, 3, 4 (Separation, Room & FlowEdit!)** |
| **Stem-Separator Bleed (`Demucs` / `SepFormer`)** | Pretrained audio source separator | Decompose generated stereo output into `(vocals, music/drums/bass, residual/noise)` energy ratios (`dB`). | **Track 3 (`H3.1`, `H11`, `H19`, `H39`)** |
| **CLAP Score, FAD & Audio `cProjCos`** | LAION-CLAP, FAD, H3 DiT `out.audio` | Text-to-audio adherence, distributional realism, and 1-pass internal H3 prompt fidelity. | Tracks 2, 4 |
| **`driftmeter.breath_events` (`>110 ms`)** | `code/meters/driftmeter/meter.py` | Unvoiced broadband sustained breath count & timing distribution (low-arousal emotion discriminator). | Track 3 (`H3.5` Jacobian emotion test) |

---

## External Benchmark Suites & Quality-Model References to Fold In

* **[PRISM-Bench](https://arxiv.org/abs/2609.04867)** (*ACM MM 2026*, `2026-09-04`): **900 verified samples, 35 evaluation criteria, 4 perceptual dimensions** separating **speech, music, and sound** AND **visible, off-screen, and mixed sources** (author-reported `>70%` human rater agreement). Adopt its source-visibility stratification directly so dialogue HNR gains never mask off-screen or broadband SFX regressions.
* **[OpenMOSS/MOSS-Audio-Tokenizer-Eval](https://github.com/OpenMOSS/MOSS-Audio-Tokenizer-Eval):** Ready-made configurable evaluation harness for codecs, VAEs, and vocoders (spectral loss, intelligibility, speaker similarity) — ideal for `H17` Audio-VAE characterization. *(Caveat: several defaults downsample to mono `16 kHz`; always run native `32 kHz` stereo checks alongside so bandwidth and stereo spatial degradation are never hidden! Note also that official H3 docs confirm the Audio VAE processes L and R channels independently using shared weights, enabling `H54` stereo reconstruction vs. stereo generation separation.)*
* **[google/zimtohrli](https://github.com/google/zimtohrli):** Modern psychoacoustic reference-distance metric for full-reference codec/VAE & repair preservation benches (`T2` / `H50`).
* **[amazon-science/avgen-eval-toolkit](https://github.com/amazon-science/avgen-eval-toolkit):** Established audiovisual generation evaluation suite (`T5` sync & multimodal alignment).
* **[sittiev/audio_fidelity_mcp](https://github.com/sittiev/audio_fidelity_mcp):** Agent-accessible ViSQOL, PEAQ, spectral, and reference-quality measurement wrapper.
* **[henricksmedia/shimmer](https://github.com/henricksmedia/shimmer)** ([SHIMMER-RESEARCH.md](https://github.com/henricksmedia/shimmer/blob/main/docs/SHIMMER-RESEARCH.md), [STEP6-FIXES.md](https://github.com/henricksmedia/shimmer/blob/main/docs/STEP6-FIXES.md)) & **[ollisulopuisto/earshot](https://github.com/ollisulopuisto/earshot):** Artifact-specific defect taxonomy (HF shimmer, vocal grain, whistles, sibilance, boxy mids, phasiness, clicks), **psychoacoustic legitimate-sound removal bound** (`H50`), and controlled-corruption metric-vs-ear calibration.
* **[higurashi-ai/FastDialogueSidon](https://github.com/higurashi-ai/FastDialogueSidon):** Fast 1-step two-speaker separation and restoration for `T3`/`T4` dataset prep & stem verification.
* **[Fraunhofer-IIS/ODAQ](https://github.com/Fraunhofer-IIS/ODAQ):** Open Dataset of Audio Quality — clean reference stems and perceptual anchors for validating `T2` codec/VAE round-trip tests.
* **[Ensemble Perceptual Audio QA with Confidence Intervals](https://arxiv.org/abs/2610.06569)** (`2026-10`): Uncertainty-calibrated ensemble quality prediction reporting confidence bounds rather than noisy point scores.
* **[ArtifactNet](https://arxiv.org/abs/2604.16254)** (`2026-04`): Neural codec artifact detector features useful for building `H22` latent artifact probes *(caveat: synthetic detection is not identical to perceptual quality)*.

---

## Practical Implementation Priority (`audio_meter_v3.py`)

1. **Tier 1 (Pure `scipy`/`numpy`, zero new model downloads — build first!):**
   - Synthetic electroacoustic stimulus generator + analyzer: **Order-Resolved THD/THD+N**, **SMPTE `60+7k` IMD**, **32k-CCIF `11+12k` IMD**, **32-tone Multitone MTDR**, **Farina ESS + CSD waterfall + Group Delay**, **40 Hz stride sidebands**, **Klippel high-order Rub & Buzz**, **GedLee $G_m$**, **True Peak `4× dBTP`**, **4-band `StCorr` + Mono-Sum Loss + L/R Crosstalk**, and **MTF/STI**.
2. **Tier 2 (Lightweight pip packages on `eval_venv`):**
   - **`mosqito`** (ISO 532-1 Zwicker Loudness, Roughness, Sharpness), **DNSMOS P.835** (`SIG/BAK/OVRL`), **NISQA** (4-axis speech), **UTMOS**, and **Demucs** stem-bleed probe (plus any repos Dylan folds in next!).
