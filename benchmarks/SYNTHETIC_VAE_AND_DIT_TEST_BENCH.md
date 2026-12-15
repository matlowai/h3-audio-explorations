# Synthetic Electroacoustic Test Bench — H3 Audio VAE Ceiling & DiT Probe

> **Inspired by `DeTangle Exp 70` Probe 1 (Zero-DiT Video VAE Ceiling):** Before blaming DiT sampling or Turbo LoRAs for harmonic distortion, IMD, fizz, stereo collapse, or 40 Hz clicks, measure the exact **electroacoustic transfer function of H3's `DAC + BigVGAN` Audio VAE alone (`encode_audio_mode → decode_audio`)** — then run the exact same calibrated stimuli through H3 DiT (`Ref2VA`, `AudioInpaint`, `Base 25st`, `Turbo 2–6st`) to separate **codec ceiling** from **generative distortion**.

---

## 1. Standard `32 kHz` Stereo Stimulus Pack (`10` Calibrated Test Signals, `5.17 s` = `124f` Video Equivalent)

All signals are generated deterministically in IEEE `float64` at `Fs = 32,000 Hz`, peak-normalized to `-6 dBFS` (plus a level sweep at `-24, -12, -6, -1 dBFS` to probe nonlinear compression / saturation knees!):

| # | Stimulus | Exact Parameters (`Fs = 32 kHz`, Nyquist = `16 kHz`) | Primary Measurements Extracted |
|---:|---|---|---|
| **S1** | **Single-Tone Sine Ladder** | Pure sines at `100 Hz`, `440 Hz`, `1,000 Hz`, `4,000 Hz`, `10,000 Hz` (separate `3 s` clips, Hann-faded) | Order-resolved **THD (`H2, H3, H4–H10`)**, **THD+N**, **GedLee $G_m$**, **40 Hz stride sidebands ($f_0 \pm 40n\text{ Hz}$)**, level linearity (`-24 → -1 dBFS`). |
| **S2** | **SMPTE IMD Dual-Tone** | `60 Hz` (`0 dB` ref) + `7,000 Hz` (`-12 dB`, `4:1` ratio) | **SMPTE IMD%** ($7000 \pm 60n\text{ Hz}$ sidebands) — measures low-frequency modulation of highs. |
| **S3** | **32k-CCIF Twin-Tone IMD** | `11,000 Hz` + `12,000 Hz` (`1:1`) AND `6,500 Hz` + `7,500 Hz` (`1:1`) | **CCIF Difference-Tone IMD%** (`1 kHz` difference tone $f_2 - f_1$ + cubic sidebands $2f_1 - f_2$, $2f_2 - f_1$). |
| **S4** | **IEC 60268-5 / Klippel 32-Tone Multitone** | 32 prime-bin log-spaced sines (`40 Hz – 14 kHz`), Schroeder phases (`Crest ≈ 12 dB`) | **Multitone Distortion Ratio (`MTDR`, dB)** — total distortion + intermod floor in empty FFT bins across the entire audible band. |
| **S5** | **Farina Exponential Sine Sweep (ESS)** | `30 Hz → 15,000 Hz` log sweep over `4.0 s` + `1.0 s` silence tail | **Frequency response ($\pm\text{dB}$)**, **Group Delay $\tau_g(f)$**, **CSD Waterfall (`-30 dB` decay & pre-ringing)**, and **time-separated `H2–H5` distortion curves**. |
| **S6** | **Impulsive Transient & Tone-Burst Train** | Band-limited Dirac impulses + `4 kHz` 5-cycle Hann bursts spaced at non-40 Hz-aligned intervals (`313 ms` spacing!) | **Attack rise time (`ms`)**, **Crest Factor / PSR loss**, **pre-/post-ringing ratio**, **40 Hz grid jitter sensitivity** (phase relative to 800-sample latent boundary!). |
| **S7** | **Stereo Crosstalk & Phase Sweeps** | `L`-only `1 kHz` + speech burst (`R = 0`); `L/R` quadrature & anti-phase (`180°`) pairs | **Stereo channel isolation (`dB` bleed `L→R`)**, **4-band `StCorr` fidelity**, **mono-sum cancellation accuracy**, **`ITD`/`ILD` preservation**. |
| **S8** | **Speech-Modulated Noise (MTF/STI)** | Pink/speech-shaped noise amplitude-modulated at `0.63 – 12.5 Hz` across 7 octave bands | **Modulation Transfer Function (MTF)** & **STI** intelligibility preservation. |
| **S9** | **Clean Vocal + Calibrated Perturbation Stems** | Real studio speech/singing mixed with controlled Pink Noise (`SNR 0/+10/+20 dB`), measured RIR reverb (`RT60 0.3 / 1.0 / 2.5 s`), and musical backing | **Gate 1 calibration** for `DNSMOS (SIG/BAK)`, `NISQA`, `Zwicker Roughness/Sharpness`, `Demucs` stem bleed, and `H3.1` 32-ch VAE subspace separability! |
| **S10** | **Digital Silence & Ultra-Low-Level Dither (`-70 dBFS`)** | Pure zeros + `-70 dBFS` TPDF dither | **Codec self-noise floor (`dBFS` / A-weighted)**, **DC offset**, and exact **`t=0` 20 ms VAE edge step** magnitude. |

---

## 2. Three Execution Stages (Separating Codec vs. Conditioning vs. Generation)

1. **Stage A — Zero-DiT H3 Audio VAE Round-Trip (`~20 s` on GPU, `0` DiT steps!):**
   - Pass `S1–S10` through `encode_audio_mode → decode_audio` in `FP32` and `BF16` (also test whether `FP32` vs `BF16` Audio VAE changes THD/IMD/noise floor!).
   - Establishes the **hard hardware/codec floor** of MiniMax-H3 (e.g., if the BigVGAN decoder itself generates `-42 dB` SMPTE IMD or `40 Hz` sidebands at `-50 dB`, we know instantly what no DiT LoRA can fix — and whether **Audio-VAE decoder fine-tuning** is warranted!).
2. **Stage B — Masked Audio-Inpaint / Partial-Denoise DiT Pass (`σ_a ∈ {0.15, 0.35, 0.55}`):**
   - Re-noise `S1–S8` latents lightly and denoise with **Base 25st** vs **`Pika 6st`** vs **`AnyFlow2 4st`** vs **`pi-H3 2st`** vs **`LightX2V 4st`**!
   - Directly exposes **how each Turbo LoRA distorts linear frequency response, SMPTE/CCIF IMD, 32-tone MTDR, phase/stereo crosstalk, and transient crest** relative to Base-H3!
3. **Stage C — Full End-to-End Real Content Eval (`N = 20` 4-Stratum Suite):**
   - Pair Stage A/B electroacoustic signatures with real-world `N=20` renders (Dialogue, Singing, Music, Broadband SFX) using `audio_meter_v2` + `Zwicker Roughness/Sharpness` + `NISQA` + `DNSMOS` + `Demucs` stem bleed + human A/B ears.

---

## 3. Why This Matters for Audio Engineers & Model Developers

- In loudspeaker testing, a driver can have a flat magnitude curve and low 1 kHz THD yet sound awful due to **SMPTE/CCIF IMD**, **high-order Rub & Buzz**, or **CSD ringing**.
- Generative audio models suffer the exact same failure modes (e.g. `Pika 6st` scored high `PraatHNR 6.25 dB` yet sounded metallic and narrow because of `CombPk 4.22` and `StCorrM 0.926`!). Running `S1–S10` gives us an **exact, repeatable, <1-minute loudspeaker-style oscilloscope** for every H3 checkpoint, Turbo LoRA, sparse attention kernel, quantization format, and fine-tuned audio adapter.
