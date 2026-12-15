# Cross-Lab Sync-Head Atlas Cross-Validation (`MatlowAI` ↔ `fblissjr`)

> **Headline Convergence:** Two independent research efforts using completely different causal/attribution methodologies inside MiniMax-H3's **2,800 attention heads (`50 blocks × 56 heads`)** independently identified the same core cross-modal circuits — including the **exact same single bidirectional hub head (`B23.H50`)**.

---

## 1. Verified Local Atlas (`results/2026-12_mech_interp/atlas_summary.json`)

Measured across `N = 4` native-720p scenes (`guitar_studio`, `dialog_cafe`, `broadway_english`, `action_blade_rain`, seed `4242`), pairwise cross-scene Pearson consensus **`r = 0.9261` (`A ← V`)** and **`r = 0.8803` (`V ← A`)**:

| Rank | Our `A ← V` (Video → Audio) Top 15 | Score | Overlap with Fred Bliss (`10`-head shortlist) | Our `V ← A` (Audio → Video) Top 15 | Score | Overlap with Fred Bliss (`ARTIC_9`) |
|---:|---|---:|:---:|---|---:|:---:|
| **1** | **`B18.H02`** | `0.7100` | **MATCH** | `B27.H01` | `0.0898` | — |
| **2** | **`B28.H27`** | `0.5000` | **MATCH** | `B24.H29` | `0.0857` | — |
| **3** | `B32.H31` | `0.4690` | — | `B19.H33` | `0.0635` | — |
| **4** | **`B36.H54`** | `0.4311` | **MATCH** | **`B32.H16`** | `0.0529` | **MATCH** |
| **5** | **`B23.H50`** *(Bidirectional Hub!)* | `0.2729` | **MATCH (shared hub!)** | **`B22.H22`** | `0.0500` | **MATCH** |
| **6** | `B11.H51` | `0.2599` | — | `B16.H35` | `0.0431` | — |
| 7 | `B10.H24` | `0.2353` | — | `B00.H55` | `0.0314` | — |
| 8 | `B10.H06` | `0.2311` | — | `B22.H47` | `0.0285` | — |
| 9 | `B10.H47` | `0.2072` | — | `B02.H25` | `0.0277` | — |
| 10 | `B07.H02` | `0.2048` | — | `B34.H53` | `0.0255` | — |
| 11 | `B08.H34` | `0.2019` | — | `B25.H36` | `0.0246` | — |
| 12 | `B21.H53` | `0.1996` | — | `B21.H14` | `0.0244` | — |
| 13 | `B11.H55` | `0.1962` | — | **`B23.H50`** *(Bidirectional Hub!)* | `0.0239` | **MATCH (shared hub!)** |
| 14 | `B07.H41` | `0.1958` | — | `B24.H54` | `0.0236` | — |
| 15 | `B10.H44` | `0.1938` | — | `B41.H44` | `0.0231` | — |

*External source:* [fblissjr/ComfyUI-h3-explorations](https://github.com/fblissjr/ComfyUI-h3-explorations) ([steering/hooks.py](https://github.com/fblissjr/ComfyUI-h3-explorations/blob/main/steering/hooks.py), [steering/lse_surgery.py](https://github.com/fblissjr/ComfyUI-h3-explorations/blob/main/steering/lse_surgery.py)).

---

## 2. Why This Overlap Is Statistically Striking

- Out of `2,800` total heads, **4 of our top 5 `A ← V` heads** (`B18.H02`, `B28.H27`, `B36.H54`, `B23.H50`) land inside Fred's `10`-head causal forward shortlist (`p < 10^{-9}` under random head draw).
- **`B23.H50`** appears as the **only shared head** between Fred's forward (`10`) and reverse (`9`) sets — and independently appears in **both** of our own Top-15 directional lists (`#5` on `A←V`, `#13` on `V←A`).
- On the reverse (`V ← A`) articulation path, **`B32.H16` (`#4`)** and **`B22.H22` (`#5`)** overlap directly with Fred's `ARTIC_9` (which Fred reported silenced unwanted mouth motion during off-screen narration while his forward intervention suppressed unwanted ambience to `-45.2 dB` in speech redubbing — *author-reported, pending local reproduction*).

---

## 3. Proposed Cross-Validation Protocol (`H25`)

Do **not** blindly union both lists. Run a strict 5-arm ablation across **Base 25st, Pika 6st, `pi-H3 2st`, and AnyFlow 2.0 4st** (verifying head indexing parity across checkpoints first):

1. **Arm 1 — Intersection Core (`4` forward `B18.H02, B23.H50, B28.H27, B36.H54`; `2`–`3` reverse `B22.H22, B32.H16, B23.H50`)**
2. **Arm 2 — MatlowAI Top-6 / Top-5 Alone**
3. **Arm 3 — Fred Bliss Full `10`-Head / `ARTIC_9` Alone**
4. **Arm 4 — Union**
5. **Arm 5 — Matched-Layer Random Head Control** *(same block counts, non-overlapping random head indices — mandatory negative control)*

**Measurements:**
- **Forward mute/boost (`m ∈ {0.0, 0.5, 1.0, 1.5}`):** Impact peak lag (`Exp D` clips), `Sync0`, lip-sync offset, ambience suppression (`DNSMOS BAK`), and `audio_meter_v2` quality.
- **Reverse mute/boost (`m ∈ {0.0, 1.0, 1.5}`):** Mouth-region pixel motion energy during off-screen narration vs on-screen speech (`Exp D` + dialogue strata).
- **Hub Isolation (`B23.H50` alone):** Test whether `B23.H50` acts as a dedicated bidirectional A/V phase synchronizer.
