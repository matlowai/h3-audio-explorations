"""h3_interleaved_sync.py — Standalone experimental Native-720p Front-Loaded Interleaved
Audio-Lead Sampler for MiniMax-H3 (zero edits to ComfyUI-MAINodes).

Interleaves fast FP8-KV-cached un-distilled Base-H3 audio-only Euler passes INSIDE a fast
native-720p pi-H3 (2-step or 4-step + Spark 20%) sampling loop so crisp Base-H3 audio
crystallizes EARLY while video hands/lips are still malleable (sigma ~ 0.87..0.73), and
then locks the remaining video steps onto that exact Base-H3 audio flow geodesic!
"""
from __future__ import annotations

import importlib.util
import math
import time
from pathlib import Path

import torch


def _load_av_lab():
    p = Path(__file__).resolve().parent / "ComfyUI-MAINodes" / "h3_av_lab.py"
    spec = importlib.util.spec_from_file_location("_h3_av_lab_ro", str(p))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_AV_LAB_MOD = None


def _av_lab():
    global _AV_LAB_MOD
    if _AV_LAB_MOD is None:
        _AV_LAB_MOD = _load_av_lab()
    return _AV_LAB_MOD


@torch.no_grad()
def _run_base_audio_pivot(
    base_model,
    conditioning,
    z_v_norm: torch.Tensor,
    z_a_init_norm: torch.Tensor,
    steps: int,
    denoise: float,
    seed: int,
) -> torch.Tensor:
    """Run `steps` FP8-KV-cached pure Base-H3 audio-only Euler steps on normalized (z_v_norm, z_a_init_norm)."""
    import comfy.ldm.common_dit as _cdit
    import comfy.ldm.minimax.model as _mm
    import comfy.model_management as cmm

    av = _av_lab()
    cmm.load_models_gpu([base_model])
    base_m = base_model.model
    mm_model = base_m.diffusion_model
    device = cmm.get_torch_device()
    compute_dtype = base_m.get_dtype_inference()

    z_v = z_v_norm.to(device=device, dtype=compute_dtype).contiguous()
    z_a_init = z_a_init_norm.to(device=device, dtype=compute_dtype).contiguous()

    cond_tensor, cond_dict = conditioning[0][0], conditioning[0][1]
    text_ctx = mm_model.preprocess_text_embeds(cond_tensor.to(device=device, dtype=compute_dtype))
    vs = z_v.shape
    layout = _mm.PackedLayout(
        text_ctx.shape[1], vs[2], (vs[3] + 1) // 2 * 2, (vs[4] + 1) // 2 * 2, z_a_init.shape[-1],
        keyframes=cond_dict.get("minimax_keyframes"), refs=cond_dict.get("minimax_refs"),
    )
    payload = {"audio_scale": 1.0, "layout": layout}
    text_tags = cond_dict.get("minimax_token_tags")
    if text_tags is not None:
        payload["text_token_tags"] = text_tags

    shift_a = float(mm_model.sigma_shift_audio)
    shift_v = float(mm_model.sigma_shift_video)
    s_base = torch.linspace(float(denoise), 0.0, int(steps) + 1)
    sigmas_a = (shift_a * s_base / (1.0 + (shift_a - 1.0) * s_base)).tolist()

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    noise_a = torch.randn(z_a_init.shape, generator=gen, dtype=torch.float32).to(device=device, dtype=compute_dtype)
    s0 = float(sigmas_a[0])
    z_a = (1.0 - s0) * z_a_init + s0 * noise_a

    audio_span = av.find_segment_span(layout, "audio")
    text_span = av.find_segment_span(layout, "text")
    video_span = av.find_segment_span(layout, "video")
    rope_freqs = _mm.rope_rotation_table(mm_model.rope_freqs(layout.position_ids, device), compute_dtype)
    t_opts = {"minimax_h3_layout": layout}

    kv_vid_cache = None
    try:
        for k in range(int(steps)):
            sa = float(sigmas_a[k])
            sa_next = float(sigmas_a[k + 1])
            if sa <= 1e-6:
                break
            sv = float(_mm.time_shift_sigma(torch.tensor(sa), shift_a, shift_v))
            t_v = 1.0 - sv
            t_a = 1.0 - sa

            if kv_vid_cache is None:
                kv_vid_cache = []
                z_v_pad = _cdit.pad_to_patch_size(z_v, mm_model.patch_size)
                h = mm_model._embed_and_pack(z_v_pad, z_a, text_ctx, layout, payload, t_opts)
                t_pin_v = max(t_v, _mm.VISUAL_COND_TIMESTEP)
                seg_t = {
                    "text": t_v, "video": t_pin_v, "audio": t_a,
                    "cond": t_pin_v, "ref_img": t_pin_v,
                    "cond_audio": max(t_a, _mm.AUDIO_COND_TIMESTEP),
                    "ref_audio": max(t_a, _mm.AUDIO_COND_TIMESTEP),
                }
                unique_t = sorted({t_v, t_a, t_pin_v} | {seg_t[kind] for _, _, kind in layout.segments})
                t_row = {t: idx for idx, t in enumerate(unique_t)}
                t_emb = mm_model._time_embedding(unique_t, device, compute_dtype)
                mod_segments = []
                for a_seg, b_seg, kind in layout.segments:
                    rb = t_row[seg_t[kind]] * 3
                    if kind == "text" and text_tags is not None:
                        mod_segments.extend(_mm._tag_runs(a_seg, b_seg, rb, text_tags))
                    else:
                        mod_segments.append((a_seg, b_seg, rb + _mm.SEG_TAG[kind]))
                va, vb = video_span
                for i, blk in enumerate(mm_model.blocks):
                    t_opts["block_index"] = i
                    h, (kf, vf) = av.run_block_custom(
                        blk, h, t_emb, mod_segments, rope_freqs, t_opts, return_kv=True,
                    )
                    kq, ksc = av._quant_fp8(kf[va:vb])
                    vq, vsc = av._quant_fp8(vf[va:vb])
                    kv_vid_cache.append((kq, ksc, vq, vsc))
                aa, ab = audio_span
                fl = mm_model.final_layer
                sh, sc = fl.adaln_proj(t_emb)
                h_fin = fl._modulate(h, sh, sc, (aa, ab, t_row[t_a]))
                a_out = fl.audio_out(h_fin) if fl.pdd_steps == 1 else _mm._pdd_head(
                    fl.audio_out, h_fin, _mm.pdd_grid(fl.pdd_steps, shift_a), 0, 1
                )
                v_pred = -_mm.unpack_audio(a_out).to(z_a.dtype)
            else:
                v_pred = av._run_text_audio_step_from_video_kv(
                    mm_model, z_a, text_ctx, t_v, t_a, kv_vid_cache, audio_span, text_span,
                    text_tags, rope_freqs, compute_dtype, t_opts, drop_text=False,
                )
            z_a = z_a + (sa_next - sa) * v_pred
    finally:
        if kv_vid_cache is not None:
            kv_vid_cache.clear()
            del kv_vid_cache
        torch.cuda.empty_cache()

    return z_a.to(dtype=z_a_init_norm.dtype)


@torch.no_grad()
def _run_base_audio_segment(
    base_model,
    conditioning,
    z_v_norm: torch.Tensor,
    z_a_cur_norm: torch.Tensor,
    sa_start: float,
    sa_end: float,
    steps: int,
) -> torch.Tensor:
    """Continuous Multi-Rate ODE segment: integrate normalized audio latent z_a from sa_start -> sa_end
    in `steps` Base-H3 FP8-KV-cached Euler sub-steps (ZERO re-noising!), watching z_v_norm."""
    import comfy.ldm.common_dit as _cdit
    import comfy.ldm.minimax.model as _mm
    import comfy.model_management as cmm

    if int(steps) <= 0 or abs(float(sa_start) - float(sa_end)) <= 1e-6:
        return z_a_cur_norm

    av = _av_lab()
    cmm.load_models_gpu([base_model])
    base_m = base_model.model
    mm_model = base_m.diffusion_model
    device = cmm.get_torch_device()
    compute_dtype = base_m.get_dtype_inference()

    z_v = z_v_norm.to(device=device, dtype=compute_dtype).contiguous()
    z_a = z_a_cur_norm.to(device=device, dtype=compute_dtype).contiguous()

    cond_tensor, cond_dict = conditioning[0][0], conditioning[0][1]
    text_ctx = mm_model.preprocess_text_embeds(cond_tensor.to(device=device, dtype=compute_dtype))
    vs = z_v.shape
    layout = _mm.PackedLayout(
        text_ctx.shape[1], vs[2], (vs[3] + 1) // 2 * 2, (vs[4] + 1) // 2 * 2, z_a.shape[-1],
        keyframes=cond_dict.get("minimax_keyframes"), refs=cond_dict.get("minimax_refs"),
    )
    payload = {"audio_scale": 1.0, "layout": layout}
    text_tags = cond_dict.get("minimax_token_tags")
    if text_tags is not None:
        payload["text_token_tags"] = text_tags

    shift_a = float(mm_model.sigma_shift_audio)
    shift_v = float(mm_model.sigma_shift_video)
    b0 = float(_mm.time_shift_sigma(torch.tensor(float(sa_start)), shift_a, 1.0)) if float(sa_start) > 1e-6 else 0.0
    b1 = float(_mm.time_shift_sigma(torch.tensor(float(sa_end)), shift_a, 1.0)) if float(sa_end) > 1e-6 else 0.0
    b_grid = torch.linspace(b0, b1, int(steps) + 1)
    sigmas_a = (shift_a * b_grid / (1.0 + (shift_a - 1.0) * b_grid)).tolist()
    sigmas_a[0] = float(sa_start)
    sigmas_a[-1] = float(sa_end)

    audio_span = av.find_segment_span(layout, "audio")
    text_span = av.find_segment_span(layout, "text")
    video_span = av.find_segment_span(layout, "video")
    rope_freqs = _mm.rope_rotation_table(mm_model.rope_freqs(layout.position_ids, device), compute_dtype)
    t_opts = {"minimax_h3_layout": layout}

    kv_vid_cache = None
    try:
        for k in range(int(steps)):
            sa = float(sigmas_a[k])
            sa_next = float(sigmas_a[k + 1])
            if sa <= 1e-6:
                break
            sv = float(_mm.time_shift_sigma(torch.tensor(sa), shift_a, shift_v))
            t_v = 1.0 - sv
            t_a = 1.0 - sa

            if kv_vid_cache is None:
                kv_vid_cache = []
                z_v_pad = _cdit.pad_to_patch_size(z_v, mm_model.patch_size)
                h = mm_model._embed_and_pack(z_v_pad, z_a, text_ctx, layout, payload, t_opts)
                t_pin_v = max(t_v, _mm.VISUAL_COND_TIMESTEP)
                seg_t = {
                    "text": t_v, "video": t_pin_v, "audio": t_a,
                    "cond": t_pin_v, "ref_img": t_pin_v,
                    "cond_audio": max(t_a, _mm.AUDIO_COND_TIMESTEP),
                    "ref_audio": max(t_a, _mm.AUDIO_COND_TIMESTEP),
                }
                unique_t = sorted({t_v, t_a, t_pin_v} | {seg_t[kind] for _, _, kind in layout.segments})
                t_row = {t: idx for idx, t in enumerate(unique_t)}
                t_emb = mm_model._time_embedding(unique_t, device, compute_dtype)
                mod_segments = []
                for a_seg, b_seg, kind in layout.segments:
                    rb = t_row[seg_t[kind]] * 3
                    if kind == "text" and text_tags is not None:
                        mod_segments.extend(_mm._tag_runs(a_seg, b_seg, rb, text_tags))
                    else:
                        mod_segments.append((a_seg, b_seg, rb + _mm.SEG_TAG[kind]))
                va, vb = video_span
                for i, blk in enumerate(mm_model.blocks):
                    t_opts["block_index"] = i
                    h, (kf, vf) = av.run_block_custom(
                        blk, h, t_emb, mod_segments, rope_freqs, t_opts, return_kv=True,
                    )
                    kq, ksc = av._quant_fp8(kf[va:vb])
                    vq, vsc = av._quant_fp8(vf[va:vb])
                    kv_vid_cache.append((kq, ksc, vq, vsc))
                aa, ab = audio_span
                fl = mm_model.final_layer
                sh, sc = fl.adaln_proj(t_emb)
                h_fin = fl._modulate(h, sh, sc, (aa, ab, t_row[t_a]))
                a_out = fl.audio_out(h_fin) if fl.pdd_steps == 1 else _mm._pdd_head(
                    fl.audio_out, h_fin, _mm.pdd_grid(fl.pdd_steps, shift_a), 0, 1
                )
                v_pred = -_mm.unpack_audio(a_out).to(z_a.dtype)
            else:
                v_pred = av._run_text_audio_step_from_video_kv(
                    mm_model, z_a, text_ctx, t_v, t_a, kv_vid_cache, audio_span, text_span,
                    text_tags, rope_freqs, compute_dtype, t_opts, drop_text=False,
                )
            z_a = z_a + (sa_next - sa) * v_pred
    finally:
        if kv_vid_cache is not None:
            kv_vid_cache.clear()
            del kv_vid_cache
        torch.cuda.empty_cache()

    return z_a.to(dtype=z_a_cur_norm.dtype)


def _parse_pivots(spec: str) -> dict[int, tuple[int, float]]:
    out = {}
    for tok in (spec or "").split(","):
        tok = tok.strip()
        if not tok:
            continue
        parts = tok.split(":")
        step_idx = int(parts[0])
        n_aud = int(parts[1])
        den = float(parts[2])
        out[step_idx] = (n_aud, den)
    return out


@torch.no_grad()
def _sample_h3_interleaved_audio_lead(
    model, x, sigmas, extra_args=None, callback=None, disable=None,
    base_model=None, conditioning=None, pivot_schedule="0:14:1.0",
    final_polish_steps=6, final_polish_denoise=0.35, audio_seed_offset=1337,
    clean_pin_audio=False,
):
    """Native-720p Euler sampler with front-loaded interleaved Base-H3 audio crystallization.

    When clean_pin_audio=True, after a Base-H3 audio pivot finishes, subsequent fast video steps
    receive 100% clean (0%-noise) z_a_crystal scaled by (sigma_v / sigma_a) alongside
    audio_denoise_mask = 0.0 so MiniMax-H3 sets seg_t['audio'] = AUDIO_COND_TIMESTEP (1.0)!
    """
    import comfy.conds
    import comfy.ldm.minimax.model as _mm
    import comfy.model_management as cmm
    from tqdm.auto import trange

    extra_args = {} if extra_args is None else extra_args
    seed = int(extra_args.get("seed", 4242) or 4242)
    s_in = x.new_ones([x.shape[0]])
    n_steps = max(1, len(sigmas) - 1)

    guider = model.inner_model
    fast_mp = guider.model_patcher
    inner_h3 = guider.inner_model
    lshapes = getattr(inner_h3, "latent_shapes", None)
    audio_scale = float(inner_h3.audio_scale()) if hasattr(inner_h3, "audio_scale") else 1.0
    shift_v = float(inner_h3.diffusion_model.sigma_shift_video)
    shift_a = float(inner_h3.diffusion_model.sigma_shift_audio)
    pivots = _parse_pivots(pivot_schedule)

    has_av = (lshapes is not None and len(lshapes) >= 2 and base_model is not None and conditioning is not None)
    vid_shape = tuple(lshapes[0]) if has_av else None
    aud_shape = tuple(lshapes[1]) if has_av else None
    vid_n = math.prod(vid_shape[1:]) if has_av else None

    # Capture exact initial audio noise eps_a at sigma_0 = 1.0 for exact geodesic trajectory-locking!
    eps_a_pack = x[..., vid_n:].clone() if has_av else None
    z_a_crystal = None  # normalized audio latent (unscaled, model space)
    pinned_mask_injected = False

    def _set_clean_audio_mask(enable: bool):
        nonlocal pinned_mask_injected
        if not hasattr(guider, "conds") or not isinstance(guider.conds, dict):
            return
        if enable and not pinned_mask_injected and aud_shape is not None:
            zero_mask = torch.zeros((1, 1, aud_shape[2], aud_shape[3]), dtype=torch.float32, device=x.device)
            for cond_list in guider.conds.values():
                if not isinstance(cond_list, list):
                    continue
                for entry in cond_list:
                    mc = entry.setdefault("model_conds", {})
                    mc["audio_denoise_mask"] = comfy.conds.CONDRegular(zero_mask)
            pinned_mask_injected = True
        elif not enable and pinned_mask_injected:
            for cond_list in guider.conds.values():
                if not isinstance(cond_list, list):
                    continue
                for entry in cond_list:
                    mc = entry.get("model_conds")
                    if isinstance(mc, dict):
                        mc.pop("audio_denoise_mask", None)
            pinned_mask_injected = False

    try:
        for i in trange(n_steps, disable=disable):
            sigma_i = sigmas[i]
            sigma_next = sigmas[i + 1]

            if has_av and z_a_crystal is not None and clean_pin_audio and float(sigma_i) > 1e-6:
                sv = float(sigma_i)
                sa = float(_mm.time_shift_sigma(torch.tensor(sv), shift_v, shift_a))
                x[..., vid_n:] = (z_a_crystal.to(device=x.device, dtype=x.dtype) * (sv / max(sa, 1e-6))).reshape(1, -1)
                _set_clean_audio_mask(True)

            denoised = model(x, sigma_i * s_in, **extra_args)
            if callback is not None:
                callback({"x": x, "i": i, "sigma": sigma_i, "sigma_hat": sigma_i, "denoised": denoised})

            # Unpack current denoised 720p video & audio predictions
            if has_av and i in pivots:
                n_aud_st, den = pivots[i]
                z_v0 = denoised[..., :vid_n].reshape(vid_shape)
                z_a_seed = (
                    z_a_crystal
                    if (z_a_crystal is not None and den < 0.999)
                    else (denoised[..., vid_n:].reshape(aud_shape) / audio_scale)
                )
                print(
                    f"[H3InterleavedSync] Pivot after step {i} (sigma={float(sigma_i):.3f}->{float(sigma_next):.3f}): "
                    f"Base-H3 audio {n_aud_st}st d={den:.2f} clean_pin={clean_pin_audio}",
                    flush=True,
                )
                try:
                    z_a_crystal = _run_base_audio_pivot(
                        base_model, conditioning, z_v0, z_a_seed,
                        steps=n_aud_st, denoise=den, seed=seed + audio_seed_offset + i * 31,
                    )
                finally:
                    # Restore pi-H3 + Spark-H3 patches onto GPU for remaining fast 720p video steps!
                    cmm.load_models_gpu([fast_mp])

            if float(sigma_next) <= 0.0:
                x = denoised.clone()
                if has_av and z_a_crystal is not None:
                    if int(final_polish_steps) > 0 and float(final_polish_denoise) > 0.0:
                        z_v_fin = denoised[..., :vid_n].reshape(vid_shape)
                        print(
                            f"[H3InterleavedSync] Final audio polish on finished 720p video: "
                            f"Base-H3 {final_polish_steps}st d={final_polish_denoise:.2f}",
                            flush=True,
                        )
                        try:
                            z_a_crystal = _run_base_audio_pivot(
                                base_model, conditioning, z_v_fin, z_a_crystal,
                                steps=int(final_polish_steps), denoise=float(final_polish_denoise),
                                seed=seed + audio_seed_offset + 999,
                            )
                        finally:
                            cmm.load_models_gpu([fast_mp])
                    x[..., vid_n:] = (z_a_crystal.to(device=x.device, dtype=x.dtype) * audio_scale).reshape(1, -1)
                break

            # Standard Euler step on packed latent (video stream always steps normally)
            d = (x - denoised) / sigma_i
            x = x + (sigma_next - sigma_i) * d

            # Lock audio stream onto crystallized native-720p Base-H3 studio audio
            if has_av and z_a_crystal is not None and not clean_pin_audio:
                z_a_pack = (z_a_crystal.to(device=x.device, dtype=x.dtype) * audio_scale).reshape(1, -1)
                sn = float(sigma_next)
                x[..., vid_n:] = (1.0 - sn) * z_a_pack + sn * eps_a_pack
    finally:
        _set_clean_audio_mask(False)

    return x


class H3InterleavedAudioLeadSampler:
    """Native-720p Front-Loaded Interleaved Audio-Lead Sampler for MiniMax-H3."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "base_model": ("MODEL",),
                "conditioning": ("CONDITIONING",),
                "pivot_schedule": ("STRING", {"default": "0:14:1.0"}),
                "final_polish_steps": ("INT", {"default": 6, "min": 0, "max": 60}),
                "final_polish_denoise": ("FLOAT", {"default": 0.35, "min": 0.0, "max": 1.0, "step": 0.05}),
            },
            "optional": {
                "clean_pin_audio": ("BOOLEAN", {"default": False}),
            },
        }

    RETURN_TYPES = ("SAMPLER",)
    RETURN_NAMES = ("sampler",)
    FUNCTION = "build"
    CATEGORY = "MAINodes/Experimental"

    def build(self, base_model, conditioning, pivot_schedule, final_polish_steps, final_polish_denoise, clean_pin_audio=False):
        import comfy.samplers
        return (comfy.samplers.KSAMPLER(
            _sample_h3_interleaved_audio_lead,
            extra_options={
                "base_model": base_model,
                "conditioning": conditioning,
                "pivot_schedule": str(pivot_schedule),
                "final_polish_steps": int(final_polish_steps),
                "final_polish_denoise": float(final_polish_denoise),
                "clean_pin_audio": bool(clean_pin_audio),
            },
        ),)


def _parse_substeps(spec: str, n_steps: int) -> list[int]:
    vals = [int(x.strip()) for x in (spec or "").split(",") if x.strip()]
    if not vals:
        return [15] * n_steps
    if len(vals) < n_steps:
        vals.extend([vals[-1]] * (n_steps - len(vals)))
    return vals[:n_steps]


@torch.no_grad()
def _sample_h3_multirate_audio_substep(
    model, x, sigmas, extra_args=None, callback=None, disable=None,
    base_model=None, conditioning=None, audio_substeps="15,15",
):
    """True Continuous Multi-Rate ODE Sub-Stepping Sampler for MiniMax-H3.

    Video takes fast native-720p pi-H3 steps along sigma_v, while un-distilled Base-H3 integrates
    the audio latent continuously along its exact shifted ODE sigma_a(k) -> sigma_a(k+1) in
    fine FP8-KV-cached sub-steps (e.g. 15+15 = 30 uninterrupted Base-H3 audio steps for 2-step video,
    or 8+8+8+12 = 36 steps for 4-step video) with ZERO re-noising and exact ModelSamplingAV carry scaling!
    """
    import comfy.ldm.minimax.model as _mm
    import comfy.model_management as cmm
    from tqdm.auto import trange

    t0_all = time.perf_counter()
    t_vid = 0.0
    t_aud = 0.0
    t_swap = 0.0

    extra_args = {} if extra_args is None else extra_args
    s_in = x.new_ones([x.shape[0]])
    n_steps = max(1, len(sigmas) - 1)
    sub_counts = _parse_substeps(audio_substeps, n_steps)

    guider = model.inner_model
    fast_mp = guider.model_patcher
    inner_h3 = guider.inner_model
    lshapes = getattr(inner_h3, "latent_shapes", None)
    audio_scale = float(inner_h3.audio_scale()) if hasattr(inner_h3, "audio_scale") else 1.0
    shift_v = float(inner_h3.diffusion_model.sigma_shift_video)
    shift_a = float(inner_h3.diffusion_model.sigma_shift_audio)

    has_av = (lshapes is not None and len(lshapes) >= 2 and base_model is not None and conditioning is not None)
    vid_shape = tuple(lshapes[0]) if has_av else None
    aud_shape = tuple(lshapes[1]) if has_av else None
    vid_n = math.prod(vid_shape[1:]) if has_av else None

    z_a_cur = None
    if has_av:
        sv0 = max(float(sigmas[0]), 1e-6)
        sa0 = float(_mm.time_shift_sigma(torch.tensor(sv0), shift_v, shift_a))
        z_a_cur = (x[..., vid_n:].reshape(aud_shape) * (sa0 / sv0)).clone()

    for i in trange(n_steps, disable=disable):
        sigma_i = sigmas[i]
        sigma_next = sigmas[i + 1]
        sv_i = float(sigma_i)
        sv_next = float(sigma_next)
        sa_i = float(_mm.time_shift_sigma(torch.tensor(sv_i), shift_v, shift_a)) if sv_i > 1e-6 else 0.0
        sa_next = float(_mm.time_shift_sigma(torch.tensor(sv_next), shift_v, shift_a)) if sv_next > 1e-6 else 0.0

        tv0 = time.perf_counter()
        denoised = model(x, sigma_i * s_in, **extra_args)
        t_vid += time.perf_counter() - tv0
        if callback is not None:
            callback({"x": x, "i": i, "sigma": sigma_i, "sigma_hat": sigma_i, "denoised": denoised})

        if has_av and z_a_cur is not None and sub_counts[i] > 0:
            z_v_est = denoised[..., :vid_n].reshape(vid_shape)
            print(
                f"[H3MultiRate] Seg {i}: Base-H3 audio {sub_counts[i]} sub-steps "
                f"sigma_a {sa_i:.3f}->{sa_next:.3f} (sigma_v {sv_i:.3f}->{sv_next:.3f})",
                flush=True,
            )
            ta0 = time.perf_counter()
            z_a_cur = _run_base_audio_segment(
                base_model, conditioning, z_v_est, z_a_cur,
                sa_start=sa_i, sa_end=sa_next, steps=sub_counts[i],
            )
            t_aud += time.perf_counter() - ta0
            if sv_next > 1e-6:
                ts0 = time.perf_counter()
                cmm.load_models_gpu([fast_mp])
                t_swap += time.perf_counter() - ts0

        if sv_next <= 0.0:
            x = denoised.clone()
            if has_av and z_a_cur is not None:
                x[..., vid_n:] = (z_a_cur.to(device=x.device, dtype=x.dtype) * audio_scale).reshape(1, -1)
            break

        # Advance video along Euler step, carry continuous Base-H3 audio at exact ModelSamplingAV scale
        d = (x - denoised) / sigma_i
        x = x + (sigma_next - sigma_i) * d
        if has_av and z_a_cur is not None:
            x[..., vid_n:] = (z_a_cur.to(device=x.device, dtype=x.dtype) * (sv_next / max(sa_next, 1e-6))).reshape(1, -1)

    t_tot = time.perf_counter() - t0_all
    print(
        f"[H3MultiRate TIMER] total={t_tot:.2f}s (video={t_vid:.2f}s, audio_substeps={t_aud:.2f}s, "
        f"repatch={t_swap:.2f}s, substeps={sub_counts})",
        flush=True,
    )
    return x


class H3MultiRateAudioSubstepSampler:
    """True Continuous Multi-Rate Audio Sub-Stepping Sampler for MiniMax-H3."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "base_model": ("MODEL",),
                "conditioning": ("CONDITIONING",),
                "audio_substeps": ("STRING", {"default": "15,15"}),
            }
        }

    RETURN_TYPES = ("SAMPLER",)
    RETURN_NAMES = ("sampler",)
    FUNCTION = "build"
    CATEGORY = "MAINodes/Experimental"

    def build(self, base_model, conditioning, audio_substeps):
        import comfy.samplers
        return (comfy.samplers.KSAMPLER(
            _sample_h3_multirate_audio_substep,
            extra_options={
                "base_model": base_model,
                "conditioning": conditioning,
                "audio_substeps": str(audio_substeps),
            },
        ),)


def _shift_spatial_tensor(t: torch.Tensor, dy: int, dx: int) -> torch.Tensor:
    """Shift last two dims (H, W) by (+dy, +dx) using reflect padding so out[..., y, x] = in[..., y-dy, x-dx]."""
    if dy == 0 and dx == 0:
        return t
    h, w = int(t.shape[-2]), int(t.shape[-1])
    pl, pr = max(dx, 0), max(-dx, 0)
    pt, pb = max(dy, 0), max(-dy, 0)
    orig_shape = t.shape
    x4 = t.reshape(-1, 1, h, w)
    x4 = torch.nn.functional.pad(x4, (pl, pr, pt, pb), mode="reflect")
    y0 = 0 if dy >= 0 else -dy
    x0 = 0 if dx >= 0 else -dx
    out = x4[:, :, y0:y0 + h, x0:x0 + w].reshape(orig_shape)
    return out.contiguous()


class H3LatentSpatialShift:
    """Zero-VAE integer spatial shift on MiniMax-H3 video latent (1 latent = 16px; +1 shifts 32x32 DWD/DiT grid by half!)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "samples": ("LATENT",),
                "dy_lat": ("INT", {"default": 1, "min": -8, "max": 8}),
                "dx_lat": ("INT", {"default": 1, "min": -8, "max": 8}),
            }
        }

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "shift"
    CATEGORY = "MAINodes/Experimental"

    def shift(self, samples, dy_lat, dx_lat):
        import comfy.nested_tensor
        s = samples["samples"]
        out = dict(samples)
        if isinstance(s, comfy.nested_tensor.NestedTensor):
            parts = list(s.unbind())
            parts[0] = _shift_spatial_tensor(parts[0], int(dy_lat), int(dx_lat))
            out["samples"] = comfy.nested_tensor.NestedTensor(parts)
        else:
            out["samples"] = _shift_spatial_tensor(s, int(dy_lat), int(dx_lat))
        return (out,)


class H3ImageSpatialShift:
    """Sub-patch pixel shift on (F, H, W, C) IMAGE tensor (e.g. +8,+8 px for 16x16 VAE lattice shift)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "dy_px": ("INT", {"default": 8, "min": -64, "max": 64}),
                "dx_px": ("INT", {"default": 8, "min": -64, "max": 64}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "shift"
    CATEGORY = "MAINodes/Experimental"

    def shift(self, images, dy_px, dx_px):
        # images: (F, H, W, C) -> (F, C, H, W) -> shift -> (F, H, W, C)
        t = images.permute(0, 3, 1, 2).contiguous()
        t = _shift_spatial_tensor(t, int(dy_px), int(dx_px))
        return (t.permute(0, 2, 3, 1).contiguous(),)


class H3SaveRawFrames:
    """Save uncompressed raw PNG frames (zero H.264 confounding) directly from IMAGE tensor."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "out_dir": ("STRING", {"default": "/tmp/h3_raw"}),
                "stem": ("STRING", {"default": "clip"}),
                "frame_indices": ("STRING", {"default": "24,54,84"}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "save"
    CATEGORY = "MAINodes/Experimental"

    def save(self, images, out_dir, stem, frame_indices):
        import numpy as np
        from PIL import Image as PILImage
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        n = int(images.shape[0])
        idxs = [int(x.strip()) for x in frame_indices.split(",") if x.strip()]
        for idx in idxs:
            if 0 <= idx < n:
                arr = (images[idx].detach().float().clamp(0.0, 1.0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
                PILImage.fromarray(arr).save(d / f"{stem}_f{idx:03d}.png")
        return (images,)


NODE_CLASS_MAPPINGS = {
    "H3InterleavedAudioLeadSampler": H3InterleavedAudioLeadSampler,
    "H3MultiRateAudioSubstepSampler": H3MultiRateAudioSubstepSampler,
    "H3LatentSpatialShift": H3LatentSpatialShift,
    "H3ImageSpatialShift": H3ImageSpatialShift,
    "H3SaveRawFrames": H3SaveRawFrames,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "H3InterleavedAudioLeadSampler": "H3 Native-720p Interleaved Audio-Lead Sampler (Lab)",
    "H3MultiRateAudioSubstepSampler": "H3 Native-720p Multi-Rate Audio Sub-Stepping Sampler (Lab)",
    "H3LatentSpatialShift": "H3 Zero-VAE Latent Spatial Shift (Lab)",
    "H3ImageSpatialShift": "H3 Pixel Spatial Shift (Lab)",
    "H3SaveRawFrames": "H3 Save Raw Uncompressed PNG Frames (Lab)",
}
