#!/usr/bin/env python3
"""Does the kvfp4s FP4 K/V store hurt AUDIO tokens more than VIDEO tokens?

Operator report 2026-08-20: kvfp4s renders show slight video ghosting but
clearly audible audio distortion. Audio is 300 of 28,931 packed tokens (1.0%);
video is 96.3%. Two candidate mechanisms, both testable offline on the real
captured H3 tensors:

  M1  The store centres K on a per-head mean taken over the FULL span, which is
      video-dominated. If audio keys sit far from that centre they land badly in
      the FP4 range and quantise worse than video keys do.
  M2  Even with equal per-token error, audio has no redundancy to average it
      out: 300 tokens carry the whole soundtrack, 27,864 carry the picture.

Measures per segment: (a) K/V round-trip error, (b) ATTENTION OUTPUT error for
query rows of each modality. (b) is the one that decides it.
"""
import sys, torch, math

CAP = "docs/measurements/sol_routing/captures"
E2M1 = [0., .5, 1., 1.5, 2., 3., 4., 6.]


def quant_fp4(x, block=16):
    """NVFP4 round trip: E2M1 values, one e4m3 scale per 16 elements."""
    lv = torch.tensor(E2M1, device=x.device, dtype=torch.float32)
    shp = x.shape
    xb = x.reshape(-1, block).float()
    scale = (xb.abs().amax(-1, keepdim=True) / 6.0)
    scale = scale.to(torch.float8_e4m3fn).float().clamp(min=1e-12)
    q = xb / scale
    idx = (q.abs().unsqueeze(-1) - lv).abs().argmin(-1)
    return (lv[idx] * torch.sign(q) * scale).reshape(shp).to(x.dtype)


def hadamard(n, device, dtype):
    h = torch.ones(1, 1, device=device, dtype=torch.float32)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return (h / math.sqrt(n)).to(dtype)


def rel_rms(a, b):
    return ((a - b).float().pow(2).mean().sqrt() / b.float().pow(2).mean().sqrt()).item()


def main(block_id, dev="cuda:1"):
    meta = torch.load(f"{CAP}/layout_meta.pt", weights_only=False)
    segs = meta["segments"]
    d = torch.load(f"{CAP}/qkv_s1_b{block_id:02d}.pt", weights_only=False)
    q, k, v = (d[x].to(dev) for x in "qkv")          # [H, S, D]
    H, S, D = k.shape
    R = hadamard(D, dev, torch.bfloat16)

    # --- the store's own recipe: rotate K, centre on the FULL-span per-head mean
    kr = k @ R
    kmean = kr.mean(dim=-2, keepdim=True)            # video-dominated by construction
    kq = quant_fp4(kr - kmean) + kmean
    vq = quant_fp4(v)

    print(f"block {block_id}  sigma {d['sigma']:.4f}  heads {H}  S {S}\n")
    print("(a) K/V round-trip error by segment")
    print(f"{'segment':8s} {'tokens':>7s} {'K rel-rms':>11s} {'V rel-rms':>11s} "
          f"{'|K-mean| in sigma':>18s}")
    kstd = (kr - kmean).float().std()
    for a, b, name in segs:
        off = (kr[:, a:b] - kmean).float().mean().abs() / kstd
        print(f"{name:8s} {b-a:7d} {rel_rms(kq[:, a:b], kr[:, a:b] ):>11.4e} "
              f"{rel_rms(vq[:, a:b], v[:, a:b]):>11.4e} {off:>18.3f}")

    # --- (b) attention OUTPUT error, per query modality, against the full K/V
    print("\n(b) attention output error for query rows of each modality")
    print(f"{'segment':8s} {'rows':>6s} {'out rel-rms':>13s} {'cos':>9s}")
    sc = D ** -0.5
    for a, b, name in segs:
        rows = torch.arange(a, min(b, a + 300), device=dev)
        qq = q[:, rows]
        ex = torch.nn.functional.scaled_dot_product_attention(
            qq.unsqueeze(0).float(), k.unsqueeze(0).float(), v.unsqueeze(0).float(), scale=sc)
        # quantised path: Q must be rotated too (scores invariant under R)
        ap = torch.nn.functional.scaled_dot_product_attention(
            (qq @ R).unsqueeze(0).float(), kq.unsqueeze(0).float(), vq.unsqueeze(0).float(), scale=sc)
        cos = torch.nn.functional.cosine_similarity(
            ex.flatten().float(), ap.flatten().float(), dim=0).item()
        print(f"{name:8s} {len(rows):6d} {rel_rms(ap, ex):>13.4e} {cos:>9.6f}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 24,
         sys.argv[2] if len(sys.argv) > 2 else "cuda:1")


def ablate(block_id, dev="cuda:1"):
    """Which half of the store carries the damage - K or V? And does rotating V
    (currently unrotated) buy the same win rotation bought for K?"""
    meta = torch.load(f"{CAP}/layout_meta.pt", weights_only=False)
    segs = meta["segments"]
    d = torch.load(f"{CAP}/qkv_s1_b{block_id:02d}.pt", weights_only=False)
    q, k, v = (d[x].to(dev) for x in "qkv")
    H, S, D = k.shape
    R = hadamard(D, dev, torch.bfloat16)
    sc = D ** -0.5
    kr = k @ R
    km = kr.mean(dim=-2, keepdim=True)
    kq = quant_fp4(kr - km) + km
    vq = quant_fp4(v)
    vqr = quant_fp4(v @ R) @ R.T.float().to(v.dtype)     # rotate V, un-rotate after

    arms = [("both quantised (shipped)", kq, vq),
            ("K quantised, V exact", kq, v),
            ("K exact, V quantised", kr, vq),
            ("K quantised, V ROTATED+quant", kq, vqr)]
    print(f"\n=== ablation, block {block_id}, attention output error by query modality")
    hdr = f"{'arm':30s}" + "".join(f"{n:>13s}" for _, _, n in [(0, 0, s[2]) for s in segs])
    print(hdr)
    for name, kk, vv in arms:
        row = f"{name:30s}"
        for a, b, _ in segs:
            rows = torch.arange(a, min(b, a + 300), device=dev)
            qq = q[:, rows]
            ex = torch.nn.functional.scaled_dot_product_attention(
                qq.unsqueeze(0).float(), k.unsqueeze(0).float(), v.unsqueeze(0).float(), scale=sc)
            ap = torch.nn.functional.scaled_dot_product_attention(
                (qq @ R).unsqueeze(0).float(), kk.unsqueeze(0).float(), vv.unsqueeze(0).float(), scale=sc)
            row += f"{rel_rms(ap, ex):>13.4e}"
        print(row)


def split_arm(block_id, dev="cuda:1"):
    """THE PROPOSED FIX: route query rows by modality. Text+audio rows (1,067 of
    28,931 = 3.7%) take an exact bf16 path over the retained bf16 K/V; video rows
    (96.3%, where the speed win lives) take the FP4 store. Prices the trade."""
    meta = torch.load(f"{CAP}/layout_meta.pt", weights_only=False)
    d = torch.load(f"{CAP}/qkv_s1_b{block_id:02d}.pt", weights_only=False)
    q, k, v = (d[x].to(dev) for x in "qkv")
    H, S, D = k.shape
    R = hadamard(D, dev, torch.bfloat16); sc = D ** -0.5
    kr = k @ R; km = kr.mean(dim=-2, keepdim=True)
    kq = quant_fp4(kr - km) + km; vq = quant_fp4(v)
    print(f"\n=== proposed split path, block {block_id}")
    for a, b, name in meta["segments"]:
        rows = torch.arange(a, min(b, a + 300), device=dev)
        qq = q[:, rows]
        ex = torch.nn.functional.scaled_dot_product_attention(
            qq.unsqueeze(0).float(), k.unsqueeze(0).float(), v.unsqueeze(0).float(), scale=sc)
        exact_row = name in ("text", "audio")
        if exact_row:                      # exact bf16 over the retained K/V
            ap = torch.nn.functional.scaled_dot_product_attention(
                qq.unsqueeze(0).float(), k.unsqueeze(0).float(), v.unsqueeze(0).float(), scale=sc)
        else:                              # FP4 store
            ap = torch.nn.functional.scaled_dot_product_attention(
                (qq @ R).unsqueeze(0).float(), kq.unsqueeze(0).float(), vq.unsqueeze(0).float(), scale=sc)
        print(f"  {name:6s} rows {len(rows):5d}  path {'EXACT bf16' if exact_row else 'fp4 store':11s}"
              f"  out rel-rms {rel_rms(ap, ex):.4e}")
    tot = S
    rows_exact = sum(b - a for a, b, n in meta["segments"] if n in ("text", "audio"))
    print(f"\n  rows on the exact path: {rows_exact} / {tot} = {100*rows_exact/tot:.2f}%")
    print(f"  attention time model: fp4 path is ~2.4x the exact path's throughput, so")
    print(f"  moving {100*rows_exact/tot:.2f}% of rows off fp4 costs "
          f"~{100*(rows_exact/tot)*(2.4-1):.1f}% more attention time")
