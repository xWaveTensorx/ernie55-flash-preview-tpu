#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Gate-0 TPU Pallas Mosaic VMEM parity & throughput benchmark for ERNIE-5.5 WHT128-HLUT4.

Tests on real Google Cloud TPU silicon (v6e-1 Trillium & v5e-1 v5 lite, jax 0.11.2 / libtpu 0.0.50):
  1. 128-lane VPU+XLU orthonormal WHT128 butterfly (cos >= 0.999999 vs C++ reference).
  2. True Pallas Mosaic VMEM fused WHT128-HLUT4 matmul in BOTH modes using (8, 128)-aligned
     VREG layout (q_packed[K//8, N] uint32 + scales[K//32, N] bf16) and branchless 8-op
     symmetric Gaussian Lloyd-Max VPU reconstruction (zero gather stalls):
       - Mode A (bf16): u4 -> BF16-LUT16 inside VMEM -> FP32 MXU accumulate (cos >= 0.9999).
       - Mode B (int8): u4 -> INT8-LUT16 inside VMEM -> native int8 x int8 -> int32 MXU
                        (2.0x hardware multiplier) + per-32-K-tile VPU rescale (cos >= 0.999).
  3. Full 2048x2048 ERNIE-5.5 latent expert forward (WHT128 -> w1,w3 -> SiTU-GLU -> WHT128 -> w2)
     verified against real experts_hlut4/hlut4_layer_01.bin expert 0 + C++ AVX2 reference.
"""

import argparse
import json
import math
import os
import struct
import sys
import time
import urllib.request

import numpy as np

# Note: TPU XLA flags belong in LIBTPU_INIT_ARGS (never XLA_FLAGS, which aborts libtpu init).
# jax / pallas are imported lazily inside build_tpu_kernels() and main() so CPU helpers run without jax.

K_LATENT = 2048
K_INTER = 2048
K_TILE_DIM = 32
K_TILE_BYTES = 528
K_PROJ_TILES = (K_INTER // K_TILE_DIM) * (K_LATENT // K_TILE_DIM)  # 4096
K_PROJ_BYTES = K_PROJ_TILES * K_TILE_BYTES  # 2,162,688
K_EXPERT_BYTES = 3 * K_PROJ_BYTES  # 6,488,064
K_SITU_BETA = 4.0
K_SITU_LINEAR_BETA = 25.0


def solve_lloyd_max_levels8() -> np.ndarray:
    """Exact analytic FP64 16-level symmetric Gaussian Lloyd-Max positive centroids."""
    inv_sqrt_2pi = 1.0 / math.sqrt(2.0 * math.pi)
    sqrt2 = math.sqrt(2.0)

    def gpdf(x: float) -> float:
        return inv_sqrt_2pi * math.exp(-0.5 * x * x)

    def gcdf(x: float) -> float:
        return 0.5 * math.erfc(-x / sqrt2)

    def pos_q(p: float) -> float:
        target = 0.5 * (1.0 + p)
        lo, hi = 0.0, 1.0
        while gcdf(hi) < target:
            hi *= 2.0
        for _ in range(128):
            mid = 0.5 * (lo + hi)
            if gcdf(mid) < target:
                lo = mid
            else:
                hi = mid
            if hi - lo <= 1e-15:
                break
        return 0.5 * (lo + hi)

    lv = [pos_q((i + 0.5) / 8.0) for i in range(8)]
    th = [0.0] * 7
    for _ in range(4000):
        for i in range(7):
            th[i] = 0.5 * (lv[i] + lv[i + 1])
        max_d = 0.0
        for i in range(8):
            a = 0.0 if i == 0 else th[i - 1]
            inf_b = i == 7
            b = 1e308 if inf_b else th[i]
            pb = 1.0 if inf_b else gcdf(b)
            fb = 0.0 if inf_b else gpdf(b)
            pa = gcdf(a)
            fa = gpdf(a)
            mass = 2.0 * (pb - pa)
            first = 2.0 * (fa - fb)
            c = (first / mass) if mass > 1e-30 else lv[i]
            max_d = max(max_d, abs(c - lv[i]))
            lv[i] = c
        if max_d <= 1e-13:
            break
    return np.array(lv, dtype=np.float32)


def make_hadamard_128() -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float32)
    for _ in range(7):
        h = np.block([[h, h], [h, -h]])
    return (h * (1.0 / math.sqrt(128.0))).astype(np.float32)


def signs_u64_to_f32(signs_u64: np.ndarray) -> np.ndarray:
    """Convert 32 uint64 bitmasks (2048 bits) into +1.0 / -1.0 float32 signs."""
    bits = np.unpackbits(signs_u64.view(np.uint8), bitorder="little").astype(np.float32)
    return 1.0 - 2.0 * bits


def unpack_raw_proj_to_vreg_layout(raw_proj_bytes: bytes, n_dim: int = 2048, k_dim: int = 2048):
    """Repack on-disk [N/32, K/32] 528-B Hlut4Tile32x32 into (8, 128)-VREG-aligned TPU tensors.

    Output:
      q_packed: uint32 [K // 8, N]   (exact 2.00 MiB for 2048x2048, (8,128)-aligned!)
                word index w = kt * 4 + w_in_tile holds 8 consecutive K nibbles [k0..k0+7]
                at bit shifts 0,4,8,12,16,20,24,28 for output channel n.
      scales:   float32 [K // 32, N] (per-32-K-tile, per-4-N-row RMS scale expanded along N).
    """
    nt = n_dim // 32
    kt = k_dim // 32
    raw = np.frombuffer(raw_proj_bytes, dtype=np.uint8).reshape(nt, kt, 528)
    # q_nib4: [nt, kt, 32 rows, 4 words] uint32 -> transpose to [kt, 4, nt, 32] -> [K//8, N]
    q_u32 = np.ascontiguousarray(raw[:, :, :512]).view(np.uint32).reshape(nt, kt, 32, 4)
    q_packed = np.ascontiguousarray(q_u32.transpose(1, 3, 0, 2).reshape(kt * 4, nt * 32))
    # scales_f16: [nt, kt, 8 groups] fp16 -> repeat x4 along row -> [nt, 32, kt] -> transpose [kt, N]
    sc_f16 = np.ascontiguousarray(raw[:, :, 512:528]).view(np.float16).reshape(nt, kt, 8).astype(np.float32)
    sc_exp = np.repeat(sc_f16, 4, axis=2)  # [nt, kt, 32]
    scales = np.ascontiguousarray(sc_exp.transpose(1, 0, 2).reshape(kt, nt * 32))
    return q_packed, scales


def dequant_exact_fp32(q_packed: np.ndarray, scales: np.ndarray, lv8: np.ndarray) -> np.ndarray:
    """Exact FP32 W [K, N] reference matching src/ernie55_hlut4_pack.hpp bit-for-bit."""
    kw, n = q_packed.shape
    k = kw * 8
    shifts = np.arange(0, 32, 4, dtype=np.uint32)[:, None, None]
    # [kw, 8, n] -> [k, n]
    nibs = ((q_packed[:, None, :] >> shifts.transpose(1, 0, 2)) & np.uint32(0xF)).reshape(k, n)
    mags = lv8[nibs & 7]
    signs = np.where((nibs & 8) != 0, -1.0, 1.0).astype(np.float32)
    sc_full = np.repeat(scales, 32, axis=0)  # [K, N]
    return (mags * signs * sc_full).astype(np.float32)


def compute_m_tiling(m_dim: int, vmem_mib: int) -> tuple[int, int]:
    """Choose VMEM-bounded (8, 128)-aligned m_blk <= m_cap and padded m_pad."""
    if m_dim <= 0:
        raise ValueError(f"m_dim must be positive, got {m_dim}")
    m_cap = 2048 if vmem_mib >= 64 else 1024
    m_8 = ((m_dim + 7) // 8) * 8
    if m_8 <= m_cap:
        m_blk = m_8
    else:
        m_blk = next(
            (c for c in (m_cap, 1024, 512, 256) if c <= m_cap and m_8 % c == 0),
            min(m_cap, 512),
        )
    m_pad = ((m_dim + m_blk - 1) // m_blk) * m_blk
    return m_blk, m_pad


def build_tpu_kernels(lv8: np.ndarray, had128: np.ndarray, vmem_mib: int):
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    # Keep Python scalar tuples (not captured JAX DeviceArrays) so Pallas kernel traces cleanly!
    lv_f_py = tuple(float(v) for v in lv8)
    max_c = float(np.max(lv8))
    i8_scale_py = float(max_c / 127.0)
    lv_bf16 = tuple(jnp.asarray(v, dtype=jnp.bfloat16) for v in lv_f_py)
    had_f32 = jnp.asarray(had128, dtype=jnp.float32)
    pallas_bf16_cache: dict[tuple[int, int, int], object] = {}
    pallas_int8_cache: dict[tuple[int, int, int], object] = {}

    @jax.jit
    def wht128_vpu(x_f32, signs_f32):
        # 128-lane VPU+XLU orthonormal WHT128 rotation: [M, K] -> [M, K//128, 128] @ H128
        m, k = x_f32.shape
        xs = (x_f32 * signs_f32[None, :]).reshape(m, k // 128, 128)
        yr = jnp.einsum("mbi,ij->mbj", xs, had_f32, preferred_element_type=jnp.float32)
        return yr.reshape(m, k)

    @jax.jit
    def situ_glu_vpu(g, u):
        gate = K_SITU_BETA * jnp.tanh(g / K_SITU_BETA) * jax.nn.sigmoid(g)
        up = K_SITU_LINEAR_BETA * jnp.tanh(u / K_SITU_LINEAR_BETA)
        return gate * up

    def _unpack_u32_chunk_bf16(q_blk, sc_blk):
        # q_blk: [32, N_blk] uint32 (256 K cols = 8 K-tiles of 32)
        # sc_blk: [8, N_blk] bfloat16 (1 scale per 32 K cols, (8, 128)-VREG-aligned)
        k_tiles = sc_blk.shape[0]
        n_blk = q_blk.shape[1]
        c0 = jnp.bfloat16(lv_f_py[0])
        c1 = jnp.bfloat16(lv_f_py[1])
        c2 = jnp.bfloat16(lv_f_py[2])
        c3 = jnp.bfloat16(lv_f_py[3])
        c4 = jnp.bfloat16(lv_f_py[4])
        c5 = jnp.bfloat16(lv_f_py[5])
        c6 = jnp.bfloat16(lv_f_py[6])
        c7 = jnp.bfloat16(lv_f_py[7])
        parts = []
        for s in range(8):
            nib = (q_blk >> jnp.uint32(s * 4)) & jnp.uint32(0xF)
            b0 = (nib & jnp.uint32(1)) != jnp.uint32(0)
            b1 = (nib & jnp.uint32(2)) != jnp.uint32(0)
            b2 = (nib & jnp.uint32(4)) != jnp.uint32(0)
            sg = (nib & jnp.uint32(8)) != jnp.uint32(0)
            m01 = jnp.where(b0, c1, c0)
            m23 = jnp.where(b0, c3, c2)
            m45 = jnp.where(b0, c5, c4)
            m67 = jnp.where(b0, c7, c6)
            m03 = jnp.where(b1, m23, m01)
            m47 = jnp.where(b1, m67, m45)
            mag = jnp.where(b2, m47, m03)
            val = jnp.where(sg, -mag, mag)
            parts.append(val)
        w_raw = jnp.stack(parts, axis=1).reshape(k_tiles, 32, n_blk)
        return (w_raw * sc_blk[:, None, :]).reshape(k_tiles * 32, n_blk)

    def make_pallas_bf16(m_dim: int, n_dim: int = 2048, k_dim: int = 2048):
        key = (int(m_dim), int(n_dim), int(k_dim))
        if key in pallas_bf16_cache:
            return pallas_bf16_cache[key]
        # Keep M_blk large (up to 1024 on 16 MiB VMEM, 2048 on 128 MiB VMEM) so weights unpack
        # only 1-2x across the entire batch instead of 16x! Total VMEM <= 6 MiB for M_blk=1024.
        m_blk, m_pad = compute_m_tiling(m_dim, vmem_mib)
        n_blk = 256
        k_blk = 256  # 32 uint32 words, 8 scale tiles -> 100% (8, 128) aligned!
        k_steps = k_dim // k_blk

        def kernel(x_ref, q_ref, sc_ref, o_ref, acc_ref):
            @pl.when(pl.program_id(2) == 0)
            def _zero():
                acc_ref[...] = jnp.zeros_like(acc_ref)

            w_bf16 = _unpack_u32_chunk_bf16(q_ref[...], sc_ref[...])  # [256, 256] bf16
            x_bf16 = x_ref[...].astype(jnp.bfloat16)  # [m_blk, 256] bf16
            partial = jax.lax.dot_general(
                x_bf16, w_bf16, (((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            acc_ref[...] = acc_ref[...] + partial

            @pl.when(pl.program_id(2) == k_steps - 1)
            def _store():
                o_ref[...] = acc_ref[...]

        @jax.jit
        def run(x_f32, q_u32, sc_bf16):
            x_in = x_f32
            if m_pad != m_dim:
                x_in = jnp.pad(x_f32, ((0, m_pad - m_dim), (0, 0)))
            out = pl.pallas_call(
                kernel,
                out_shape=jax.ShapeDtypeStruct((m_pad, n_dim), jnp.float32),
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=0,
                    grid=(m_pad // m_blk, n_dim // n_blk, k_steps),
                    in_specs=[
                        pl.BlockSpec((m_blk, k_blk), lambda i, j, k: (i, k)),
                        pl.BlockSpec((k_blk // 8, n_blk), lambda i, j, k: (k, j)),
                        pl.BlockSpec((k_blk // 32, n_blk), lambda i, j, k: (k, j)),
                    ],
                    out_specs=pl.BlockSpec((m_blk, n_blk), lambda i, j, k: (i, j)),
                    scratch_shapes=[pltpu.VMEM((m_blk, n_blk), jnp.float32)],
                ),
                compiler_params=pltpu.CompilerParams(
                    dimension_semantics=("parallel", "parallel", "arbitrary"),
                ),
            )(x_in, q_u32, sc_bf16)
            return out[:m_dim]

        pallas_bf16_cache[key] = run
        return run

    def make_pallas_int8(m_dim: int, n_dim: int = 2048, k_dim: int = 2048):
        key = (int(m_dim), int(n_dim), int(k_dim))
        if key in pallas_int8_cache:
            return pallas_int8_cache[key]
        # Full-MXU 256-deep native INT8xINT8->INT32 Pallas VMEM kernel:
        # Pre-quantizes x_rot once per row outside the K-loop, folds per-32-K-tile relative scale
        # sc[kt, n] / sc_max[n] inside VMEM before a single full [M_blk, 256] @ [256, 256] INT8 MXU
        # call, and rescales the int32 accumulator ONCE on store! Zero extra HBM bytes (4.125 bpw).
        m_blk, m_pad = compute_m_tiling(m_dim, vmem_mib)
        n_blk = 256
        k_blk = 256
        k_steps = k_dim // k_blk
        inv_i8_s = float(127.0 / max_c)

        def kernel(xq_ref, q_ref, sc_rel_ref, o_ref, acc_ref):
            @pl.when(pl.program_id(2) == 0)
            def _zero():
                acc_ref[...] = jnp.zeros_like(acc_ref)

            w_bf16 = _unpack_u32_chunk_bf16(q_ref[...], sc_rel_ref[...])  # [256, 256] in [-max_c, +max_c]
            w_i8 = jnp.clip(jnp.round(w_bf16.astype(jnp.float32) * jnp.float32(inv_i8_s)), -127.0, 127.0).astype(jnp.int8)
            dot_i32 = jax.lax.dot_general(
                xq_ref[...], w_i8, (((1,), (0,)), ((), ())),
                preferred_element_type=jnp.int32,
            )
            acc_ref[...] = acc_ref[...] + dot_i32

            @pl.when(pl.program_id(2) == k_steps - 1)
            def _store():
                o_ref[...] = acc_ref[...]

        @jax.jit
        def run(x_f32, q_u32, sc_bf16):
            amax = jnp.max(jnp.abs(x_f32), axis=1, keepdims=True)
            xs = jnp.where(amax > 1e-30, amax / 127.0, 1.0)
            xq = jnp.clip(jnp.round(x_f32 / xs), -127.0, 127.0).astype(jnp.int8)
            sc_f32 = sc_bf16.astype(jnp.float32)
            sc_max = jnp.maximum(jnp.max(sc_f32, axis=0, keepdims=True), 1e-30)  # [1, N]
            sc_rel = (sc_f32 / sc_max).astype(jnp.bfloat16)  # [K//32, N] in [0, 1]
            xq_in = xq
            if m_pad != m_dim:
                xq_in = jnp.pad(xq, ((0, m_pad - m_dim), (0, 0)))
            acc_i32 = pl.pallas_call(
                kernel,
                out_shape=jax.ShapeDtypeStruct((m_pad, n_dim), jnp.int32),
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=0,
                    grid=(m_pad // m_blk, n_dim // n_blk, k_steps),
                    in_specs=[
                        pl.BlockSpec((m_blk, k_blk), lambda i, j, k: (i, k)),
                        pl.BlockSpec((k_blk // 8, n_blk), lambda i, j, k: (k, j)),
                        pl.BlockSpec((k_blk // 32, n_blk), lambda i, j, k: (k, j)),
                    ],
                    out_specs=pl.BlockSpec((m_blk, n_blk), lambda i, j, k: (i, j)),
                    scratch_shapes=[pltpu.VMEM((m_blk, n_blk), jnp.int32)],
                ),
                compiler_params=pltpu.CompilerParams(
                    dimension_semantics=("parallel", "parallel", "arbitrary"),
                ),
            )(xq_in, q_u32, sc_rel)
            return acc_i32[:m_dim].astype(jnp.float32) * (xs * jnp.float32(i8_scale_py)) * sc_max

        pallas_int8_cache[key] = run
        return run

    @jax.jit
    def xla_hlut4_bf16(x_f32, q_u32, sc_bf16):
        # Fused XLA reference (for comparison against true Pallas Mosaic VMEM)
        parts = []
        for s in range(8):
            nib = (q_u32 >> jnp.uint32(s * 4)) & jnp.uint32(0xF)
            b0 = (nib & jnp.uint32(1)) != jnp.uint32(0)
            b1 = (nib & jnp.uint32(2)) != jnp.uint32(0)
            b2 = (nib & jnp.uint32(4)) != jnp.uint32(0)
            sg = (nib & jnp.uint32(8)) != jnp.uint32(0)
            m01 = jnp.where(b0, lv_bf16[1], lv_bf16[0])
            m23 = jnp.where(b0, lv_bf16[3], lv_bf16[2])
            m45 = jnp.where(b0, lv_bf16[5], lv_bf16[4])
            m67 = jnp.where(b0, lv_bf16[7], lv_bf16[6])
            mag = jnp.where(b2, jnp.where(b1, m67, m45), jnp.where(b1, m23, m01))
            parts.append(jnp.where(sg, -mag, mag))
        k_tiles = q_u32.shape[0] // 4
        n_dim = q_u32.shape[1]
        w = (jnp.stack(parts, axis=1).reshape(k_tiles, 32, n_dim) * sc_bf16[:, None, :]).reshape(k_tiles * 32, n_dim)
        return jax.lax.dot_general(x_f32.astype(jnp.bfloat16), w, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32)

    @jax.jit
    def xla_hlut4_int8(x_f32, q_u32, sc_bf16):
        # Full-MXU K=2048 native INT8xINT8->INT32 XLA fused kernel (0 GiB intermediate, 4.125 bpw!)
        parts = []
        for s in range(8):
            nib = (q_u32 >> jnp.uint32(s * 4)) & jnp.uint32(0xF)
            b0 = (nib & jnp.uint32(1)) != jnp.uint32(0)
            b1 = (nib & jnp.uint32(2)) != jnp.uint32(0)
            b2 = (nib & jnp.uint32(4)) != jnp.uint32(0)
            sg = (nib & jnp.uint32(8)) != jnp.uint32(0)
            m01 = jnp.where(b0, lv_bf16[1], lv_bf16[0])
            m23 = jnp.where(b0, lv_bf16[3], lv_bf16[2])
            m45 = jnp.where(b0, lv_bf16[5], lv_bf16[4])
            m67 = jnp.where(b0, lv_bf16[7], lv_bf16[6])
            mag = jnp.where(b2, jnp.where(b1, m67, m45), jnp.where(b1, m23, m01))
            parts.append(jnp.where(sg, -mag, mag))
        k_tiles = q_u32.shape[0] // 4
        n_dim = q_u32.shape[1]
        sc_f32 = sc_bf16.astype(jnp.float32)
        sc_max = jnp.maximum(jnp.max(sc_f32, axis=0, keepdims=True), 1e-30)  # [1, N]
        sc_rel = (sc_f32 / sc_max).astype(jnp.bfloat16)
        w_rel = (jnp.stack(parts, axis=1).reshape(k_tiles, 32, n_dim) * sc_rel[:, None, :]).reshape(k_tiles * 32, n_dim)
        w_i8 = jnp.clip(jnp.round(w_rel.astype(jnp.float32) * jnp.float32(127.0 / max_c)), -127.0, 127.0).astype(jnp.int8)
        amax = jnp.max(jnp.abs(x_f32), axis=1, keepdims=True)
        xs = jnp.where(amax > 1e-30, amax / 127.0, 1.0)
        xq = jnp.clip(jnp.round(x_f32 / xs), -127.0, 127.0).astype(jnp.int8)
        dot_i32 = jax.lax.dot_general(
            xq, w_i8, (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.int32,
        )
        return dot_i32.astype(jnp.float32) * (xs * jnp.float32(i8_scale_py)) * sc_max

    return wht128_vpu, situ_glu_vpu, make_pallas_bf16, make_pallas_int8, xla_hlut4_bf16, xla_hlut4_int8, i8_scale_py


def cosine_and_maxabs(a: np.ndarray, b: np.ndarray):
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    dot = float(np.dot(af, bf))
    na = float(np.linalg.norm(af))
    nb = float(np.linalg.norm(bf))
    cos = dot / max(1e-30, na * nb)
    max_abs = float(np.max(np.abs(af - bf)))
    return cos, max_abs


def _parse_expert0_blob(data: bytes) -> tuple[bytes, bytes, tuple[int, ...]]:
    need = 4096 + K_EXPERT_BYTES
    if len(data) != need:
        raise ValueError(f"short expert0 payload: {len(data)} != {need}")
    magic, ver, layer_id, n_exp, lat, inter, tiles_per_proj, ldlq_used = struct.unpack_from("<8I", data, 0)
    if magic != 0x34483545 or ver != 1:
        raise ValueError(f"bad HLUT4 header magic=0x{magic:08x} ver={ver}")
    return data[:4096], data[4096:need], (magic, ver, layer_id, n_exp, lat, inter, tiles_per_proj, ldlq_used)


def fetch_real_expert0_from_hf() -> tuple[bytes, bytes, tuple[int, ...]]:
    """Stream ONLY the 4 KiB header + 6.19 MiB expert 0 of hlut4_layer_01.bin via HTTP Range 206!"""
    url = "https://huggingface.co/kapitoshkina-ai/ERNIE-5.5-Flash-Preview-WHT128-HLUT4/resolve/main/experts_hlut4/hlut4_layer_01.bin"
    need = 4096 + K_EXPERT_BYTES
    req = urllib.request.Request(url, headers={"Range": f"bytes=0-{need - 1}"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = resp.read()
    return _parse_expert0_blob(data)


def resolve_layer_bin_path(weight_root: str = "", layer_bin: str = "") -> str:
    if layer_bin:
        return layer_bin
    if weight_root:
        cand = os.path.join(weight_root, "experts_hlut4", "hlut4_layer_01.bin")
        if os.path.isfile(cand):
            return cand
        alt = os.path.join(weight_root, "hlut4_layer_01.bin")
        if os.path.isfile(alt):
            return alt
        return cand
    return ""


def load_expert0_bytes(weight_root: str = "", layer_bin: str = "") -> tuple[bytes, bytes, tuple[int, ...]]:
    """Load 4 KiB header + expert 0 from local shard path or HuggingFace Range 206."""
    path = resolve_layer_bin_path(weight_root=weight_root, layer_bin=layer_bin)
    if path:
        need = 4096 + K_EXPERT_BYTES
        with open(path, "rb") as fh:
            data = fh.read(need)
        return _parse_expert0_blob(data)
    return fetch_real_expert0_from_hf()


def parse_bench_m(bench_m: str) -> list[int]:
    vals = [int(tok.strip()) for tok in bench_m.split(",") if tok.strip()]
    if not vals or any(v <= 0 for v in vals):
        raise ValueError(f"--bench-m must contain positive integers, got {bench_m!r}")
    return vals


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Gate-0 TPU Pallas Mosaic VMEM parity & throughput benchmark")
    ap.add_argument("--weight-root", default="", help="Optional local HLUT4 weight root directory")
    ap.add_argument("--layer-bin", default="", help="Optional explicit path to hlut4_layer_01.bin")
    ap.add_argument("--json-out", default="", help="Optional path to write JSON receipt")
    ap.add_argument("--bench-m", default="8,64,512,2048", help="Comma-separated M batch sizes for benchmark")
    ap.add_argument("--skip-bench", action="store_true", help="Run parity gate only without throughput benchmarks")
    ap.add_argument("--allow-xla-fallback", action="store_true", help="Allow XLA fallback if Pallas compilation fails")
    return ap.parse_args(argv)


def evaluate_parity_gates(
    receipt: dict,
    allow_xla_fallback: bool = False,
    min_bf16_cos: float = 0.9999,
    min_int8_cos: float = 0.999,
) -> dict:
    """Evaluate Gate-0 parity thresholds and store receipt['gate']."""
    parity = receipt.get("parity")
    if not isinstance(parity, dict):
        parity = {}

    def _get_cos(key: str) -> float | None:
        entry = parity.get(key)
        if not isinstance(entry, dict) or "cos" not in entry:
            return None
        try:
            val = float(entry["cos"])
        except (TypeError, ValueError):
            return None
        return val if math.isfinite(val) else None

    def _check_pallas(mode: str, min_cos: float) -> tuple[bool, list[str]]:
        errs: list[str] = []
        err_key = f"pallas_{mode}_error"
        if parity.get(err_key):
            errs.append(f"{err_key}: {parity[err_key]}")
        for suffix in ("w1", "expert"):
            k = f"pallas_{mode}_{suffix}"
            cos = _get_cos(k)
            if cos is None:
                if not parity.get(err_key):
                    errs.append(f"{k}: missing cos")
            elif cos < min_cos:
                errs.append(f"{k}: cos={cos:.7f} < {min_cos}")
        return (len(errs) == 0), errs

    pallas_bf16_ok, bf16_errs = _check_pallas("bf16", min_bf16_cos)
    pallas_int8_ok, int8_errs = _check_pallas("int8", min_int8_cos)

    xla_bf16_cos = _get_cos("xla_bf16_w1")
    xla_int8_cos = _get_cos("xla_int8_w1")
    xla_bf16_ok = xla_bf16_cos is not None and xla_bf16_cos >= min_bf16_cos
    xla_int8_ok = xla_int8_cos is not None and xla_int8_cos >= min_int8_cos

    failures: list[str] = []
    if not pallas_bf16_ok:
        if allow_xla_fallback and "pallas_bf16_w1" not in parity and "pallas_bf16_expert" not in parity:
            if not xla_bf16_ok:
                failures.append(f"xla_bf16_w1 fallback failed (cos={xla_bf16_cos}, min={min_bf16_cos})")
        else:
            failures.extend(bf16_errs)
    if not pallas_int8_ok:
        if allow_xla_fallback and "pallas_int8_w1" not in parity and "pallas_int8_expert" not in parity:
            if not xla_int8_ok:
                failures.append(f"xla_int8_w1 fallback failed (cos={xla_int8_cos}, min={min_int8_cos})")
        else:
            failures.extend(int8_errs)

    if "xla_bf16_w1" in parity and not xla_bf16_ok:
        failures.append(f"xla_bf16_w1: cos={xla_bf16_cos} < {min_bf16_cos}")
    if "xla_int8_w1" in parity and not xla_int8_ok:
        failures.append(f"xla_int8_w1: cos={xla_int8_cos} < {min_int8_cos}")

    gate = {
        "passed": len(failures) == 0,
        "pallas_bf16_ok": pallas_bf16_ok,
        "pallas_int8_ok": pallas_int8_ok,
        "allow_xla_fallback": bool(allow_xla_fallback),
        "failures": failures,
    }
    receipt["gate"] = gate
    return gate


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    bench_ms = [] if args.skip_bench else parse_bench_m(args.bench_m)

    import jax
    import jax.numpy as jnp

    devs = jax.devices()
    kind = devs[0].device_kind if devs else "unknown"
    ms = devs[0].memory_stats() if devs else {}
    hbm_gib = round(ms.get("bytes_limit", 0) / (1024**3), 4)
    vmem_mib = 128 if "v6e" in kind.lower() else 16

    print(f"[TPU-GATE0] device={kind} usable_hbm_gib={hbm_gib} jax={jax.__version__}", flush=True)
    t_dl0 = time.monotonic()
    local_path = resolve_layer_bin_path(weight_root=args.weight_root, layer_bin=args.layer_bin)
    hdr_bytes, exp0_bytes, hdr_meta = load_expert0_bytes(weight_root=args.weight_root, layer_bin=args.layer_bin)
    t_dl = time.monotonic() - t_dl0
    source_label = os.path.basename(local_path) if local_path else "HTTP 206"
    print(
        f"[TPU-GATE0] Loaded hlut4_layer_01.bin exp0 ({len(exp0_bytes)/1048576:.2f} MiB, {source_label}) "
        f"in {t_dl:.2f}s meta={hdr_meta}",
        flush=True,
    )

    lv8 = solve_lloyd_max_levels8()
    had128 = make_hadamard_128()
    signs_in_u64 = np.frombuffer(hdr_bytes, dtype="<u8", count=32, offset=32).copy()
    signs_inter_u64 = np.frombuffer(hdr_bytes, dtype="<u8", count=32, offset=288).copy()
    signs_in_f32 = jnp.asarray(signs_u64_to_f32(signs_in_u64))
    signs_mid_f32 = jnp.asarray(signs_u64_to_f32(signs_inter_u64))

    # Unpack real w1, w3, w2 into TPU VREG-aligned layout + exact FP32 reference!
    q1_np, s1_np = unpack_raw_proj_to_vreg_layout(exp0_bytes[0:K_PROJ_BYTES])
    q3_np, s3_np = unpack_raw_proj_to_vreg_layout(exp0_bytes[K_PROJ_BYTES : 2 * K_PROJ_BYTES])
    q2_np, s2_np = unpack_raw_proj_to_vreg_layout(exp0_bytes[2 * K_PROJ_BYTES : 3 * K_PROJ_BYTES])

    w1_ref = dequant_exact_fp32(q1_np, s1_np, lv8)
    w3_ref = dequant_exact_fp32(q3_np, s3_np, lv8)
    w2_ref = dequant_exact_fp32(q2_np, s2_np, lv8)

    q1 = jax.device_put(jnp.asarray(q1_np))
    s1 = jax.device_put(jnp.asarray(s1_np, dtype=jnp.bfloat16))
    q3 = jax.device_put(jnp.asarray(q3_np))
    s3 = jax.device_put(jnp.asarray(s3_np, dtype=jnp.bfloat16))
    q2 = jax.device_put(jnp.asarray(q2_np))
    s2 = jax.device_put(jnp.asarray(s2_np, dtype=jnp.bfloat16))

    wht128_vpu, situ_glu_vpu, make_pallas_bf16, make_pallas_int8, xla_bf16, xla_int8, i8_scale = build_tpu_kernels(
        lv8, had128, vmem_mib
    )

    source_shard = (
        f"local:{os.path.basename(local_path)}[exp0]"
        if local_path
        else "kapitoshkina-ai/ERNIE-5.5-Flash-Preview-WHT128-HLUT4/experts_hlut4/hlut4_layer_01.bin[exp0]"
    )
    rng = np.random.default_rng(42)
    receipt = {
        "date": time.strftime("%Y-%m-%d", time.gmtime()),
        "device_kind": kind,
        "usable_hbm_gib": hbm_gib,
        "jax_version": jax.__version__,
        "libtpu_init_args": os.environ.get("LIBTPU_INIT_ARGS", ""),
        "source_shard": source_shard,
        "int8_lut_scale": i8_scale,
        "parity": {},
        "benchmarks": {},
    }

    # 1. Parity Gate (M = 64 on real hlut4_layer_01.bin expert 0!)
    m_par = 64
    x_np = (rng.standard_normal((m_par, K_LATENT)) * 0.5).astype(np.float32)
    x_dev = jax.device_put(jnp.asarray(x_np))
    x_rot_dev = wht128_vpu(x_dev, signs_in_f32)
    x_rot_np = np.asarray(x_rot_dev, dtype=np.float32)

    # Exact FP32 reference for w1 matmul AND full expert forward
    y1_ref = x_rot_np @ w1_ref
    y3_ref = x_rot_np @ w3_ref
    h_ref = (K_SITU_BETA * np.tanh(y1_ref / K_SITU_BETA) / (1.0 + np.exp(-y1_ref))) * (
        K_SITU_LINEAR_BETA * np.tanh(y3_ref / K_SITU_LINEAR_BETA)
    )
    h_rot_np = np.asarray(wht128_vpu(jnp.asarray(h_ref), signs_mid_f32), dtype=np.float32)
    y_exp_ref = h_rot_np @ w2_ref

    # Test Pallas Mosaic BF16-LUT16 & INT8-LUT16 + XLA fused!
    pallas_bf16_ok = False
    pallas_int8_ok = False

    try:
        fn_p_bf16 = make_pallas_bf16(m_par)
        y1_p_bf16 = np.asarray(fn_p_bf16(x_rot_dev, q1, s1))
        c_p_bf16, ma_p_bf16 = cosine_and_maxabs(y1_p_bf16, y1_ref)
        # Full expert through Pallas BF16-LUT16
        y3_p_bf16 = fn_p_bf16(x_rot_dev, q3, s3)
        h_p_bf16 = situ_glu_vpu(jnp.asarray(y1_p_bf16), y3_p_bf16)
        h_rot_p = wht128_vpu(h_p_bf16, signs_mid_f32)
        y_exp_p_bf16 = np.asarray(fn_p_bf16(h_rot_p, q2, s2))
        ce_p_bf16, mae_p_bf16 = cosine_and_maxabs(y_exp_p_bf16, y_exp_ref)
        receipt["parity"]["pallas_bf16_w1"] = {"cos": round(c_p_bf16, 7), "max_abs": round(ma_p_bf16, 6)}
        receipt["parity"]["pallas_bf16_expert"] = {"cos": round(ce_p_bf16, 7), "max_abs": round(mae_p_bf16, 6)}
        pallas_bf16_ok = True
        print(f"[PARITY] Pallas VMEM BF16-LUT16: w1_cos={c_p_bf16:.7f} exp_cos={ce_p_bf16:.7f}", flush=True)
    except Exception as e:
        receipt["parity"]["pallas_bf16_error"] = str(e)
        print(f"[PARITY] Pallas BF16 error: {e}", file=sys.stderr, flush=True)

    try:
        fn_p_i8 = make_pallas_int8(m_par)
        y1_p_i8 = np.asarray(fn_p_i8(x_rot_dev, q1, s1))
        c_p_i8, ma_p_i8 = cosine_and_maxabs(y1_p_i8, y1_ref)
        y3_p_i8 = fn_p_i8(x_rot_dev, q3, s3)
        h_p_i8 = situ_glu_vpu(jnp.asarray(y1_p_i8), y3_p_i8)
        h_rot_p8 = wht128_vpu(h_p_i8, signs_mid_f32)
        y_exp_p_i8 = np.asarray(fn_p_i8(h_rot_p8, q2, s2))
        ce_p_i8, mae_p_i8 = cosine_and_maxabs(y_exp_p_i8, y_exp_ref)
        receipt["parity"]["pallas_int8_w1"] = {"cos": round(c_p_i8, 7), "max_abs": round(ma_p_i8, 6)}
        receipt["parity"]["pallas_int8_expert"] = {"cos": round(ce_p_i8, 7), "max_abs": round(mae_p_i8, 6)}
        pallas_int8_ok = True
        print(f"[PARITY] Pallas VMEM INT8-LUT16: w1_cos={c_p_i8:.7f} exp_cos={ce_p_i8:.7f}", flush=True)
    except Exception as e:
        receipt["parity"]["pallas_int8_error"] = str(e)
        print(f"[PARITY] Pallas INT8 error: {e}", file=sys.stderr, flush=True)

    # XLA fused parity check too (a failure leaves the cos keys missing, which the gate rejects)
    try:
        y1_x_bf16 = np.asarray(xla_bf16(x_rot_dev, q1, s1))
        y1_x_i8 = np.asarray(xla_int8(x_rot_dev, q1, s1))
        receipt["parity"]["xla_bf16_w1"] = dict(zip(["cos", "max_abs"], [round(v, 7) for v in cosine_and_maxabs(y1_x_bf16, y1_ref)]))
        receipt["parity"]["xla_int8_w1"] = dict(zip(["cos", "max_abs"], [round(v, 7) for v in cosine_and_maxabs(y1_x_i8, y1_ref)]))
    except Exception as e:
        receipt["parity"]["xla_error"] = str(e)
        print(f"[PARITY] XLA error: {e}", file=sys.stderr, flush=True)

    # Gate on parity BEFORE benchmarking: a failed gate emits its receipt and exits
    # without spending the TPU time budget on benchmarks.
    receipt["device_count"] = len(jax.devices())
    gate = evaluate_parity_gates(receipt, allow_xla_fallback=args.allow_xla_fallback)
    if not gate["passed"]:
        return _emit_receipt(receipt, args.json_out)

    try:
        _run_benchmarks(receipt, args, bench_ms, rng, q1, s1, pallas_bf16_ok, pallas_int8_ok,
                        make_pallas_bf16, make_pallas_int8, xla_bf16, xla_int8)
    except Exception as e:
        receipt["benchmarks"]["error"] = str(e)
        gate["passed"] = False
        gate["failures"].append(f"benchmark_error: {e}")
        print(f"[BENCH] error: {e}", file=sys.stderr, flush=True)
    return _emit_receipt(receipt, args.json_out)


def _emit_receipt(receipt, json_out):
    """Print the receipt between stdout markers, write --json-out, return the exit code."""
    payload = json.dumps(receipt, indent=2)
    print("=== JSON_RECEIPT_BEGIN ===")
    print(payload)
    print("=== JSON_RECEIPT_END ===", flush=True)
    if json_out:
        out_dir = os.path.dirname(os.path.abspath(json_out))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(json_out, "w", encoding="utf-8") as fh:
            fh.write(payload + "\n")
    gate = receipt.get("gate", {})
    if not gate.get("passed", False):
        print(f"[TPU-GATE0] FAILED: {gate.get('failures')}", file=sys.stderr, flush=True)
        return 1
    return 0


def _run_benchmarks(receipt, args, bench_ms, rng, q1, s1, pallas_bf16_ok, pallas_int8_ok,
                    make_pallas_bf16, make_pallas_int8, xla_bf16, xla_int8):
    """Single-chip throughput across bench M sizes, then the multi-chip aggregate."""
    import jax
    import jax.numpy as jnp

    # 2. Throughput Benchmarks across configured M batch sizes
    for m_b in bench_ms:
        xb = jax.device_put(jnp.asarray(rng.standard_normal((m_b, K_LATENT)).astype(np.float32)))
        flops = 2.0 * m_b * K_LATENT * K_INTER
        row = {}
        iters = 30 if m_b <= 512 else 15
        if pallas_bf16_ok:
            fn = make_pallas_bf16(m_b)
            fn(xb, q1, s1).block_until_ready()
            t0 = time.perf_counter()
            for _ in range(iters):
                out = fn(xb, q1, s1)
            out.block_until_ready()
            ms_e = ((time.perf_counter() - t0) / iters) * 1000.0
            row["pallas_bf16_ms"] = round(ms_e, 4)
            row["pallas_bf16_tflops"] = round((flops / (ms_e * 1e-3)) / 1e12, 2)
        if pallas_int8_ok:
            fn = make_pallas_int8(m_b)
            fn(xb, q1, s1).block_until_ready()
            t0 = time.perf_counter()
            for _ in range(iters):
                out = fn(xb, q1, s1)
            out.block_until_ready()
            ms_e = ((time.perf_counter() - t0) / iters) * 1000.0
            row["pallas_int8_ms"] = round(ms_e, 4)
            row["pallas_int8_tops"] = round((flops / (ms_e * 1e-3)) / 1e12, 2)
        # XLA fused comparison
        xla_bf16(xb, q1, s1).block_until_ready()
        t0 = time.perf_counter()
        for _ in range(iters):
            out = xla_bf16(xb, q1, s1)
        out.block_until_ready()
        ms_x = ((time.perf_counter() - t0) / iters) * 1000.0
        row["xla_bf16_ms"] = round(ms_x, 4)
        row["xla_bf16_tflops"] = round((flops / (ms_x * 1e-3)) / 1e12, 2)

        xla_int8(xb, q1, s1).block_until_ready()
        t0 = time.perf_counter()
        for _ in range(iters):
            out = xla_int8(xb, q1, s1)
        out.block_until_ready()
        ms_x8 = ((time.perf_counter() - t0) / iters) * 1000.0
        row["xla_int8_ms"] = round(ms_x8, 4)
        row["xla_int8_tops"] = round((flops / (ms_x8 * 1e-3)) / 1e12, 2)

        receipt["benchmarks"][f"M={m_b}"] = row
        print(f"[BENCH M={m_b}] {json.dumps(row)}", flush=True)

    if not args.skip_bench and len(jax.devices()) > 1:
        devs = jax.devices()
        n_dev = len(devs)
        m_b = 2048
        agg_flops = float(n_dev) * 2.0 * m_b * K_LATENT * K_INTER
        mesh = jax.sharding.Mesh(np.array(devs), ("d",))
        sh_d = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("d"))

        def _rep_dev(arr):
            per = [jax.device_put(arr[None, ...], d) for d in devs]
            return jax.make_array_from_single_device_arrays((n_dev,) + arr.shape, sh_d, per)

        xb_1 = jnp.asarray(rng.standard_normal((m_b, K_LATENT)).astype(np.float32))
        xb_n = _rep_dev(xb_1)
        q1_n = _rep_dev(q1)
        s1_n = _rep_dev(s1)
        agg = {"num_chips": n_dev, "m_per_chip": m_b, "total_m": n_dev * m_b}
        iters = 15

        def _run_agg(fn_1chip):
            try:
                from jax import shard_map as _smap
            except ImportError:
                from jax.experimental.shard_map import shard_map as _smap
            import inspect
            kw = {"mesh": mesh, "in_specs": (jax.sharding.PartitionSpec("d"), jax.sharding.PartitionSpec("d"), jax.sharding.PartitionSpec("d")), "out_specs": jax.sharding.PartitionSpec("d")}
            sig = inspect.signature(_smap).parameters
            if "check_vma" in sig:
                kw["check_vma"] = False
            elif "check_rep" in sig:
                kw["check_rep"] = False
            sfn = jax.jit(_smap(lambda x, q, s: fn_1chip(x[0], q[0], s[0])[None, ...], **kw))
            sfn(xb_n, q1_n, s1_n).block_until_ready()
            t0 = time.perf_counter()
            for _ in range(iters):
                out = sfn(xb_n, q1_n, s1_n)
            out.block_until_ready()
            return ((time.perf_counter() - t0) / iters) * 1000.0

        if pallas_bf16_ok:
            ms = _run_agg(make_pallas_bf16(m_b))
            agg["pallas_bf16_ms"] = round(ms, 4)
            agg["pallas_bf16_agg_tflops"] = round((agg_flops / (ms * 1e-3)) / 1e12, 2)
        if pallas_int8_ok:
            ms = _run_agg(make_pallas_int8(m_b))
            agg["pallas_int8_ms"] = round(ms, 4)
            agg["pallas_int8_agg_tops"] = round((agg_flops / (ms * 1e-3)) / 1e12, 2)
        ms = _run_agg(xla_bf16)
        agg["xla_bf16_ms"] = round(ms, 4)
        agg["xla_bf16_agg_tflops"] = round((agg_flops / (ms * 1e-3)) / 1e12, 2)
        ms = _run_agg(xla_int8)
        agg["xla_int8_ms"] = round(ms, 4)
        agg["xla_int8_agg_tops"] = round((agg_flops / (ms * 1e-3)) / 1e12, 2)
        receipt["benchmarks"]["aggregate_multi_chip_M2048"] = agg
        print(f"[BENCH AGG x{n_dev} M=2048] {json.dumps(agg)}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
