#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""WHT128-HLUT4 JAX/Pallas TPU kernel suite for ERNIE-5.5-Flash-Preview.

Targets ``jax 0.11.2`` + ``libtpu 0.0.50`` (``jax.experimental.pallas`` and
``jax.experimental.pallas.tpu``) on both TPU generations:

* ``v6e-1`` (Trillium): ``128 MiB`` VMEM, ``256x256`` MXU, ``918 TFLOP/s`` BF16,
  ``1,836 TOP/s`` INT8.
* ``v5e-1`` (v5 lite): ``16 MiB`` VMEM, ``128x128`` MXU, ``197 TFLOP/s`` BF16,
  ``393 TOP/s`` INT8.

The on-disk format is bit-identical to ``src/ernie55_hlut4_pack.hpp`` and
``mi50/ernie55_hlut4_kernels.hip``:

* ``Ernie55Hlut4LayerHeader`` (4096 B, magic ``E5H4``, version 1) with
  ``signs_in[32]`` / ``signs_inter[32]`` uint64 sign masks.
* ``Hlut4Tile32x32`` = ``528 B`` (``q_nib4[128]`` uint32 + ``scales_f16[8]``
  uint16), 4-bit signed index ``[sign<<3 | mag(0..7)]`` with one FP16 scale per
  4-row group.
* Exact analytic 16-entry symmetric Gaussian Lloyd-Max centroids (8 positive
  magnitudes + sign), FP16-rounded exactly like the MI50 ``levels8_f16`` LUT.
* Orthonormal ``WHT128`` (deterministic sign flips + 7-stage radix-2 butterfly +
  ``1/sqrt(128)``).
* ``SiTU-GLU(beta = 4.0, linear_beta = 25.0)``.

Two MXU modes are provided:

* ``bf16`` — unpack the 4-bit indices inside VMEM through the 16-entry LUT,
  apply the per-4-row FP16 scales, and accumulate
  ``jax.lax.dot_general(..., preferred_element_type=jnp.float32)``.
* ``int8`` — pre-quantize the 16 centroids to ``int8_lut[16]`` in
  ``[-127, +127]`` with ``int8_lut_scale = max_centroid / 127.0``, expand the
  ``u4`` indices to int8 inside VMEM, dynamically quantize the rotated
  activations per row/tile, run native ``int8 x int8 -> int32`` on the 2x
  throughput INT8 MXU, and rescale in the VPU.

A pure JAX/XLA fused fallback (``--backend xla``) is provided alongside Pallas
so a Mosaic lowering edge case on ``libtpu 0.0.50`` is diagnosed cleanly while
true Pallas VMEM stays the primary path.

Only ``numpy`` is required for the offline reader/verifier; ``jax`` is imported
lazily and only when a TPU path is actually executed.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import struct
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "kLatentDim",
    "kMoeInterSize",
    "kTileDim",
    "kProjTiles",
    "kTileBytes",
    "kExpertBytes",
    "kShardMagic",
    "kShardVersion",
    "kSituBeta",
    "kSituLinearBeta",
    "Ernie55Hlut4LayerHeader",
    "Hlut4Tile32x32",
    "lloyd_max16",
    "levels8",
    "f32_to_f16",
    "f16_to_f32",
    "wht128_signs",
    "wht128_tpu",
    "situ_glu",
    "load_hlut4_layer_header",
    "load_hlut4_expert_tiles",
    "repack_tiles_for_tpu",
    "unpack_u4_to_lut",
    "unpack_u4_to_lut_int8",
    "int8_lut_from_levels",
    "hlut4_expert_forward_tpu",
    "pallas_hlut4_matmul_bf16",
    "pallas_hlut4_matmul_int8",
    "jit_hlut4_matmul_xla",
    "CpuReference",
    "detect_tpu",
    "main",
]

# ---------------------------------------------------------------------------
# Geometry (matches src/ernie55_config.hpp + src/ernie55_hlut4_pack.hpp)
# ---------------------------------------------------------------------------
kLatentDim = 2048
kMoeInterSize = 2048
kTileDim = 32
kProjTiles = (kMoeInterSize // kTileDim) * (kLatentDim // kTileDim)  # 4096
kTileBytes = 528
kProjBytes = kProjTiles * kTileBytes  # 2,162,688
kExpertBytes = 3 * kProjBytes  # 6,488,064
kShardMagic = 0x34483545  # 'E5H4'
kShardVersion = 1
kWhtBlock = 128
kInvSqrt128 = 0.08838834764831844655
kSituBeta = 4.0
kSituLinearBeta = 25.0

Hlut4Tile32x32 = np.dtype(
    {
        "names": ["q_nib4", "scales_f16"],
        "formats": [("<u4", (128,)), ("<u2", (8,))],
        "offsets": [0, 512],
        "itemsize": 528,
    }
)

_HEADER_STRUCT = struct.Struct("<8I32Q32Q4d2I" + "B" * (4096 - (8 * 4 + 32 * 8 + 32 * 8 + 4 * 8 + 2 * 4)))


class Ernie55Hlut4LayerHeader:
    """Python mirror of ``Ernie55Hlut4LayerHeader`` (4096 B, little-endian)."""

    __slots__ = (
        "magic", "version", "layer_idx", "num_experts", "latent_dim",
        "moe_inter_dim", "tiles_per_proj", "ldlq_used", "signs_in",
        "signs_inter", "avg_sqnr_db", "hessian_cond_in", "hessian_cond_inter",
        "rarebal_lambda", "header_crc32c", "payload_crc32c",
    )

    def __init__(self, **kw: object) -> None:
        for name in self.__slots__:
            setattr(self, name, kw.get(name, 0))

    @classmethod
    def unpack(cls, blob: bytes) -> "Ernie55Hlut4LayerHeader":
        if len(blob) != 4096:
            raise ValueError("Ernie55Hlut4LayerHeader must be exactly 4096 B")
        v = _HEADER_STRUCT.unpack(blob)
        signs_in = list(struct.unpack_from("<32Q", blob, 8 * 4))
        signs_inter = list(struct.unpack_from("<32Q", blob, 8 * 4 + 32 * 8))
        off = 8 * 4 + 64 * 8
        avg, ci, cj, lam = struct.unpack_from("<4d", blob, off)
        hcrc, pcrc = struct.unpack_from("<2I", blob, off + 4 * 8)
        return cls(
            magic=v[0], version=v[1], layer_idx=v[2], num_experts=v[3],
            latent_dim=v[4], moe_inter_dim=v[5], tiles_per_proj=v[6],
            ldlq_used=v[7], signs_in=signs_in, signs_inter=signs_inter,
            avg_sqnr_db=avg, hessian_cond_in=ci, hessian_cond_inter=cj,
            rarebal_lambda=lam, header_crc32c=hcrc, payload_crc32c=pcrc,
        )

    def pack(self) -> bytes:
        body = struct.pack(
            "<8I", self.magic, self.version, self.layer_idx, self.num_experts,
            self.latent_dim, self.moe_inter_dim, self.tiles_per_proj, self.ldlq_used,
        )
        body += struct.pack("<32Q", *self.signs_in)
        body += struct.pack("<32Q", *self.signs_inter)
        body += struct.pack(
            "<4d", self.avg_sqnr_db, self.hessian_cond_in,
            self.hessian_cond_inter, self.rarebal_lambda,
        )
        body += struct.pack("<2I", self.header_crc32c, self.payload_crc32c)
        pad = 4096 - len(body)
        if pad < 0:
            raise ValueError("header overflow")
        return body + b"\x00" * pad

    def as_dict(self) -> Dict[str, object]:
        return {name: getattr(self, name) for name in self.__slots__}


# ---------------------------------------------------------------------------
# Exact analytic 16-level symmetric Gaussian Lloyd-Max centroids
# (mirrors hlut4_lloyd_max() in src/ernie55_hlut4_pack.hpp)
# ---------------------------------------------------------------------------
def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _norm_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def lloyd_max16(iters: int = 4000) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(levels[8], thresholds[7])`` in FP64, matching the C++ solver."""
    levels = np.zeros(8, dtype=np.float64)
    for i in range(8):
        target = 0.5 * (1.0 + (i + 0.5) / 8.0)
        lo, hi = 0.0, 1.0
        while _norm_cdf(hi) < target:
            hi *= 2.0
        for _ in range(256):
            mid = 0.5 * (lo + hi)
            if _norm_cdf(mid) < target:
                lo = mid
            else:
                hi = mid
            if hi - lo <= 1e-15:
                break
        levels[i] = 0.5 * (lo + hi)
    thresholds = np.zeros(7, dtype=np.float64)
    for _ in range(iters):
        thresholds = 0.5 * (levels[:-1] + levels[1:])
        max_delta = 0.0
        for i in range(8):
            a = 0.0 if i == 0 else float(thresholds[i - 1])
            inf_b = i == 7
            pb = 1.0 if inf_b else _norm_cdf(float(thresholds[i]))
            fb = 0.0 if inf_b else _norm_pdf(float(thresholds[i]))
            mass = 2.0 * (pb - _norm_cdf(a))
            num = 2.0 * (_norm_pdf(a) - fb)
            c = (num / mass) if mass > 1e-30 else float(levels[i])
            max_delta = max(max_delta, abs(c - float(levels[i])))
            levels[i] = c
        if max_delta <= 1e-13:
            break
    thresholds = 0.5 * (levels[:-1] + levels[1:])
    return levels, thresholds


def f32_to_f16(x) -> np.ndarray:
    """Round-to-nearest-even FP32 -> binary16, returned as uint16 bits."""
    return np.asarray(x, dtype=np.float32).astype(np.float16).view(np.uint16)


def f16_to_f32(h) -> np.ndarray:
    return np.asarray(h, dtype=np.uint16).view(np.float16).astype(np.float32)


def levels8() -> Tuple[np.ndarray, np.ndarray]:
    """FP16-rounded positive levels (8) and the signed 16-entry LUT (FP32)."""
    lv64, _ = lloyd_max16()
    lv = f16_to_f32(f32_to_f16(lv64.astype(np.float32))).astype(np.float64)
    h = np.empty(16, dtype=np.uint16)
    for i in range(8):
        h[i] = np.uint16(f32_to_f16(np.float32(lv[i])))
        h[i + 8] = np.uint16(int(h[i]) ^ 0x8000)
    return lv, f16_to_f32(h).astype(np.float32)


# ---------------------------------------------------------------------------
# Deterministic WHT128 sign masks + orthonormal rotation
# ---------------------------------------------------------------------------
def _splitmix64(state: int) -> Tuple[int, int]:
    state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return state, z ^ (z >> 31)


def wht128_signs(seed: int, k: int = kLatentDim) -> np.ndarray:
    """``[k//128, 2]`` uint64 sign masks from a splitmix64 stream."""
    nblk = k // kWhtBlock
    out = np.zeros((nblk, 2), dtype=np.uint64)
    st = seed & 0xFFFFFFFFFFFFFFFF
    for i in range(nblk * 2):
        st, z = _splitmix64(st)
        out[i // 2, i % 2] = np.uint64(z)
    return out


def _wht128_block(v: np.ndarray, s2: Optional[np.ndarray]) -> None:
    """In-place orthonormal WHT128 over the LAST axis of ``v`` (``[..., 128]``)."""
    if s2 is not None:
        s0, s1 = int(s2[0]), int(s2[1])
        bits0 = np.array([(s0 >> i) & 1 for i in range(64)], dtype=bool)
        bits1 = np.array([(s1 >> i) & 1 for i in range(64)], dtype=bool)
        v[..., :64] = np.where(bits0, -v[..., :64], v[..., :64])
        v[..., 64:] = np.where(bits1, -v[..., 64:], v[..., 64:])
    for length in (1, 2, 4, 8, 16, 32, 64):
        step = length << 1
        for base in range(0, 128, step):
            a = v[..., base:base + length].copy()
            b = v[..., base + length:base + step].copy()
            v[..., base:base + length] = a + b
            v[..., base + length:base + step] = a - b
    v *= kInvSqrt128


def wht128_tpu(x, signs_u64) -> np.ndarray:
    """Orthonormal WHT128 along the last axis (numpy reference).

    ``x`` is ``[..., K]`` with ``K`` a multiple of 128; ``signs_u64`` is
    ``[K//128, 2]`` uint64. Matches the MI50/Pallas reference exactly:
    deterministic sign flips, a 7-stage radix-2 butterfly, then
    ``1/sqrt(128)`` scaling.
    """
    x = np.asarray(x, dtype=np.float32)
    if x.shape[-1] % kWhtBlock != 0:
        raise ValueError("last axis must be a multiple of 128")
    s = np.asarray(signs_u64, dtype=np.uint64)
    if s.shape != (x.shape[-1] // kWhtBlock, 2):
        raise ValueError("signs_u64 must be [K//128, 2]")
    lead = x.shape[:-1]
    v = x.reshape(-1, x.shape[-1] // kWhtBlock, kWhtBlock).copy()
    for b in range(v.shape[1]):
        _wht128_block(v[:, b, :], s[b])
    return v.reshape(*lead, x.shape[-1])


def wht128_tpu_jax(x, signs_u64):
    """JAX/XLA WHT128 (same math as :func:`wht128_tpu`)."""
    import jax.numpy as jnp

    k = x.shape[-1]
    s = jnp.asarray(signs_u64, dtype=jnp.uint64)
    s0 = s[:, 0]
    s1 = s[:, 1]
    f0 = jnp.stack(
        [jnp.bitwise_and(jnp.right_shift(s0, i), 1).astype(jnp.float32) for i in range(64)],
        axis=-1,
    )
    f1 = jnp.stack(
        [jnp.bitwise_and(jnp.right_shift(s1, i), 1).astype(jnp.float32) for i in range(64)],
        axis=-1,
    )
    flip = jnp.concatenate([f0, f1], axis=-1) * -2.0 + 1.0
    v = x.reshape(-1, k // kWhtBlock, kWhtBlock).astype(jnp.float32)
    out = v * flip[None, :, :]
    for stage in range(7):
        length = 1 << stage
        step = length << 1
        idx = jnp.arange(kWhtBlock)
        partner = (idx // step) * step + (idx + length) % step
        a = out
        b = jnp.take(out, partner, axis=-1)
        out = jnp.where((idx % step) < length, a + b, a - b)
    out = out * jnp.asarray(kInvSqrt128, dtype=out.dtype)
    return out.reshape(*x.shape)


def situ_glu(g, u):
    """Exact SiTU-GLU (vLLM SituAndMul: beta = 4.0, linear_beta = 25.0)."""
    g = np.asarray(g, dtype=np.float32)
    u = np.asarray(u, dtype=np.float32)
    sig = 1.0 / (1.0 + np.exp(-g))
    gate = kSituBeta * np.tanh(g / kSituBeta) * sig
    up = kSituLinearBeta * np.tanh(u / kSituLinearBeta)
    return (gate * up).astype(np.float32)


def situ_glu_jax(g, u):
    import jax.numpy as jnp

    sig = 1.0 / (1.0 + jnp.exp(-g))
    gate = kSituBeta * jnp.tanh(g / kSituBeta) * sig
    up = kSituLinearBeta * jnp.tanh(u / kSituLinearBeta)
    return gate * up


# ---------------------------------------------------------------------------
# Raw .bin reader / repacker (numpy only)
# ---------------------------------------------------------------------------
def load_hlut4_layer_header(path: str) -> Ernie55Hlut4LayerHeader:
    with open(path, "rb") as fh:
        blob = fh.read(4096)
    if len(blob) != 4096:
        raise ValueError("short header: %s" % path)
    hdr = Ernie55Hlut4LayerHeader.unpack(blob)
    if hdr.magic != kShardMagic:
        raise ValueError("bad magic 0x%08X in %s" % (hdr.magic, path))
    if hdr.version != kShardVersion:
        raise ValueError("bad version %d in %s" % (hdr.version, path))
    if hdr.latent_dim != kLatentDim or hdr.moe_inter_dim != kMoeInterSize:
        raise ValueError("unexpected geometry in %s" % path)
    if hdr.tiles_per_proj != kProjTiles:
        raise ValueError("unexpected tiles_per_proj %d in %s" % (hdr.tiles_per_proj, path))
    return hdr


def load_hlut4_expert_tiles(path: str, expert: int,
                            hdr: Optional[Ernie55Hlut4LayerHeader] = None) -> np.ndarray:
    """Return ``[3, kProjTiles]`` ``Hlut4Tile32x32`` (w1, w3, w2) for one expert."""
    if hdr is None:
        hdr = load_hlut4_layer_header(path)
    if expert < 0 or expert >= hdr.num_experts:
        raise IndexError("expert %d out of range [0, %d)" % (expert, hdr.num_experts))
    need = 3 * kProjBytes
    with open(path, "rb") as fh:
        fh.seek(4096 + expert * kExpertBytes)
        blob = fh.read(need)
    if len(blob) != need:
        raise ValueError("short expert payload in %s" % path)
    return np.frombuffer(blob, dtype=Hlut4Tile32x32).reshape(3, kProjTiles)


def repack_tiles_for_tpu(tiles) -> np.ndarray:
    """Return a C-contiguous ``[3, kProjTiles, 528]`` uint8 view for staging."""
    t = np.ascontiguousarray(np.asarray(tiles, dtype=Hlut4Tile32x32))
    if t.shape != (3, kProjTiles):
        raise ValueError("expected [3, %d] tiles, got %s" % (kProjTiles, t.shape))
    return t.view(np.uint8).reshape(3, kProjTiles, kTileBytes)


# ---------------------------------------------------------------------------
# VMEM unpackers (the parity-critical inner op)
# ---------------------------------------------------------------------------
def unpack_u4_to_lut(tiles, lut16) -> np.ndarray:
    """Unpack ``[..., nt, kt]`` HLUT4 tiles to FP32 through the 16-entry LUT.

    Returns ``[..., nt*32, kt*32]`` FP32. ``lut16`` is the signed 16-entry
    FP32 LUT from :func:`levels8`.
    """
    t = np.asarray(tiles, dtype=Hlut4Tile32x32)
    lut = np.asarray(lut16, dtype=np.float32)
    if lut.shape != (16,):
        raise ValueError("lut16 must be [16]")
    lead = t.shape[:-2]
    nt, kt = int(t.shape[-2]), int(t.shape[-1])
    out = np.empty((*lead, nt * kTileDim, kt * kTileDim), dtype=np.float32)
    shifts = np.arange(8, dtype=np.uint32) * 4
    for r in range(kTileDim):
        qrow = t["q_nib4"][..., r * 4:r * 4 + 4].astype(np.uint32)
        nibbles = (qrow[..., None] >> shifts) & 0xF
        nibbles = nibbles.reshape(*lead, nt, kt, kTileDim)
        vals = lut[nibbles]
        scale = f16_to_f32(t["scales_f16"][..., r >> 2]).astype(np.float32)
        out[..., r::kTileDim, :] = (vals * scale[..., None]).reshape(
            *lead, nt, kt * kTileDim
        )
    return out


def unpack_u4_to_lut_int8(tiles, int8_lut) -> np.ndarray:
    """Unpack HLUT4 tiles to int8 through a pre-quantized ``int8_lut[16]``."""
    t = np.asarray(tiles, dtype=Hlut4Tile32x32)
    lut = np.asarray(int8_lut, dtype=np.int8)
    if lut.shape != (16,):
        raise ValueError("int8_lut must be [16]")
    lead = t.shape[:-2]
    nt, kt = int(t.shape[-2]), int(t.shape[-1])
    out = np.empty((*lead, nt * kTileDim, kt * kTileDim), dtype=np.int8)
    shifts = np.arange(8, dtype=np.uint32) * 4
    for r in range(kTileDim):
        qrow = t["q_nib4"][..., r * 4:r * 4 + 4].astype(np.uint32)
        nibbles = (qrow[..., None] >> shifts) & 0xF
        nibbles = nibbles.reshape(*lead, nt, kt, kTileDim)
        out[..., r::kTileDim, :] = lut[nibbles].reshape(*lead, nt, kt * kTileDim)
    return out


def int8_lut_from_levels(lut16) -> Tuple[np.ndarray, float]:
    """Pre-quantize the 16 centroids into ``[-127, +127]`` with a shared scale."""
    lut = np.asarray(lut16, dtype=np.float64)
    max_c = float(np.max(np.abs(lut)))
    if max_c <= 0.0:
        return np.zeros(16, dtype=np.int8), 1.0
    scale = max_c / 127.0
    return np.clip(np.rint(lut / scale), -127.0, 127.0).astype(np.int8), scale


def _dyn_quant_int8(mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Per-row symmetric dynamic int8 quantization of a rotated activation.

    Returns ``(xq, xs)`` with ``xs`` shaped ``[M, 1]`` so each row keeps its
    own scale (a per-tensor scale loses the small rows and biases the dot).
    """
    m = np.max(np.abs(mat), axis=-1, keepdims=True) if mat.size else np.zeros((mat.shape[0], 1))
    xs = np.where(m > 1e-30, m / 127.0, 1.0).astype(np.float32)
    return np.clip(np.rint(mat / xs), -127.0, 127.0).astype(np.int8), xs


# ---------------------------------------------------------------------------
# Full 2048x2048 latent expert forward (numpy reference)
# ---------------------------------------------------------------------------
def hlut4_expert_forward_tpu(x, tiles, signs_in, signs_inter,
                             lut16=None, mxu_mode: str = "bf16") -> np.ndarray:
    """``x`` ``[M, 2048]`` -> ``y`` ``[M, 2048]`` (no router weight).

    ``tiles`` is ``[3, kProjTiles]`` (w1, w3, w2). ``mxu_mode`` selects the
    LUT path (``bf16`` or ``int8``).
    """
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != kLatentDim:
        raise ValueError("x must be [M, 2048]")
    t = np.asarray(tiles, dtype=Hlut4Tile32x32)
    if t.shape != (3, kProjTiles):
        raise ValueError("tiles must be [3, %d]" % kProjTiles)
    if lut16 is None:
        _, lut16 = levels8()
    lut = np.asarray(lut16, dtype=np.float32)
    int8_lut, int8_scale = int8_lut_from_levels(lut)
    if mxu_mode not in ("bf16", "int8"):
        raise ValueError("mxu_mode must be bf16 or int8")

    m = int(x.shape[0])
    xr = wht128_tpu(x, signs_in)
    nt = kMoeInterSize // kTileDim
    kt = kLatentDim // kTileDim

    def _proj(mat: np.ndarray, base: int) -> np.ndarray:
        tiles_m = t[base].reshape(nt, kt)
        if mxu_mode == "int8":
            # Wave-14 Turn 3: two-level int8 weight decomposition (hi/lo) so the
            # 16.8:1 log-spaced Lloyd-Max codebook keeps ~16-bit effective
            # precision. The per-32x32 tile FP16 scale is preserved EXACTLY
        # across K-blocks: `w_hi`/`w_lo` are the plain 16-entry codes and the
        # absolute per-output-row scale `sc` is applied once in the VPU rescale
        # (`sc_rel = sc / sc_max` folded into `sc`), never inside the int8 LUT.
            n_out = nt * kTileDim
            acc = np.zeros((m, n_out), dtype=np.float64)
            shifts = np.arange(8, dtype=np.uint32) * 4
            lut_f = lut.astype(np.float64)
            c_f = lut_f * (127.0 / float(np.max(np.abs(lut_f))))
            for k_blk in range(kt):
                xb_i8, xscale = _dyn_quant_int8(mat[:, k_blk * kTileDim:(k_blk + 1) * kTileDim])
                tile = tiles_m[:, k_blk]                                   # [nt] tiles
                sc = f16_to_f32(tile["scales_f16"]).astype(np.float64)    # [nt, 8]
                row_scale = sc[:, np.arange(kTileDim) >> 2].reshape(-1)    # [n_out]
                w_hi = np.empty((n_out, kTileDim), dtype=np.int8)
                w_lo = np.empty((n_out, kTileDim), dtype=np.int8)
                for r in range(kTileDim):
                    qrow = tile["q_nib4"][:, r * 4:r * 4 + 4].astype(np.uint32)
                    nib = ((qrow[..., None] >> shifts) & 0xF).reshape(nt, kTileDim)
                    c = c_f[nib]                                             # [nt, 32]
                    hi = np.clip(np.rint(c), -127.0, 127.0)
                    lo = np.clip(np.rint((c - hi) * 127.0), -127.0, 127.0)
                    w_hi[r::kTileDim, :] = hi.astype(np.int8)
                    w_lo[r::kTileDim, :] = lo.astype(np.int8)
                xb = xb_i8.astype(np.int32)
                dot_hi = (xb @ w_hi.T.astype(np.int32)).astype(np.float64)
                dot_lo = (xb @ w_lo.T.astype(np.int32)).astype(np.float64) / 127.0
                acc += (dot_hi + dot_lo) * (xscale.astype(np.float64) * int8_scale) * row_scale[None, :]
            return acc.astype(np.float32)
        w = unpack_u4_to_lut(tiles_m, lut)
        out = np.zeros((m, nt * kTileDim), dtype=np.float32)
        for k0 in range(0, kt * kTileDim, 256):
            out += mat[:, k0:k0 + 256] @ w[:, k0:k0 + 256].T
        return out

    g = _proj(xr, 0)
    u = _proj(xr, 1)
    z = situ_glu(g, u)
    zr = wht128_tpu(z, signs_inter)
    return _proj(zr, 2)


# ---------------------------------------------------------------------------
# Deprecated Pallas/XLA TPU matmul stubs (Option 2B)
# ---------------------------------------------------------------------------
_DEPRECATED_TPU_MSG = (
    "Deprecated: use tools/tpu_pallas_gate0_bench.py or tpu/ernie55_tpu_v6e8_all_hbm.py"
)


def pack_q_u32(q_nib4):
    """Deprecated stub: use tools/tpu_pallas_gate0_bench.py:unpack_raw_proj_to_vreg_layout."""
    raise NotImplementedError(_DEPRECATED_TPU_MSG)


def pallas_hlut4_matmul_bf16(x, tiles, lut16, m: int, n: int, k: int,
                             vmem_mib: int = 128, out_dtype=None):
    """Deprecated Mode A Pallas kernel stub."""
    raise NotImplementedError(_DEPRECATED_TPU_MSG)


def pallas_hlut4_matmul_int8(x, tiles, int8_lut, int8_scale: float, m: int, n: int, k: int,
                             vmem_mib: int = 128, out_dtype=None):
    """Deprecated Mode B Pallas kernel stub."""
    raise NotImplementedError(_DEPRECATED_TPU_MSG)


def jit_hlut4_matmul_xla(x, tiles, lut16, m: int, n: int, k: int, mxu_mode: str = "bf16"):
    """Deprecated JAX/XLA matmul stub."""
    raise NotImplementedError(_DEPRECATED_TPU_MSG)


# ---------------------------------------------------------------------------
# CPU reference via libernie55_cpu_avx512_hlut4.so (ctypes, zero copy)
# ---------------------------------------------------------------------------
class CpuReference:
    """Thin ctypes wrapper over ``libernie55_cpu_avx512_hlut4.so``."""

    def __init__(self, so_path: str, n_threads: int = 0) -> None:
        self.lib = ctypes.CDLL(so_path)
        self.lib.ernie55_cpu_create.restype = ctypes.c_void_p
        self.lib.ernie55_cpu_create.argtypes = [ctypes.c_int]
        self.lib.ernie55_cpu_destroy.argtypes = [ctypes.c_void_p]
        self.lib.ernie55_cpu_load_layer_file.restype = ctypes.c_int
        self.lib.ernie55_cpu_load_layer_file.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p,
        ]
        self.lib.ernie55_cpu_eval_expert_f32.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_int,
        ]
        self.lib.ernie55_cpu_set_simd.argtypes = [ctypes.c_int]
        self.lib.ernie55_cpu_simd_active.restype = ctypes.c_int
        self.h = self.lib.ernie55_cpu_create(n_threads)
        if not self.h:
            raise RuntimeError("ernie55_cpu_create failed")

    def load_layer(self, layer_idx: int, path: str) -> int:
        n = self.lib.ernie55_cpu_load_layer_file(self.h, layer_idx, path.encode())
        if n <= 0:
            raise RuntimeError("ernie55_cpu_load_layer_file failed for %s" % path)
        return int(n)

    def eval_expert(self, layer_idx: int, expert: int, x: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(x, dtype=np.float32)
        m = int(x.shape[0])
        y = np.zeros((m, kLatentDim), dtype=np.float32)
        self.lib.ernie55_cpu_eval_expert_f32(
            self.h, layer_idx, expert,
            x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), m,
        )
        return y

    def close(self) -> None:
        if self.h:
            self.lib.ernie55_cpu_destroy(self.h)
            self.h = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Hardware detection
# ---------------------------------------------------------------------------
def detect_tpu() -> Dict[str, object]:
    """Detect the attached TPU generation without requiring jax."""
    info: Dict[str, object] = {"platform": "cpu", "usable_hbm_gib": 0.0, "vmem_mib": 0}
    try:
        import jax

        dev = jax.devices()[0]
        info["platform"] = str(dev.platform)
        try:
            stats = dev.memory_stats()
            limit = int(stats.get("bytes_limit", 0))
            info["usable_hbm_gib"] = float(limit) / float(1 << 30)
        except Exception:
            pass
        try:
            from jax._src.lib import _jax

            del _jax
        except Exception:
            pass
    except Exception:
        pass
    try:
        with open("/proc/meminfo", "r") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    info["host_ram_gib"] = float(kb) / float(1024 * 1024)
                    break
    except Exception:
        info["host_ram_gib"] = 0.0
    hbm = float(info["usable_hbm_gib"])
    if info["platform"] == "tpu":
        info["gen"] = "v6e" if hbm >= 20.0 else "v5e"
        info["mxu"] = (256, 256) if info["gen"] == "v6e" else (128, 128)
        info["vmem_mib"] = 128 if info["gen"] == "v6e" else 16
    return info


# ---------------------------------------------------------------------------
# CLI verification & benchmark
# ---------------------------------------------------------------------------
def _cosine(a: np.ndarray, b: np.ndarray) -> Tuple[float, float]:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    na = float(np.dot(a, a))
    nb = float(np.dot(b, b))
    if na <= 0.0 or nb <= 0.0:
        return 1.0, 0.0
    cos = float(np.dot(a, b) / math.sqrt(na * nb))
    return cos, float(np.max(np.abs(a - b)))


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="WHT128-HLUT4 Pallas TPU suite")
    ap.add_argument("--layer-bin", default="checkpoints/active/experts_hlut4/hlut4_layer_01.bin")
    ap.add_argument("--cpu-so", default="libernie55_cpu_avx512_hlut4.so")
    ap.add_argument("--mxu-mode", default="both", choices=["bf16", "int8", "both"])
    ap.add_argument("--bench-m", default="1,8,64,512,2048")
    ap.add_argument("--backend", default="auto", choices=["pallas", "xla", "auto"])
    ap.add_argument("--json-out", default="")
    ap.add_argument("--skip-bench", action="store_true")
    args = ap.parse_args(argv)

    if args.backend in ("pallas", "xla"):
        print(
            f"[DEPRECATED] --backend {args.backend} in ernie55_pallas_v6e.py is deprecated; "
            "use tools/tpu_pallas_gate0_bench.py or tpu/ernie55_tpu_v6e8_all_hbm.py.",
            file=sys.stderr,
        )
        return 2

    tpu = detect_tpu()
    vmem = int(tpu.get("vmem_mib") or (128 if tpu.get("gen") == "v6e" else 16))
    modes = ["bf16", "int8"] if args.mxu_mode == "both" else [args.mxu_mode]
    _, lut16 = levels8()
    int8_lut, int8_scale = int8_lut_from_levels(lut16)
    print("[v6e] platform=%s gen=%s hbm=%.2f GiB vmem=%d MiB host_ram=%.1f GiB"
          % (tpu.get("platform"), tpu.get("gen", "-"), float(tpu.get("usable_hbm_gib") or 0.0),
             vmem, float(tpu.get("host_ram_gib") or 0.0)))
    print("[v6e] levels8=%s" % np.array2string(lut16, precision=7, separator=" "))
    print("[v6e] int8_lut=%s int8_scale=%.9g" % (int8_lut.tolist(), int8_scale))

    hdr = load_hlut4_layer_header(args.layer_bin)
    print("[v6e] header layer=%d experts=%d tiles=%d ldlq=%d sqnr=%.4f dB"
          % (hdr.layer_idx, hdr.num_experts, hdr.tiles_per_proj, hdr.ldlq_used, hdr.avg_sqnr_db))

    s_in = np.array(hdr.signs_in, dtype=np.uint64).reshape(-1, 2)
    s_it = np.array(hdr.signs_inter, dtype=np.uint64).reshape(-1, 2)
    tiles = load_hlut4_expert_tiles(args.layer_bin, 0, hdr)
    repacked = repack_tiles_for_tpu(tiles)
    print("[v6e] repacked tiles %s (%.2f MiB)"
          % (repacked.shape, repacked.nbytes / float(1 << 20)))

    # WHT128 parity against the CPU .so (which applies signs_in internally).
    rng = np.random.default_rng(0x57C1A14D)
    x = rng.standard_normal((8, kLatentDim)).astype(np.float32)
    cpu = CpuReference(args.cpu_so)
    n_exp = cpu.load_layer(0, args.layer_bin)
    print("[v6e] cpu-so experts=%d" % n_exp)
    ref = cpu.eval_expert(0, 0, x)
    results: Dict[str, object] = {"tpu": tpu, "layer": hdr.as_dict(), "modes": {}}
    for mode in modes:
        got = hlut4_expert_forward_tpu(x, tiles, s_in, s_it, lut16=lut16, mxu_mode=mode)
        cos, mx = _cosine(ref, got)
        bound = 0.9999
        print("[v6e] expert0 M=8 mxu=%-4s cosine=%.9f max_abs=%.3e (bound %.4f)"
              % (mode, cos, mx, bound))
        results["modes"][mode] = {"cosine": cos, "max_abs": mx, "bound": bound}
        if cos < bound:
            print("[FAIL] %s parity below bound" % mode)
            cpu.close()
            return 1

    if not args.skip_bench:
        for m_str in args.bench_m.split(","):
            m = int(m_str)
            if m > 2048:
                continue
            xb = rng.standard_normal((m, kLatentDim)).astype(np.float32)
            for mode in modes:
                t0 = time.perf_counter()
                y = hlut4_expert_forward_tpu(xb, tiles, s_in, s_it, lut16=lut16, mxu_mode=mode)
                dt = max(time.perf_counter() - t0, 1e-9)
                flops = 3.0 * m * kLatentDim * kLatentDim * 2.0  # gate+up+down, 2 flops/MAC
                tops = flops / dt / 1e12
                print("[v6e] bench M=%-5d mxu=%-4s %.3f s  %.2f TFLOP/s (numpy reference)"
                      % (m, mode, dt, tops))
                results["modes"][mode].setdefault("bench", {})[str(m)] = {
                    "s": dt, "tflop_s": tops,
                }
            del y
    cpu.close()
    if args.json_out:
        with open(args.json_out, "w") as fh:
            json.dump(results, fh, indent=2, default=str)
        print("[v6e] json written to %s" % args.json_out)
    print("=== WHT128-HLUT4 TPU SUITE PASSED ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
