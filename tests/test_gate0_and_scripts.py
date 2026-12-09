#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit tests for Gate-0 Pallas bench, deprecated stubs, Colab & v6e-8 scripts."""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import types
import unittest
from unittest import mock

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def _cosine(a, b) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    return float(np.dot(af, bf) / denom) if denom > 0.0 else 0.0


def _make_synthetic_layer_bin(path: str, n_exp: int = 1, seed: int = 7) -> tuple[bytes, object]:
    """Write a minimal valid 4096-B header + n_exp HLUT4 experts for CPU unit tests."""
    import tools.tpu_pallas_gate0_bench as g0

    rng = np.random.default_rng(seed)
    hdr = bytearray(4096)
    struct.pack_into(
        "<8I",
        hdr,
        0,
        0x34483545,
        1,
        1,
        n_exp,
        g0.K_LATENT,
        g0.K_INTER,
        g0.K_PROJ_TILES,
        1,
    )
    signs_in = rng.integers(0, np.iinfo(np.uint64).max, size=32, dtype=np.uint64)
    signs_mid = rng.integers(0, np.iinfo(np.uint64).max, size=32, dtype=np.uint64)
    hdr[32:288] = signs_in.astype("<u8").tobytes()
    hdr[288:544] = signs_mid.astype("<u8").tobytes()

    raw_tiles = bytearray()
    for _ in range(n_exp * 3 * g0.K_PROJ_TILES):
        q = rng.integers(0, 0xFFFFFFFF, size=128, dtype=np.uint32)
        sc = rng.uniform(0.05, 0.25, size=8).astype(np.float16)
        raw_tiles.extend(q.astype("<u4").tobytes())
        raw_tiles.extend(sc.view("<u2").tobytes())

    with open(path, "wb") as fh:
        fh.write(hdr)
        fh.write(raw_tiles)
    return bytes(hdr), bytes(raw_tiles)


class TestGate0Bench(unittest.TestCase):
    def test_lazy_import_without_jax_and_dead_code_removed(self) -> None:
        # Fresh interpreter: an in-process re-import would be a cached no-op.
        probe = (
            "import sys, tools.tpu_pallas_gate0_bench as g0; "
            "assert not [m for m in sys.modules if m == 'jax' or m.startswith('jax.')], 'jax imported'; "
            "assert not hasattr(g0, '_unpack_u32_tile64_i8'); "
            "assert not hasattr(g0, 'make_wht_signs_u64')"
        )
        proc = subprocess.run([sys.executable, "-B", "-c", probe], cwd=_REPO_ROOT,
                              capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_parse_args_and_utc_date(self) -> None:
        import tools.tpu_pallas_gate0_bench as g0

        dflt = g0.parse_args([])
        self.assertEqual(dflt.weight_root, "")
        self.assertEqual(dflt.layer_bin, "")
        self.assertEqual(dflt.json_out, "")
        self.assertEqual(dflt.bench_m, "8,64,512,2048")
        self.assertFalse(dflt.skip_bench)
        self.assertFalse(dflt.allow_xla_fallback)

        custom = g0.parse_args(
            [
                "--weight-root",
                "/w",
                "--layer-bin",
                "/l.bin",
                "--json-out",
                "/o.json",
                "--bench-m",
                "8,64",
                "--skip-bench",
                "--allow-xla-fallback",
            ]
        )
        self.assertEqual(custom.weight_root, "/w")
        self.assertEqual(custom.layer_bin, "/l.bin")
        self.assertEqual(custom.json_out, "/o.json")
        self.assertEqual(g0.parse_bench_m(custom.bench_m), [8, 64])
        self.assertTrue(custom.skip_bench)
        self.assertTrue(custom.allow_xla_fallback)

        bench_path = os.path.join(_REPO_ROOT, "tools", "tpu_pallas_gate0_bench.py")
        with open(bench_path, "r", encoding="utf-8") as fh:
            src = fh.read()
        self.assertIn('time.strftime("%Y-%m-%d", time.gmtime())', src)
        self.assertNotIn("2026-11-29", src)

    def test_compute_m_tiling_bounds(self) -> None:
        import tools.tpu_pallas_gate0_bench as g0

        for vmem_mib, m_cap in ((16, 1024), (128, 2048)):
            for m_dim in (1, 8, 64, 135, 512, 1024, 1025, 2048, 2049, 3000):
                m_blk, m_pad = g0.compute_m_tiling(m_dim, vmem_mib)
                self.assertGreaterEqual(m_blk, 8)
                self.assertLessEqual(m_blk, m_cap)
                self.assertEqual(m_blk % 8, 0)
                self.assertGreaterEqual(m_pad, m_dim)
                self.assertEqual(m_pad % m_blk, 0)

        with self.assertRaises(ValueError):
            g0.compute_m_tiling(0, 128)

    @unittest.skipIf(np is None, "numpy required")
    def test_solve_lloyd_max_levels8(self) -> None:
        import tools.tpu_pallas_gate0_bench as g0

        lv8 = g0.solve_lloyd_max_levels8()
        self.assertEqual(lv8.shape, (8,))
        self.assertEqual(lv8.dtype, np.float32)
        self.assertTrue(np.all(np.diff(lv8) > 0))
        expected = [0.1284, 0.3881, 0.6568, 0.9424, 1.2559, 1.6180, 2.0690, 2.7326]
        for got, exp in zip(lv8, expected):
            self.assertAlmostEqual(float(got), exp, delta=1e-3)

    @unittest.skipIf(np is None, "numpy required")
    def test_unpack_raw_proj_and_dequant_roundtrip(self) -> None:
        import tools.tpu_pallas_gate0_bench as g0

        lv8 = g0.solve_lloyd_max_levels8()
        n_dim, k_dim = 64, 64
        nt, kt = n_dim // 32, k_dim // 32
        rng = np.random.default_rng(123)
        nibbles = rng.integers(0, 16, size=(nt, kt, 32, 32), dtype=np.uint32)
        scales_f16 = rng.uniform(0.1, 0.9, size=(nt, kt, 8)).astype(np.float16)

        q_words = np.zeros((nt, kt, 32, 4), dtype=np.uint32)
        nib_words = nibbles.reshape(nt, kt, 32, 4, 8)
        for s in range(8):
            q_words |= nib_words[:, :, :, :, s] << np.uint32(s * 4)

        raw = bytearray()
        for t_n in range(nt):
            for t_k in range(kt):
                raw.extend(q_words[t_n, t_k].astype("<u4").tobytes())
                raw.extend(scales_f16[t_n, t_k].view("<u2").tobytes())

        q_packed, scales = g0.unpack_raw_proj_to_vreg_layout(bytes(raw), n_dim=n_dim, k_dim=k_dim)
        self.assertEqual(q_packed.shape, (k_dim // 8, n_dim))
        self.assertEqual(q_packed.dtype, np.uint32)
        self.assertEqual(scales.shape, (k_dim // 32, n_dim))
        self.assertEqual(scales.dtype, np.float32)

        w_got = g0.dequant_exact_fp32(q_packed, scales, lv8)
        self.assertEqual(w_got.shape, (k_dim, n_dim))

        # Reconstruct [N, K] explicitly and transpose to [K, N]
        expected_nk = np.empty((n_dim, k_dim), dtype=np.float32)
        for t_n in range(nt):
            for t_k in range(kt):
                for r in range(32):
                    sc = float(scales_f16[t_n, t_k, r >> 2].astype(np.float32))
                    for c in range(32):
                        nib = int(nibbles[t_n, t_k, r, c])
                        mag = float(lv8[nib & 7])
                        val = -mag if (nib & 8) else mag
                        expected_nk[t_n * 32 + r, t_k * 32 + c] = val * sc
        np.testing.assert_allclose(w_got, expected_nk.T, atol=0.0, rtol=0.0)

    @unittest.skipIf(np is None, "numpy required")
    def test_load_expert0_bytes_local_paths(self) -> None:
        import tools.tpu_pallas_gate0_bench as g0

        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = os.path.join(tmp, "experts_hlut4")
            os.makedirs(exp_dir, exist_ok=True)
            bin_path = os.path.join(exp_dir, "hlut4_layer_01.bin")
            exp_hdr, exp_payload = _make_synthetic_layer_bin(bin_path)

            hdr1, pay1, meta1 = g0.load_expert0_bytes(layer_bin=bin_path)
            self.assertEqual(hdr1, exp_hdr)
            self.assertEqual(pay1, exp_payload)
            self.assertEqual(meta1[0], 0x34483545)

            hdr2, pay2, meta2 = g0.load_expert0_bytes(weight_root=tmp)
            self.assertEqual(hdr2, exp_hdr)
            self.assertEqual(pay2, exp_payload)
            self.assertEqual(meta2[1], 1)

            with self.assertRaises(FileNotFoundError):
                g0.load_expert0_bytes(layer_bin=os.path.join(tmp, "missing.bin"))

    def test_evaluate_parity_gates_on_real_receipts(self) -> None:
        import tools.tpu_pallas_gate0_bench as g0

        pass_path = os.path.join(_REPO_ROOT, "artifacts", "gate0_tpu_v6e8_pallas_vmem_receipt.json")
        fail_path = os.path.join(_REPO_ROOT, "artifacts", "gate0_tpu_v6e1_pallas_receipt.json")

        with open(pass_path, "r", encoding="utf-8") as fh:
            r_pass = json.load(fh)
        gate_pass = g0.evaluate_parity_gates(r_pass)
        self.assertTrue(gate_pass["passed"])
        self.assertTrue(gate_pass["pallas_bf16_ok"])
        self.assertTrue(gate_pass["pallas_int8_ok"])
        self.assertFalse(gate_pass["allow_xla_fallback"])
        self.assertEqual(gate_pass["failures"], [])
        self.assertEqual(r_pass["gate"], gate_pass)

        with open(fail_path, "r", encoding="utf-8") as fh:
            r_fail = json.load(fh)
        gate_fail = g0.evaluate_parity_gates(r_fail)
        self.assertFalse(gate_fail["passed"])
        self.assertFalse(gate_fail["pallas_bf16_ok"])
        self.assertFalse(gate_fail["pallas_int8_ok"])
        self.assertFalse(gate_fail["allow_xla_fallback"])
        self.assertGreaterEqual(len(gate_fail["failures"]), 2)

        with open(fail_path, "r", encoding="utf-8") as fh:
            r_fb = json.load(fh)
        gate_fb = g0.evaluate_parity_gates(r_fb, allow_xla_fallback=True)
        self.assertTrue(gate_fb["passed"])
        self.assertFalse(gate_fb["pallas_bf16_ok"])
        self.assertFalse(gate_fb["pallas_int8_ok"])
        self.assertTrue(gate_fb["allow_xla_fallback"])
        self.assertEqual(gate_fb["failures"], [])

        # Low numeric cosine on Pallas must fail even if allow_xla_fallback=True
        r_bad_num = {
            "parity": {
                "pallas_bf16_w1": {"cos": 0.95},
                "pallas_bf16_expert": {"cos": 0.99999},
                "pallas_int8_w1": {"cos": 0.9995},
                "pallas_int8_expert": {"cos": 0.9995},
                "xla_bf16_w1": {"cos": 0.99999},
                "xla_int8_w1": {"cos": 0.9995},
            }
        }
        gate_bad_num = g0.evaluate_parity_gates(r_bad_num, allow_xla_fallback=True)
        self.assertFalse(gate_bad_num["passed"])
        self.assertFalse(gate_bad_num["pallas_bf16_ok"])
        self.assertTrue(gate_bad_num["pallas_int8_ok"])

    @unittest.skipIf(np is None, "numpy required")
    def test_build_tpu_kernels_caches_pallas_closures(self) -> None:
        import tools.tpu_pallas_gate0_bench as g0

        fake_jnp = types.SimpleNamespace(
            bfloat16=np.float32,
            float32=np.float32,
            asarray=lambda x, dtype=None: np.asarray(x, dtype=dtype if dtype is not None else None),
        )
        fake_pltpu = types.ModuleType("jax.experimental.pallas.tpu")
        fake_pl = types.ModuleType("jax.experimental.pallas")
        fake_pl.tpu = fake_pltpu
        fake_exp = types.ModuleType("jax.experimental")
        fake_exp.pallas = fake_pl
        fake_jax = types.ModuleType("jax")
        fake_jax.jit = lambda fn: fn
        fake_jax.numpy = fake_jnp
        fake_jax.experimental = fake_exp

        lv8 = g0.solve_lloyd_max_levels8()
        had128 = g0.make_hadamard_128()
        with mock.patch.dict(
            sys.modules,
            {
                "jax": fake_jax,
                "jax.numpy": fake_jnp,
                "jax.experimental": fake_exp,
                "jax.experimental.pallas": fake_pl,
                "jax.experimental.pallas.tpu": fake_pltpu,
            },
        ):
            _, _, make_bf16, make_int8, _, _, _ = g0.build_tpu_kernels(lv8, had128, 128)
            self.assertIs(make_bf16(64), make_bf16(64))
            self.assertIs(make_int8(64), make_int8(64))
            self.assertIsNot(make_bf16(64), make_bf16(512))
            self.assertIsNot(make_int8(64), make_int8(512))

    @unittest.skipIf(np is None, "numpy required")
    def test_main_json_out_and_allow_xla_fallback_on_cpu_mock(self) -> None:
        import tools.tpu_pallas_gate0_bench as g0

        fake_jnp = types.SimpleNamespace(
            bfloat16=np.float32,
            float32=np.float32,
            asarray=lambda x, dtype=None: np.asarray(x, dtype=dtype if dtype is not None else None),
        )
        fake_dev = types.SimpleNamespace(device_kind="CPU-MOCK", memory_stats=lambda: {"bytes_limit": 32 * (1024**3)})
        fake_jax = types.SimpleNamespace(
            __version__="0.12.1",
            numpy=fake_jnp,
            devices=lambda: [fake_dev],
            device_put=lambda x: np.asarray(x),
        )

        def fake_build(lv8, had128, vmem_mib):
            def wht_vpu(x, s):
                xs = (np.asarray(x, dtype=np.float32) * np.asarray(s, dtype=np.float32)[None, :]).reshape(
                    x.shape[0], x.shape[1] // 128, 128
                )
                return np.einsum("mbi,ij->mbj", xs, had128).reshape(x.shape)

            def situ_vpu(g, u):
                g_np = np.asarray(g, dtype=np.float32)
                u_np = np.asarray(u, dtype=np.float32)
                return (
                    g0.K_SITU_BETA * np.tanh(g_np / g0.K_SITU_BETA) / (1.0 + np.exp(-g_np))
                ) * (g0.K_SITU_LINEAR_BETA * np.tanh(u_np / g0.K_SITU_LINEAR_BETA))

            def make_fail(_m):
                def _boom(*_a, **_kw):
                    raise RuntimeError("Mosaic compile failure simulated")

                return _boom

            def xla_fn(x, q, sc):
                w = g0.dequant_exact_fp32(np.asarray(q), np.asarray(sc, dtype=np.float32), lv8)
                return np.asarray(x, dtype=np.float32) @ w

            return wht_vpu, situ_vpu, make_fail, make_fail, xla_fn, xla_fn, float(np.max(lv8) / 127.0)

        with tempfile.TemporaryDirectory() as tmp:
            bin_path = os.path.join(tmp, "hlut4_layer_01.bin")
            out_fail = os.path.join(tmp, "receipt_fail.json")
            out_fb = os.path.join(tmp, "receipt_fb.json")
            _make_synthetic_layer_bin(bin_path)

            with (
                mock.patch.dict(sys.modules, {"jax": fake_jax, "jax.numpy": fake_jnp}),
                mock.patch.object(g0, "build_tpu_kernels", side_effect=fake_build),
            ):
                buf1 = io.StringIO()
                with contextlib.redirect_stdout(buf1), contextlib.redirect_stderr(io.StringIO()):
                    rc1 = g0.main(["--layer-bin", bin_path, "--json-out", out_fail, "--skip-bench"])
                self.assertEqual(rc1, 1)
                self.assertIn("=== JSON_RECEIPT_BEGIN ===", buf1.getvalue())
                self.assertIn("=== JSON_RECEIPT_END ===", buf1.getvalue())
                with open(out_fail, "r", encoding="utf-8") as fh:
                    rec1 = json.load(fh)
                self.assertFalse(rec1["gate"]["passed"])
                self.assertFalse(rec1["gate"]["allow_xla_fallback"])

                buf2 = io.StringIO()
                with contextlib.redirect_stdout(buf2):
                    rc2 = g0.main(
                        ["--layer-bin", bin_path, "--json-out", out_fb, "--skip-bench", "--allow-xla-fallback"]
                    )
                self.assertEqual(rc2, 0)
                with open(out_fb, "r", encoding="utf-8") as fh:
                    rec2 = json.load(fh)
                self.assertTrue(rec2["gate"]["passed"])
                self.assertTrue(rec2["gate"]["allow_xla_fallback"])
                self.assertFalse(rec2["gate"]["pallas_bf16_ok"])

                # Parity passes (XLA fallback) but the benchmark phase throws: the receipt
                # must still be written, keep the parity data, and the run must exit 1.
                out_bench = os.path.join(tmp, "receipt_bench_err.json")
                buf3 = io.StringIO()
                with contextlib.redirect_stdout(buf3), contextlib.redirect_stderr(io.StringIO()):
                    rc3 = g0.main(["--layer-bin", bin_path, "--json-out", out_bench,
                                   "--bench-m", "8", "--allow-xla-fallback"])
                self.assertEqual(rc3, 1)
                self.assertIn("=== JSON_RECEIPT_END ===", buf3.getvalue())
                with open(out_bench, "r", encoding="utf-8") as fh:
                    rec3 = json.load(fh)
                self.assertFalse(rec3["gate"]["passed"])
                self.assertIn("error", rec3["benchmarks"])
                self.assertTrue(any(f.startswith("benchmark_error") for f in rec3["gate"]["failures"]))
                self.assertIn("xla_bf16_w1", rec3["parity"])


class TestErnie55PallasV6eDeprecated(unittest.TestCase):
    @unittest.skipIf(np is None, "numpy required")
    def test_cpu_parity_and_jax_free_import(self) -> None:
        probe = (
            "import sys, tpu.ernie55_pallas_v6e; "
            "assert not [m for m in sys.modules if m == 'jax' or m.startswith('jax.')], 'jax imported'"
        )
        proc = subprocess.run([sys.executable, "-B", "-c", probe], cwd=_REPO_ROOT,
                              capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        import tpu.ernie55_pallas_v6e as pv6

        info = pv6.detect_tpu()
        self.assertEqual(info["platform"], "cpu")

        _, lut16 = pv6.levels8()
        self.assertEqual(lut16.shape, (16,))

        rng = np.random.default_rng(99)
        s_in = pv6.wht128_signs(11, pv6.kLatentDim)
        s_it = pv6.wht128_signs(22, pv6.kMoeInterSize)
        tiles = np.empty((3, pv6.kProjTiles), dtype=pv6.Hlut4Tile32x32)
        tiles["q_nib4"] = rng.integers(0, 0xFFFFFFFF, size=(3, pv6.kProjTiles, 128), dtype=np.uint32)
        tiles["scales_f16"] = pv6.f32_to_f16(rng.uniform(0.05, 0.25, size=(3, pv6.kProjTiles, 8)).astype(np.float32))

        x = (rng.standard_normal((4, pv6.kLatentDim)) * 0.5).astype(np.float32)
        nt = pv6.kMoeInterSize // pv6.kTileDim
        kt = pv6.kLatentDim // pv6.kTileDim
        xr = pv6.wht128_tpu(x, s_in)
        w1 = pv6.unpack_u4_to_lut(tiles[0].reshape(nt, kt), lut16)
        w3 = pv6.unpack_u4_to_lut(tiles[1].reshape(nt, kt), lut16)
        w2 = pv6.unpack_u4_to_lut(tiles[2].reshape(nt, kt), lut16)
        z_ref = pv6.situ_glu(xr @ w1.T, xr @ w3.T)
        y_ref = pv6.wht128_tpu(z_ref, s_it) @ w2.T

        y_bf16 = pv6.hlut4_expert_forward_tpu(x, tiles, s_in, s_it, lut16=lut16, mxu_mode="bf16")
        y_int8 = pv6.hlut4_expert_forward_tpu(x, tiles, s_in, s_it, lut16=lut16, mxu_mode="int8")
        self.assertGreaterEqual(_cosine(y_ref, y_bf16), 0.99999)
        self.assertGreaterEqual(_cosine(y_ref, y_int8), 0.9999)

        # Header pack/unpack roundtrip
        hdr = pv6.Ernie55Hlut4LayerHeader(
            magic=pv6.kShardMagic,
            version=pv6.kShardVersion,
            layer_idx=1,
            num_experts=512,
            latent_dim=pv6.kLatentDim,
            moe_inter_dim=pv6.kMoeInterSize,
            tiles_per_proj=pv6.kProjTiles,
            ldlq_used=1,
            signs_in=s_in.reshape(-1).tolist(),
            signs_inter=s_it.reshape(-1).tolist(),
            avg_sqnr_db=22.5,
            hessian_cond_in=1.2,
            hessian_cond_inter=1.3,
            rarebal_lambda=0.01,
            header_crc32c=123,
            payload_crc32c=456,
        )
        hdr2 = pv6.Ernie55Hlut4LayerHeader.unpack(hdr.pack())
        self.assertEqual(hdr2.magic, pv6.kShardMagic)
        self.assertEqual(hdr2.signs_in, hdr.signs_in)

    def test_deprecated_tpu_stubs_and_backend_cli_rejection(self) -> None:
        import tpu.ernie55_pallas_v6e as pv6

        for fn, args in (
            (pv6.pack_q_u32, (None,)),
            (pv6.pallas_hlut4_matmul_bf16, (None, None, None, 8, 256, 256)),
            (pv6.pallas_hlut4_matmul_int8, (None, None, None, 1.0, 8, 256, 256)),
            (pv6.jit_hlut4_matmul_xla, (None, None, None, 8, 256, 256)),
        ):
            with self.subTest(fn=fn.__name__), self.assertRaises(NotImplementedError) as ctx:
                fn(*args)
            self.assertIn("tools/tpu_pallas_gate0_bench.py", str(ctx.exception))

        for backend in ("pallas", "xla"):
            with self.subTest(backend=backend):
                err_buf = io.StringIO()
                with contextlib.redirect_stderr(err_buf):
                    rc = pv6.main(["--backend", backend])
                self.assertNotEqual(rc, 0)
                self.assertIn("tools/tpu_pallas_gate0_bench.py", err_buf.getvalue())

        proc = subprocess.run(
            [sys.executable, os.path.join(_REPO_ROOT, "tpu", "ernie55_pallas_v6e.py"), "--backend", "pallas"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("tools/tpu_pallas_gate0_bench.py", proc.stderr)


class TestScriptsAndNotebook(unittest.TestCase):
    def test_shell_scripts_syntax_and_colab_contracts(self) -> None:
        sched = os.path.join(_REPO_ROOT, "tools", "schedule_v6e8_2h.sh")
        colab = os.path.join(_REPO_ROOT, "tools", "run_colab_300b_tpu.sh")
        for path in (sched, colab):
            proc = subprocess.run(["bash", "-n", path], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, msg=f"bash -n {path} failed: {proc.stderr}")

        with open(colab, "r", encoding="utf-8") as fh:
            colab_src = fh.read()
        self.assertIn("<v5e1|v6e1|v6e1-adopted>", colab_src)
        self.assertNotIn("ernie55_pallas_v6e.py", colab_src)
        self.assertNotIn("2026-11-29", colab_src)
        self.assertIn('time.strftime("%Y-%m-%d", time.gmtime())', colab_src)
        self.assertIn("/tmp/jax_venv", colab_src)
        self.assertIn("jax[tpu]>=0.12.1", colab_src)
        self.assertIn('make -C "$ROOT" verify-sanitize', colab_src)
        self.assertIn("--json-out", colab_src)

        bad_cli = subprocess.run(["bash", colab, "invalid-mode"], capture_output=True, text=True, check=False)
        self.assertEqual(bad_cli.returncode, 2)
        self.assertIn("<v5e1|v6e1|v6e1-adopted>", bad_cli.stderr)

    def test_schedule_v6e8_2h_contracts_and_parity_preflight(self) -> None:
        sched = os.path.join(_REPO_ROOT, "tools", "schedule_v6e8_2h.sh")
        with open(sched, "r", encoding="utf-8") as fh:
            src = fh.read()
        self.assertIn("GCP_PROJECT", src)
        self.assertIn('MAX_RUN_DURATION="30m"', src)
        self.assertIn("ACTIVE_WATCHDOG_SEC=1800", src)
        self.assertIn("gate0_tpu_v6e8_pallas_vmem_receipt.json", src)
        self.assertIn("--weight-root /dev/shm/weights_hlut4", src)

        with tempfile.TemporaryDirectory() as tmp:
            # Stub gcloud first on PATH so this test can never reach real cloud APIs.
            stub_dir = os.path.join(tmp, "bin")
            os.makedirs(stub_dir)
            gcloud_log = os.path.join(tmp, "gcloud_calls.log")
            stub = os.path.join(stub_dir, "gcloud")
            with open(stub, "w", encoding="utf-8") as fh:
                fh.write(f'#!/usr/bin/env bash\necho "$*" >> "{gcloud_log}"\nexit 97\n')
            os.chmod(stub, 0o755)

            env = os.environ.copy()
            env["PATH"] = stub_dir + os.pathsep + env.get("PATH", "")
            env["GCP_PROJECT"] = "dummy-unit-project"
            env["PARITY_MODE"] = "1"
            env["OUT_DIR"] = os.path.join(tmp, "out")
            env.pop("OVERLAY_TARBALL", None)

            p1 = subprocess.run(["bash", sched], env=env, capture_output=True, text=True, check=False)
            self.assertNotEqual(p1.returncode, 0)
            self.assertIn("ernie55_cpu_ref_logits.npz", p1.stderr)
            self.assertNotIn("Verifying zero leftover", p1.stdout)

            bad_tar = os.path.join(tmp, "empty_overlay.tar.gz")
            dummy_txt = os.path.join(tmp, "README.txt")
            with open(dummy_txt, "w", encoding="utf-8") as fh:
                fh.write("placeholder\n")
            with tarfile.open(bad_tar, "w:gz") as tf:
                tf.add(dummy_txt, arcname="README.txt")
            env["OVERLAY_TARBALL"] = bad_tar

            p2 = subprocess.run(["bash", sched], env=env, capture_output=True, text=True, check=False)
            self.assertNotEqual(p2.returncode, 0)
            self.assertIn("ernie55_cpu_ref_logits.npz", p2.stderr)
            self.assertNotIn("Verifying zero leftover", p2.stdout)
            self.assertFalse(os.path.exists(gcloud_log), "preflight failures must not call gcloud")

            # Valid overlay with the npz FIRST among 20k entries: `tar | grep -q` would
            # SIGPIPE tar under pipefail and falsely reject it.
            good_tar = os.path.join(tmp, "good_overlay.tar.gz")
            with tarfile.open(good_tar, "w:gz") as tf:
                for name in ["ernie55_cpu_ref_logits.npz"] + [f"pad/{i:05d}.txt" for i in range(20000)]:
                    info = tarfile.TarInfo(name)
                    info.size = 0
                    tf.addfile(info, io.BytesIO(b""))
            env["OVERLAY_TARBALL"] = good_tar
            for _ in range(3):
                p3 = subprocess.run(["bash", sched], env=env, capture_output=True, text=True, check=False, timeout=120)
                self.assertIn("Verifying zero leftover", p3.stdout,
                              msg=f"valid overlay rejected by preflight: {p3.stderr[-400:]}")
                self.assertNotEqual(p3.returncode, 0)  # stub gcloud exits 97 after preflight
            self.assertTrue(os.path.exists(gcloud_log), "stub gcloud should have been called")

    def test_colab_notebook_schema_and_zero_provenance(self) -> None:
        nb_path = os.path.join(_REPO_ROOT, "notebooks", "ernie55_tpu_colab.ipynb")
        with open(nb_path, "r", encoding="utf-8") as fh:
            raw = fh.read()
        nb = json.loads(raw)

        self.assertEqual(nb.get("nbformat"), 4)
        self.assertIsInstance(nb.get("cells"), list)
        self.assertGreaterEqual(len(nb["cells"]), 5)

        forbidden = [
            "authorship_" + "tag",
            "pro" + "venance",
            "file_" + "id",
            "drive." + "google.com/",
            "2026-11-29",
        ]
        for tok in forbidden:
            self.assertNotIn(tok, raw)

        for cell in nb["cells"]:
            self.assertEqual(cell.get("metadata"), {})
            if cell.get("cell_type") == "code":
                self.assertIsNone(cell.get("execution_count"))
                self.assertEqual(cell.get("outputs"), [])

        cell1_src = "".join(nb["cells"][1]["source"])
        self.assertIn("ERNIE55_REPO_URL", cell1_src)
        self.assertIn("ERNIE55_REPO_BRANCH", cell1_src)

        cell2_src = "".join(nb["cells"][2]["source"])
        self.assertIn("0, 11, 2", cell2_src)
        self.assertIn("/tmp/jax_venv", cell2_src)
        self.assertIn("jax[tpu]>=0.12.1", cell2_src)
        self.assertIn("ERNIE55_PY_BIN", cell2_src)

        cell4_src = "".join(nb["cells"][4]["source"])
        self.assertIn("ERNIE55_PY_BIN", cell4_src)
        self.assertIn("tpu_pallas_gate0_bench.py", cell4_src)
        self.assertIn("--layer-bin", cell4_src)
        self.assertIn("/content/gate0_pallas_receipt.json", cell4_src)
        self.assertIn("ERNIE55_PARITY_CHECK", cell4_src)
        self.assertIn("--pallas-parity-check", cell4_src)


if __name__ == "__main__":
    unittest.main()
