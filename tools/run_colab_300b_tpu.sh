#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Full 300B ERNIE-5.5-Flash-Preview-WHT128-HLUT4 Google Cloud TPU deployment & benchmark driver.
# Zero credentials/tokens ever sent to Colab VM (anonymous public HF HTTPS pull via ernie55_hf_pull).
# Supports:
#   run_colab_300b_tpu.sh v5e1         (isolated config, auto-stops CLI-created v5e1 session on exit)
#   run_colab_300b_tpu.sh v6e1         (isolated config, 173 GiB DDR5 /dev/shm fast-stream, auto-stops on exit)
#   run_colab_300b_tpu.sh v6e1-adopted (runs on adopted Chrome ernie55-v6e1, leaves browser lifecycle intact)

set -euo pipefail

MODE="${1:-v5e1}"
ROOT="${ERNIE55_TPU_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export PATH="$HOME/.local/bin:$PATH"
export COLAB_CLI_REQUEST_TIMEOUT=300
COLAB_PY="$HOME/.local/share/uv/tools/google-colab-cli/bin/python"
if [[ ! -x "$COLAB_PY" ]]; then
  COLAB_PY="$(command -v python3)"
fi

if [[ "$MODE" == "v5e1" ]]; then
  CFG_FILE="/tmp/colab_v5e1_300b.json"
  CFG_ARGS=(--auth=oauth2 --config "$CFG_FILE")
  SESS="ernie55-v5e1-300b"
  OUT_PREFIX="tpu_v5e1"
  AUTO_STOP=1
  echo "[300B-DEPLOY] Provisioning TPU v5e-1 session '$SESS' (isolated config, same-hash 502-safe reconciler)..."
  rm -f "$CFG_FILE"
  "$COLAB_PY" -u "$ROOT/tools/colab_assign_tpu.py" \
    --config "$CFG_FILE" -s "$SESS" --tpu v5e1 --skip-public-api \
    --cycles 2 --poll-seconds 150 --unassign-on-abort
elif [[ "$MODE" == "v6e1" ]]; then
  CFG_FILE="/tmp/colab_v6e1_300b.json"
  CFG_ARGS=(--auth=oauth2 --config "$CFG_FILE")
  SESS="ernie55-v6e1-300b"
  OUT_PREFIX="tpu_v6e1"
  AUTO_STOP=1
  if [[ "${SKIP_ASSIGN:-0}" == "1" && -f "$CFG_FILE" ]]; then
    echo "[300B-DEPLOY] Reusing pre-acquired TPU v6e-1 Trillium session '$SESS' ($CFG_FILE)..."
  else
    echo "[300B-DEPLOY] Provisioning TPU v6e-1 Trillium session '$SESS' (isolated config, same-hash 502-safe reconciler)..."
    rm -f "$CFG_FILE"
    "$COLAB_PY" -u "$ROOT/tools/colab_assign_tpu.py" \
      --config "$CFG_FILE" -s "$SESS" --tpu v6e1 --skip-public-api \
      --cycles 2 --poll-seconds 150 --unassign-on-abort
  fi
elif [[ "$MODE" == "v6e1-adopted" ]]; then
  CFG_FILE=""
  CFG_ARGS=(--auth=oauth2)
  SESS="ernie55-v6e1"
  OUT_PREFIX="tpu_v6e1"
  AUTO_STOP=0
  echo "[300B-DEPLOY] Using adopted TPU v6e-1 Trillium session '$SESS'..."
else
  echo "Usage: $0 <v5e1|v6e1|v6e1-adopted>" >&2
  exit 2
fi

cleanup() {
  if [[ "$AUTO_STOP" == "1" ]]; then
    echo "[300B-DEPLOY] Auto-stopping CLI-created session '$SESS'..."
    colab "${CFG_ARGS[@]}" stop -s "$SESS" || true
    if [[ -n "$CFG_FILE" ]]; then
      rm -f "$CFG_FILE"
    fi
    colab --auth=oauth2 usage || true
  fi
}
trap cleanup EXIT

echo "[300B-DEPLOY] Creating /content/ernie55_tpu and uploading pure C++17 + Python/Pallas sources..."
cat <<'PYEOF' | colab "${CFG_ARGS[@]}" exec -s "$SESS"
import os
os.makedirs("/content/ernie55_tpu/include", exist_ok=True)
os.makedirs("/content/weights_hlut4", exist_ok=True)
print("Remote dirs ready")
PYEOF

colab "${CFG_ARGS[@]}" upload -s "$SESS" "$ROOT/include/ernie55_json.hpp" /content/ernie55_tpu/include/ernie55_json.hpp
colab "${CFG_ARGS[@]}" upload -s "$SESS" "$ROOT/tools/ernie55_hf_pull.cpp" /content/ernie55_tpu/ernie55_hf_pull.cpp
colab "${CFG_ARGS[@]}" upload -s "$SESS" "$ROOT/tpu/ernie55_cpu_avx512_hlut4.cpp" /content/ernie55_tpu/ernie55_cpu_avx512_hlut4.cpp
colab "${CFG_ARGS[@]}" upload -s "$SESS" "$ROOT/tpu/ernie55_tpu_fe.py" /content/ernie55_tpu/ernie55_tpu_fe.py
colab "${CFG_ARGS[@]}" upload -s "$SESS" "$ROOT/tpu/ernie55_tpu_300b_bench.py" /content/ernie55_tpu/ernie55_tpu_300b_bench.py
colab "${CFG_ARGS[@]}" upload -s "$SESS" "$ROOT/tools/tpu_pallas_gate0_bench.py" /content/ernie55_tpu/tpu_pallas_gate0_bench.py

echo "[300B-DEPLOY] Phase 1: Compiling native C++17 binaries & streaming full 157.65 GiB 300B checkpoint (0 B ~/.cache)..."
cat <<'PYEOF' | colab "${CFG_ARGS[@]}" exec --timeout 1800 -s "$SESS"
import json, os, shutil, subprocess, time

def run(cmd, env=None):
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, env=env)

os.chdir("/content/ernie55_tpu")
run(["g++", "-std=c++17", "-O3", "-march=native", "-pthread", "-Wall", "-Wextra", "-Werror",
     "-Iinclude", "ernie55_hf_pull.cpp", "-o", "ernie55_hf_pull"])
run(["g++", "-std=c++17", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC",
     "-Wall", "-Wextra", "-Werror", "ernie55_cpu_avx512_hlut4.cpp", "-o", "libernie55_cpu_avx512_hlut4.so"])
run(["g++", "-std=c++17", "-O3", "-march=native", "-fopenmp", "-Wall", "-Wextra", "-Werror",
     "-DERNIE55_CPU_HLUT4_MAIN", "ernie55_cpu_avx512_hlut4.cpp", "-o", "test_cpu_hlut4"])

# Auto-enable /dev/shm RAM-direct fast stream on 173 GiB TPU v6e-1 hosts to skip /content 28 MiB/s pd-balanced cap.
mem_kb = 0
with open("/proc/meminfo") as fh:
    for line in fh:
        if line.startswith("MemTotal:"):
            mem_kb = int(line.split()[1])
            break
ram_gib = mem_kb / (1024.0 * 1024.0)
shm_fast_path = False
exp_link = "/content/weights_hlut4/experts_hlut4"
if ram_gib >= 155.0:
    rc_m = subprocess.run(["mount", "-o", "remount,size=155G", "/dev/shm"], check=False).returncode
    shm_free_gib = shutil.disk_usage("/dev/shm").free / (1024.0 ** 3)
    if rc_m == 0 and shm_free_gib >= 142.0:
        os.makedirs("/dev/shm/ernie55_experts_hlut4", exist_ok=True)
        if os.path.islink(exp_link) or os.path.isfile(exp_link):
            os.unlink(exp_link)
        elif os.path.isdir(exp_link) and not os.listdir(exp_link):
            os.rmdir(exp_link)
        if not os.path.exists(exp_link):
            os.symlink("/dev/shm/ernie55_experts_hlut4", exp_link)
            shm_fast_path = True
            print(f"[HF-PULL] v6e-1 /dev/shm DDR5 fast-stream active ({shm_free_gib:.1f} GiB free)", flush=True)

t0 = time.monotonic()
du0 = shutil.disk_usage("/content").used
shm0 = shutil.disk_usage("/dev/shm").used
cmd = ["./ernie55_hf_pull",
       "--repo", "kapitoshkina-ai/ERNIE-5.5-Flash-Preview-WHT128-HLUT4",
       "--revision", "main",
       "--out-dir", "/content/weights_hlut4",
       "--workers", "24",
       "--range-mib", "64",
       "--json-out", "/content/hf_pull_receipt.json"]
print("+", " ".join(cmd), flush=True)
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
last_hb = t0
while proc.poll() is None:
    time.sleep(5)
    now = time.monotonic()
    if now - last_hb >= 15:
        c_gib = max(0.0, (shutil.disk_usage("/content").used - du0) / (1024**3))
        s_gib = max(0.0, (shutil.disk_usage("/dev/shm").used - shm0) / (1024**3)) if shm_fast_path else 0.0
        used_gib = c_gib + s_gib
        rate = (used_gib * 1024.0) / max(1.0, now - t0)
        tag = "RAM+SSD" if shm_fast_path else "SSD"
        print(f"[HF-PULL] elapsed={now - t0:.0f}s written={used_gib:.2f}/157.65 GiB ({rate:.1f} MiB/s, {tag})", flush=True)
        last_hb = now
out_txt, _ = proc.communicate()
if out_txt:
    print(out_txt[-2000:], flush=True)
if proc.returncode != 0:
    raise RuntimeError(f"ernie55_hf_pull failed rc={proc.returncode}")
dt = time.monotonic() - t0
du = shutil.disk_usage("/content")
cache_exists = os.path.exists(os.path.expanduser("~/.cache/huggingface"))
pull_summary = {
    "date": time.strftime("%Y-%m-%d", time.gmtime()),
    "pull_wall_s": round(dt, 2),
    "shm_ram_fast_path": shm_fast_path,
    "content_free_gib_after": round(du.free / (1024**3), 2),
    "content_used_gib_after": round(du.used / (1024**3), 2),
    "hf_cache_dir_created": cache_exists,
}
try:
    raw = json.load(open("/content/hf_pull_receipt.json"))
    for k in ("files_total", "files_downloaded", "files_skipped", "bytes_total", "bytes_downloaded", "failed_ranges"):
        if k in raw:
            pull_summary[k] = raw[k]
except Exception as e:
    pull_summary["parse_note"] = str(e)
open("/content/hf_pull_clean_receipt.json", "w").write(json.dumps(pull_summary, indent=2) + "\n")
print("[PULL-DONE]", json.dumps(pull_summary), flush=True)

# Verify native CPU SIMD parity directly on the Colab TPU host VM
run(["./test_cpu_hlut4", "/content/weights_hlut4/experts_hlut4/hlut4_layer_01.bin"])
PYEOF

echo "[300B-DEPLOY] Phase 2: Running live TPU Gate-0 Pallas Mosaic VMEM + Full 300B 43-Layer End-to-End Benchmark..."
phase2_rc=0
cat <<'PYEOF' | colab "${CFG_ARGS[@]}" exec --timeout 1800 -s "$SESS" || phase2_rc=$?
import json, os, shutil, subprocess, sys

def _ver_tuple(v):
    parts = []
    for tok in v.split(".")[:3]:
        digits = "".join(ch for ch in tok if ch.isdigit())
        parts.append(int(digits or "0"))
    while len(parts) < 3:
        parts.append(0)
    return tuple(parts)

def _find_uv():
    for cand in (shutil.which("uv"), os.path.expanduser("~/.local/bin/uv")):
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    subprocess.run(["bash", "-lc", "set -o pipefail; curl -LsSf https://astral.sh/uv/install.sh | sh"], check=True)
    uv_path = os.path.expanduser("~/.local/bin/uv")
    if not (os.path.isfile(uv_path) and os.access(uv_path, os.X_OK)):
        raise RuntimeError(f"uv install reported success but {uv_path} is missing")
    return uv_path

py_bin = ""
for cand in ("/tmp/jax_venv/bin/python", sys.executable):
    if os.path.isfile(cand) and os.access(cand, os.X_OK):
        try:
            ver = subprocess.check_output(
                [cand, "-c", "import jax; print(jax.__version__)"], text=True
            ).strip()
            if _ver_tuple(ver) >= (0, 11, 2):
                py_bin = cand
                print(f"[TPU-HOST] Using JAX {ver} from {py_bin}", flush=True)
                break
            print(f"[TPU-HOST] Found JAX {ver} (< 0.11.2) in {cand}; auto-provisioning /tmp/jax_venv...", flush=True)
        except Exception:
            pass

if not py_bin:
    uv_bin = _find_uv()
    shutil.rmtree("/tmp/jax_venv", ignore_errors=True)
    subprocess.run([uv_bin, "venv", "--python", "3.12", "/tmp/jax_venv"], check=True)
    subprocess.run(
        [uv_bin, "pip", "install", "--python", "/tmp/jax_venv/bin/python", "-q",
         "jax[tpu]>=0.12.1", "-f", "https://storage.googleapis.com/jax-releases/libtpu_releases.html"],
        check=True,
    )
    py_bin = "/tmp/jax_venv/bin/python"

env = os.environ.copy()
dev_kind = subprocess.check_output(
    [py_bin, "-c", "import jax; print(jax.devices()[0].device_kind)"], text=True
).strip()
print(f"[TPU-HOST] Detected device_kind={dev_kind}", flush=True)
if "v6e" in dev_kind.lower():
    cur = env.get("LIBTPU_INIT_ARGS", "")
    if "xla_tpu_scoped_vmem_limit_kib" not in cur:
        env["LIBTPU_INIT_ARGS"] = (cur + " --xla_tpu_scoped_vmem_limit_kib=65536").strip()

# 1. Exact Gate-0 Pallas VMEM parity & throughput on real hlut4_layer_01.bin
p_g0 = subprocess.run(
    [py_bin, "/content/ernie55_tpu/tpu_pallas_gate0_bench.py",
     "--layer-bin", "/content/weights_hlut4/experts_hlut4/hlut4_layer_01.bin",
     "--json-out", "/content/gate0_pallas_clean.json"],
    env=env, text=True, capture_output=True, check=False,
)
if p_g0.stdout:
    print(p_g0.stdout, flush=True)
if p_g0.stderr:
    print(p_g0.stderr, file=sys.stderr, flush=True)
if p_g0.returncode != 0:
    raise RuntimeError(f"tpu_pallas_gate0_bench.py failed rc={p_g0.returncode}")
with open("/content/gate0_pallas_clean.json", "r", encoding="utf-8") as fh:
    g0_receipt = json.load(fh)
if not g0_receipt.get("gate", {}).get("passed", False):
    raise RuntimeError(f"Gate-0 parity gate failed: {g0_receipt.get('gate')}")

# 2. Full 43-layer 300B real-weight prefill + greedy decode + /dev/shm .kvblk benchmark
p_300b = subprocess.Popen(
    [py_bin, "-u", "/content/ernie55_tpu/ernie55_tpu_300b_bench.py",
     "--weight-root", "/content/weights_hlut4",
     "--cpu-so", "/content/ernie55_tpu/libernie55_cpu_avx512_hlut4.so",
     "--prefill-m", "2048",
     "--decode-steps", "16",
     "--prefill-active-experts-per-layer", "32",
     "--json-out", "/content/gate_tpu_300b_receipt.json"],
    env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
)
assert p_300b.stdout is not None
for ln in p_300b.stdout:
    print(ln, end="", flush=True)
rc_300b = p_300b.wait()
if rc_300b != 0:
    raise RuntimeError(f"ernie55_tpu_300b_bench.py failed rc={rc_300b}")
PYEOF

if (( phase2_rc != 0 )); then
  # Bring back the Gate-0 receipt (written by --json-out even on failure) before exiting.
  mkdir -p "$ROOT/artifacts"
  colab "${CFG_ARGS[@]}" download -s "$SESS" /content/gate0_pallas_clean.json "$ROOT/artifacts/gate0_${OUT_PREFIX}_pallas_receipt.json" || true
  echo "[300B-DEPLOY] Phase 2 failed rc=$phase2_rc (Gate-0 receipt downloaded if present)" >&2
  exit "$phase2_rc"
fi

echo "[300B-DEPLOY] Phase 3: Downloading sanitized JSON receipts..."
mkdir -p "$ROOT/artifacts"
colab "${CFG_ARGS[@]}" download -s "$SESS" /content/hf_pull_clean_receipt.json "$ROOT/artifacts/${OUT_PREFIX}_hf_pull_receipt.json"
colab "${CFG_ARGS[@]}" download -s "$SESS" /content/gate0_pallas_clean.json "$ROOT/artifacts/gate0_${OUT_PREFIX}_pallas_receipt.json"
colab "${CFG_ARGS[@]}" download -s "$SESS" /content/gate_tpu_300b_receipt.json "$ROOT/artifacts/gate_${OUT_PREFIX}_300b_receipt.json"
if [[ "$OUT_PREFIX" == "tpu_v6e1" ]]; then
  cp -a "$ROOT/artifacts/gate_${OUT_PREFIX}_300b_receipt.json" "$ROOT/artifacts/gate_tpu_v6e1_trillium_receipt.json"
fi

echo "[300B-DEPLOY] Running C++17 Zero-PII & Zero-Account-Linkage Verifier..."
make -C "$ROOT" verify-sanitize
echo "[300B-DEPLOY] COMPLETE for mode=$MODE."
