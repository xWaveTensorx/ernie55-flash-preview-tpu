#!/usr/bin/env bash
set -euo pipefail

PROJECT="${GCP_PROJECT:?Set GCP_PROJECT}"
ZONES=("us-east5-a" "us-central1-a" "europe-west4-a" "asia-northeast1-b")
TS="$(date +%s)"
MAX_WAIT_SEC=7200          # 2-hour wait cap matching --valid-until-duration=2h
MAX_RUN_DURATION="30m"     # Hard Flex-Start runtime cap
ACTIVE_WATCHDOG_SEC=1800   # 30m hard watchdog for Spot or Flex active execution
POLL_INTERVAL_SEC=30
SPOT_CHECK_EVERY_ROUNDS=10 # Check Spot every 5 minutes (10 * 30s)
SPOT_PROBE_WAIT_SEC=45

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/artifacts/v6e8_2026_12_07}"
OVERLAY_TARBALL="${OVERLAY_TARBALL:-}"
PARITY_MODE="${PARITY_MODE:-0}"
REPO_URL="${REPO_URL:-$((git -C "$REPO_ROOT" remote get-url origin 2>/dev/null || true) | sed 's|^.*github\.com[:/]|https://github.com/|')}"
: "${REPO_URL:?Set REPO_URL}"
REPO_BRANCH="${REPO_BRANCH:-main}"
mkdir -p "$OUT_DIR"

declare -A FLEX_QRS
declare -A FLEX_NODES
ACTIVE_ZONE=""
ACTIVE_NODE=""
ACTIVE_MODE=""
ACTIVE_QR=""
ACTIVE_START=0
CURRENT_SPOT_QR=""
CURRENT_SPOT_ZONE=""
CLEANUP_DONE=0

cleanup() {
  local rc=$?
  if [[ "$CLEANUP_DONE" -eq 1 ]]; then
    return
  fi
  CLEANUP_DONE=1
  trap - EXIT INT TERM
  set +e
  if [[ "$ACTIVE_START" -gt 0 ]]; then
    local end_ts elapsed
    end_ts=$(date +%s)
    elapsed=$((end_ts - ACTIVE_START))
    echo "[GUARDRAIL-TEARDOWN] Winner=$ACTIVE_MODE ($ACTIVE_NODE in $ACTIVE_ZONE) active_seconds=${elapsed}s"
  fi

  local -a pending_qrs=()
  local -a pending_zones=()
  if [[ -n "$CURRENT_SPOT_QR" && -n "$CURRENT_SPOT_ZONE" ]]; then
    echo "[GUARDRAIL-TEARDOWN] Deleting Spot QR $CURRENT_SPOT_QR in $CURRENT_SPOT_ZONE..."
    CLOUDSDK_CORE_DISABLE_PROMPTS=1 gcloud compute tpus queued-resources delete "$CURRENT_SPOT_QR" \
      --project="$PROJECT" --zone="$CURRENT_SPOT_ZONE" --force --async --quiet 2>/dev/null || true
    pending_qrs+=("$CURRENT_SPOT_QR")
    pending_zones+=("$CURRENT_SPOT_ZONE")
  fi
  for z in "${ZONES[@]}"; do
    local qr="${FLEX_QRS[$z]:-}"
    if [[ -n "$qr" ]]; then
      echo "[GUARDRAIL-TEARDOWN] Deleting Flex QR $qr in $z..."
      CLOUDSDK_CORE_DISABLE_PROMPTS=1 gcloud compute tpus queued-resources delete "$qr" \
        --project="$PROJECT" --zone="$z" --force --async --quiet 2>/dev/null || true
      pending_qrs+=("$qr")
      pending_zones+=("$z")
    fi
  done

  # Confirm deletion synchronously (bounded 120s wait) so no ACTIVE/DELETING QR is left behind
  if (( ${#pending_qrs[@]} > 0 )); then
    local wait_deadline=$(( $(date +%s) + 120 ))
    while (( $(date +%s) < wait_deadline )); do
      local still_present=0
      for i in "${!pending_qrs[@]}"; do
        local pqr="${pending_qrs[$i]}"
        local pzone="${pending_zones[$i]}"
        [[ -z "$pqr" ]] && continue
        local st
        st=$(CLOUDSDK_CORE_DISABLE_PROMPTS=1 gcloud compute tpus queued-resources describe "$pqr" \
          --project="$PROJECT" --zone="$pzone" --format="value(state.state)" 2>/dev/null || true)
        if [[ -z "$st" ]]; then
          pending_qrs[$i]=""
        else
          still_present=1
        fi
      done
      if (( still_present == 0 )); then
        echo "[GUARDRAIL-TEARDOWN] All queued resources confirmed deleted."
        break
      fi
      sleep 5
    done
    for i in "${!pending_qrs[@]}"; do
      if [[ -n "${pending_qrs[$i]}" ]]; then
        echo "[GUARDRAIL-TEARDOWN] WARNING: ${pending_qrs[$i]} in ${pending_zones[$i]} still present after 120s teardown wait." >&2
      fi
    done
  fi
  exit "$rc"
}
trap cleanup EXIT INT TERM

if [[ "$PARITY_MODE" == "1" ]]; then
  if [[ -z "$OVERLAY_TARBALL" || ! -f "$OVERLAY_TARBALL" ]]; then
    echo "[PREFLIGHT] PARITY_MODE=1 requires OVERLAY_TARBALL containing ernie55_cpu_ref_logits.npz" >&2
    exit 1
  fi
  # Read the full listing first: `tar | grep -q` can SIGPIPE tar under pipefail
  # and falsely reject a valid overlay.
  overlay_listing="$(tar -tzf "$OVERLAY_TARBALL" 2>/dev/null)" || overlay_listing=""
  if ! grep -Eq '^(\./)?ernie55_cpu_ref_logits\.npz$' <<<"$overlay_listing"; then
    echo "[PREFLIGHT] OVERLAY_TARBALL ($OVERLAY_TARBALL) must contain ernie55_cpu_ref_logits.npz at archive root" >&2
    exit 1
  fi
fi

echo "[PREFLIGHT] Verifying zero leftover ernie55 queued resources..."
for z in "${ZONES[@]}"; do
  existing=$(CLOUDSDK_CORE_DISABLE_PROMPTS=1 gcloud compute tpus queued-resources list \
    --project="$PROJECT" --zone="$z" --filter="name~ernie55-" --format="value(name)" 2>/dev/null || true)
  if [[ -n "$existing" ]]; then
    echo "[PREFLIGHT] Found leftover queued resource(s) in $z: $existing" >&2
    exit 1
  fi
done

for z in "${ZONES[@]}"; do
  qr="ernie55-flex2h-${z//-/}-${TS}"
  node="ernie55-node2h-${z//-/}-${TS}"
  FLEX_QRS["$z"]="$qr"
  FLEX_NODES["$z"]="$node"
  echo "[FLEX-2H] Queuing $qr ($node, v6e-8, valid-until=2h, max-run=$MAX_RUN_DURATION) in $z..."
  CLOUDSDK_CORE_DISABLE_PROMPTS=1 gcloud alpha compute tpus queued-resources create "$qr" \
    --project="$PROJECT" \
    --zone="$z" \
    --accelerator-type=v6e-8 \
    --runtime-version=v2-alpha-tpuv6e \
    --node-id="$node" \
    --provisioning-model=flex-start \
    --max-run-duration="$MAX_RUN_DURATION" \
    --valid-until-duration=2h \
    --async
done

WAIT_START=$(date +%s)
round=0
spot_idx=0

while true; do
  now=$(date +%s)
  elapsed_wait=$((now - WAIT_START))
  if (( elapsed_wait >= MAX_WAIT_SEC )); then
    echo "[GUARDRAIL-TIMEOUT] Reached 2h wait cap (${elapsed_wait}s >= ${MAX_WAIT_SEC}s). Exiting cleanly."
    exit 1
  fi
  round=$((round + 1))

  # 1. Poll all active Flex-Start queued resources
  for z in "${ZONES[@]}"; do
    qr="${FLEX_QRS[$z]:-}"
    [[ -z "$qr" ]] && continue
    STATE=$(CLOUDSDK_CORE_DISABLE_PROMPTS=1 gcloud compute tpus queued-resources describe "$qr" \
      --project="$PROJECT" --zone="$z" --format="value(state.state)" 2>/dev/null || echo "UNKNOWN")
    REASON=$(CLOUDSDK_CORE_DISABLE_PROMPTS=1 gcloud compute tpus queued-resources describe "$qr" \
      --project="$PROJECT" --zone="$z" --format="value(state.failedData.error.message)" 2>/dev/null || true)
    echo "[FLEX-2H] Round $round (${elapsed_wait}s/7200s) [$z]: state=$STATE reason=$REASON"
    if [[ "$STATE" == "ACTIVE" ]]; then
      ACTIVE_ZONE="$z"
      ACTIVE_NODE="${FLEX_NODES[$z]}"
      ACTIVE_MODE="FLEX_START"
      ACTIVE_QR="$qr"
      ACTIVE_START=$(date +%s)
      echo "[WINNER] Flex-Start ACTIVE: $ACTIVE_NODE in $ACTIVE_ZONE"
      break 2
    elif [[ "$STATE" == "FAILED" || "$STATE" == "SUSPENDED" ]]; then
      echo "[FLEX-2H] [$z] failed ($REASON); removing from pool."
      CLOUDSDK_CORE_DISABLE_PROMPTS=1 gcloud compute tpus queued-resources delete "$qr" \
        --project="$PROJECT" --zone="$z" --force --async --quiet 2>/dev/null || true
      unset "FLEX_QRS[$z]"
    fi
  done

  if [[ "${#FLEX_QRS[@]}" -eq 0 ]]; then
    echo "[FLEX-2H] All Flex-Start zones failed/exhausted." >&2
    exit 1
  fi

  # 2. Periodic Spot check while waiting
  if (( round % SPOT_CHECK_EVERY_ROUNDS == 1 )); then
    sz="${ZONES[$((spot_idx % ${#ZONES[@]}))]}"
    spot_idx=$((spot_idx + 1))
    sqr="ernie55-spotchk-${sz//-/}-$(date +%s)"
    snode="ernie55-spotnode-${sz//-/}-$(date +%s)"
    CURRENT_SPOT_QR="$sqr"
    CURRENT_SPOT_ZONE="$sz"
    echo "[SPOT-PROBE] Checking Spot v6e-8 in $sz ($sqr)..."
    if CLOUDSDK_CORE_DISABLE_PROMPTS=1 gcloud compute tpus queued-resources create "$sqr" \
      --project="$PROJECT" --zone="$sz" --accelerator-type=v6e-8 \
      --runtime-version=v2-alpha-tpuv6e --node-id="$snode" \
      --spot --valid-until-duration=2m --async 2>/dev/null; then
      for sp in $(seq 1 3); do
        sleep 15
        SSTATE=$(CLOUDSDK_CORE_DISABLE_PROMPTS=1 gcloud compute tpus queued-resources describe "$sqr" \
          --project="$PROJECT" --zone="$sz" --format="value(state.state)" 2>/dev/null || echo "UNKNOWN")
        echo "[SPOT-PROBE] [$sz] check $sp/3: state=$SSTATE"
        if [[ "$SSTATE" == "ACTIVE" ]]; then
          ACTIVE_ZONE="$sz"
          ACTIVE_NODE="$snode"
          ACTIVE_MODE="SPOT"
          ACTIVE_QR="$sqr"
          ACTIVE_START=$(date +%s)
          echo "[WINNER] Spot slot became ACTIVE in $sz! Switching to Spot and cancelling all Flex-Start requests."
          break 2
        elif [[ "$SSTATE" == "FAILED" || "$SSTATE" == "SUSPENDED" ]]; then
          break
        fi
      done
    fi
    # Clean up unsuccessful Spot probe immediately
    CLOUDSDK_CORE_DISABLE_PROMPTS=1 gcloud compute tpus queued-resources delete "$sqr" \
      --project="$PROJECT" --zone="$sz" --force --async --quiet 2>/dev/null || true
    CURRENT_SPOT_QR=""
    CURRENT_SPOT_ZONE=""
  else
    sleep "$POLL_INTERVAL_SEC"
  fi
done

# Cancel all losing Flex-Start requests (and Spot probe if Flex won)
for z in "${ZONES[@]}"; do
  qr="${FLEX_QRS[$z]:-}"
  if [[ -n "$qr" && "$qr" != "$ACTIVE_QR" ]]; then
    echo "[MUTEX] Cancelling losing Flex QR $qr in $z..."
    CLOUDSDK_CORE_DISABLE_PROMPTS=1 gcloud compute tpus queued-resources delete "$qr" \
      --project="$PROJECT" --zone="$z" --force --async --quiet 2>/dev/null || true
    unset "FLEX_QRS[$z]"
  fi
done
if [[ "$ACTIVE_MODE" == "FLEX_START" && -n "$CURRENT_SPOT_QR" ]]; then
  CLOUDSDK_CORE_DISABLE_PROMPTS=1 gcloud compute tpus queued-resources delete "$CURRENT_SPOT_QR" \
    --project="$PROJECT" --zone="$CURRENT_SPOT_ZONE" --force --async --quiet 2>/dev/null || true
  CURRENT_SPOT_QR=""
fi

echo "[SMOKE] Waiting for SSH readiness on $ACTIVE_NODE ($ACTIVE_MODE in $ACTIVE_ZONE)..."
ssh_ready=0
for attempt in $(seq 1 12); do
  if gcloud compute tpus tpu-vm ssh "$ACTIVE_NODE" \
      --project="$PROJECT" --zone="$ACTIVE_ZONE" --strict-host-key-checking=no \
      --command="true" >/dev/null 2>&1; then
    ssh_ready=1
    break
  fi
  echo "[SMOKE] SSH attempt ${attempt}/12 not ready; retrying in 5s..."
  sleep 5
done
if (( ssh_ready == 0 )); then
  echo "[SMOKE] SSH failed to become ready on $ACTIVE_NODE after 60s." >&2
  exit 1
fi

if [[ -n "$OVERLAY_TARBALL" ]]; then
  echo "[SMOKE] Transferring overlay $OVERLAY_TARBALL to $ACTIVE_NODE..."
  if [[ ! -f "$OVERLAY_TARBALL" ]]; then
    echo "[SMOKE] Missing $OVERLAY_TARBALL" >&2
    exit 1
  fi
  CLOUDSDK_CORE_DISABLE_PROMPTS=1 gcloud compute tpus tpu-vm scp \
    "$OVERLAY_TARBALL" "${ACTIVE_NODE}:/tmp/phase3_ungating_overlay.tar.gz" \
    --project="$PROJECT" --zone="$ACTIVE_ZONE" --strict-host-key-checking=no
else
  echo "[SMOKE] No OVERLAY_TARBALL specified; using upstream git clone directly."
fi

echo "[SMOKE] Running v6e-8 smoke routine on $ACTIVE_NODE ($ACTIVE_MODE in $ACTIVE_ZONE, watchdog=${ACTIVE_WATCHDOG_SEC}s)..."
remote_rc=0
printf -v REMOTE_ENV_HEADER 'export PARITY_MODE=%q REPO_URL=%q REPO_BRANCH=%q\n' \
  "${PARITY_MODE:-0}" "$REPO_URL" "$REPO_BRANCH"
timeout "$ACTIVE_WATCHDOG_SEC" gcloud compute tpus tpu-vm ssh "$ACTIVE_NODE" \
  --project="$PROJECT" --zone="$ACTIVE_ZONE" --strict-host-key-checking=no --command="${REMOTE_ENV_HEADER}"'
set -euo pipefail
PY_BIN=""
for cand in /tmp/jax_venv/bin/python python3.12 /opt/conda/bin/python3 /usr/local/bin/python3; do
  if command -v "$cand" >/dev/null 2>&1 && "$cand" -c "import jax, tokenizers, pytest" 2>/dev/null; then
    PY_BIN="$(command -v "$cand")"
    break
  fi
done
if [[ -z "$PY_BIN" ]]; then
  for cand in /tmp/jax_venv/bin/python python3.12 /opt/conda/bin/python3 /usr/local/bin/python3; do
    if command -v "$cand" >/dev/null 2>&1 && "$cand" -c "import jax" 2>/dev/null; then
      PY_BIN="$(command -v "$cand")"
      echo "[SETUP] Installing tokenizers and pytest into $PY_BIN..."
      if command -v uv >/dev/null 2>&1; then
        uv pip install --python "$PY_BIN" -q "tokenizers>=0.20" "pytest>=8.0"
      else
        "$PY_BIN" -m pip install -q "tokenizers>=0.20" "pytest>=8.0"
      fi
      break
    fi
  done
fi
if [[ -z "$PY_BIN" ]]; then
  echo "[SETUP] Provisioning Python 3.12 + jax[tpu]>=0.12.1 + tokenizers + pytest via uv..."
  if curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1 && [[ -x "$HOME/.local/bin/uv" ]]; then
    rm -rf /tmp/jax_venv
    if "$HOME/.local/bin/uv" venv --python 3.12 /tmp/jax_venv && \
       "$HOME/.local/bin/uv" pip install --python /tmp/jax_venv/bin/python -q "jax[tpu]>=0.12.1" "tokenizers>=0.20" "pytest>=8.0" -f https://storage.googleapis.com/jax-releases/libtpu_releases.html; then
      PY_BIN="/tmp/jax_venv/bin/python"
    fi
  fi
fi
if [[ -z "$PY_BIN" ]]; then
  echo "[SETUP] uv Python 3.12 failed; falling back to deadsnakes PPA..."
  rm -rf /tmp/jax_venv
  sudo apt-get update -qq
  sudo apt-get install -y -qq software-properties-common
  sudo add-apt-repository -y ppa:deadsnakes/ppa
  sudo apt-get update -qq
  sudo apt-get install -y -qq python3.12 python3.12-venv
  python3.12 -m venv /tmp/jax_venv
  /tmp/jax_venv/bin/pip install -q "jax[tpu]>=0.12.1" "tokenizers>=0.20" "pytest>=8.0" -f https://storage.googleapis.com/jax-releases/libtpu_releases.html
  PY_BIN="/tmp/jax_venv/bin/python"
fi
"$PY_BIN" --version
"$PY_BIN" -c "import jax, tokenizers, pytest; print(\"jax\", jax.__version__, \"tokenizers\", tokenizers.__version__, \"devices\", len(jax.devices()), jax.devices()[0].device_kind)"
df -h /dev/shm
rm -rf /tmp/ernie55_tpu
git clone --depth 1 --branch "$REPO_BRANCH" "$REPO_URL" /tmp/ernie55_tpu
cd /tmp/ernie55_tpu
if [[ -f /tmp/phase3_ungating_overlay.tar.gz ]]; then
  tar -xzf /tmp/phase3_ungating_overlay.tar.gz -C /tmp/ernie55_tpu
fi
g++ -std=c++17 -O3 -march=native -pthread -Wall -Wextra -Werror -Iinclude tools/ernie55_hf_pull.cpp -o ernie55_hf_pull
./ernie55_hf_pull --out-dir /dev/shm/weights_hlut4 --workers 64
export LIBTPU_INIT_ARGS="--xla_tpu_scoped_vmem_limit_kib=65536"
mkdir -p artifacts
"$PY_BIN" -m pytest -v tests/test_phase3_ungating.py | tee artifacts/test_phase3_ungating.log
if [[ "$PARITY_MODE" == "1" ]]; then
  "$PY_BIN" -u tpu/ernie55_tpu_v6e8_all_hbm.py --weight-root /dev/shm/weights_hlut4 --pallas-parity-check --json-out artifacts/gate_tpu_v6e8_pallas_parity_receipt.json | tee artifacts/pallas_parity_stdout.log
  "$PY_BIN" -u tpu/ernie55_tpu_v6e8_all_hbm.py --weight-root /dev/shm/weights_hlut4 --parity-only --moe-mode bf16 --prompt "Explain ERNIE 5.5 Flash Preview on TPU v6e-8." --max-new-tokens 64 --max-seq 4096 --compare-logits /tmp/ernie55_tpu/ernie55_cpu_ref_logits.npz --dump-logits artifacts/tpu_v6e8_bf16_logits.npz --json-out artifacts/gate_tpu_v6e8_prompt_receipt.json | tee artifacts/prompt_bf16_stdout.log
  "$PY_BIN" -u tpu/ernie55_tpu_v6e8_all_hbm.py --weight-root /dev/shm/weights_hlut4 --parity-only --moe-mode int8 --prompt "Explain ERNIE 5.5 Flash Preview on TPU v6e-8." --max-new-tokens 64 --max-seq 4096 --compare-logits /tmp/ernie55_tpu/ernie55_cpu_ref_logits.npz --dump-logits artifacts/tpu_v6e8_int8_logits.npz --json-out artifacts/gate_tpu_v6e8_prompt_int8_receipt.json | tee artifacts/prompt_int8_stdout.log
else
  "$PY_BIN" -u tools/tpu_pallas_gate0_bench.py --weight-root /dev/shm/weights_hlut4 --json-out artifacts/gate0_tpu_v6e8_pallas_vmem_receipt.json | tee artifacts/gate0_tpu_v6e8_stdout.log
  "$PY_BIN" -u tpu/ernie55_tpu_v6e8_all_hbm.py --weight-root /dev/shm/weights_hlut4 --prefill-m 2048 --decode-steps 32 --json-out artifacts/gate_tpu_v6e8_all_hbm_receipt.json | tee artifacts/all_hbm_stdout.log
  "$PY_BIN" -u tpu/ernie55_tpu_v6e8_all_hbm.py --weight-root /dev/shm/weights_hlut4 --moe-mode bf16 --prompt "Explain ERNIE 5.5 Flash Preview on TPU v6e-8." --max-new-tokens 32 --max-seq 4096 --json-out artifacts/gate_tpu_v6e8_prompt_receipt.json | tee artifacts/prompt_stdout.log
fi
' || remote_rc=$?

echo "[SMOKE] Copying receipt JSONs and logs back (remote_rc=$remote_rc)..."
CLOUDSDK_CORE_DISABLE_PROMPTS=1 gcloud compute tpus tpu-vm scp \
  "${ACTIVE_NODE}:/tmp/ernie55_tpu/artifacts/*" "$OUT_DIR/" \
  --project="$PROJECT" --zone="$ACTIVE_ZONE" --strict-host-key-checking=no || true
if (( remote_rc != 0 )); then
  echo "[SMOKE] Remote smoke routine failed with exit code $remote_rc." >&2
  exit "$remote_rc"
fi
if [[ "$PARITY_MODE" == "1" ]]; then
  for req in gate_tpu_v6e8_pallas_parity_receipt.json gate_tpu_v6e8_prompt_receipt.json gate_tpu_v6e8_prompt_int8_receipt.json; do
    if [[ ! -s "$OUT_DIR/$req" ]]; then
      echo "[SMOKE] Missing or empty $req in $OUT_DIR" >&2
      exit 1
    fi
  done
else
  if [[ ! -s "$OUT_DIR/gate0_tpu_v6e8_pallas_vmem_receipt.json" ]]; then
    echo "[SMOKE] Missing or empty gate0_tpu_v6e8_pallas_vmem_receipt.json in $OUT_DIR" >&2
    exit 1
  fi
  python3 -c '
import json, sys
with open(sys.argv[1], "r", encoding="utf-8") as fh:
    receipt = json.load(fh)
gate = receipt.get("gate", {})
if not gate.get("passed", False):
    raise SystemExit(f"[SMOKE] Gate-0 parity gate failed: {gate}")
' "$OUT_DIR/gate0_tpu_v6e8_pallas_vmem_receipt.json"
  if [[ ! -s "$OUT_DIR/gate_tpu_v6e8_all_hbm_receipt.json" ]]; then
    echo "[SMOKE] Missing or empty gate_tpu_v6e8_all_hbm_receipt.json in $OUT_DIR" >&2
    exit 1
  fi
  if [[ ! -s "$OUT_DIR/gate_tpu_v6e8_prompt_receipt.json" ]]; then
    echo "[SMOKE] Missing or empty gate_tpu_v6e8_prompt_receipt.json in $OUT_DIR" >&2
    exit 1
  fi
fi

echo "[SMOKE] Completed successfully ($ACTIVE_MODE in $ACTIVE_ZONE)."
