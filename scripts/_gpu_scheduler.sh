#!/bin/bash
# Shared GPU scheduler for training scripts.
# Source this file, then call:
#   init_scheduler [--parallel]   -- set up parallel/sequential mode
#   run_job "desc" <cmd>          -- schedule a job (waits if parallel mode full)
#   wait_all                      -- wait for all background jobs
#
# In parallel mode, jobs are dispatched to free GPUs (one job per GPU).
# In sequential mode, jobs run one at a time on whatever GPU cfg specifies.

PARALLEL=false
NUM_GPUS=1
PIDS=()
GPU_OF_PID=()
DESC_OF_PID=()
FAILED_JOBS=()

GPU_LIST=()

init_scheduler() {
    [ "$1" = "--parallel" ] && PARALLEL=true
    # An outer CUDA_VISIBLE_DEVICES defines the GPU pool (`nvidia-smi -L`
    # ignores it); run_job re-exports the variable per job.
    if [ -n "$CUDA_VISIBLE_DEVICES" ]; then
        IFS=',' read -r -a GPU_LIST <<< "$CUDA_VISIBLE_DEVICES"
    else
        mapfile -t GPU_LIST < <(nvidia-smi -L 2>/dev/null | sed -n 's/^GPU \([0-9]*\).*/\1/p')
    fi
    [ ${#GPU_LIST[@]} -eq 0 ] && GPU_LIST=(0)
    NUM_GPUS=${#GPU_LIST[@]}
    $PARALLEL && echo "Parallel mode: $NUM_GPUS GPUs (${GPU_LIST[*]})" || echo "Sequential mode"
}

_reap() {
    # Collect one finished pid (array index $1), recording a nonzero exit.
    local i="$1" st=0
    wait "${PIDS[$i]}" || st=$?
    if [ "$st" -ne 0 ]; then
        echo "[FAILED exit=$st] ${DESC_OF_PID[$i]}" >&2
        FAILED_JOBS+=("${DESC_OF_PID[$i]} (exit=$st)")
    fi
    unset 'PIDS[$i]'
    unset 'GPU_OF_PID[$i]'
    unset 'DESC_OF_PID[$i]'
    PIDS=("${PIDS[@]}")
    GPU_OF_PID=("${GPU_OF_PID[@]}")
    DESC_OF_PID=("${DESC_OF_PID[@]}")
}

_wait_for_gpu() {
    while [ ${#PIDS[@]} -ge "$NUM_GPUS" ]; do
        for i in "${!PIDS[@]}"; do
            if ! kill -0 "${PIDS[$i]}" 2>/dev/null; then
                _reap "$i"
                return
            fi
        done
        sleep 5
    done
}

_get_free_gpu() {
    for g in $(seq 0 $((NUM_GPUS - 1))); do
        local in_use=0
        for used_g in "${GPU_OF_PID[@]}"; do
            [ "$g" -eq "$used_g" ] && in_use=1 && break
        done
        [ "$in_use" -eq 0 ] && echo "$g" && return
    done
    echo 0
}

run_job() {
    local desc="$1"
    shift
    if $PARALLEL; then
        _wait_for_gpu
        local slot dev
        slot=$(_get_free_gpu)
        dev=${GPU_LIST[$slot]}
        echo "[GPU $dev] $desc"
        CUDA_VISIBLE_DEVICES="$dev" "$@" &
        PIDS+=($!)
        GPU_OF_PID+=("$slot")  # slot index; _get_free_gpu compares slots
        DESC_OF_PID+=("$desc")
    else
        echo ">>> $desc"
        "$@"
    fi
}

wait_all() {
    # Returns nonzero when any job of the batch failed, so a caller's `set -e`
    # stops at the phase boundary.
    local i st
    for i in "${!PIDS[@]}"; do
        st=0
        wait "${PIDS[$i]}" || st=$?
        if [ "$st" -ne 0 ]; then
            echo "[FAILED exit=$st] ${DESC_OF_PID[$i]}" >&2
            FAILED_JOBS+=("${DESC_OF_PID[$i]} (exit=$st)")
        fi
    done
    PIDS=()
    GPU_OF_PID=()
    DESC_OF_PID=()
    if [ ${#FAILED_JOBS[@]} -gt 0 ]; then
        echo "${#FAILED_JOBS[@]} job(s) failed:" >&2
        printf '  %s\n' "${FAILED_JOBS[@]}" >&2
        FAILED_JOBS=()
        return 1
    fi
}
