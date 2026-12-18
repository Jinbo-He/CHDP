#!/bin/bash
set -euo pipefail

CURRENT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
LOG_DIR="${CURRENT_DIR}/log"
LOG_INFO_FILE="${LOG_DIR}/loginfo.txt"

mkdir -p "${LOG_DIR}"
: > "${LOG_INFO_FILE}"

# Uncomment the experiments you want to launch in detached screen sessions.
# Per-environment optimal defaults (N, eta, latent_dis, step2_dis_noise, linear_decay_step)
# are configured in harl/configs/algos_cfgs/chdp.yaml and harl/configs/envs_cfgs/*.yaml.
EXPERIMENTS=(
    "--env hard_move --act_dim 8 --exp_name hard_move_8"
    # "--env hard_move --act_dim 4 --exp_name hard_move_4"
    # "--env hard_move --act_dim 6 --exp_name hard_move_6"
    # "--env hard_move --act_dim 10 --exp_name hard_move_10"
    # "--env hard_goal --exp_name hard_goal"
    # "--env goal --exp_name goal"
    # "--env platform --exp_name platform"
    # "--env simple_catch --exp_name simple_catch"
)

for args in "${EXPERIMENTS[@]}"; do
    timestamp="$(date +%m%d_%H%M)"
    hash="$(printf '%s' "${args}" | md5sum | awk '{print substr($1, 1, 6)}')"
    session_name="chdp_${timestamp}_${hash}"
    log_file="${LOG_DIR}/${session_name}.txt"

    screen -dmS "${session_name}" bash -c \
        "${PYTHON_BIN} -u \"${CURRENT_DIR}/examples/train.py\" ${args} 2>&1 | stdbuf -oL tee \"${log_file}\""

    echo "Started session: ${session_name} | args: ${args} | log: ${log_file}" | tee -a "${LOG_INFO_FILE}"
    sleep 0.5
done
