#!/bin/bash
# Called inside a network-isolated, single-device runtime with mounted private inputs.
set -euo pipefail
export OMNI_KIT_ALLOW_ROOT=1
export PATH="/opt/nvidia-bin:$PATH"
ln -sfn /opt/nvidia-bin/nvidia-smi /usr/bin/nvidia-smi
export LD_LIBRARY_PATH="/opt/driver:${LD_LIBRARY_PATH:-}"
export VK_ICD_FILENAMES=/tmp/nvidia.json ACCEPT_EULA=Y PRIVACY_CONSENT=N
printf '%s\n' '{"file_format_version":"1.0.0","ICD":{"library_path":"/opt/driver/libEGL_nvidia.so.0","api_version":"1.3.0"}}' >"$VK_ICD_FILENAMES"
export OPENPI_DATA_HOME=/tmp/openpi-cache UV_OFFLINE=1 HF_HUB_OFFLINE=1 USE_RELATIVE_MODE=False
# OpenPI chmods the cache during bootstrap. Keep the staged input read-only.
mkdir -p "$OPENPI_DATA_HOME/big_vision"
install -m 0644 /inputs/cache/big_vision/paligemma_tokenizer.model \
  "$OPENPI_DATA_HOME/big_vision/paligemma_tokenizer.model"
export XLA_PYTHON_CLIENT_MEM_FRACTION=.40 CUDA_VISIBLE_DEVICES=0
export HDF5_TRAJ_SOURCE_DIR=/tmp/empty
mkdir -p "$HDF5_TRAJ_SOURCE_DIR"
unset HDF5_TRAJ_SOURCE_PATH TACMANIP_HDF5_FOLDER TACMANIP_HDF5_FOLDER_PATH
cd /opt/Taco
ln -sfn /inputs/assets/benchmarks/datasets/realworld/USD assets/USD
ln -sfn /inputs/assets/benchmarks/datasets/realworld/USD_aug assets/USD_aug
for dir in Sensors/Xense/calibs Scenes/RealArmless Robots/xarm_umi; do
  path=source/tac_manip/tac_manip/assets/data/$dir
  mkdir -p "$(dirname "$path")"
  if [[ -L "$path" ]]; then unlink "$path"; fi
  test ! -e "$path"
  ln -s "/inputs/assets/$path" "$path"
done
M=pi05_lora_tacfield_pick_and_place_sim_replay_4x4
ckpt=/inputs/model/checkpoints/$M/$M/29999
test -s "$ckpt/params/_METADATA"
client=benchmarks/openpi/sim/openpi_inference_client.py
observed=benchmarks/openpi/sim/observed.py
if [[ ${2:-} == qualify ]]; then
  observed=benchmarks/openpi/sim/qualified.py
  export TACO_NONSTEPPING=1
fi
[[ -f "$observed" ]] || python /code/recorder.py "$client" "$observed"
export PYTHONPATH=/code
case "$1" in
preflight)
  /opt/nvidia-bin/nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv >/out/device.csv
  grep -q 'RTX PRO 6000' /out/device.csv
  vulkaninfo > /out/vulkan.txt
  grep -E 'deviceName\s*=.*NVIDIA RTX PRO 6000' /out/vulkan.txt
  grep -q VK_KHR_ray_tracing_pipeline /out/vulkan.txt
  timeout 240 isaacsim isaacsim.exp.compatibility_check --/app/quitAfter=10 --no-window > /out/compatibility.log 2>&1
  python /code/taco_preflight.py /out/compatibility.log
  cp /opt/{packages.tsv,t2.lock,sim.lock} /out/
  python -c 'import torch; assert torch.cuda.is_available(); x=torch.eye(2,device="cuda"); print(torch.linalg.solve(x,x)); print(torch.cuda.get_device_capability())'
  cd /opt/T2-VLA
  .venv/bin/python -c 'import jax; assert jax.default_backend()=="gpu"; print(jax.devices()); print(jax.numpy.eye(2).block_until_ready())'
  bash /code/guest.sh 0 qualify
  bash /code/guest.sh 1 qualify
  ;;
0|1)
  id=$1
  if [[ ${2:-} == qualify ]]; then
    export TACO_NONSTEPPING=1
    export TACO_CAPTURE=/out/task-$id/events
    evidence="/out/task-$id"
    mkdir -p "$TACO_CAPTURE"
  else
    evidence=/out
    export TACO_CAPTURE=/out/events
    mkdir "$TACO_CAPTURE"
  fi
  export TACO_EXPECTED_PROMPT=$(python -c 'import json,sys; print(json.load(open("benchmarks/datasets/realworld/config/pick_and_place.json"))["tasks"][int(sys.argv[1])]["language_instruction"])' "$id")
  test -n "$TACO_EXPECTED_PROMPT"
  /opt/nvidia-bin/nvidia-smi --query-gpu=timestamp,uuid,memory.used,utilization.gpu --format=csv -l 2 >/out/gpu.csv &
  monitor=$!
  cd /opt/T2-VLA
  .venv/bin/python -u scripts/serve_policy.py --port 8000 policy:checkpoint --policy.config="$M" --policy.dir="$ckpt" >"${evidence}/policy.log" 2>&1 &
  server=$!
  trap 'kill "$monitor" "$server" 2>/dev/null || true' EXIT
  for i in {1..300}; do
    kill -0 "$server"
    if (echo >/dev/tcp/127.0.0.1/8000) 2>/dev/null; then break; fi
    sleep 1
  done
  test "$i" -lt 300
  cd /opt/Taco
  python -u "$observed" --server-host 127.0.0.1 --server-port 8000 \
    --task-domain realworld --task-suite pick_and_place --task-id "$id" --control-mode hybrid_tactile \
    --force-alignment auto --hdf5-folder "$HDF5_TRAJ_SOURCE_DIR" --num-envs 1 --num-total-experiments 1 \
    --seed 11 --inference-mode async --max-inference-steps 30 --replan-steps 10 --num-success-steps 8 \
    --debug-mode 6 --debug-run-dir /out/debug --eval-result-path /out/result.json
  [[ ${TACO_NONSTEPPING:-} != 1 ]] || exit 0
  python /code/audit.py /out/events benchmarks/datasets/realworld/config/pick_and_place.json "$id" >/out/measured.csv
  ;;
*) exit 2;;
esac
