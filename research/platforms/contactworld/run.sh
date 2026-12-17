#!/bin/bash
set -euo pipefail
export TAR_OPTIONS=--no-same-owner
export LD_LIBRARY_PATH="/opt/driver:$LD_LIBRARY_PATH"
export VK_ICD_FILENAMES=/tmp/nvidia.json
echo '{"file_format_version":"1.0.0","ICD":{"library_path":"/opt/driver/libEGL_nvidia.so.0","api_version":"1.3.0"}}' > "$VK_ICD_FILENAMES"
test -e /opt/driver/libEGL_nvidia.so.0
/opt/nvidia-bin/nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv
LD_DEBUG=libs vulkaninfo 2>/out/loader.log > /out/vulkan.txt
grep -E 'deviceName\s*=.*NVIDIA L4' /out/vulkan.txt
uuid=$(/opt/nvidia-bin/nvidia-smi --query-gpu=uuid --format=csv,noheader | sed 's/^GPU-//;s/-//g')
test -n "$uuid"
sed 's/-//g' /out/vulkan.txt | grep -iE "deviceUUID.*$uuid"
mkdir -p /tmp/cw/thirdparty
cd /tmp/cw
tar xzf /inputs/cw-verified.tgz --strip-components=1
for d in manifeel manifeel-isaacgymenvs; do
    mkdir -p thirdparty/$d
    tar xzf /inputs/$d.tgz -C thirdparty/$d --strip-components=1
done
tar xzf /inputs/tacsl.part -C thirdparty
tar xf /inputs/industreal.tar -C thirdparty/manifeel-isaacgymenvs/assets
BACKUP=false bash scripts/manifeel_codepatch/replace_code.sh >/out/overlay.log
export PYTHONPATH=$PWD TORCH_EXTENSIONS_DIR=/tmp/extensions
exec python -u /code/peg.py "$1"
