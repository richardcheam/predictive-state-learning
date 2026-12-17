set -euo pipefail
export TAR_OPTIONS=--no-same-owner
cd /workspace
sha256sum -c inputs.sha256
mkdir -p /tmp/cw/thirdparty
cd /tmp/cw
tar xzf /workspace/cw-verified.tgz --strip-components=1
for d in manifeel manifeel-isaacgymenvs; do
 mkdir -p thirdparty/$d
 tar xzf /workspace/$d.tgz -C thirdparty/$d --strip-components=1
done
tar xzf /workspace/tacsl.part -C thirdparty
tar xf /workspace/industreal.tar -C thirdparty/manifeel-isaacgymenvs/assets
BACKUP=false bash scripts/manifeel_codepatch/replace_code.sh >/tmp/patch.log
export PYTHONPATH=$PWD
export TORCH_EXTENSIONS_DIR=/tmp/extensions
cd /tmp/cw
lib=thirdparty/IsaacGym_Preview_TacSL_Package/isaacgym/python/isaacgym/_bindings/linux-x86_64
ldd "$lib/gym_38.so" | tee /tmp/libs
if grep 'not found' /tmp/libs; then exit 1; fi
python -u /workspace/check.py
