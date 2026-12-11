#!/bin/bash
# JW01 Stage A instance setup (Linux, Thunder A6000). Everything under /home/ubuntu/jw. No credentials are used or uploaded.
set -x; cd /home/ubuntu; mkdir -p jw/dl jw/data jw/logs; cd jw
COMMIT=13cf1d9c7e476f53c17714d2e0f1dc239a883ce0
( [ -d repo ] || git clone -q https://github.com/facebookresearch/jepa-wms repo ) && git -C repo checkout -q $COMMIT && git -C repo rev-parse HEAD > upstream_commit.txt
# downloads in parallel with the install
( curl -sL -o dl/jepa_wm_pusht.pth.tar https://huggingface.co/facebook/jepa-wms/resolve/main/jepa_wm_pusht.pth.tar; curl -sL -o dl/dino_wm_pusht.pth.tar https://huggingface.co/facebook/jepa-wms/resolve/main/dino_wm_pusht.pth.tar; echo CKPT_DONE ) > dl_ckpt.log 2>&1 &
( curl -sL -o dl/pusht_noise.zip https://osf.io/download/k2d8w/ && cd data && unzip -q ../dl/pusht_noise.zip && rm ../dl/pusht_noise.zip; echo DATA_DONE ) > dl_data.log 2>&1 &
pip install -q uv 2>&1 | tail -1; export PATH=$PATH:$HOME/.local/bin
uv venv --python 3.10 venv && uv pip install --python venv/bin/python -q torch torchvision timm einops "numpy<2" pandas h5py scipy scikit-image opencv-python-headless pillow tqdm omegaconf hydra-core ruamel.yaml submitit nevergrad "gym==0.23.1" "pymunk==6.8.0" shapely pygame matplotlib termcolor lpips datasets imageio tensordict torchrl wandb clusterscope mediapy moviepy seaborn decord pyyaml 2>&1 | tail -3
venv/bin/python -c "import torch;print('torch',torch.__version__,torch.cuda.is_available())"
venv/bin/pip freeze > pip_freeze.txt 2>/dev/null || uv pip freeze --python venv/bin/python > pip_freeze.txt
wait
sha256sum dl/*.tar > hashes_ckpt.txt; echo SETUP_DONE
