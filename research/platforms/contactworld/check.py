import sys,platform
assert sys.version_info[:3]==(3,8,18) and platform.machine()=='x86_64'
import eval_planner
from isaacgym import gymapi, gymtorch
import torch, numpy as np, zarr, cv2, imageio, imageio_ffmpeg, warp, pysdf, av
from isaacgymenvs.tasks.tacsl.tacsl_task_peg import TacSLTaskPeg
assert hasattr(gymapi.Gym,'acquire_sdf_view_tensor') and hasattr(gymapi.Gym,'refresh_sdf_view_tensor')
assert torch.version.cuda=='11.8' and torch.__version__=='2.2.0+cu118'
x=np.arange(12)
zarr.save('/tmp/round.zarr',x)
assert np.array_equal(zarr.load('/tmp/round.zarr'),x)
assert av.codec.Codec('libx264','w')
print('CW offline checks passed',torch.__version__,np.__version__,imageio_ffmpeg.get_ffmpeg_version())
