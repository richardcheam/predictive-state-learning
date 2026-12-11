# local macOS engineering shim for decord (no arm64 wheel): minimal VideoReader over OpenCV, THWC RGB frames (torch tensor when bridge is "torch")
import cv2, numpy as np, torch
_bridge = {"b": "native"}
class bridge:
    @staticmethod
    def set_bridge(name): _bridge["b"] = name
def cpu(*a): return None
def gpu(*a): return None
class _Batch:
    def __init__(self, a): self.a = a
class VideoReader:
    def __init__(self, path, num_threads=1, **k):
        cap = cv2.VideoCapture(path); fr = []
        while True:
            ok, f = cap.read()
            if not ok: break
            fr.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        cap.release(); assert fr, path; self.fr = np.stack(fr)
    def __len__(self): return len(self.fr)
    def get_batch(self, idx):
        a = self.fr[np.asarray(list(idx))]
        return torch.from_numpy(a) if _bridge["b"] == "torch" else _Batch(a)
