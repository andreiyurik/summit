import pathlib
import numpy as np
import OpenEXR

TABLE = np.load(pathlib.Path(__file__).resolve().parent.parent / "work/tone.npy")
LOW, HIGH = -12.0, 7.0


def load(path):
    channels = OpenEXR.File(str(path)).parts[0].channels, OpenEXR.File(str(path)).parts
    color = depth = None
    for part in channels[1]:
        for name, ch in part.channels.items():
            if "Combined" in name:
                color = ch.pixels[..., :3]
            if "Depth" in name:
                depth = ch.pixels
    return np.nan_to_num(color.astype(np.float32)), np.minimum(np.nan_to_num(depth.astype(np.float32), posinf=1e6), 1e6)


def agx(rgb):
    n = TABLE.shape[0]
    at = np.clip((np.log2(np.maximum(rgb, 2.0**LOW)) - LOW) / (HIGH - LOW) * (n - 1), 0, n - 1.001).astype(np.float32)
    base = at.astype(np.int32)
    part = at - base
    out = np.zeros_like(at)
    for i in (0, 1):
        for j in (0, 1):
            for k in (0, 1):
                w = (part[..., 0] if i else 1 - part[..., 0]) * (part[..., 1] if j else 1 - part[..., 1]) * (part[..., 2] if k else 1 - part[..., 2])
                out += TABLE[base[..., 0] + i, base[..., 1] + j, base[..., 2] + k] * w[..., None]
    return np.clip(out, 0, 1)
