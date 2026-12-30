import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from skimage.measure import marching_cubes
from noise import value3, smoothstep

ROOT = pathlib.Path(__file__).resolve().parent.parent


def vec(*a):
    return np.array(a, dtype=np.float32)


def unit(v):
    return v / np.linalg.norm(v)


def capsule(p, a, b, ra, rb):
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    ab = b - a
    t = np.clip(((p - a) @ ab) / (ab @ ab), 0, 1)
    return np.linalg.norm(p - a - t[..., None] * ab, axis=-1) - (ra + (rb - ra) * t)


def tapered(p, a, b, ra, rb):
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    length = np.linalg.norm(b - a)
    d = (b - a) / length
    t = (p - a) @ d
    radial = np.linalg.norm(p - a - t[..., None] * d, axis=-1)
    return radial - (ra + (rb - ra) * np.clip(t / length, 0, 1)), t, length


def block(p, c, half, r):
    q = np.abs(p - np.asarray(c, np.float32)) - (np.asarray(half, np.float32) - r)
    return np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(-1), 0) - r


def blend(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)


def mesh(field, lo, hi, voxel):
    axes = [np.arange(l, h, voxel, dtype=np.float32) for l, h in zip(lo, hi)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1)
    v, f, _, _ = marching_cubes(field(grid), 0.0, spacing=(voxel,) * 3)
    return (v + np.asarray(lo)).astype(np.float32), f[:, ::-1].astype(np.int32)


def folds(p, freq, seed, stretch=(1, 1, 1)):
    q = p * np.asarray(stretch, np.float32) * freq
    bend = np.stack([value3(q * 0.5 + 9, seed + 1), value3(q * 0.5 + 31, seed + 2), value3(q * 0.5 + 57, seed + 3)], -1)
    return 1 - np.abs(value3(q + bend * 0.9, seed)) * 2


def glove(p, thumb):
    p = p * vec(1, -thumb, 1)
    hand = block(p, (0.004, 0, 0.004), (0.054, 0.047, 0.027), 0.024)
    hand = blend(hand, capsule(p, (-0.045, 0, 0), (0.0, 0, 0.004), 0.037, 0.038), 0.02)
    fingers = None
    for i, side in enumerate((-0.0365, -0.0125, 0.0125, 0.0360)):
        reach = (0.0, 0.006, 0.003, -0.006)[i]
        size = (0.0150, 0.0155, 0.0150, 0.0138)[i]
        joints = [(0.040, side, 0.010), (0.079 + reach, side * 1.03, 0.004), (0.087 + reach, side, -0.036), (0.052 + reach, side * 0.96, -0.058)]
        one = None
        for k in range(3):
            seg = capsule(p, joints[k], joints[k + 1], size * (1.06 - 0.05 * k), size * (1.0 - 0.05 * k))
            one = seg if one is None else blend(one, seg, 0.006)
        fingers = one if fingers is None else blend(fingers, one, 0.0022)
    hand = blend(hand, fingers, 0.011)
    grip = blend(capsule(p, (-0.022, -0.036, -0.008), (0.022, -0.060, -0.030), 0.021, 0.0175),
                 capsule(p, (0.022, -0.060, -0.030), (0.064, -0.046, -0.054), 0.0170, 0.0150), 0.006)
    hand = blend(hand, grip, 0.012)
    back = smoothstep(-0.005, 0.02, p[..., 2])
    ribs = np.abs(((p[..., 0] + 0.03) / 0.017) % 1 - 0.5) * 2
    pad = back * smoothstep(-0.045, -0.03, p[..., 0]) * smoothstep(0.036, 0.022, p[..., 0]) * smoothstep(0.042, 0.034, np.abs(p[..., 1]))
    hand -= pad * (0.0045 - 0.0035 * smoothstep(0.75, 1.0, ribs))
    cuff, t, length = tapered(p, (-0.040, 0, 0), (-0.150, 0, 0.004), 0.040, 0.062)
    cuff = np.maximum(cuff, np.maximum(-t, t - length))
    hand = blend(hand, cuff, 0.014)
    strap = np.exp(-(((p[..., 0] + 0.060) / 0.008) ** 2))
    hand += strap * 0.0035
    hand -= folds(p, 48, 3, (1.4, 0.7, 1.0)) * 0.0014 + folds(p, 105, 8) * 0.0006
    return hand


def sleeve(p, a, b, ra, rb, seed, baffle=0.062, puff=0.013):
    d, t, length = tapered(p, a, b, ra, rb)
    phase = (t / baffle) % 1
    seam = np.sqrt(np.clip(1 - (2 * phase - 1) ** 2, 0, 1))
    d = d - puff * seam
    d -= folds(p, 30, seed) * 0.0060 * (0.5 + 0.5 * (1 - seam)) + folds(p, 75, seed + 5) * 0.0026
    return np.maximum(d, np.maximum(-t, t - length))


def arm(p, seed):
    x = -p[..., 0]
    radial = np.hypot(p[..., 1], p[..., 2])
    size = np.interp(x, [0.10, 0.125, 0.30, 0.42, 0.55, 0.80], [0.047, 0.050, 0.058, 0.066, 0.072, 0.084]).astype(np.float32)
    phase = ((x - 0.128) / 0.056) % 1
    seam = np.sqrt(np.clip(1 - (2 * phase - 1) ** 2, 0, 1))
    pinch = 1 - smoothstep(0.0, 0.55, seam)
    around = np.arctan2(p[..., 2], p[..., 1])
    ring = np.stack([x * 9, np.cos(around) * 4.2, np.sin(around) * 4.2], -1)
    gathers = np.abs(value3(ring * (1.0, 2.3, 2.3) + seed, seed))
    crumple = folds(p, 24, seed + 9, (1.3, 0.9, 0.9))
    joint = np.exp(-(((x - 0.42) / 0.075) ** 2))
    d = radial - size - 0.010 * seam * smoothstep(0.125, 0.17, x)
    d += pinch * gathers * 0.0050 - crumple * (0.0052 + 0.0050 * joint) - folds(p, 66, seed + 5) * 0.0019
    cuff = np.exp(-(((x - 0.117) / 0.007) ** 2))
    d -= cuff * 0.0022
    return np.maximum(d, np.maximum(0.102 - x, np.linalg.norm(p - vec(-0.74, 0, 0), axis=-1) * (x > 0.74) - 0.090 * (x > 0.74)))


def boot(p):
    foot = block(p, (0, 0.075, 0.062), (0.050, 0.150, 0.046), 0.043)
    toe = capsule(p, (0, 0.165, 0.050), (0, 0.180, 0.050), 0.050, 0.046)
    foot = blend(foot, toe, 0.03)
    ankle = blend(capsule(p, (0, 0.0, 0.10), (0, -0.015, 0.20), 0.062, 0.066), capsule(p, (0, -0.015, 0.20), (0, -0.01, 0.36), 0.068, 0.078), 0.03)
    foot = blend(foot, ankle, 0.075)
    foot = np.maximum(foot, 0.018 - p[..., 2])
    foot -= folds(p, 24, 21, (0.7, 1.0, 1.7)) * 0.0050 * smoothstep(0.08, 0.16, p[..., 2]) + folds(p, 70, 25) * 0.0010
    zipper = np.exp(-((p[..., 0] / 0.006) ** 2)) * smoothstep(0.10, 0.13, p[..., 2])
    foot -= zipper * 0.0035
    rand = np.exp(-(((p[..., 2] - 0.066) / 0.003) ** 2))
    return foot + rand * 0.0018


def sole(p):
    body = block(p, (0, 0.078, 0.020), (0.053, 0.158, 0.020), 0.010)
    nose = np.maximum(np.hypot(p[..., 0], p[..., 1] - 0.182) - 0.053, np.abs(p[..., 2] - 0.020) - 0.018)
    return np.minimum(np.maximum(body, p[..., 1] - 0.19), nose)


def crampon(p):
    bar = lambda a, b, w: block_between(p, a, b, w, 0.0035)
    parts = []
    for s in (-1, 1):
        rail = [(0.040 * s, -0.070, 0.004), (0.046 * s, 0.02, 0.004), (0.058 * s, 0.10, 0.006), (0.056 * s, 0.170, 0.006), (0.026 * s, 0.232, 0.006)]
        for a, b in zip(rail, rail[1:]):
            parts.append(bar(a, b, 0.009))
        parts.append(spike(p, (0.026 * s, 0.215, 0.004), (0.027 * s, 0.292, -0.020), 0.0085))
        for x, y in ((0.058, 0.165), (0.060, 0.105), (0.046, 0.02), (0.041, -0.060)):
            parts.append(spike(p, (x * s, y, 0.008), (x * s * 1.12, y, -0.036), 0.009))
            parts.append(block_between(p, (x * s, y, 0.0), (x * s * 1.02, y, 0.034), 0.008, 0.0028))
    parts.append(bar((-0.052, 0.165, 0.006), (0.052, 0.165, 0.006), 0.009))
    parts.append(bar((-0.046, 0.03, 0.006), (0.046, 0.03, 0.006), 0.009))
    bail = [(0.057, 0.165, 0.030), (0.050, 0.205, 0.046), (0.022, 0.236, 0.050), (-0.022, 0.236, 0.050), (-0.050, 0.205, 0.046), (-0.057, 0.165, 0.030)]
    for a, b in zip(bail, bail[1:]):
        parts.append(capsule(p, a, b, 0.0034, 0.0034))
    return np.minimum.reduce(parts)


def block_between(p, a, b, w, t):
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    d = unit(b - a)
    side = np.cross(d, vec(0, 0, 1) if abs(d[2]) < 0.9 else vec(1, 0, 0))
    side = unit(side)
    up = np.cross(side, d)
    q = p - (a + b) / 2
    e = np.stack([np.abs(q @ d) - np.linalg.norm(b - a) / 2, np.abs(q @ side) - w, np.abs(q @ up) - t], -1)
    return np.linalg.norm(np.maximum(e, 0), axis=-1) + np.minimum(e.max(-1), 0) - 0.0008


def spike(p, a, b, w):
    return capsule(p, a, b, w * 0.75, 0.0012)


def straps(p):
    shell = np.abs(boot(p) - 0.0028) - 0.0016
    band = lambda c, tilt: np.abs((p[..., 1] - c) * np.cos(tilt) + (p[..., 2] - 0.10) * np.sin(tilt)) - 0.0095
    over = np.maximum(shell, np.minimum(band(0.075, 0.55), band(0.0, -0.75)))
    return np.maximum(over, 0.034 - p[..., 2])


def axe_head(p):
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    curve = -0.55 * np.maximum(y, 0) ** 2 / 0.19
    height = 0.0135 - 0.040 * np.maximum(y - 0.02, 0) + 0.0
    pick = np.maximum(np.abs(z - curve) - height * (1 - smoothstep(0.12, 0.185, y) * 0.75), np.maximum(-y, y - 0.185))
    teeth = 0.004 * np.abs(((y / 0.011) % 1) - 0.5) * 2 * smoothstep(0.08, 0.10, y) * (z < curve)
    pick = np.maximum(pick + teeth, np.abs(x) - 0.0036)
    spread = 0.010 + 0.020 * smoothstep(-0.03, -0.10, y)
    adze = np.maximum(np.maximum(np.abs(x) - spread, np.abs(z + 0.30 * np.maximum(-y, 0) ** 1.3) - 0.0036), np.maximum(y, -y - 0.105))
    neck = block(p, (0, 0, -0.03), (0.0125, 0.018, 0.045), 0.005)
    return np.minimum(np.minimum(pick, adze), neck)




PARTS = {
    "glove_right": (lambda p: glove(p, 1), (-0.17, -0.10, -0.10), (0.13, 0.10, 0.09), 0.0014),
    "glove_left": (lambda p: glove(p, -1), (-0.17, -0.10, -0.10), (0.13, 0.10, 0.09), 0.0014),
    "sleeve_right": (lambda p: sleeve(p, (-0.115, 0, 0), (-0.42, 0, 0.0), 0.046, 0.058, 40, 0.048, 0.009), (-0.45, -0.12, -0.12), (-0.10, 0.12, 0.12), 0.0022),
    "sleeve_left": (lambda p: sleeve(p, (-0.115, 0, 0), (-0.42, 0, 0.0), 0.046, 0.058, 60, 0.048, 0.009), (-0.45, -0.12, -0.12), (-0.10, 0.12, 0.12), 0.0022),
    "arm_right": (lambda p: arm(p, 140), (-0.84, -0.115, -0.115), (-0.095, 0.115, 0.115), 0.0021),
    "arm_left": (lambda p: arm(p, 170), (-0.84, -0.115, -0.115), (-0.095, 0.115, 0.115), 0.0021),
    "boot": (boot, (-0.10, -0.12, 0.0), (0.10, 0.25, 0.42), 0.0022),
    "sole": (sole, (-0.07, -0.10, -0.01), (0.07, 0.25, 0.05), 0.0018),
    "crampon": (crampon, (-0.08, -0.09, -0.045), (0.08, 0.30, 0.06), 0.0012),
    "straps": (straps, (-0.09, -0.12, 0.02), (0.09, 0.20, 0.24), 0.0016),
    "axe_head": (axe_head, (-0.035, -0.11, -0.08), (0.035, 0.19, 0.03), 0.0011),
    "shin": (lambda p: sleeve(p, (0, 0, 0), (0, 0, 0.32), 0.082, 0.092, 80, 0.075, 0.015), (-0.13, -0.13, -0.01), (0.13, 0.13, 0.33), 0.0026),
    "thigh": (lambda p: sleeve(p, (0, 0, 0), (0, 0, 0.44), 0.092, 0.110, 95, 0.080, 0.018), (-0.16, -0.16, -0.01), (0.16, 0.16, 0.45), 0.003),
    "knee": (lambda p: np.linalg.norm(p, axis=-1) - 0.108 - folds(p, 24, 120) * 0.006 - folds(p, 60, 121) * 0.0015, (-0.14, -0.14, -0.14), (0.14, 0.14, 0.14), 0.0026),
}


def work(name):
    v, f = mesh(*PARTS[name])
    np.savez(ROOT / f"work/gear_{name}.npz", v=v, f=f)
    return name, len(v), v.min(0).round(3).tolist(), v.max(0).round(3).tolist()


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        for line in pool.map(work, sys.argv[1:] or PARTS):
            print(*line)
