import pathlib
import sys
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from scipy.ndimage import map_coordinates
from noise import perlin2, smoothstep
from ridge import crest, offset, path, ridge

ROOT = pathlib.Path(__file__).resolve().parent.parent
UP = "up" in sys.argv
PEAK = (27.0, 122.7)
ARC = (-80, 135) if UP else (-82, 82)
STAND = (0.0, -340.0)
CLOUD_TOP = 6420.0


def rays(quality):
    view = np.radians(np.linspace(*ARC, int(1700 * quality)))
    rest = np.radians(np.linspace(ARC[1], ARC[0] + 360, int(260 * quality))[1:-1])
    angle = np.concatenate([view, rest])
    radius = np.geomspace(0.10, 44000, int(2600 * quality))
    return angle, radius


def quads(rows, cols):
    i = np.arange((rows - 1) * cols).reshape(rows - 1, cols)
    j = np.roll(i, -1, axis=1)
    return np.stack([i, j, j + cols, i + cols], -1).reshape(-1, 4).astype(np.int32)


class Mountain:
    def __init__(self):
        data = np.load(ROOT / "work/terrain.npz")
        self.z, self.x, self.y = data["z"], data["x"], data["y"]
        near = [(self.dem_world(np.array([STAND[0] + d]), np.array([STAND[1] + d * 0.87]))[0], d) for d in np.arange(-60, 60, 2.0)]
        self.base, shift = max(near)
        self.stand = (STAND[0] + shift, STAND[1] + shift * 0.87)
        self.heading = np.arctan2(PEAK[0] - self.stand[0], PEAK[1] - self.stand[1]) if UP else np.radians(139.0)

    def dem_world(self, e, n):
        c = (e - self.x[0]) / (self.x[1] - self.x[0])
        r = (n - self.y[0]) / (self.y[1] - self.y[0])
        return map_coordinates(self.z, [r, c], order=3, mode="nearest")

    def dem(self, x, y):
        s, c = np.sin(self.heading), np.cos(self.heading)
        return self.dem_world(self.stand[0] + x * c + y * s, self.stand[1] - x * s + y * c) - self.base


def stamp(x, y, cx, cy, turn, depth):
    c, s = np.cos(turn), np.sin(turn)
    u, v = (x - cx) * c - (y - cy) * s, (x - cx) * s + (y - cy) * c
    half = 0.058 + 0.012 * np.cos(v * 9)
    q = np.hypot(np.maximum(np.abs(u) - half + 0.04, 0), np.maximum(np.abs(v) - 0.115, 0)) - 0.04
    sink = -depth * smoothstep(0.022, -0.012, q)
    rim = depth * 0.32 * np.exp(-(((q - 0.035) / 0.022) ** 2))
    lugs = 0.007 * np.sign(np.sin(v * 130)) * (q < -0.012)
    return sink + rim + lugs


def footprints(x, y):
    rng = np.random.default_rng(8)
    out = np.zeros_like(x)
    steps = [(0.0, 0)] + [(0.45 + i * 0.36, i) for i in range(70)]
    for travel in range(2):
        for at, i in steps:
            side = 1 if (i + travel) % 2 else -1
            cy = at + rng.normal(0, 0.05) + travel * 0.17
            cx = path(cy) + side * 0.135 + rng.normal(0, 0.035)
            near = (np.abs(x - cx) < 0.3) & (np.abs(y - cy) < 0.35)
            if near.any():
                out[near] += stamp(x[near], y[near], cx, cy, rng.normal(side * 0.12, 0.09), rng.uniform(0.035, 0.075))
    return np.clip(out, -0.10, 0.04)


def sector(job):
    quality, first, last = job
    m = Mountain()
    whole, radius = rays(quality)
    angle = whole[np.arange(first - 1, last + 1) % len(whole)]
    a, r = np.meshgrid(angle, radius)
    x, y = np.sin(a) * r, np.cos(a) * r
    step = np.maximum(r * (whole[1] - whole[0]), r * np.log(radius[1] / radius[0]) * 0.45)
    far = smoothstep(28, 170, r)
    dem = m.dem(x, y)
    base = ridge(x, y, UP) * (1 - far) + dem * far
    gx = (m.dem(x + 25, y) - m.dem(x - 25, y)) / 50
    gy = (m.dem(x, y + 25) - m.dem(x, y - 25)) / 50
    steep = np.hypot(gx, gy)
    rough = smoothstep(0.35, 1.0, steep) * 0.85 + 0.15
    if UP:
        over = np.maximum(-offset(x, y, True) - 1.6, 0)
        base = base - 1100 * (1 - np.exp(-over / 620)) * smoothstep(5200, 1500, r)
    z = base.copy()
    ridged = np.zeros_like(z)
    wave = 420.0
    seed = 1
    while wave > 0.35:
        keep = smoothstep(2.2, 4.5, wave / step)
        away = smoothstep(wave * 0.25, wave * 1.6 + 6, r)
        if (keep * away).max() > 0:
            warp = perlin2(x / wave * 0.6, y / wave * 0.6, seed + 50) * 0.7
            n = 1 - 2 * np.abs(perlin2(x / wave + warp, y / wave - warp, seed))
            amount = keep * away * rough
            z += n * wave * 0.105 * amount
            ridged += n * amount * min(1, wave / 60)
        wave *= 0.53
        seed += 1
    absolute = z + m.base
    strata = perlin2(absolute / 26 + x * 0.002, y * 0.0007, 90) + 0.5 * perlin2(absolute / 7.0 + x * 0.004, y * 0.003, 91)
    cliff = smoothstep(0.75, 1.5, steep) * far
    z += strata * 5.0 * cliff * smoothstep(3, 9, 26 / step)

    snowy = 1 - far
    along = x * 0.75 + y * 0.66
    across = -x * 0.66 + y * 0.75
    scour = 1 - np.abs(perlin2(across / 0.42, along / 1.5, 207)) * 2
    drift = perlin2(across / 1.1, along / 3.4, 200) * 0.060 + perlin2(across / 0.30, along / 1.05, 201) * 0.026 + np.maximum(scour, 0) ** 3 * 0.020
    crust = perlin2(x / 0.10, y / 0.10, 202) * 0.009 + perlin2(x / 0.035, y / 0.035, 203) * 0.0022 * smoothstep(9, 3, r)
    trodden = np.exp(-(((x - path(y)) / 0.36) ** 2)) * (y > -1) * smoothstep(60, 25, r)
    lumps = perlin2(x / 0.16, y / 0.16, 205) * 0.022 + perlin2(x / 0.06, y / 0.06, 206) * 0.010
    z += snowy * (drift * (1 - 0.6 * trodden) + crust + trodden * (lumps - 0.05))
    z += footprints(x, y) * snowy * (0.6 if UP else 1)

    d = offset(x, y, UP)
    outcrop = smoothstep(0.12, 0.5, perlin2(x / 5.5, y / 5.5, 300) + 0.35 * perlin2(x / 1.3, y / 1.3, 301))
    outcrop *= smoothstep(1.9, 3.6, d) * smoothstep(2.5, 5, r) * (1 - far)
    facets = np.abs(perlin2(x / 1.1, y / 1.1, 302)) + 0.5 * np.abs(perlin2(x / 0.42, y / 0.42, 303)) + 0.25 * np.abs(perlin2(x / 0.15, y / 0.15, 304))
    z += outcrop * (0.15 + facets * 0.9)

    dr = np.gradient(z, axis=0) / np.gradient(r, axis=0)
    da = (np.roll(z, -1, 1) - np.roll(z, 1, 1)) / (2 * step)
    slope = np.hypot(dr, da)
    patch = perlin2(x / 210, y / 210, 400) * 0.20 + perlin2(x / 47, y / 47, 401) * 0.13 + perlin2(x / 13, y / 13, 402) * 0.10
    height = smoothstep(4900, 5800, z + m.base + patch * 700)
    rock_far = smoothstep(0.70, 1.22, slope * 0.62 + steep * 0.42 + patch - ridged * 0.05)
    rock = np.maximum(rock_far * far, outcrop)
    rock = 1 - (1 - rock) * (1 - (1 - height) * far)

    puff = np.zeros_like(z)
    wave, gain, seed = 5200.0, 300.0, 500
    while wave > 60:
        keep = smoothstep(2.2, 4.5, wave / step)
        puff += (0.55 - np.abs(perlin2(x / wave, y / wave, seed)) * 2) * -gain * keep
        wave *= 0.47
        gain *= 0.52
        seed += 1
    bank = perlin2(x / 14000 + 3.3, y / 14000, 600)
    cloud = CLOUD_TOP - m.base + puff + bank * 520 - 130
    gaps = perlin2(x / 9000 + 7.1, y / 9000 + 2.2, 601) + 0.45 * perlin2(x / 2600, y / 2600, 602)
    cover = smoothstep(10, 650, cloud - z) * smoothstep(1500, 2600, r) * smoothstep(-0.62, -0.12, gaps)
    start = int(np.searchsorted(radius, 1400))

    drop = (r * r) / (2 * 6371000 * 1.15)
    keep = slice(1, -1)
    pick = lambda q: q[:, keep].astype(np.float32)
    return pick(x), pick(y), pick(z - drop), pick(rock), pick(cloud - drop)[start:], pick(cover)[start:], start, m.base


def build(quality, workers=6):
    angle, radius = rays(quality)
    cols = len(angle)
    cuts = np.linspace(0, cols, workers * 2 + 1).astype(int)
    with ProcessPoolExecutor(workers) as pool:
        parts = list(pool.map(sector, [(quality, a, b) for a, b in zip(cuts, cuts[1:])]))
    x, y, z, rock, cloud, cover = (np.hstack([p[i] for p in parts]) for i in range(6))
    start, base = parts[0][6], parts[0][7]
    np.savez(
        ROOT / f"work/landscape{'_up' if UP else ''}.npz",
        verts=np.stack([x, y, z], -1).reshape(-1, 3),
        quads=quads(len(radius), cols),
        rock=rock.ravel(),
        cloud_verts=np.stack([x[start:], y[start:], cloud], -1).reshape(-1, 3),
        cloud_quads=quads(len(radius) - start, cols),
        cover=cover.ravel(),
        base=base,
    )
    print("elevation", base, "heading", float(np.degrees(Mountain().heading)), "verts", z.size)


if __name__ == "__main__":
    build(float(sys.argv[1]) if len(sys.argv) > 1 else 0.6)
