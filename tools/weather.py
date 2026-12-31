import os
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np
import story
from film import agx, load
from noise import perlin2, smoothstep
from ridge import offset, ridge

ROOT = pathlib.Path(__file__).resolve().parent.parent
W = int(os.environ.get("SUMMIT_WIDTH", 1280))
H = W * 9 // 16
K = W / 1280
HALF_FOV = np.radians(122) / 2
WIND = np.array([13.0, -3.5, -0.8])
SUN = np.array([np.sin(np.radians(72)) * np.cos(np.radians(25)), np.cos(np.radians(72)) * np.cos(np.radians(25)), np.sin(np.radians(25))])
AIR = np.array([1.18, 1.25, 1.33], np.float32)
BOX = np.array([11.0, 11.0, 7.0])
COUNT = 16000
rng = np.random.default_rng(12)
SEEDS = rng.uniform(0, 1, (COUNT, 3)) * BOX
SPEED = rng.uniform(0.7, 1.3, (COUNT, 1))
SWIRL = rng.uniform(0, 6.28, (COUNT, 3))
SIZE = 0.6 + rng.pareto(3.0, COUNT) * 0.7
DRIFT = np.cumsum(np.clip(story.TRACKS["gust"] * (1 + 0.16 * story.FLUTTER), 0.05, 2)) / 240


def blur(img, sigma):
    return cv2.GaussianBlur(img, (0, 0), sigma * K)


def rays(w, h):
    x, y = np.meshgrid((np.arange(w) + 0.5) / w * 2 - 1, (0.5 - (np.arange(h) + 0.5) / h) * 2 * h / w)
    r = np.hypot(x, y)
    theta = 2 * np.arcsin(np.clip(r * np.sin(HALF_FOV / 2), 0, 1))
    k = np.sin(theta) / np.maximum(r, 1e-6)
    return np.stack([x * k, y * k, -np.cos(theta)], -1).astype(np.float32)


def project(p):
    d = np.linalg.norm(p, axis=-1)
    theta = np.arccos(np.clip(-p[..., 2] / d, -1, 1))
    r = np.sin(theta / 2) / np.sin(HALF_FOV / 2)
    flat = np.maximum(np.hypot(p[..., 0], p[..., 1]), 1e-6)
    return np.stack([(r * p[..., 0] / flat + 1) * W / 2, H / 2 - r * p[..., 1] / flat * W / 2], -1), d, theta


FULL, SMALL = rays(W, H), rays(320, 180)
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
nx, ny = (xx - W / 2) / (W / 2), (yy - H / 2) / (W / 2)
R2 = nx**2 + ny**2
ICE = perlin2(xx / K / 90, yy / K / 90, 70) * 0.40 + perlin2(xx / K / 27, yy / K / 27, 71) * 0.30 + perlin2(xx / K / 7, yy / K / 7, 72) * 0.32 + perlin2(xx / K / 2.6, yy / K / 2.6, 73) * 0.22
SPLAT = perlin2(xx / K / 110, yy / K / 110, 80) * 0.42 + perlin2(xx / K / 34, yy / K / 34, 81) * 0.40 + perlin2(xx / K / 11, yy / K / 11, 82) * 0.34 + perlin2(xx / K / 4, yy / K / 4, 83) * 0.20
GRIT = perlin2(xx / K / 5, yy / K / 5, 84) * 0.6 + perlin2(xx / K / 1.9, yy / K / 1.9, 85) * 0.5


def squash(c):
    return blur(c / (c + 0.3), 1.2)


def steady(source, n, color, depth, reach=2):
    h, w = depth.shape
    here = story.state(n / story.FPS)
    look = rays(w, h) @ story.camera_matrix(here).T.astype(np.float32)
    point = look * np.minimum(depth, 60000)[..., None]
    total, weight, mark = color.copy(), np.ones((h, w), np.float32), squash(color)
    for step in (-1, 1, -2, 2)[: reach * 2]:
        path = source.with_name(f"{n + step:04d}.exr")
        if not path.exists():
            continue
        there = story.state((n + step) / story.FPS)
        turn = story.camera_matrix(there)
        angle = np.degrees(np.arccos(np.clip((np.trace(turn.T @ story.camera_matrix(here)) - 1) / 2, -1, 1)))
        if angle > 2.2 * abs(step):
            continue
        other, far = load(path)
        spot, d, _ = project((point + (here["eye"] - there["eye"]).astype(np.float32)) @ turn)
        mx, my = (spot[..., 0] * w / W - 0.5).astype(np.float32), (spot[..., 1] * h / H - 0.5).astype(np.float32)
        moved = cv2.remap(other, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(-9, -9, -9))
        deep = cv2.remap(np.minimum(far, 60000), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=-9)
        valid = (moved.min(-1) > -0.05) & (deep > 0)
        moved = np.maximum(moved, 0)
        like = np.exp(-(((deep - d) / (0.05 * d + 0.01)) ** 2) - (np.abs(squash(moved) - mark).max(-1) / 0.035) ** 2) * valid * (1 - 0.15 * abs(step))
        total += moved * like[..., None].astype(np.float32)
        weight += like.astype(np.float32)
    return total / weight[..., None]


def tumbling(t, eye, turn, depth):
    layer = np.zeros((H, W), np.float32)
    rng = np.random.default_rng(31)
    for start, x, y, count, push in ((story.SLIP + 0.10, 0.75, 2.05, 260, 1.0), (story.CATCH - 0.15, 1.25, 1.95, 420, 1.5), (20.35, 1.38, 2.3, 60, 0.4), (story.STRIKES[0], 1.25, 2.55, 90, 0.5), (story.STRIKES[1], 1.2, 2.6, 150, 0.6)):
        born = start + rng.uniform(0, 0.45, count)
        speed = np.stack([rng.gamma(2.0, 0.55, count) * push, rng.normal(0.2, 0.55, count) * push, rng.gamma(2.0, 0.55, count) * push], -1)
        where = np.stack([x + rng.normal(0, 0.10, count), y + rng.normal(0, 0.18, count), np.zeros(count)], -1)
        size = 0.0035 + rng.pareto(2.6, count) * 0.0045
        age = t - born
        live = (age > 0) & (age < 2.4)
        if not live.any():
            continue
        base = ridge(where[:, 0], where[:, 1], True) + 0.03

        def flight(a):
            p = where + speed * a[:, None]
            p[:, 0] += 0.9 * a**2 * story.gust(t)
            p[:, 2] = base + speed[:, 2] * a - 4.9 * a**2
            p[:, 2] = np.maximum(p[:, 2], ridge(p[:, 0], p[:, 1], True) + 0.01)
            return p

        a, da, ta = project((flight(np.maximum(age, 0)) - eye) @ turn)
        b, _, tb = project((flight(np.maximum(age - 0.017, 0)) - eye) @ turn)
        for i in np.flatnonzero(live & (ta < 1.35) & (tb < 1.35) & (da > 0.12)):
            px, py = int(a[i, 0]), int(a[i, 1])
            if 0 <= px < W and 0 <= py < H and depth[py, px] > da[i] - 0.03:
                r = min(size[i], 0.03) * 620 * K / da[i]
                if r >= 0.2:
                    cv2.line(layer, (int(a[i, 0] * 16), int(a[i, 1] * 16)), (int(b[i, 0] * 16), int(b[i, 1] * 16)), float(min(1.0, 0.35 + r / K * 0.4)), max(1, min(int(11 * K), int(round(r * 1.5)))), cv2.LINE_AA, 4)
    return blur(layer, 1.1) * np.clip(0.80 + 0.45 * GRIT, 0, 1).astype(np.float32)


def exhale(t):
    phase = np.interp(t, story.CLOCK, story.PHASE) % 1
    out = np.interp(phase, [0, 0.46, 0.60, 0.80, 1.0], [0, 0, 1, 0.45, 0]) * np.interp(t, story.CLOCK, story.EFFORT)
    if out < 0.02:
        return np.zeros((H, W), np.float32)
    grow = np.clip((phase - 0.46) / 0.5, 0, 1)
    cx, cy = 0.10 + 0.55 * grow, 0.50 - 0.22 * grow
    blob = np.exp(-(((nx - cx) / (0.30 + 0.45 * grow)) ** 2 + ((ny - cy) / (0.16 + 0.20 * grow)) ** 2))
    puff = np.clip(0.55 + perlin2(nx * 2.6 - t * 1.9, ny * 3.4 + t * 1.2, 90) + 0.5 * perlin2(nx * 6.5 - t * 3.2, ny * 7 + t * 2.0, 91), 0, None)
    return (0.42 * out * blob * puff).astype(np.float32)


def snowfield(s, t, eye, turn, depth):
    d = SMALL @ turn.T.astype(np.float32)
    near = cv2.resize(depth, (320, 180), interpolation=cv2.INTER_NEAREST)
    travel = np.interp(t, story.CLOCK, DRIFT)
    wind = s["gust"]
    edges = np.geomspace(0.35, 55, 15)
    thick = np.zeros(near.shape, np.float32)
    for a, b in zip(edges, edges[1:]):
        mid = (a + b) / 2
        part = np.clip((near - a) / (b - a), 0, 1) * (b - a)
        if part.max() == 0:
            continue
        p = eye + d * np.minimum(mid, near)[..., None]
        h = p[..., 2] - ridge(p[..., 0], p[..., 1], True)
        side = -offset(p[..., 0], p[..., 1], True)
        low = np.exp(-np.maximum(h, 0) / (0.07 + 0.22 * wind))
        u, v = p[..., 0] - travel * 9.0, p[..., 1] + travel * 2.4
        streak = perlin2(u / 1.9, v / 0.55 + h * 0.7, 30) + 0.55 * perlin2(u / 0.7, v / 0.22, 31)
        crest_z = ridge(np.zeros_like(h), p[..., 1], True) + 0.35 - 0.16 * np.maximum(side - 1.3, 0)
        plume = np.exp(-(((p[..., 2] - crest_z) / (0.35 + 0.18 * np.maximum(side - 1.3, 0))) ** 2)) * smoothstep(1.0, 1.8, side) * smoothstep(9, 3, side)
        puffs = np.clip(0.35 + perlin2(u / 2.6, v / 1.3 + p[..., 2] * 0.6, 32) * 1.3, 0, None)
        density = 1.5 * wind**1.5 * low * np.clip(streak + 0.16, 0, None) + 0.55 * wind**1.6 * plume * puffs
        thick += (density * part).astype(np.float32)
    clumps = perlin2(d[..., 0] * 2.2 - travel * 1.6, d[..., 2] * 2.2 + d[..., 1] + travel * 0.4, 40) + 0.5 * perlin2(d[..., 0] * 5.5 - travel * 3.1, d[..., 2] * 5 + travel * 0.7, 41)
    return cv2.resize(thick, (W, H), interpolation=cv2.INTER_CUBIC).clip(0), cv2.resize(clumps.astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)


def flakes(s, t, eye, turn, depth):
    travel = np.interp(t, story.CLOCK, DRIFT)
    wind = s["gust"]
    count = int(COUNT * np.clip(wind**1.8, 0.03, 1))
    move = WIND * travel * SPEED[:count] + 0.16 * np.sin(SWIRL[:count] + t * np.array([3.1, 2.3, 4.0]))
    local = (SEEDS[:count] + move - eye) % BOX - BOX / 2
    flow = WIND * wind * SPEED[:count] + 0.5 * np.cos(SWIRL[:count] + t * np.array([3.1, 2.3, 4.0]))
    a, da, ta = project(local @ turn)
    b, _, tb = project((local + flow * 0.0150) @ turn)
    layers = [np.zeros((H, W), np.uint8) for _ in range(3)]
    ok = (ta < 1.35) & (tb < 1.35) & (da > 0.22)
    for i in np.flatnonzero(ok):
        px, py = int(a[i, 0]), int(a[i, 1])
        if not (0 <= px < W and 0 <= py < H) or depth[py, px] < da[i]:
            continue
        width = SIZE[i] * 0.0026 * 600 * K / da[i]
        layer = 0 if da[i] < 0.75 else 1 if da[i] < 1.8 else 2
        shade = int(255 * min(1.0, 0.25 + width / K * 0.30) * (0.45 if layer == 0 else 0.75 if layer == 1 else 0.85) * (1 if da[i] < 3 else 3 / da[i]))
        cv2.line(layers[layer], (int(a[i, 0] * 16), int(a[i, 1] * 16)), (int(b[i, 0] * 16), int(b[i, 1] * 16)), shade, max(1, min(int(6 * K), int(round(width)))), cv2.LINE_AA, 4)
    near = blur(layers[0], 4.5)
    middle = blur(layers[1], 1.6)
    layers[2] = blur(layers[2], 0.7)
    return 1 - (1 - near / 255.0) * (1 - middle / 255.0) * (1 - layers[2] / 255.0)


def on_lens(img, t):
    frost = np.interp(t, [0, 12.8, 14.5, 18.8, 23, 30], [0.02, 0.04, 0.34, 0.50, 0.42, 0.24])
    ring = smoothstep(1.16 - frost * 0.62, 1.30 - frost * 0.32, np.sqrt(R2) + ICE * 0.42)
    hit = np.interp(t, [19.15, 19.45, 19.9, 20.3, 21.2, 23, 27, 30], [0, 0.40, 0.85, 0.50, 0.30, 0.22, 0.06, 0.0])
    fall = max(0, t - 19.9) * 7
    moved = np.roll(SPLAT, int(fall * K), 0) if fall else SPLAT
    slab = smoothstep(0.62 - 0.55 * hit, 0.80 - 0.50 * hit, moved + 0.30 * np.sqrt(R2)) * (hit > 0)
    cover = np.clip(1 - (1 - 0.80 * ring) * (1 - 0.90 * slab), 0, 1)
    cover = blur(cover.astype(np.float32), 1.5)[..., None]
    soft = blur(img, 14)
    texture = (0.80 + 0.12 * ICE + 0.13 * GRIT)[..., None] * np.array([0.93, 0.96, 1.0])
    snow = 0.35 * soft + 0.65 * texture * (0.30 + 0.85 * soft.mean())
    cover = cover * (1 - 0.45 * float(np.interp(t, [19.9, 20.4, 21.4, 22.2], [0, 1, 1, 0], 0, 0)))
    return img * (1 - cover) + np.maximum(snow, img * 0.96) * cover


def frame(job):
    source, target, n = job
    t = n / story.FPS
    s = story.state(t)
    turn = story.camera_matrix(s)
    color, depth = load(source)
    color = steady(source, n, color, depth).astype(np.float32)
    sky = cv2.resize((depth > 9e4).astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    color = cv2.resize(color, (W, H), interpolation=cv2.INTER_CUBIC).clip(0)
    haze = 1 / cv2.resize(1 / np.maximum(depth, 0.05), (W, H), interpolation=cv2.INTER_LINEAR)
    depth = cv2.resize(depth, (W, H), interpolation=cv2.INTER_NEAREST)
    eye = s["eye"]
    look = FULL @ turn.T.astype(np.float32)
    toward = np.clip(look @ SUN.astype(np.float32), 0, 1)
    thick, clumps = snowfield(s, t, eye, turn, depth)
    window = float(np.interp(t, [19.5, 20.15, 21.4, 22.2], [0, 1, 1, 0], 0, 0))
    thick = thick * (1 - 0.96 * window)
    fog = np.minimum(haze, 45000) * (1 - 0.8 * sky) / s["sight"] * np.clip(1 + 0.75 * clumps, 0.15, None)
    veil = blur((1 - np.exp(-(fog + thick))).astype(np.float32), 1.3)
    dense = smoothstep(900, 4, s["sight"])
    air = AIR * (1 + 0.45 * toward[..., None] ** 5) * (0.92 + 0.10 * clumps[..., None] * dense)
    color = color * (1 - veil[..., None]) + air * veil[..., None]
    snow = flakes(s, t, eye, turn, depth)[..., None]
    color = color * (1 - snow) + np.array([1.7, 1.75, 1.8]) * snow

    lumps = tumbling(t, eye, turn, depth)[..., None]
    color = color * (1 - lumps) + np.array([1.05, 1.10, 1.18]) * lumps
    steam = exhale(t)[..., None]
    color = color * (1 - steam) + AIR * 0.85 * steam

    clear = np.exp(-600 / s["sight"])
    spot, _, angle = project(SUN @ turn)
    if angle < 1.45:
        r = np.hypot(xx - spot[0], yy - spot[1]) / W
        px, py = int(np.clip(spot[0], 0, W - 1)), int(np.clip(spot[1], 0, H - 1))
        seen = clear * (sky[py, px] if (px, py) == (int(spot[0]), int(spot[1])) else 0.6)
        color = color + ((0.030 / (r * r + 0.0016) * 0.10 + 0.40 * np.exp(-r / 0.22)) * seen)[..., None] * np.array([1.0, 0.93, 0.82])
    gain = np.interp(t, [0, 12.8, 13.6, 14.4, 25.5, 27.0, 28.2, 30], [1.45, 1.45, 1.70, 1.12, 1.12, 1.75, 1.55, 1.45])
    gain *= 1 - 0.16 * window
    img = agx(color.astype(np.float32) * gain).astype(np.float32)

    img = on_lens(img, t).astype(np.float32)
    k = 0.0016 * R2 * W
    img[..., 0] = cv2.remap(img[..., 0], xx + nx * k, yy + ny * k, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    img[..., 2] = cv2.remap(img[..., 2], xx - nx * k, yy - ny * k, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    tunnel = np.interp(t, [0, 14, 18, 19.9, 21, 23, 26.5, 28], [0.14, 0.18, 0.32, 0.50, 0.42, 0.34, 0.20, 0.14])
    tunnel *= 1 - 0.45 * window
    if 17 < t < 26:
        tunnel += 0.07 * np.sin(2 * np.pi * t / 0.53)
    img *= (1 - np.clip(tunnel * R2 ** 1.1, 0, 0.92))[..., None]
    grey = img @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    faded = np.interp(t, [18, 19.9, 22, 26], [1.02, 0.80, 0.84, 1.02])
    faded += (1.05 - faded) * 0.8 * window
    img = grey[..., None] + (img - grey[..., None]) * faded
    img += (img - blur(img, 1.5)) * 0.65
    grain = np.random.default_rng(n).normal(0, 0.012, (H, W, 1))
    img = np.clip(img + grain, 0, 1)
    img *= np.interp(t, [0, 0.25, 29.75, 29.95], [0, 1, 1, 0])
    cv2.imwrite(str(target), (img[..., ::-1] * 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 100, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])
    return n


if __name__ == "__main__":
    cv2.setNumThreads(1)
    source, target = ROOT / "work" / sys.argv[1], ROOT / "work" / sys.argv[2]
    target.mkdir(exist_ok=True)
    jobs = [(f, target / f"{f.stem}.jpg", int(f.stem)) for f in sorted(source.glob("*.exr"))]
    jobs = [j for j in jobs if "redo" in sys.argv or not j[1].exists()]
    with ProcessPoolExecutor(int(sys.argv[3]) if len(sys.argv) > 3 else 6) as pool:
        done = sum(1 for _ in pool.map(frame, jobs))
    print("weathered", done)
