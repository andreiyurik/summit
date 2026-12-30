import numpy as np
from noise import smoothstep
from ridge import path, ridge

FPS = 24
LENGTH = 30.0
SLIP, CATCH, RISE, UP = 19.0, 19.92, 25.1, 27.3
STEPS = [(0.9, 1.1, 0.40), (3.3, 1.2, 0.38), (5.5, 1.2, 0.36), (14.5, 1.6, 0.30), (16.9, 1.7, 0.26), (28.0, 1.4, 0.34)]
STRIKES = [24.05, 24.85]
CLOCK = np.arange(-1, LENGTH + 1, 1 / 240)

VIEW = np.array([
    (-1, -12, 0, 0), (0, -13, 0, 1), (0.9, -29, 2, 2), (2.2, -28, -1, -2), (3.1, -15, 0, 0), (3.6, -31, 2, 3), (4.8, -28, 0, -2),
    (5.4, -25, 1, 1), (6.3, -9, -2, 0), (7.2, -5, 0, 0), (8.3, -30, 62, 5), (9.4, -44, 82, 8), (10.7, -39, 88, 5), (11.7, -26, 64, 3), (12.6, -14, 4, 1),
    (13.2, -24, 10, 7), (14.4, -34, 6, 9), (15.8, -29, -2, 6), (16.8, -36, 4, 9), (18.3, -31, 2, 7), (18.95, -36, 5, 9), (19.3, -52, 24, 30), (19.9, -44, 58, 36),
    (20.3, -47, 66, 29), (21.3, -52, 70, 25), (21.9, -45, 62, 24), (22.6, -22, 6, 20), (23.1, -13, -7, 18), (23.7, -13, 8, 15), (24.9, -19, 9, 13), (26.0, -30, 3, 6), (27.3, -16, 0, 2),
    (28.0, -13, 0, 1), (28.8, -22, 1, 3), (29.6, -7, 0, 0), (31, -4, 0, 0)], float)
GUST = np.array([(-1, .16), (4, .22), (8, .28), (11, .50), (12.8, .62), (13.2, 1), (18.9, 1), (19.6, .85), (20.8, .45), (22.8, .40), (24.6, .58), (26.5, .34), (30, .20), (31, .2)])
SIGHT = np.array([(-1, 60000), (10.4, 60000), (11.6, 9000), (12.5, 1200), (13.0, 60), (13.4, 4.5), (15, 2.7), (18.9, 3.1), (19.45, 5), (19.95, 2500), (20.35, 90000), (21.45, 90000), (21.9, 900), (22.6, 6), (23.5, 4.2), (25.2, 8), (26.6, 45), (27.6, 900), (28.6, 30000), (31, 40000)])


def softened(values, sigma):
    n = int(sigma * 240 * 3)
    k = np.exp(-0.5 * (np.arange(-n, n + 1) / (sigma * 240)) ** 2)
    return np.convolve(np.pad(values, n, mode="edge"), k / k.sum(), "valid")


def wander(sigma, seed):
    w = softened(np.random.default_rng(seed).normal(0, 1, len(CLOCK)), sigma)
    return w / w.std()


def track(table, col, sigma, log=False):
    v = np.log(table[:, col]) if log else table[:, col]
    out = softened(np.interp(CLOCK, table[:, 0], v), sigma)
    return np.exp(out) if log else out


TRACKS = {
    "pitch": track(VIEW, 1, 0.17), "yaw": track(VIEW, 2, 0.19), "roll": track(VIEW, 3, 0.14),
    "gust": track(GUST, 1, 0.12), "sight": track(SIGHT, 1, 0.14, True),
}
EFFORT = softened(np.interp(CLOCK, [-1, 6, 9, 13, 18.9, 19, 19.6, 21.2, 23, 25, 27, 31], [.55, .7, .55, .85, 1, 1, 0, 0, .75, 1, .9, .75]), 0.1)
RATE = softened(np.interp(CLOCK, [-1, 8, 13, 19, 23, 27, 31], [.62, .55, .8, .95, .75, .85, .7]), 0.5)
PHASE = np.cumsum(RATE) / 240
SHAKE = [wander(s, i) for i, s in enumerate((0.055, 0.055, 0.07, 0.30, 0.30, 0.35))]
FLUTTER = wander(0.16, 20)


def at(values, t):
    return float(np.interp(t, CLOCK, values))


def gust(t):
    return max(0.05, at(TRACKS["gust"], t) * (1 + 0.16 * at(FLUTTER, t)))


def sight(t):
    return at(TRACKS["sight"], t) * float(np.exp(-0.16 * at(FLUTTER, t)))


def ground(x, y):
    return float(ridge(np.float64(x), np.float64(y), True)) - 0.035


def ease(a, b, t):
    return float(smoothstep(a, b, t))


def plan():
    y = [0.0]
    for _, _, length in STEPS:
        y.append(y[-1] + length)
    return y


MARKS = plan()


def advance(t):
    return sum(l * ease(s + 0.35 * d, s + d + 0.25, t) for s, d, l in STEPS)


def feet(t):
    where = {1: MARKS[0] - 0.16, -1: MARKS[0] + 0.22}
    lift = {1: 0.0, -1: 0.0}
    for k, (s, d, _) in enumerate(STEPS):
        side = 1 if k % 2 == 0 else -1
        go = ease(s, s + 0.65 * d, t)
        where[side] += (MARKS[k + 1] + 0.22 - where[side]) * go
        lift[side] += 0.17 * np.sin(np.pi * go)
    return {side: np.array([path(where[side]) + 0.13 * side, where[side], 0]) + np.array([0, 0, ground(path(where[side]) + 0.13 * side, where[side] + 0.08) + lift[side]]) for side in where}


def fallen(t):
    return ease(SLIP, SLIP + 0.5, t) * (1 - ease(RISE, UP, t))


def reach(t, x, ahead, height, lead):
    y = MARKS[0] + ahead
    hop = 0.0
    for k, (s, d, _) in enumerate(STEPS):
        go = ease(s - lead, s - 0.05, t)
        y += (MARKS[k + 1] + ahead - y) * go
        hop += np.sin(np.pi * go)
        if k in (3, 4):
            again = np.clip((t - s) / 0.5, 0, 1)
            hop += 0.6 * np.sin(np.pi * again) * (x > 0)
    px = path(y) + x
    return np.array([px, y, ground(px, y) + height + 0.11 * hop])


def lerp(a, b, f):
    return np.asarray(a, float) * (1 - f) + np.asarray(b, float) * f


def on_snow(x, y, h):
    return np.array([x, y, ground(x, y) + h])


def keyed(t, keys):
    for (ta, pa, ua), (tb, pb, ub) in zip(keys, keys[1:]):
        if t < tb:
            f = ease(ta, tb, t)
            return lerp(pa, pb, f), lerp(ua, ub, f)
    return np.asarray(keys[-1][1], float), np.asarray(keys[-1][2], float)


def state(t):
    y = advance(t)
    x = path(y)
    f = fallen(t)
    breath = np.sin(2 * np.pi * at(PHASE, t)) * at(EFFORT, t)
    wind = gust(t)
    bob = sum(np.exp(-((t - (s + 0.62 * d)) / 0.11) ** 2) * 0.026 - np.sin(np.pi * np.clip((t - s) / d, 0, 1)) * 0.022 for s, d, _ in STEPS)
    sway = sum((1 if k % 2 else -1) * np.sin(np.pi * np.clip((t - s) / (d + 0.4), 0, 1)) * 0.055 for k, (s, d, _) in enumerate(STEPS))
    stand = np.array([x + sway + 0.05 * wind, y + 0.06, ground(x, y) + 1.72 - 0.10 * smoothstep(0.55, 1, wind) - bob])
    slide = ease(SLIP + 0.1, CATCH + 0.02, t)
    over = ease(SLIP + 0.3, CATCH, t) * (1 - ease(21.75, 22.7, t))
    down = on_snow(x + 0.45 + 0.50 * slide + 0.22 * over, y + 0.30 - 0.12 * slide, 0.42)
    stand[0] += 0.42 * ease(7.8, 9.2, t) * (1 - ease(11.0, 12.6, t))
    eye = lerp(stand, down, f)
    late = max(0.0, t - CATCH)
    jerk = np.exp(-late * 4.5) * np.sin(late * 21) * (t > CATCH)
    eye = eye + np.array([0.05 * jerk, 0.02 * jerk, 0.06 * jerk])
    shake = [at(s, t) for s in SHAKE]
    hit = sum(np.exp(-(t - s) * 14) * (t > s) for s in STRIKES)
    rough = 0.0015 + 0.0050 * wind**2 * (1 - 0.7 * f)
    eye = eye + np.array([shake[0], 0.5 * shake[1], shake[2]]) * rough + np.array([0, 0, 0.007 * breath - 0.010 * hit])
    pitch = at(TRACKS["pitch"], t) + 0.75 * breath + 7 * jerk + shake[3] * 0.8 + shake[1] * (0.12 + 0.75 * wind**2) - 1.6 * hit
    yaw = at(TRACKS["yaw"], t) + shake[4] * 1.1 + shake[0] * (0.10 + 0.6 * wind**2)
    roll = at(TRACKS["roll"], t) + shake[5] * 0.7 + 6 * jerk + shake[2] * 0.4 * wind**2 + sway * 28

    left_stand = reach(t, -0.33, 0.56, 1.03, 0.75)
    left_down = on_snow(x + 0.60, y + 0.74, 0.27)
    left = lerp(left_stand, left_down, f)
    traction = t > SLIP + 0.25
    if not traction:
        right = lerp(reach(t, 0.33, 0.58, 0.86, 1.0), on_snow(x + 1.10, y + 0.76, 0.25), ease(SLIP, SLIP + 0.4, t))
        right = lerp(right, on_snow(x + 0.36, y + 0.02, 0.86), ease(6.7, 7.8, t) * (1 - ease(11.5, 12.7, t)))
        dorsal = np.array([0.10, 0.10, 1.0])
    else:
        rest = on_snow(x + 0.84, y + 0.72, 0.13)
        high = on_snow(x + 1.18, y + 0.60, 0.46)
        dug = on_snow(x + 1.12, y + 0.76, 0.15)
        poor = on_snow(x + 1.20, y + 0.70, 0.14)
        carried = on_snow(x + 0.34, y + 0.56, 0.98)
        a, b = STRIKES
        right, dorsal = keyed(t, [(SLIP, on_snow(x + 1.10, y + 0.76, 0.25), (.6, 0, .8)), (CATCH, rest, (.55, 0, .85)), (21.8, rest, (.55, 0, .85)), (23.1, on_snow(x + 1.14, y + 0.68, 0.13), (.55, 0, .85)), (a - 0.12, high, (1, 0, .1)), (a, poor, (1, 0, .2)),
                                  (a + 0.12, poor + (0.05, -0.10, 0.02), (1, 0, .3)), (b - 0.14, high + (0, 0, 0.05), (1, 0, .1)), (b, dug, (1, 0, .1)), (25.7, dug, (1, 0, .1)), (27.2, carried, (1, 0, .25))])
    a, b = STRIKES
    swing = float(np.interp(t, [CATCH, a - 0.45, a - 0.12, a, a + 0.12, b - 0.14, b, 25.7, 27.2], [82, 80, -25, 80, 70, -30, 82, 82, 62]))
    tremble = np.array([shake[2], shake[0], shake[1]]) * (0.0012 + 0.0035 * wind + 0.003 * (22.5 < t < 26))
    return {"t": t, "eye": eye, "pitch": pitch, "yaw": yaw, "roll": roll, "body": np.array([x, y, ground(x, y)]), "fallen": f, "left": left + tremble, "right": right - tremble,
            "dorsal": dorsal, "traction": traction, "swing": swing, "feet": feet(t), "gust": wind, "sight": sight(t), "taut": f, "over": over}


def camera_matrix(s):
    p, r, w = np.radians([90 + s["pitch"], s["roll"], -s["yaw"]])
    rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    ry = np.array([[np.cos(r), 0, np.sin(r)], [0, 1, 0], [-np.sin(r), 0, np.cos(r)]])
    rz = np.array([[np.cos(w), -np.sin(w), 0], [np.sin(w), np.cos(w), 0], [0, 0, 1]])
    return rz @ ry @ rx
