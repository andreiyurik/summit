import numpy as np
from noise import smoothstep


def crest(y):
    return 0.9 * np.sin(y / 13.0) * smoothstep(1, 14, y) + 2.4 * np.sin(y / 41.0) * smoothstep(5, 60, y)


def path(y):
    return crest(y) + 0.10 + 0.22 * np.sin(y / 3.7) * smoothstep(1, 6, y)


def offset(x, y, up=False):
    return crest(y) - x if up else x - crest(y)


def ridge(x, y, up=False):
    d = offset(x, y, up)
    run = (0.34 if up else -0.36) * y - 0.5 * np.sin(y / 9.0) * smoothstep(2, 12, y)
    soft = lambda t, k: k * np.logaddexp(0, t / k)
    left = soft(-d - 1.35, 0.16) * 1.45
    right = soft(d - 1.0, 0.45) * 0.86
    lip = 0.22 * np.exp(-(((d + 1.15) / 0.45) ** 2))
    return run - left - right + lip
