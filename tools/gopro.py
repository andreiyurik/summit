import sys
import numpy as np
from PIL import Image, ImageFilter
from scipy.ndimage import gaussian_filter, map_coordinates

source, target = sys.argv[1:3]
img = np.asarray(Image.open(source).convert("RGB")).astype(np.float32) / 255
h, w, _ = img.shape
s = w / 1920
rng = np.random.default_rng(3)
yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
nx, ny = (xx - w / 2) / (w / 2), (yy - h / 2) / (w / 2)
r2 = nx**2 + ny**2


def sample(image, dx, dy):
    return np.stack([map_coordinates(image[..., c], [yy + dy, xx + dx], order=1, mode="nearest") for c in range(3)], -1)


dx, dy, wet = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
for cx, cy, size in ((0.115, 0.30, 34), (0.145, 0.375, 13), (0.865, 0.56, 42), (0.90, 0.44, 15), (0.70, 0.13, 18), (0.33, 0.10, 11)):
    size *= s
    u, v = (xx - cx * w) / size, (yy - cy * h) / (size * 1.12)
    d = np.sqrt(u * u + v * v) + 0.10 * np.sin(3 * np.arctan2(v, u) + cx * 40)
    inside = np.clip((1 - d) * 3.5, 0, 1)
    dx -= inside * u * size * 1.7
    dy -= inside * v * size * 1.9
    wet = np.maximum(wet, inside)
blurred = np.stack([gaussian_filter(img[..., c], 5 * s) for c in range(3)], -1)
drops = sample(blurred, dx, dy)
img = img * (1 - 0.8 * wet[..., None]) + drops * 0.8 * wet[..., None]

fringe = 0.0011 * r2
img[..., 0] = map_coordinates(img[..., 0], [yy + ny * fringe * w, xx + nx * fringe * w], order=1, mode="nearest")
img[..., 2] = map_coordinates(img[..., 2], [yy - ny * fringe * w, xx - nx * fringe * w], order=1, mode="nearest")

bright = np.clip(img - 0.80, 0, 1)
glow = np.stack([gaussian_filter(bright[..., c], 38 * s) for c in range(3)], -1)
img = img + glow * np.array([0.55, 0.50, 0.42])
side = np.exp(-(((nx + 1.02) / 0.55) ** 2 + ((ny + 0.50) / 0.42) ** 2))[..., None]
img = 1 - (1 - np.clip(img, 0, 1)) * (1 - side * np.array([0.30, 0.25, 0.17]))

img *= (1 - 0.17 * r2)[..., None]
luma = img @ np.array([0.2126, 0.7152, 0.0722])
img = luma[..., None] + (img - luma[..., None]) * 1.10
img = np.clip(img * 1.035, 0, 1)
soft = np.stack([gaussian_filter(img[..., c], 1.3 * s) for c in range(3)], -1)
img = img + (img - soft) * 0.75
grain = gaussian_filter(rng.normal(0, 1, (h, w)), 0.6)
img += (grain * 0.013 * (1.25 - luma))[..., None]
Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).save(target, quality=91, subsampling=2)
