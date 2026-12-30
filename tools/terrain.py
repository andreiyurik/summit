import pathlib
import numpy as np
import tifffile

ROOT = pathlib.Path(__file__).resolve().parent.parent
SUMMIT = (27.98806, 86.92528)
REACH_M = 45000
M_LAT = 110850.0
M_LON = 111320.0 * np.cos(np.radians(SUMMIT[0]))


def tile(lat, lon):
    return tifffile.imread(ROOT / f"assets/dem_n{lat}e{lon:03d}.tif").astype(np.float32)


def mosaic():
    north = np.hstack([tile(28, 86), tile(28, 87)])
    south = np.hstack([tile(27, 86), tile(27, 87)])
    return np.vstack([north, south])


def main():
    full = mosaic()
    rows = (29.0 - SUMMIT[0]) * 3600
    cols = (SUMMIT[1] - 86.0) * 3600
    half_r = int(REACH_M / M_LAT * 3600)
    half_c = int(REACH_M / M_LON * 3600)
    r0, c0 = round(rows), round(cols)
    r_lo, r_hi = max(0, r0 - half_r), min(full.shape[0], r0 + half_r)
    c_lo, c_hi = max(0, c0 - half_c), min(full.shape[1], c0 + half_c)
    crop = full[r_lo:r_hi, c_lo:c_hi]
    y = (rows - np.arange(r_lo, r_hi)) / 3600 * M_LAT
    x = (np.arange(c_lo, c_hi) - cols) / 3600 * M_LON
    np.savez(ROOT / "work/terrain.npz", z=crop, x=x, y=y)
    print(crop.shape, x[[0, -1]], y[[0, -1]], crop.min(), crop.max())


main()
