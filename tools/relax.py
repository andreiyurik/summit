import pathlib
import sys
import numpy as np
from scipy.sparse import coo_matrix, diags

ROOT = pathlib.Path(__file__).resolve().parent.parent
for name in sys.argv[1:]:
    path = ROOT / f"work/gear_{name}.npz"
    data = np.load(path)
    v, f = data["v"].astype(np.float64), data["f"]
    a = np.concatenate([f[:, 0], f[:, 1], f[:, 2]])
    b = np.concatenate([f[:, 1], f[:, 2], f[:, 0]])
    link = coo_matrix((np.ones(len(a) * 2), (np.r_[a, b], np.r_[b, a])), shape=(len(v), len(v))).tocsr()
    link.data[:] = 1
    mean = diags(1 / np.maximum(link.sum(1).A1, 1)) @ link
    for _ in range(6):
        v += 0.55 * (mean @ v - v)
        v -= 0.57 * (mean @ v - v)
    np.savez(path, v=v.astype(np.float32), f=f)
    print(name, "relaxed", len(v))
