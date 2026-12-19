"""Read first-token float32 logits and forced log-probabilities from a fresh run."""
from pathlib import Path
import sys
import numpy as np


def read(key, runs):
    folder = Path(sys.argv[1])
    logits = np.fromfile(folder / (key + '.first.0'), '<f4').astype('d')
    if len(logits) != 248320 or not np.isfinite(logits).all():
        raise ValueError('incomplete first logits')
    logits -= logits.max()
    logits -= np.log(np.exp(logits).sum())
    rows = np.loadtxt(folder / (key + '.lp'), usecols=(0, 1, 2, 3))
    if rows.shape != (256 * runs, 4) or not np.isfinite(rows).all():
        raise ValueError('use an empty directory for each experiment')
    rows = rows.reshape(runs, 256, 4)
    if not (np.diff(rows[:, :, 0], axis=1) == 1).all():
        raise ValueError('missing positions')
    return logits, rows


data = {k: read(k, 1 if k == 'plain' else 2) for k in ('ref', 'both', 'nohc', 'notc', 'plain')}
for a, b in [('both', 'ref'), ('nohc', 'ref'), ('notc', 'ref'), ('plain', 'both')]:
    x, u = data[a]
    y, v = data[b]
    if not np.all(u[:, :, :2] == v[:, :, :2]):
        raise ValueError('mismatched target tokens')
    print(a, b, 'first_KL', np.dot(np.exp(x), x-y), 'top1_changes',
          np.sum(u[:, :, 3] != v[:, :, 3], axis=1), 'PPL',
          np.exp(-u[:, :, 2].mean()), np.exp(-v[:, :, 2].mean()))
