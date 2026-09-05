"""Diversity and expressive-range metrics over a set of generated levels."""
import numpy as np
from . import zelda


def pairwise_diversity(grids):
    """Mean normalized pairwise Hamming distance (fraction of differing cells)."""
    n = len(grids)
    if n < 2:
        return 0.0
    flats = [np.asarray(g).ravel() for g in grids]
    tot = cnt = 0
    for i in range(n):
        for j in range(i + 1, n):
            tot += np.mean(flats[i] != flats[j])
            cnt += 1
    return float(tot / cnt)


def unique_rate(grids):
    seen = {np.asarray(g).tobytes() for g in grids}
    return len(seen) / len(grids)


def mean_tile_entropy(grids, n_tiles=6):
    ents = []
    for g in grids:
        counts = np.bincount(np.asarray(g).ravel(), minlength=n_tiles).astype(float)
        p = counts / counts.sum()
        p = p[p > 0]
        ents.append(float(-(p * np.log2(p)).sum()))
    return float(np.mean(ents))


def expressive_features(grids):
    """Return (wall_density, path_length, n_enemy) arrays over the set."""
    dens, plen, en = [], [], []
    for g in grids:
        g = np.asarray(g)
        ev = zelda.evaluate(g)
        dens.append(float(np.mean(g == 0)))
        plen.append(ev["path_len"] if ev["path_len"] >= 0 else 0)
        en.append(ev["n_enemy"])
    return np.array(dens), np.array(plen, float), np.array(en, float)


def coverage(a, b, nbins=8):
    """Fraction of an nbins x nbins feature grid occupied by (a, b) points."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    an = (a - a.min()) / (np.ptp(a) + 1e-9)
    bn = (b - b.min()) / (np.ptp(b) + 1e-9)
    cells = set(zip(np.clip((an * nbins).astype(int), 0, nbins - 1),
                    np.clip((bn * nbins).astype(int), 0, nbins - 1)))
    return len(cells) / (nbins * nbins)
