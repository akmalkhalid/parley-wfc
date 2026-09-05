"""A compact implementation of the overlapping Wave Function Collapse model.

WFC learns the set of N x N tile patterns present in a single example image
together with their frequencies, and which patterns may overlap-adjoin. It then
fills an output grid by repeatedly collapsing the lowest-entropy cell to a
frequency-sampled pattern and propagating the resulting constraints, restarting
on contradiction. Output is purely local: the model has no notion of global
tile counts or reachability -- the gap PARLEY closes.
"""
import numpy as np

_DIRS = [(-1, 0), (1, 0), (0, -1), (0, 1)]


def _transforms(pat, symmetry):
    """Yield symmetry variants of a pattern (identity, reflections, rotations)."""
    outs = [pat]
    if symmetry >= 2:
        outs += [np.fliplr(pat), np.flipud(pat)]
    if symmetry >= 4:
        outs += [np.rot90(pat, 1), np.rot90(pat, 2), np.rot90(pat, 3)]
    return outs


class WFCModel:
    def __init__(self, example, N=2, periodic_input=True, symmetry=1):
        self.N = N
        example = np.asarray(example)
        H, W = example.shape
        pat_index = {}
        patterns = []
        weights = []

        def add(pat):
            key = pat.tobytes()
            if key in pat_index:
                weights[pat_index[key]] += 1
            else:
                pat_index[key] = len(patterns)
                patterns.append(pat.copy())
                weights.append(1)

        rmax = H if periodic_input else H - N + 1
        cmax = W if periodic_input else W - N + 1
        for r in range(rmax):
            for c in range(cmax):
                block = np.array([[example[(r + i) % H, (c + j) % W]
                                   for j in range(N)] for i in range(N)])
                for t in _transforms(block, symmetry):
                    add(t)

        self.patterns = np.array(patterns)          # (P, N, N)
        self.weights = np.array(weights, dtype=float)
        self.P = len(patterns)

        # adjacency[d] : (P, P) boolean; adjacency[d][a, b] True if pattern b may
        # sit in direction d of pattern a (overlap agrees).
        self.dirs = _DIRS
        self.adj = [np.zeros((self.P, self.P), dtype=bool) for _ in self.dirs]
        for di, (dr, dc) in enumerate(self.dirs):
            for a in range(self.P):
                pa = self.patterns[a]
                for b in range(self.P):
                    if self._compatible(pa, self.patterns[b], dr, dc):
                        self.adj[di][a, b] = True

    def _compatible(self, a, b, dr, dc):
        N = self.N
        if dr == 0 and dc == 1:      # b to the right of a
            return np.array_equal(a[:, 1:], b[:, :N - 1])
        if dr == 0 and dc == -1:     # b to the left
            return np.array_equal(a[:, :N - 1], b[:, 1:])
        if dr == 1 and dc == 0:      # b below
            return np.array_equal(a[1:, :], b[:N - 1, :])
        if dr == -1 and dc == 0:     # b above
            return np.array_equal(a[:N - 1, :], b[1:, :])
        return False

    def generate(self, H, W, rng, max_restarts=30):
        """Return (grid, telemetry). grid is (H, W) of tile ids."""
        for attempt in range(max_restarts):
            grid = self._run(H, W, rng)
            if grid is not None:
                return grid, {"restarts": attempt, "success": True}
        # Fallback: sample each cell independently by pattern frequency.
        flat = rng.choice(self.P, size=H * W, p=self.weights / self.weights.sum())
        grid = np.array([self.patterns[p][0, 0] for p in flat]).reshape(H, W)
        return grid.astype(np.int64), {"restarts": max_restarts, "success": False}

    def _run(self, H, W, rng):
        P = self.P
        wave = np.ones((H, W, P), dtype=bool)     # allowed patterns per cell
        collapsed = np.zeros((H, W), dtype=bool)

        def entropy(r, c):
            n = wave[r, c].sum()
            return n

        while True:
            # find min-entropy uncollapsed cell (>1 option)
            best, bcell = None, None
            for r in range(H):
                for c in range(W):
                    if collapsed[r, c]:
                        continue
                    n = wave[r, c].sum()
                    if n == 0:
                        return None  # contradiction
                    if n == 1:
                        collapsed[r, c] = True
                        continue
                    e = n + rng.random() * 0.1
                    if best is None or e < best:
                        best, bcell = e, (r, c)
            if bcell is None:
                break  # all collapsed

            r, c = bcell
            options = np.where(wave[r, c])[0]
            w = self.weights[options]
            choice = rng.choice(options, p=w / w.sum())
            wave[r, c, :] = False
            wave[r, c, choice] = True
            collapsed[r, c] = True

            if not self._propagate(wave, r, c, H, W):
                return None

        out = np.zeros((H, W), dtype=np.int64)
        for r in range(H):
            for c in range(W):
                idx = np.where(wave[r, c])[0]
                out[r, c] = self.patterns[idx[0]][0, 0]
        return out

    def _propagate(self, wave, r0, c0, H, W):
        stack = [(r0, c0)]
        while stack:
            r, c = stack.pop()
            cur = wave[r, c]
            for di, (dr, dc) in enumerate(self.dirs):
                nr, nc = r + dr, c + dc
                if not (0 <= nr < H and 0 <= nc < W):
                    continue
                # patterns allowed in the neighbour given current cell options
                allowed = self.adj[di][cur].any(axis=0)
                before = wave[nr, nc].copy()
                wave[nr, nc] &= allowed
                if not wave[nr, nc].any():
                    return False
                if (wave[nr, nc] != before).any():
                    stack.append((nr, nc))
        return True
