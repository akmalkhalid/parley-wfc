"""PCGRL baseline: a level designer trained by reinforcement learning.

Procedural Content Generation via RL (Khalifa et al. 2020) in its *narrow* form:
the agent visits cells in random order and at each one keeps the tile or sets
one of the six. It starts from the WFC draft PARLEY repairs. Reward: the change in the
utility the DCOP baselines climb (pcg/dcop.py: valid 2x2 windows, minus
5 per extra region, missing or surplus entity), scaled by 0.2. An episode is three
sweeps of the grid. The policy sees a 32x32 crop centred on the cell and five
global numbers (surplus of regions, player, key, door, enemies), so one policy
runs at any grid size.

PPO in JAX (CPU). Needs jax, optax and numba (pip install "parley-wfc[baselines]").
"""
import pickle
import time

import numba as nb
import numpy as np

from . import dcop

CROP, SWEEPS, SCALE, W = 32, 3, 0.2, 5.0


@nb.njit(cache=True)
def _observe(g, pos, out):
    """Tile ids in the crop around each cell; 6 = outside the grid."""
    B, H, Wd = g.shape
    h = out.shape[1] // 2
    for b in range(B):
        r0, c0 = pos[b, 0] - h, pos[b, 1] - h
        for i in range(out.shape[1]):
            for j in range(out.shape[2]):
                r, c = r0 + i, c0 + j
                out[b, i, j] = g[b, r, c] if 0 <= r < H and 0 <= c < Wd else 6


@nb.njit(cache=True)
def _globals(g, ne, out):
    H, Wd = g.shape[1:]
    lab, st = np.empty((H, Wd), np.int64), np.empty(H * Wd, np.int64)
    for b in range(len(g)):
        n = np.zeros(6)
        for v in g[b].ravel():
            n[v] += 1
        x = (dcop._label(g[b], lab, st) - 1.0, n[2] - 1, n[3] - 1, n[4] - 1, n[5] - ne[b])
        for i in range(5):
            out[b, i] = min(max(x[i], -10.0), 10.0) / 5.0


@nb.njit(cache=True)
def _step(g, pos, act, ok, K, ne, u, viol):
    """Apply actions (0 keep, 1..6 set tile) in place; returns utility gains."""
    B = len(g)
    rew = np.zeros(B, np.float32)
    for b in range(B):
        r, c = pos[b]
        if act[b] == 0 or g[b, r, c] == act[b] - 1:
            continue
        g[b, r, c] = act[b] - 1
        n, v = dcop.utility(g[b], ok, K, W, W, ne[b])
        rew[b] = n - u[b]
        u[b], viol[b] = n, v
    return rew


class Env:
    def __init__(self, agent, drafts, n_enemies, rng):
        self.ok, self.K = agent.valid_win.astype(np.int64), agent.num_tiles
        self.drafts, self.rng = np.asarray(drafts, np.int64), rng
        self.targets = np.asarray(n_enemies, np.int64)
        self.shape = self.drafts.shape[1:]
        self.size = self.shape[0] * self.shape[1]
        self.horizon = SWEEPS * self.size

    def reset(self, idx):
        """Start (or restart) the environments from the given drafts, all in step."""
        self.g, self.ne = self.drafts[idx].copy(), self.targets[idx]
        s = [dcop.utility(x, self.ok, self.K, W, W, n) for x, n in zip(self.g, self.ne)]
        self.u = np.array([a for a, _ in s], float)
        self.viol = np.array([b for _, b in s], np.int64)
        self.order = np.stack([np.concatenate([self.rng.permutation(self.size)
                                               for _ in range(SWEEPS)]) for _ in idx])
        self.t = 0
        self.obs = np.empty((len(idx), CROP, CROP), np.int8)
        return self._obs()

    def _obs(self):
        o = self.order[:, min(self.t, self.horizon - 1)]
        self.pos = np.stack([o // self.shape[1], o % self.shape[1]], 1)
        _observe(self.g, self.pos, self.obs)
        glob = np.empty((len(self.g), 5), np.float32)
        _globals(self.g, self.ne, glob)
        return self.obs.copy(), glob

    def step(self, act):
        rew = _step(self.g, self.pos, act.astype(np.int64), self.ok, self.K, self.ne, self.u, self.viol)
        self.t += 1
        return self._obs(), rew * SCALE, self.t >= self.horizon


# ---- network ---------------------------------------------------------------
def init(key):
    import jax
    dims = [("c1", (4, 4, 7, 32)), ("c2", (3, 3, 32, 64)),
            ("near", (5 * 5 * 7, 128)), ("d", (4 * 4 * 64, 128)), ("h", (261, 128)),
            ("pi", (128, 7)), ("v", (128, 1))]
    p = {}
    for (n, s), k in zip(dims, jax.random.split(key, len(dims))):
        gain = {"pi": 0.01, "v": 1.0}.get(n, 2 ** 0.5)
        o = jax.nn.initializers.orthogonal(gain)
        p[n] = (o(k, s), np.zeros(s[-1], np.float32))
    return p


def apply(p, obs, glob):
    import jax
    import jax.numpy as jnp
    x = jax.nn.one_hot(obs, 7)
    m = CROP // 2
    near = x[:, m - 2:m + 3, m - 2:m + 3].reshape(len(x), -1)
    for n, s in (("c1", 4), ("c2", 2)):
        x = jax.lax.conv_general_dilated(x, p[n][0], (s, s), "SAME",
                                         dimension_numbers=("NHWC", "HWIO", "NHWC")) + p[n][1]
        x = jax.nn.relu(x)

    def dense(n, y):
        return y @ p[n][0] + p[n][1]
    y = jnp.concatenate([jax.nn.relu(dense("d", x.reshape(len(x), -1))),
                         jax.nn.relu(dense("near", near)), glob], 1)
    y = jax.nn.relu(dense("h", y))
    return dense("pi", y), dense("v", y)[:, 0]


def train(agent, drafts, n_enemies, steps, out, seed=0, n_env=128, T=128, epochs=2, mb=2048,
          gamma=0.99, lam=0.95, lr=3e-4, ent=0.01, log=None, budget_s=None):
    """PPO. Saves parameters to ``out`` whenever 5% of the steps have passed."""
    import jax
    import jax.numpy as jnp
    import optax
    rng = np.random.default_rng(seed)
    env = Env(agent, drafts, n_enemies, rng)
    p = init(jax.random.PRNGKey(seed))
    n_upd = steps // (n_env * T)
    sched = optax.linear_schedule(lr, 0.1 * lr, n_upd * epochs * (n_env * T // mb))
    opt = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(sched, eps=1e-5))
    st = opt.init(p)

    @jax.jit
    def act(p, obs, key):
        lo, v = apply(p, *obs)
        a = jax.random.categorical(key, lo)
        return a, jax.nn.log_softmax(lo)[jnp.arange(len(a)), a], v

    def loss(p, o, gl, a, lp0, adv, ret):
        lo, v = apply(p, o, gl)
        lp = jax.nn.log_softmax(lo)
        r = jnp.exp(lp[jnp.arange(len(a)), a] - lp0)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        pg = -jnp.minimum(r * adv, jnp.clip(r, 0.8, 1.2) * adv).mean()
        e = -(jnp.exp(lp) * lp).sum(1).mean()
        return pg + 0.5 * ((v - ret) ** 2).mean() - ent * e

    @jax.jit
    def update(p, st, *b):
        g = jax.grad(loss)(p, *b)
        d, st = opt.update(g, st, p)
        return optax.apply_updates(p, d), st

    key = jax.random.PRNGKey(seed + 1)
    obs = env.reset(rng.integers(0, len(drafts), n_env))
    t0, hist, done_u, done_v = time.time(), [], [], []
    for k in range(1, n_upd + 1):
        O, G, A, L, V, R, D = [], [], [], [], [], [], []
        for _ in range(T):
            key, sub = jax.random.split(key)
            a, lp, v = (np.asarray(x) for x in act(p, obs, sub))
            nxt, r, d = env.step(a)
            O.append(obs[0]); G.append(obs[1]); A.append(a); L.append(lp); V.append(v); R.append(r); D.append(d)
            if d:
                done_u.append(env.u.mean())
                done_v.append((env.viol == 0).mean())
                nxt = env.reset(rng.integers(0, len(drafts), n_env))
            obs = nxt
        key, sub = jax.random.split(key)
        nv = np.asarray(act(p, obs, sub)[2])
        adv, g = np.zeros((T, n_env), np.float32), 0.0
        for t in range(T - 1, -1, -1):
            cont = 0.0 if D[t] else 1.0
            g = R[t] + gamma * nv * cont - V[t] + gamma * lam * cont * g
            adv[t], nv = g, V[t]
        flat = [np.concatenate(x) for x in (O, G, A, L)]
        ad, ret = adv.reshape(-1), (adv + np.stack(V)).reshape(-1)
        for _ in range(epochs):
            perm = rng.permutation(len(ad))
            for i in range(0, len(ad), mb):
                j = perm[i:i + mb]
                p, st = update(p, st, *(x[j] for x in flat), ad[j], ret[j])
        over = budget_s is not None and time.time() - t0 > budget_s
        if k % max(1, n_upd // 50) == 0 or k == n_upd or over:
            row = {"steps": k * n_env * T, "time": time.time() - t0,
                   "utility": float(np.mean(done_u[-3:])) if done_u else None,
                   "valid": float(np.mean(done_v[-3:])) if done_v else None}
            hist.append(row)
            if log:
                log(row)
        if k % max(1, n_upd // 20) == 0 or k == n_upd or over:
            with open(out, "wb") as fh:
                pickle.dump({"params": jax.tree_util.tree_map(np.asarray, p), "history": hist}, fh)
        if over:
            break
    return p, hist


def load(path):
    """Parameters from a file this module wrote (a pickle: load only your own)."""
    with open(path, "rb") as fh:
        return pickle.load(fh)["params"]


def repair(agent, p, draft, n_enemies, rng):
    """One episode on one draft; returns the best level seen, valid levels first."""
    import jax
    if not hasattr(repair, "fwd"):
        repair.fwd = jax.jit(lambda p, o, g: apply(p, o, g)[0])
        repair.fwd(p, np.zeros((1, CROP, CROP), np.int8), np.zeros((1, 5), np.float32))    # compile outside the timing
    t0 = time.perf_counter()
    env = Env(agent, [draft], [n_enemies], rng)
    obs, d = env.reset(np.array([0])), False
    best, bk = env.g[0].copy(), (-int(env.viol[0]), env.u[0])
    while not d:
        lo = np.asarray(repair.fwd(p, *obs))[0]
        a = int(np.argmax(lo + rng.gumbel(size=7)))
        obs, _, d = env.step(np.array([a]))
        k = (-int(env.viol[0]), env.u[0])
        if k > bk:
            best, bk = env.g[0].copy(), k
    return best, {"time": time.perf_counter() - t0, "steps": env.horizon}
