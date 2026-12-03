"""Sign-family optimizers as implicit Max-Cut solvers on quadratics L(w)=1/2 w^T H w.

Every optimizer is written in its l_inf-steepest (degree-1 homogeneous) form:
    w <- w - eta * a_t * d_t,   d_t in roughly [-1,1]^p,  a_t = ||.||_1 of the signal d_t is built from,
so a quadratic has a sharp divergence threshold. On a locked pattern s=sign(Hs), plain l_inf
descent has w -> (1 - eta*kappa(s)) w, kappa(s)=s^T H s, so it diverges iff eta*kappa(s) > 2.
All optimizers run batched over an eta grid (columns of W). States are renormalised every step
(the dynamics are scale-free) and the log-norm is tracked.
"""
import numpy as np

# ---------------------------------------------------------------- instances
P_STAR = 0.7633
L1 = {"flat": lambda p: p, "half": lambda p: p / 2, "quarter": lambda p: p / 4,
      "eighth": lambda p: p / 8, "gauss": lambda p: 2 * p / np.pi}


def spike(kind, p, rng):
    if kind == "gauss":
        u = rng.normal(size=p)
    else:
        k = {"flat": p, "half": p // 2, "quarter": p // 4, "eighth": p // 8}[kind]
        u = np.zeros(p); u[rng.choice(p, k, replace=False)] = rng.choice([-1., 1.], k)
    return u / np.linalg.norm(u)


def spiked_sk(p, kind, x, rng, c=2.0):
    """H = c I + lam u u^T + J, J GOE zero-diag ||J||~2, lam = x * lam*."""
    lam = x * 2 * P_STAR * p / L1[kind](p)
    A = rng.normal(size=(p, p)) / np.sqrt(p); J = (A + A.T) / np.sqrt(2); np.fill_diagonal(J, 0)
    u = spike(kind, p, rng)
    return c * np.eye(p) + lam * np.outer(u, u) + J, u, lam


def kappa(H, s):
    return float(s @ H @ s)

# ---------------------------------------------------------------- classic heuristics


def spi(H, s, maxit=1000):
    for _ in range(maxit):
        t = np.sign(H @ s); t[t == 0] = s[t == 0]
        if np.array_equal(t, s): break
        s = t
    return s


def greedy(H, s):
    s = s.copy(); h = H @ s; d = np.diag(H)
    while True:
        gain = -4 * (s * h - d)
        j = int(np.argmax(gain))
        if gain[j] <= 1e-10: return s
        h -= 2 * s[j] * H[:, j]; s[j] *= -1


def anneal(H, rng, sweeps=200, T0=None, T1=None):
    """Metropolis single-flip SA maximising s^T H s, geometric temperature schedule."""
    p = len(H); s = rng.choice([-1., 1.], p); h = H @ s; d = np.diag(H)
    scale = np.sqrt((H - np.diag(d)) ** 2).sum() / p  # typical |local field|
    T0 = T0 or 2.0 * scale; T1 = T1 or 0.01 * scale
    temps = np.geomspace(T0, T1, sweeps)
    for T in temps:
        order = rng.permutation(p); u = rng.random(p)
        for j in order:
            dE = -4 * (s[j] * h[j] - d[j])           # gain in s^T H s
            if dE >= 0 or u[j] < np.exp(dE / T):
                h -= 2 * s[j] * H[:, j]; s[j] *= -1
    return greedy(H, s)


def gw(H, rng, rounds=200, iters=300):
    """Goemans-Williamson via the mixing method (Burer-Monteiro coordinate ascent).
    Returns (best rounded s, mean rounded kappa, SDP value estimate)."""
    p = len(H); k = int(np.ceil(np.sqrt(2 * p))) + 1
    V = rng.normal(size=(p, k)); V /= np.linalg.norm(V, axis=1, keepdims=True)
    Hz = H - np.diag(np.diag(H)); G = Hz @ V; prev = -np.inf
    for it in range(iters):
        for i in range(p):
            gi = G[i]; nrm = np.linalg.norm(gi)
            if nrm < 1e-12: continue
            new = gi / nrm; dv = new - V[i]
            if np.abs(dv).max() > 0:
                G += np.outer(Hz[:, i], dv); V[i] = new
        val = np.trace(V.T @ Hz @ V) + np.trace(H)
        if val - prev < 1e-9 * abs(val): break
        prev = val
    R = rng.normal(size=(k, rounds)); S = np.sign(V @ R); S[S == 0] = 1
    vals = np.einsum("ir,ij,jr->r", S, H, S)
    return S[:, np.argmax(vals)], float(vals.mean()), float(val)


def sdp_upper(H, iters=200):
    """Valid upper bound on S_inf: min_d p*lmax(H-D)+tr D (subgradient, any d is valid)."""
    p = len(H); d = np.zeros(p); best = np.inf
    for t in range(iters):
        e, V = np.linalg.eigh(H - np.diag(d)); v = V[:, -1]
        best = min(best, p * e[-1] + d.sum())
        g = 1 - p * v * v
        d -= (0.5 * abs(e[-1]) + 1) / np.sqrt(t + 1) * g / (np.linalg.norm(g) + 1e-12)
    return best

# ---------------------------------------------------------------- optimizers (batched over eta)
# Each spec: dict(name=..., kind=..., hyper...). Gradient noise is relative: g + sigma*||g||_2/sqrt(p)*xi.


def run_opt(H, spec, etas, w0, rng, T=2000, up=np.log(1e6), down=np.log(1e-9)):
    """Returns per-eta: diverged (bool), step of decision, sign pattern of w at decision."""
    p = len(H); K = len(etas); etas = np.asarray(etas)[None, :]
    W = np.repeat(w0[:, None], K, 1).astype(float); W /= np.linalg.norm(W, axis=0)
    M = np.zeros_like(W); V = np.zeros_like(W); Wp = W.copy()
    logn = np.zeros(K); done = np.zeros(K, bool); div = np.zeros(K, bool)
    tdec = np.full(K, T); S = np.sign(W); Sp = np.sign(W)
    kind = spec["kind"]; sig = spec.get("sigma", 0.0)
    b1 = spec.get("b1", 0.0); b2 = spec.get("b2", 0.0); eps = spec.get("eps", 1e-8)
    q = spec.get("q", None)
    Hz = H - np.diag(np.diag(H)); dg = np.diag(H)
    for t in range(1, T + 1):
        if q is not None:      # minibatch Hessian: keep each off-diagonal coupling w.p. q, rescale
            Mk = rng.random(H.shape) < q; Mk = np.triu(Mk, 1); Mk = Mk | Mk.T
            G = (Hz * Mk) @ W / q + dg[:, None] * W
        else:
            G = H @ W
        G0 = G
        if sig > 0 and spec.get("anneal"):
            st = sig * max(0.0, 1 - t / (spec["anneal"] * T))
            if st > 0: G = G + st * np.linalg.norm(G, axis=0) / np.sqrt(p) * rng.normal(size=G.shape)
        elif sig > 0:
            G = G + sig * np.linalg.norm(G, axis=0) / np.sqrt(p) * rng.normal(size=G.shape)
        if kind == "sign":
            D = np.sign(G); a = np.abs(G0).sum(0)   # step scale from the clean gradient; only the sign is noisy
            step = etas * a * D
        elif kind == "hb":       # Polyak heavy ball on the l_inf step
            D = np.sign(G); a = np.abs(G).sum(0)
            step = etas * a * D - b1 * (W - Wp)
        elif kind == "signum":   # EMA momentum, step along sign(m)
            M = b1 * M + (1 - b1) * G
            D = np.sign(M); a = np.abs(M).sum(0)
            step = etas * a * D
        elif kind == "lion":
            C = b1 * M + (1 - b1) * G
            D = np.sign(C); a = np.abs(C).sum(0)
            M = b2 * M + (1 - b2) * G
            step = etas * a * D
        elif kind == "adam":     # bias-corrected Adam, eps relative to mean sqrt(v)
            M = b1 * M + (1 - b1) * G; V = b2 * V + (1 - b2) * G * G
            mh = M / (1 - b1 ** t); vh = np.sqrt(V / (1 - b2 ** t))
            D = mh / (vh + eps * vh.mean(0)); a = np.abs(mh).sum(0)
            step = etas * a * D
        else:
            raise ValueError(kind)
        Wn = W - step
        nr = np.linalg.norm(Wn, axis=0); nr[nr == 0] = 1e-300
        logn += np.log(nr)
        Wp = W / nr; W = Wn / nr; M = M / nr; V = V / nr ** 2
        newdiv = (~done) & (logn > up); newconv = (~done) & (logn < down)
        S[:, newdiv] = np.sign(W[:, newdiv]); Sp[:, newdiv] = np.sign(Wp[:, newdiv])
        tdec[newdiv | newconv] = t; div |= newdiv; done |= newdiv | newconv
        if done.all(): break
    S[:, ~done] = np.sign(W[:, ~done]); Sp[:, ~done] = np.sign(Wp[:, ~done])
    run_opt.flip = (S * Sp < 0).mean(0)
    return div, tdec, S, logn


OPTS = {
    "signGD":        dict(kind="sign"),
    "signSGD σ=.1":  dict(kind="sign", sigma=0.1),
    "signSGD σ=.2":  dict(kind="sign", sigma=0.2),
    "signSGD σ=.3":  dict(kind="sign", sigma=0.3),
    "signSGD σ=.5":  dict(kind="sign", sigma=0.5),
    "signSGD σ=1":   dict(kind="sign", sigma=1.0),
    "signSGD σ:.5→0": dict(kind="sign", sigma=0.5, anneal=0.5),
    "HB β=.1":       dict(kind="hb", b1=0.1),
    "HB β=.3":       dict(kind="hb", b1=0.3),
    "HB β=.5":       dict(kind="hb", b1=0.5),
    "HB β=.9":       dict(kind="hb", b1=0.9),
    "Signum β=.1":   dict(kind="signum", b1=0.1),
    "Signum β=.3":   dict(kind="signum", b1=0.3),
    "Signum β=.9":   dict(kind="signum", b1=0.9),
    "Lion .9/.99":   dict(kind="lion", b1=0.9, b2=0.99),
    "Lion .5/.99":   dict(kind="lion", b1=0.5, b2=0.99),
    "Adam .9/.999":  dict(kind="adam", b1=0.9, b2=0.999, eps=1e-8),
    "Adam 0/.999":   dict(kind="adam", b1=0.0, b2=0.999, eps=1e-8),
    "Adam .9/.95":   dict(kind="adam", b1=0.9, b2=0.95, eps=1e-8),
}


def first_div(H, spec, etas, w0, rng, T):
    div, tdec, S, _ = run_opt(H, spec, etas, w0, rng, T=T)
    first_div.flip = None
    if not div.any(): return None, None, False
    i = int(np.argmax(div)); first_div.flip = float(run_opt.flip[i]); first_div.t = int(tdec[i])
    return etas[i], S[:, i], bool(not div[i:].all())


def find_edge(H, spec, scale, w0, rng, T, lo=0.25, hi=1.6):
    """Two-stage scan: 25-pt coarse geometric grid over [lo,hi]*scale, then 21 pts inside the bracket."""
    g = np.geomspace(lo, hi, 25) * scale
    e, s, nm = first_div(H, spec, g, w0, rng, T)
    if e is None: return None, None, False, None
    i = int(np.argmin(abs(g - e)))
    if i == 0: return e, s, nm, first_div.flip
    e2, s2, nm2 = first_div(H, spec, np.geomspace(g[i - 1], g[i], 21), w0, rng, T)
    if e2 is None: return e, s, nm, None
    return e2, s2, nm or nm2, first_div.flip


def calibrate(H, S, spec, rng, T=3000):
    """Edge constant E = eta_c * S on an easy instance whose best pattern value is S."""
    w0 = rng.normal(size=len(H))
    e, _, _ = first_div(H, spec, np.geomspace(0.5, 120, 160) / S, w0, rng, T)
    if e is None: return np.nan
    e2, _, _ = first_div(H, spec, np.geomspace(0.93, 1.0, 30) * e, w0, rng, T)
    return float((e2 if e2 is not None else e) * S)
