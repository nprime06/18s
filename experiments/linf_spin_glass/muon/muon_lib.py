"""Matrix (spectral / Muon) analogue of the l_inf spin glass.

Parameter W in R^{n x n}, loss 0.5 vec(W)^T H vec(W), vec column-major, d = n^2.
Spectral steepest descent ("scaled Muon"):  W <- W - eta ||G||_* polar(G),  G = H[W].
Spectral sharpness S_op = max_{||S||_op<=1} <S, H[S]>; for PSD H it is attained on O(n).
Lock: if S = msign(H[S]) then W = a S maps to a(1 - eta kappa(S)) S, kappa(S) = <S,H[S]>,
so the ray through S destabilises at eta = 2/kappa(S)."""
import numpy as np

def vec(M): return M.reshape(-1, order="F")
def unvec(v, n): return v.reshape(n, n, order="F")

def polar(G):
    U, s, Vt = np.linalg.svd(G)
    return U @ Vt, s.sum()

NS_COEF = (3.4445, -4.7750, 2.0315)
def ns_polar(G, steps=5):
    """Muon's quintic Newton-Schulz (Keller Jordan coefficients). Returns X, ||G||_* (exact)."""
    a, b, c = NS_COEF
    X = G / (np.linalg.norm(G) + 1e-30)
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    return X, np.linalg.svd(G, compute_uv=False).sum()

def kappa(H, S):
    v = vec(S); return float(v @ H @ v)

def fixed_resid(H, S):
    n = S.shape[0]; P, _ = polar(unvec(H @ vec(S), n))
    return float(np.linalg.norm(P - S) / np.sqrt(n))

def polar_power(H, S, maxit=500, tol=1e-12):
    """S <- msign(H[S]). Monotone ascent of <S,H S> for PSD H (MM argument)."""
    n = S.shape[0]
    for _ in range(maxit):
        T, _ = polar(unvec(H @ vec(S), n))
        if np.linalg.norm(T - S) < tol * np.sqrt(n): return T
        S = T
    return S

def haar(n, rng):
    Q, R = np.linalg.qr(rng.normal(size=(n, n)))
    return Q * np.sign(np.diag(R))

def S_op_lower(H, n, rng, starts_extra=(), restarts=60):
    starts = list(starts_extra)
    top = unvec(np.linalg.eigh(H)[1][:, -1], n); starts.append(polar(top)[0])
    starts += [haar(n, rng) for _ in range(restarts)]
    best, Sb = -np.inf, None
    for S0 in starts:
        S = polar_power(H, S0); k = kappa(H, S)
        if k > best: best, Sb = k, S
    return best, Sb

def S_op_upper(H, n, iters=200):
    """Dual bound: for any symmetric L, <S,HS> <= n*lmax(H - L(x)I) + tr L on O(n)."""
    L = np.zeros((n, n)); I = np.eye(n); best = np.inf
    for t in range(iters):
        e, V = np.linalg.eigh(H - np.kron(L, I)); v = V[:, -1]
        val = n * e[-1] + np.trace(L); best = min(best, val)
        Vm = unvec(v, n); g = I - n * (Vm.T @ Vm); g = (g + g.T) / 2
        L -= (0.5 * abs(e[-1]) + 1) / np.sqrt(t + 1) * g / (np.linalg.norm(g) + 1e-12)
    return best

def run(H, W0, eta, T=2000, ns=False):
    """Returns (diverged, polar direction at the end or at divergence)."""
    n = W0.shape[0]; W = W0.copy(); n0 = np.linalg.norm(W0)
    f = ns_polar if ns else polar
    for _ in range(T):
        G = unvec(H @ vec(W), n); P, nuc = f(G)
        W = W - eta * nuc * P
        nw = np.linalg.norm(W)
        if nw > 1e6 * n0: return True, polar(W)[0]
        if nw < 1e-9 * n0: return False, polar(W)[0]
    return False, polar(W)[0]

def make_H(n, lam, rank, rng, c=2.0):
    d = n * n
    A = rng.normal(size=(d, d)) / np.sqrt(d); J = (A + A.T) / np.sqrt(2); np.fill_diagonal(J, 0)
    Q1, Q2 = haar(n, rng), haar(n, rng)
    U0 = Q1[:, :rank] @ Q2[:, :rank].T            # rank-k partial isometry, ||U0||_* = k
    u = vec(U0) / np.sqrt(rank)
    return c * np.eye(d) + lam * np.outer(u, u) + J, U0

def dpolar_matrix(M):
    """d x d matrix of the derivative of polar() at M (vec column-major)."""
    n = M.shape[0]; U, s, Vt = np.linalg.svd(M); V = Vt.T
    den = s[:, None] + s[None, :]
    Dm = np.zeros((n * n, n * n))
    for k in range(n * n):
        E = np.zeros(n * n); E[k] = 1; X = U.T @ unvec(E, n) @ V
        Om = (X - X.T) / den
        Dm[:, k] = vec(U @ Om @ Vt)
    return Dm

def ray_mu(H, S):
    """Largest eigenvalue of D_polar(H[S]) H. Linearisation (derived in RESULTS): for eta*kappa>2 the
    ray through a fixed point S attracts nearby directions iff mu_max < 1."""
    n = S.shape[0]; M = unvec(H @ vec(S), n)
    ev = np.linalg.eigvals(dpolar_matrix(M) @ H)
    return float(ev.real.max())
