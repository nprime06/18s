"""Sign-family optimizers on toy networks: at EoS, does the optimizer's locked pattern s_t reach the
true l_inf sharpness S_inf(H) = max_s s^T H s (i.e. does it "solve Max-Cut" on its own Hessian)?

Optimizers are the same homogeneous l_inf forms as lib.py (step = eta * ||signal||_1 * direction).
Every `ev` steps: full Hessian H, S_inf(H) (best of SA / SPI+greedy / GW), kappa(s_t) for the
current update sign pattern, SDP value, and glassiness proxies of H.
Output: results/toy.jsonl (one line per run, with the time series).
"""
import os, sys, json, time
os.environ["OMP_NUM_THREADS"] = "1"; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np, torch
from lib import spi, greedy, anneal, gw, kappa
torch.set_default_dtype(torch.float64); torch.set_num_threads(1)


# ------------------------------------------------------------------ toy models
def make_task(name, seed):
    g = torch.Generator().manual_seed(seed)
    if name == "mlp-tanh":            # 5-16-1 tanh, 40 points, random teacher (113 params)
        X = torch.randn(40, 5, generator=g); y = torch.sin(X @ torch.randn(5, generator=g)) + 0.3 * X[:, 0] ** 2
        shapes = [(16, 5), (16,), (1, 16), (1,)]
        def f(ps, X): return (torch.tanh(X @ ps[0].T + ps[1]) @ ps[2].T + ps[3]).squeeze(-1)
    elif name == "mlp2-tanh":         # 4-10-10-1 tanh, 40 points (171 params)
        X = torch.randn(40, 4, generator=g); y = torch.tanh(X @ torch.randn(4, 3, generator=g)).sum(1)
        shapes = [(10, 4), (10,), (10, 10), (10,), (1, 10), (1,)]
        def f(ps, X):
            h = torch.tanh(X @ ps[0].T + ps[1]); h = torch.tanh(h @ ps[2].T + ps[3])
            return (h @ ps[4].T + ps[5]).squeeze(-1)
    elif name == "deep-linear":        # 3-layer 6x6 linear net fitting a random matrix (108 params)
        X = torch.randn(30, 6, generator=g); y = X @ torch.randn(6, 6, generator=g) / 2
        shapes = [(6, 6), (6, 6), (6, 6)]
        def f(ps, X): return X @ ps[0].T @ ps[1].T @ ps[2].T
    elif name == "mf":                 # matrix factorisation 8x8 rank 3 target, width 6 (96 params)
        A = torch.randn(8, 3, generator=g); M = A @ A.T / 3; X = torch.eye(8); y = M
        shapes = [(6, 8), (8, 6)]
        def f(ps, X): return X @ ps[0].T @ ps[1].T
    else:
        raise ValueError(name)
    sizes = [int(np.prod(s)) for s in shapes]
    def unflat(w):
        out, i = [], 0
        for s, n in zip(shapes, sizes): out.append(w[i:i + n].reshape(s)); i += n
        return out
    def loss(w, idx=None):
        Xi, yi = (X, y) if idx is None else (X[idx], y[idx])
        return 0.5 * ((f(unflat(w), Xi) - yi) ** 2).mean() * (1 if y.dim() == 1 else y.shape[1])
    w0 = torch.cat([torch.randn(n, generator=g) / np.sqrt(s[-1] if len(s) > 1 else 4) for s, n in zip(shapes, sizes)])
    return loss, w0, X.shape[0]


def s_inf(H, rng):
    p = len(H); R = lambda: rng.choice([-1., 1.], p)
    cands = [greedy(H, spi(H, R())) for _ in range(40)] + [anneal(H, rng, 300) for _ in range(2)]
    cands.append(greedy(H, spi(H, np.sign(np.linalg.eigh(H)[1][:, -1]) + 0.)))
    ks = [kappa(H, s) for s in cands]; i = int(np.argmax(ks))
    single = float(np.mean(ks[:40]))
    return ks[i], cands[i], single


# ------------------------------------------------------------------ optimizers (same forms as lib.run_opt)
def step(state, g, spec, eta, t):
    k = spec["kind"]
    if k == "sign":
        d = torch.sign(g); a = g.abs().sum(); return eta * a * d, d
    if k == "hb":
        d = torch.sign(g); a = g.abs().sum(); u = eta * a * d - spec["b1"] * state.get("dw", 0 * g); return u, d
    if k == "signum":
        m = state["m"] = spec["b1"] * state.get("m", 0 * g) + (1 - spec["b1"]) * g
        d = torch.sign(m); return eta * m.abs().sum() * d, d
    if k == "lion":
        m = state.get("m", 0 * g); c = spec["b1"] * m + (1 - spec["b1"]) * g
        state["m"] = spec["b2"] * m + (1 - spec["b2"]) * g
        d = torch.sign(c); return eta * c.abs().sum() * d, d
    if k == "adam":
        b1, b2 = spec["b1"], spec["b2"]
        m = state["m"] = b1 * state.get("m", 0 * g) + (1 - b1) * g
        v = state["v"] = b2 * state.get("v", 0 * g) + (1 - b2) * g * g
        mh = m / (1 - b1 ** t); vh = (v / (1 - b2 ** t)).sqrt()
        d = mh / (vh + spec.get("eps", 1e-8) * vh.mean()); return eta * mh.abs().sum() * d, torch.sign(d)
    raise ValueError(k)


TOY_OPTS = {
    "signGD": dict(kind="sign"),
    "signSGD b=1/4": dict(kind="sign", batch=0.25),
    "signSGD b=1/2": dict(kind="sign", batch=0.5),
    "HB β=.3": dict(kind="hb", b1=0.3),
    "Signum β=.3": dict(kind="signum", b1=0.3),
    "Lion .9/.99": dict(kind="lion", b1=0.9, b2=0.99),
    "Adam 0/.999": dict(kind="adam", b1=0.0, b2=0.999),
    "Adam .9/.999": dict(kind="adam", b1=0.9, b2=0.999),
}


def run(task, seed, oname, E, T=3000, ev=250, eta_mult=6.0):
    spec = TOY_OPTS[oname]; loss, w, n = make_task(task, seed); rng = np.random.default_rng(seed)
    H0 = torch.autograd.functional.hessian(loss, w).numpy(); S0, _, _ = s_inf(H0, rng)
    eta = eta_mult * E / (4.0 * S0)          # eta_mult=6: start at 1.5x the edge -> immediate EoS
    state, rows = {}, []; tg = torch.Generator().manual_seed(seed + 7)
    for t in range(1, T + 1):
        w.requires_grad_(True)
        if spec.get("batch"):
            idx = torch.randperm(n, generator=tg)[: max(1, int(spec["batch"] * n))]
            L = loss(w, idx)
        else:
            L = loss(w)
        g, = torch.autograd.grad(L, w); w = w.detach()
        u, d = step(state, g, spec, eta, t)
        state["dw"] = -u; w = w - u
        if not torch.isfinite(w).all() or L.item() > 1e6: rows.append(dict(t=t, diverged=True)); break
        if t % ev == 0 or t == 1:
            H = torch.autograd.functional.hessian(loss, w).numpy(); H = (H + H.T) / 2
            S, sbest, single = s_inf(H, rng); s = d.numpy().copy(); s[s == 0] = 1
            ev_ = np.linalg.eigvalsh(H)
            row = dict(t=t, loss=float(loss(w)), S_inf=S, k_lock=kappa(H, s),
                       k_lock_greedy=kappa(H, greedy(H, s)), single_local=single,
                       lmax=float(ev_[-1]), p_lmax=float(len(H) * ev_[-1]),
                       spike_share=float(ev_[-1] * (np.linalg.eigh(H)[1][:, -1] @ sbest) ** 2 / S),
                       fixedpt=float((np.sign(H @ sbest) == sbest).mean()))
            if t % (5 * ev) == 0: row["SDP"] = gw(H, rng, rounds=50, iters=200)[2]
            rows.append(row)
    return dict(task=task, seed=seed, opt=oname, E=E, eta=eta, p=len(w), rows=rows)


if __name__ == "__main__":
    from multiprocessing import Pool
    E = json.load(open("results/edges.json"))["100"]
    E["signSGD b=1/4"] = E["signSGD b=1/2"] = E["signGD"]
    M = float(os.environ.get("ETA_MULT", 6.0))
    tasks = sys.argv[1].split(",") if len(sys.argv) > 1 else ["mlp-tanh", "mlp2-tanh", "deep-linear", "mf"]
    opts = sys.argv[2].split(",") if len(sys.argv) > 2 else list(TOY_OPTS)
    jobs = [(t, s, o, E[o], 3000, 250, M) for t in tasks for s in range(3) for o in opts]
    with Pool(int(os.environ.get("NPROC", 4))) as pool, open(f"results/toy_m{M:g}.jsonl", "a") as f:
        for r in pool.starmap(run, jobs):
            f.write(json.dumps(r) + "\n"); f.flush()
            last = [x for x in r["rows"] if "S_inf" in x][-3:]
            print(r["task"], r["seed"], r["opt"], "eta*S/E:",
                  [round(r["eta"] * x["S_inf"] / r["E"], 3) for x in last],
                  "eta*k_lock/E:", [round(r["eta"] * x["k_lock"] / r["E"], 3) for x in last], flush=True)
