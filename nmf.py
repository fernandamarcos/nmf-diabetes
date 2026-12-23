"""Four solvers for  min 0.5*||X - WH||_F^2  subject to  W >= 0, H >= 0.

X is (patients x variables), W is (patients x k), H is (k x variables).

References
  MU    Lee & Seung, "Algorithms for non-negative matrix factorization", NIPS 2000
  PG    projected gradient, step 1/L (see also Lin, Neural Computation, 2007)
  ANLS  Kim & Park, block principal pivoting, SIAM J. Sci. Comput., 2011
  HALS  Cichocki & Phan, IEICE Trans. Fundamentals, 2009
"""
import time
import numpy as np

EPS = 1e-12


# ---------- one full iteration (update W, then H) per method ----------

def step_mu(X, W, H):
    W *= (X @ H.T) / (W @ (H @ H.T) + EPS)
    H *= (W.T @ X) / ((W.T @ W) @ H + EPS)
    return W, H


def _pg_block(A, G, B, inner):
    """Projected gradient on  min_{A>=0} 0.5 tr(A G A^T) - tr(A B^T)."""
    L = np.linalg.eigvalsh(G)[-1] + EPS          # Lipschitz constant of the gradient
    for _ in range(inner):
        A = np.maximum(0.0, A - (A @ G - B) / L)
    return A


def step_pg(X, W, H, inner=5):
    W = _pg_block(W, H @ H.T, X @ H.T, inner)
    H = _pg_block(H.T, W.T @ W, X.T @ W, inner).T
    return W, H


def nnls_bpp(G, B):
    """Exact  min_{x>=0} 0.5 x^T G x - b^T x  for every row b of B."""
    n, k = B.shape
    G = G + EPS * (np.trace(G) + 1.0) * np.eye(k)
    A = np.zeros((n, k))
    Y = -B.copy()                                # gradient (dual variables)
    F = np.zeros((n, k), dtype=bool)             # passive (free) set
    alpha = np.full(n, 3)
    beta = np.full(n, k + 1)
    tol = 1e-10
    bits = 1 << np.arange(k)
    for _ in range(20 * k):
        V = (F & (A < -tol)) | (~F & (Y < -tol))  # violated KKT conditions
        count = V.sum(1)
        bad = np.flatnonzero(count)
        if bad.size == 0:
            break
        better = bad[count[bad] < beta[bad]]
        rest = bad[count[bad] >= beta[bad]]
        beta[better] = count[better]
        alpha[better] = 3
        full = rest[alpha[rest] > 0]
        alpha[full] -= 1
        single = rest[~np.isin(rest, full)]      # backup rule, prevents cycling
        swap = np.concatenate([better, full])
        F[swap] ^= V[swap]
        if single.size:
            last = k - 1 - np.argmax(V[single][:, ::-1], axis=1)
            F[single, last] ^= True
        # rows sharing a passive set are solved together
        codes = F[bad] @ bits
        for code in np.unique(codes):
            rows = bad[codes == code]
            P = np.flatnonzero(code & bits)
            x = np.zeros((rows.size, k))
            if P.size:
                x[:, P] = np.linalg.solve(G[np.ix_(P, P)], B[np.ix_(rows, P)].T).T
            y = x @ G - B[rows]
            y[:, P] = 0.0
            A[rows], Y[rows] = x, y
    return np.maximum(A, 0.0)


def step_anls(X, W, H):
    W = nnls_bpp(H @ H.T, X @ H.T)
    H = nnls_bpp(W.T @ W, X.T @ W).T
    return W, H


def step_hals(X, W, H):
    XHt, HHt = X @ H.T, H @ H.T
    for j in range(W.shape[1]):
        W[:, j] = np.maximum(EPS, W[:, j] + (XHt[:, j] - W @ HHt[:, j]) / (HHt[j, j] + EPS))
    WtX, WtW = W.T @ X, W.T @ W
    for j in range(H.shape[0]):
        H[j] = np.maximum(EPS, H[j] + (WtX[j] - WtW[j] @ H) / (WtW[j, j] + EPS))
    return W, H


METHODS = {"MU": step_mu, "PG": step_pg, "ANLS": step_anls, "HALS": step_hals}


# ---------- monitoring ----------

def init_factors(X, k, seed):
    """Random start, identical for all methods given the same seed."""
    rng = np.random.default_rng(seed)
    scale = np.sqrt(X.mean() / k)
    return (scale * rng.uniform(0.1, 2.0, (X.shape[0], k)),
            scale * rng.uniform(0.1, 2.0, (k, X.shape[1])))


def normalize(W, H):
    """Give each row of H unit norm; the product WH does not change."""
    d = np.linalg.norm(H, axis=1) + EPS
    return W * d, H / d[:, None]


def rel_error(X, W, H, norm_x2):
    value = norm_x2 - 2 * np.sum((X @ H.T) * W) + np.sum((W.T @ W) * (H @ H.T))
    return np.sqrt(max(value, 0.0) / norm_x2)


def kkt_residual(X, W, H):
    """Norm of the projected gradient; zero at a stationary (KKT) point."""
    W, H = normalize(W, H)
    gW = W @ (H @ H.T) - X @ H.T
    gH = (W.T @ W) @ H - W.T @ X
    pW = np.where(W > 1e-10, gW, np.minimum(gW, 0.0))
    pH = np.where(H > 1e-10, gH, np.minimum(gH, 0.0))
    return np.sqrt(np.sum(pW ** 2) + np.sum(pH ** 2))


def fit(X, k, method, seed=0, max_iter=300, max_time=30.0, tol=1e-4):
    """Run one solver. Time spent on monitoring is not counted."""
    step = METHODS[method]
    W, H = init_factors(X, k, seed)
    norm_x2 = np.sum(X ** 2)
    res0 = kkt_residual(X, W, H)
    hist = [(0, 0.0, rel_error(X, W, H, norm_x2), 1.0)]
    elapsed = 0.0
    for it in range(1, max_iter + 1):
        start = time.perf_counter()
        W, H = step(X, W, H)
        elapsed += time.perf_counter() - start
        res = kkt_residual(X, W, H) / res0
        hist.append((it, elapsed, rel_error(X, W, H, norm_x2), res))
        if res < tol or elapsed > max_time:
            break
    W, H = normalize(W, H)
    return W, H, np.array(hist)