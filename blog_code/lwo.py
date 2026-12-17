"""Experiment for the post on leave-a-window-out (LWO).

The multivariate MA(1) example from Jiang, Barber, Pananjady and Xie:
X_i = w_{i-1} + w_i in R^d, Y_i = X_{i+1}, with a 2-nearest-neighbour predictor.
We compare split conformal, the leave-one-out jackknife and LWO.
"""
import numpy as np

from style import BLUE, GREY, ORANGE, OUT, plt

rng = np.random.default_rng(3)
ALPHA, N, K_NN, TAU = 0.1, 200, 2, 2
DIMS = [1, 5, 20, 50, 100]
TRIALS = 1000
KQ = int(np.ceil((1 - ALPHA) * (N + 1)))           # rank used for the quantile of n scores
KQ_SPLIT = int(np.ceil((1 - ALPHA) * (N // 2 + 1)))


def knn_predict(dist_row, Y, mask):
    """Mean of Y over the K_NN nearest points among those allowed by mask."""
    d = np.where(mask, dist_row, np.inf)
    nn = np.argpartition(d, K_NN)[:K_NN]
    return Y[nn].mean(axis=0)


def one_trial(d):
    w = rng.standard_normal((N + 3, d))
    X = w[:-1] + w[1:]                 # X_1 .. X_{N+2}
    Xs, Ys = X[:N + 1], X[1:N + 2]     # pairs (X_i, Y_i = X_{i+1}), i = 1..N+1
    Xtr, Ytr, x_new, y_new = Xs[:N], Ys[:N], Xs[N], Ys[N]
    D = np.linalg.norm(Xtr[:, None, :] - Xtr[None, :, :], axis=2)
    d_new = np.linalg.norm(Xtr - x_new, axis=1)
    idx = np.arange(N)
    out = {}

    # full-data prediction for the test point (used by jackknife and LWO)
    full_pred = knn_predict(d_new, Ytr, np.ones(N, bool))
    err_new = np.linalg.norm(y_new - full_pred)

    loo, lwo = np.empty(N), np.empty(N)
    for k in range(N):
        m_loo = idx != k
        m_lwo = (idx < k) | (idx > k + TAU)
        loo[k] = np.linalg.norm(Ytr[k] - knn_predict(D[k], Ytr, m_loo))
        lwo[k] = np.linalg.norm(Ytr[k] - knn_predict(D[k], Ytr, m_lwo))
    q_loo = np.sort(loo)[KQ - 1] if KQ <= N else np.inf
    q_lwo = np.sort(lwo)[KQ - 1] if KQ <= N else np.inf
    out["jackknife"] = (err_new <= q_loo, q_loo)
    out["LWO"] = (err_new <= q_lwo, q_lwo)

    # split conformal: train on the first half, calibrate on the second half
    h = N // 2
    tr = idx < h
    cal = np.array([np.linalg.norm(Ytr[i] - knn_predict(D[i], Ytr, tr)) for i in range(h, N)])
    q_sp = np.sort(cal)[KQ_SPLIT - 1]
    sp_pred = knn_predict(d_new, Ytr, tr)
    out["split conformal"] = (np.linalg.norm(y_new - sp_pred) <= q_sp, q_sp)
    return out


methods = ["split conformal", "jackknife", "LWO"]
cov = {m: [] for m in methods}
rad = {m: [] for m in methods}
for d in DIMS:
    hits = {m: [] for m in methods}
    radii = {m: [] for m in methods}
    for _ in range(TRIALS):
        o = one_trial(d)
        for m in methods:
            hits[m].append(o[m][0])
            radii[m].append(o[m][1])
    for m in methods:
        cov[m].append(np.mean(hits[m]))
        rad[m].append(np.median(radii[m]) / np.sqrt(d))
    print(d, {m: round(cov[m][-1], 3) for m in methods}, flush=True)

cols = {"split conformal": GREY, "jackknife": ORANGE, "LWO": BLUE}
fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
for m in methods:
    axes[0].plot(DIMS, cov[m], "o-", color=cols[m], label=m)
    axes[1].plot(DIMS, rad[m], "o-", color=cols[m], label=m)
axes[0].axhline(1 - ALPHA, color="black", ls="--", lw=1)
axes[0].set_ylabel("coverage")
axes[0].set_ylim(0.4, 1.0)
axes[1].set_ylabel("median radius / √d")
for ax in axes:
    ax.set_xlabel("dimension d")
    ax.set_xticks(DIMS)
axes[0].legend(fontsize=8, loc="lower left")
fig.savefig(OUT / "lwo_ma1.png")

se = np.sqrt(0.09 / TRIALS)
with open(OUT / "lwo_numbers.txt", "w") as fh:
    print(f"n={N}, trials={TRIALS} (s.e. about {se:.3f}), 2-NN, window tau={TAU}", file=fh)
    for m in methods:
        print(f"{m:16s} coverage " + ", ".join(f"d={d}: {c:.3f}" for d, c in zip(DIMS, cov[m])), file=fh)
        print(f"{'':16s} radius/sqrt(d) " + ", ".join(f"d={d}: {r:.3f}" for d, r in zip(DIMS, rad[m])), file=fh)
print(open(OUT / "lwo_numbers.txt").read())
