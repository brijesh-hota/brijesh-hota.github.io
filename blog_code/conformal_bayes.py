"""Experiment for the post on Bayesian and conformal prediction.

Bayesian linear regression with a known noise scale (sigma = 1) and a N(0, tau^2 I) prior, fitted to data whose
true coefficients are larger than the prior expects and whose noise is Student-t with 3 degrees of freedom.

For one test point per replication we compare
  1. the 90% central posterior predictive (credible) interval,
  2. conformal Bayes (Fong and Holmes, 2021) computed exactly: the model is conjugate, so the posterior after
     adding a candidate (x*, y) is available in closed form,
  3. conformal Bayes computed the usual way, by add-one-in importance sampling (AOI) from S posterior draws.
For the AOI weights at the true y we also compute the Pareto k-hat diagnostic of Vehtari et al. (PSIS).
"""
import numpy as np

from style import BLUE, GREY, ORANGE, OUT, plt

N, D, TAU, ALPHA, REPS = 50, 10, 0.5, 0.1, 2000
GRID = np.linspace(-10, 10, 201)


def gpd_khat(lw):
    """Pareto k-hat of importance weights given as log-weights (Zhang-Stephens fit with the weak prior of PSIS)."""
    S = len(lw)
    M = int(np.ceil(min(0.2 * S, 3 * np.sqrt(S))))
    w = np.exp(lw - lw.max())
    srt = np.sort(w)
    x = srt[-M:] - srt[-M - 1]
    x = x[x > 0]
    n = len(x)
    if n < 5:
        return -np.inf
    m = 30 + int(np.sqrt(n))
    b = 1 - np.sqrt(m / (np.arange(1, m + 1) - 0.5))
    b = b / (3 * x[int(n / 4 + 0.5) - 1]) + 1 / x[-1]
    k = np.log1p(-b[:, None] * x).mean(axis=1)
    ll = n * (np.log(-b / k) - k - 1)
    wt = 1 / np.exp(ll - ll[:, None]).sum(axis=1)
    keep = wt >= 10 * np.finfo(float).eps
    b_post = (b[keep] * wt[keep]).sum() / wt[keep].sum()
    k_post = np.log1p(-b_post * x).mean()
    return (n * k_post + 10 * 0.5) / (n + 10)


def posterior(X, y):
    P = X.T @ X + np.eye(X.shape[1]) / TAU ** 2
    C = np.linalg.inv(P)
    return C @ X.T @ y, C


def norm_pdf(r, v):
    return np.exp(-0.5 * r * r / v) / np.sqrt(2 * np.pi * v)


def pvals_exact(X, y, xs, ys):
    """Full conformal p-values of candidates ys at xs; score = exact posterior predictive density given all n+1."""
    out = np.empty(len(ys))
    for j, yc in enumerate(ys):
        Xa, ya = np.vstack([X, xs]), np.append(y, yc)
        mu, C = posterior(Xa, ya)
        v = 1 + np.einsum("ij,jk,ik->i", Xa, C, Xa)
        s = norm_pdf(ya - Xa @ mu, v)
        out[j] = np.mean(s <= s[-1])
    return out


def pvals_aoi(X, y, xs, ys, th):
    """The same p-values by add-one-in importance sampling from posterior draws th (S x D), with the Pareto
    k-hat of the weights for every candidate."""
    Fx, fs = th @ X.T, th @ xs                      # S x n, S
    Lik = norm_pdf(y[None, :] - Fx, 1.0)            # S x n
    out, khat = np.empty(len(ys)), np.empty(len(ys))
    for j, yc in enumerate(ys):
        lw = -0.5 * (yc - fs) ** 2
        w = np.exp(lw - lw.max())
        w /= w.sum()
        s = np.append(w @ Lik, w @ norm_pdf(yc - fs, 1.0))
        out[j] = np.mean(s <= s[-1])
        khat[j] = gpd_khat(lw)
    return out, khat


def interval(p):
    idx = np.flatnonzero(p > ALPHA)
    return (idx.min(), idx.max()) if len(idx) else (None, None)


BINS = [-np.inf, 0.5, 0.7, 1.0, np.inf]
BIN_LABELS = ["< 0.5", "0.5-0.7", "0.7-1", "> 1"]


def main():
    cred_cov, cred_w, ex_cov, ex_w = [], [], [], []
    is_cov = {200: [], 2000: []}
    endpoint = {200: [], 2000: []}     # (k-hat at an exact endpoint, |AOI endpoint - exact endpoint|), both endpoints
    for r in range(REPS):
        rng = np.random.default_rng(r)
        beta = rng.normal(0, 1.5, D)
        X = rng.normal(size=(N + 1, D))
        y = X @ beta + rng.standard_t(3, N + 1)
        X, y, xs, ys = X[:N], y[:N], X[N], y[N]
        mu, C = posterior(X, y)
        m, sd = xs @ mu, np.sqrt(1 + xs @ C @ xs)
        cred_cov.append(abs(ys - m) <= 1.645 * sd)
        cred_w.append(2 * 1.645 * sd)
        cand = np.append(GRID + m, ys)
        p_ex = pvals_exact(X, y, xs, cand)
        ex_cov.append(p_ex[-1] > ALPHA)
        lo_e, hi_e = interval(p_ex[:-1])
        ex_w.append(GRID[hi_e] - GRID[lo_e])
        L = np.linalg.cholesky(C)
        for S in (200, 2000):
            th = mu + rng.standard_normal((S, D)) @ L.T
            p_is, k = pvals_aoi(X, y, xs, cand, th)
            is_cov[S].append(p_is[-1] > ALPHA)
            lo_i, hi_i = interval(p_is[:-1])
            endpoint[S] += [(k[lo_e], abs(GRID[lo_i] - GRID[lo_e])), (k[hi_e], abs(GRID[hi_i] - GRID[hi_e]))]
    se = lambda v: np.sqrt(np.mean(v) * (1 - np.mean(v)) / len(v))
    lines = [f"n = {N}, d = {D}, tau = {TAU}, true beta ~ N(0, 1.5^2), t3 noise, {REPS} replications, alpha = {ALPHA}",
             f"credible interval      coverage {np.mean(cred_cov):.3f} (se {se(cred_cov):.3f})  median width {np.median(cred_w):.2f}",
             f"conformal Bayes exact  coverage {np.mean(ex_cov):.3f} (se {se(ex_cov):.3f})  median width {np.median(ex_w):.2f}"]
    binned = {}
    for S in (200, 2000):
        E = np.array(endpoint[S])
        lines.append(f"conformal Bayes AOI, S = {S}: coverage {np.mean(is_cov[S]):.3f}; "
                     f"disagrees with exact on covering the true y in {np.mean(np.array(is_cov[S]) != np.array(ex_cov)):.3f} of replications")
        b = np.digitize(E[:, 0], BINS[1:-1])
        binned[S] = [E[b == i, 1].mean() if (b == i).any() else np.nan for i in range(4)]
        lines.append("    endpoints: share in k-hat bins " + ", ".join(f"{l}: {np.mean(b == i):.3f}" for i, l in enumerate(BIN_LABELS)))
        lines.append("    mean |endpoint error| by k-hat bin " + ", ".join(f"{l}: {v:.3f}" for l, v in zip(BIN_LABELS, binned[S])))
        hi = E[:, 0] > 0.7
        lines.append(f"    k-hat > 0.7 at {hi.mean():.3f} of endpoints; mean endpoint error {E[~hi, 1].mean():.3f} (k-hat <= 0.7) "
                     f"vs {E[hi, 1].mean():.3f} (k-hat > 0.7); share of endpoints off by more than 0.5: "
                     f"{np.mean(E[~hi, 1] > 0.5):.3f} vs {np.mean(E[hi, 1] > 0.5):.3f}")
    txt = "\n".join(lines)
    print(txt)
    (OUT / "conformal_bayes_numbers.txt").write_text(txt + "\n")

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    labels = ["credible", "conformal\nBayes (exact)", "AOI\nS = 200", "AOI\nS = 2000"]
    covs = [np.mean(cred_cov), np.mean(ex_cov), np.mean(is_cov[200]), np.mean(is_cov[2000])]
    ax[0].bar(labels, covs, color=[ORANGE, BLUE, BLUE, BLUE], alpha=0.85)
    ax[0].axhline(1 - ALPHA, color=GREY, ls="--", lw=1)
    ax[0].set_ylim(0.5, 1)
    ax[0].set_ylabel("coverage")
    ax[0].set_title("Coverage of 90% intervals")
    xs_ = np.arange(4)
    ax[1].plot(xs_, binned[200], "o-", color=BLUE, label="S = 200")
    ax[1].plot(xs_, binned[2000], "o-", color=ORANGE, label="S = 2000")
    ax[1].set_xticks(xs_, BIN_LABELS)
    ax[1].set_yscale("log")
    ax[1].set_xlabel(r"Pareto $\hat k$ of the add-one-in weights at the endpoint")
    ax[1].set_ylabel("mean endpoint error")
    ax[1].set_title("Error in the interval's endpoints")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(OUT / "conformal_bayes.png")


if __name__ == "__main__":
    main()
