"""Experiment for the post on why split conformal works on time series.

Regression with moving-average noise of order t, as in the toy example of
Barber and Pananjady. The predictor is the true regression function, so the
scores are |eps_i|, and only the dependence in the noise can break coverage.
We also plot the lower bound 1 - alpha - t/(n+1), which follows from their
beta-mixing bound because an MA(t) process has beta(t) = 0.
"""
import numpy as np

from style import BLUE, GREEN, GREY, ORANGE, OUT, RED, plt

rng = np.random.default_rng(2)
ALPHA = 0.1
NS = [9, 19, 49, 99, 199, 499]        # (1 - alpha)(n + 1) is an integer for each
TS = [0, 1, 5, 20]
TRIALS = 200_000
CHUNK = 20_000


def coverage(n, t):
    k = int(round((1 - ALPHA) * (n + 1)))
    hits = 0
    for _ in range(TRIALS // CHUNK):
        w = rng.standard_normal((CHUNK, n + 1 + t))
        c = np.cumsum(w, axis=1)
        c = np.concatenate([np.zeros((CHUNK, 1)), c], axis=1)
        eps = c[:, t + 1:] - c[:, :n + 1]          # eps_i = W_i + ... + W_{i+t}
        s = np.abs(eps)
        q = np.partition(s[:, :n], k - 1, axis=1)[:, k - 1]
        hits += np.sum(s[:, n] <= q)
    return hits / TRIALS


res = {t: [coverage(n, t) for n in NS] for t in TS}
se = np.sqrt(0.09 / TRIALS)

fig, ax = plt.subplots(figsize=(6.5, 3.6))
cols = {0: GREY, 1: BLUE, 5: GREEN, 20: ORANGE}
for t in TS:
    ax.plot(NS, res[t], "o-", color=cols[t], label=f"MA({t})" + (" (iid)" if t == 0 else ""))
    if t > 0:
        ax.plot(NS, [1 - ALPHA - t / (n + 1) for n in NS], ":", color=cols[t], lw=1)
ax.axhline(1 - ALPHA, color="black", ls="--", lw=1)
ax.set_xscale("log")
ax.set_xticks(NS)
ax.set_xticklabels([str(n) for n in NS])
ax.set_ylim(0.55, 0.95)
ax.set_xlabel("number of calibration points n")
ax.set_ylabel("coverage")
ax.legend(fontsize=8, loc="lower right")
ax.set_title("Coverage (solid) and the lower bound 1 − α − t/(n+1) (dotted)", fontsize=9)
fig.savefig(OUT / "ma_coverage.png")

with open(OUT / "ma_coverage_numbers.txt", "w") as fh:
    print(f"trials {TRIALS}, standard error about {se:.4f}", file=fh)
    for t in TS:
        print(f"t={t:2d}: " + ", ".join(f"n={n}: {c:.4f} (bound {1 - ALPHA - t / (n + 1):.3f})"
                                       for n, c in zip(NS, res[t])), file=fh)
print(open(OUT / "ma_coverage_numbers.txt").read())
