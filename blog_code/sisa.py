"""Experiment for the post on machine unlearning.

SISA-style sharding on the scikit-learn digits data (8x8 images, 10 classes).
Each shard trains its own logistic regression; predictions are combined by
majority vote. Deleting a point means retraining only the shard that held it.
"""
import time

import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from style import BLUE, ORANGE, OUT, plt

X, y = load_digits(return_X_y=True)
SHARDS = [1, 2, 4, 8, 16, 32]
REPEATS = 10


def fit(Xs, ys):
    return LogisticRegression(max_iter=2000).fit(Xs, ys)


acc = {s: [] for s in SHARDS}
cost = {s: [] for s in SHARDS}
for r in range(REPEATS):
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=r, stratify=y)
    sc = StandardScaler().fit(Xtr)
    Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    rng = np.random.default_rng(r)
    perm = rng.permutation(len(Xtr))
    for s in SHARDS:
        parts = np.array_split(perm, s)
        t0 = time.perf_counter()
        models = [fit(Xtr[p], ytr[p]) for p in parts]
        total = time.perf_counter() - t0
        votes = np.stack([m.predict(Xte) for m in models])          # shards x test
        counts = np.apply_along_axis(lambda v: np.bincount(v, minlength=10), 0, votes)
        acc[s].append(np.mean(counts.argmax(axis=0) == yte))
        # cost of one deletion = retraining the one shard that held the point
        t0 = time.perf_counter()
        fit(Xtr[parts[0]], ytr[parts[0]])
        cost[s].append(time.perf_counter() - t0)

base = np.mean(cost[1])
mean_acc = [np.mean(acc[s]) for s in SHARDS]
rel_cost = [np.mean(cost[s]) / base for s in SHARDS]

fig, ax1 = plt.subplots(figsize=(6.2, 3.4))
ax1.plot(SHARDS, mean_acc, "o-", color=BLUE, label="test accuracy")
ax1.set_xscale("log", base=2)
ax1.set_xticks(SHARDS)
ax1.set_xticklabels([str(s) for s in SHARDS])
ax1.set_xlabel("number of shards S")
ax1.set_ylabel("test accuracy", color=BLUE)
ax2 = ax1.twinx()
ax2.plot(SHARDS, rel_cost, "s--", color=ORANGE, label="time to delete one point")
ax2.set_ylabel("deletion cost (relative to S = 1)", color=ORANGE)
ax2.set_ylim(0, 1.05)
ax2.grid(False)
ax2.spines["right"].set_visible(True)
fig.savefig(OUT / "sisa_digits.png")

with open(OUT / "sisa_numbers.txt", "w") as fh:
    print(f"train size {int(len(X) * 0.7)}, repeats {REPEATS}", file=fh)
    for s, a, c in zip(SHARDS, mean_acc, rel_cost):
        print(f"S={s:2d}: accuracy {a:.3f} (sd {np.std(acc[s]):.3f}), points per shard {int(len(X) * 0.7 / s)}, "
              f"relative deletion cost {c:.3f}", file=fh)
print(open(OUT / "sisa_numbers.txt").read())
