"""Experiments for the post "What split conformal prediction guarantees".

1. Training errors vs calibration errors for setting the interval width.
2. Constant-width vs scaled intervals on data whose noise grows with x.
3. Coverage of a single calibration set (the Beta distribution).
"""
import numpy as np
from scipy import stats
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression

from style import BLUE, GREY, ORANGE, OUT, plt

rng = np.random.default_rng(0)
ALPHA = 0.1


def f_true(x):
    return 2 * np.sin(2 * np.pi * x)


def noise_sd(x):
    return 0.1 + 0.9 * x


def sample(n):
    x = rng.uniform(0, 1, n)
    y = f_true(x) + noise_sd(x) * rng.standard_normal(n)
    return x, y


def conformal_q(scores, alpha=ALPHA):
    n = len(scores)
    k = int(np.ceil((1 - alpha) * (n + 1)))
    return np.inf if k > n else np.sort(scores)[k - 1]


# ---------------------------------------------------------------- data and model
x_tr, y_tr = sample(1000)
x_cal, y_cal = sample(1000)
x_te, y_te = sample(20000)

model = GradientBoostingRegressor(n_estimators=500, max_depth=6, learning_rate=0.1, random_state=0)
model.fit(x_tr[:, None], y_tr)
pred = lambda x: model.predict(x[:, None])  # noqa: E731

# ---------------------------------------------------------------- 1. training vs calibration errors
q_train = conformal_q(np.abs(y_tr - pred(x_tr)))
q_cal = conformal_q(np.abs(y_cal - pred(x_cal)))
cov_train = np.mean(np.abs(y_te - pred(x_te)) <= q_train)
cov_cal = np.mean(np.abs(y_te - pred(x_te)) <= q_cal)

# ---------------------------------------------------------------- 2. constant vs scaled band
# Fit the model for |residual| on a separate half of the training data.
half = len(x_tr) // 2
f_a = GradientBoostingRegressor(n_estimators=150, max_depth=2, learning_rate=0.05, subsample=0.7, random_state=0).fit(x_tr[:half, None], y_tr[:half])
sd_model = LinearRegression()  # a simple model for how the noise level changes with x
sd_model.fit(x_tr[half:, None], np.abs(y_tr[half:] - f_a.predict(x_tr[half:, None])))
fa = lambda x: f_a.predict(x[:, None])  # noqa: E731
sd = lambda x: np.maximum(sd_model.predict(x[:, None]), 0.02)  # noqa: E731

q_const = conformal_q(np.abs(y_cal - fa(x_cal)))
q_scaled = conformal_q(np.abs(y_cal - fa(x_cal)) / sd(x_cal))
in_const = np.abs(y_te - fa(x_te)) <= q_const
in_scaled = np.abs(y_te - fa(x_te)) <= q_scaled * sd(x_te)
w_const = 2 * q_const
w_scaled = np.mean(2 * q_scaled * sd(x_te))

bins = np.linspace(0, 1, 11)
idx = np.digitize(x_te, bins) - 1
cov_bin_const = np.array([in_const[idx == b].mean() for b in range(10)])
cov_bin_scaled = np.array([in_scaled[idx == b].mean() for b in range(10)])

fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
grid = np.linspace(0, 1, 400)
for ax, name, lo, hi, col in [
    (axes[0], "Constant width", fa(grid) - q_const, fa(grid) + q_const, ORANGE),
    (axes[1], "Scaled by estimated noise", fa(grid) - q_scaled * sd(grid), fa(grid) + q_scaled * sd(grid), BLUE),
]:
    ax.scatter(x_cal, y_cal, s=4, color=GREY, alpha=0.4, label="calibration data")
    ax.fill_between(grid, lo, hi, color=col, alpha=0.25, label="90% interval")
    ax.plot(grid, fa(grid), color=col, lw=1.5, label="prediction")
    ax.set_title(name)
    ax.set_xlabel("x")
axes[0].set_ylabel("y")
axes[0].legend(loc="lower left", fontsize=8)
fig.savefig(OUT / "split_conformal_bands.png")

fig, ax = plt.subplots(figsize=(6, 3.2))
mid = (bins[:-1] + bins[1:]) / 2
ax.bar(mid - 0.02, cov_bin_const, width=0.04, color=ORANGE, label="constant width")
ax.bar(mid + 0.02, cov_bin_scaled, width=0.04, color=BLUE, label="scaled")
ax.axhline(1 - ALPHA, color="black", ls="--", lw=1, label="target 90%")
ax.set_ylim(0.5, 1.02)
ax.set_xlabel("x (bins of width 0.1)")
ax.set_ylabel("coverage in bin")
ax.legend(loc="lower left", fontsize=8)
fig.savefig(OUT / "split_conformal_coverage_by_x.png")

# ---------------------------------------------------------------- 3. coverage of one calibration set
# Use the true score distribution |N(0, sd(x)^2)| under the fitted model, estimated on a big sample.
big_x, big_y = sample(200000)
big_scores = np.abs(big_y - pred(big_x))
sorted_big = np.sort(big_scores)
fig, ax = plt.subplots(figsize=(6, 3.2))
summary = {}
for n_cal, col in [(100, ORANGE), (1000, BLUE)]:
    covs = []
    for _ in range(2000):
        xc, yc = sample(n_cal)
        q = conformal_q(np.abs(yc - pred(xc)))
        covs.append(np.searchsorted(sorted_big, q, side="right") / len(sorted_big))
    covs = np.array(covs)
    k = int(np.ceil((1 - ALPHA) * (n_cal + 1)))
    a, b = k, n_cal + 1 - k
    ax.hist(covs, bins=40, density=True, color=col, alpha=0.45, label=f"n = {n_cal}: simulated")
    g = np.linspace(0.8, 1.0, 400)
    ax.plot(g, stats.beta.pdf(g, a, b), color=col, lw=1.5, label=f"n = {n_cal}: Beta({a}, {b})")
    summary[n_cal] = (covs.mean(), covs.std(), stats.beta.std(a, b), np.mean(covs < 0.88))
ax.axvline(1 - ALPHA, color="black", ls="--", lw=1)
ax.set_xlim(0.8, 1.0)
ax.set_xlabel("coverage on future data, for one calibration set")
ax.set_ylabel("density")
ax.legend(fontsize=8)
fig.savefig(OUT / "split_conformal_beta.png")

with open(OUT / "split_conformal_numbers.txt", "w") as fh:
    print(f"training-error interval: coverage {cov_train:.3f} (q={q_train:.3f})", file=fh)
    print(f"calibration interval:    coverage {cov_cal:.3f} (q={q_cal:.3f})", file=fh)
    print(f"constant band: overall {in_const.mean():.3f}, avg width {w_const:.3f}", file=fh)
    print(f"scaled band:   overall {in_scaled.mean():.3f}, avg width {w_scaled:.3f}", file=fh)
    print("coverage by bin const :", np.round(cov_bin_const, 3).tolist(), file=fh)
    print("coverage by bin scaled:", np.round(cov_bin_scaled, 3).tolist(), file=fh)
    for n_cal, (m, s, sb, p) in summary.items():
        print(f"n={n_cal}: mean {m:.4f}, sd {s:.4f}, Beta sd {sb:.4f}, P(cov<0.88) {p:.3f}", file=fh)
print(open(OUT / "split_conformal_numbers.txt").read())
