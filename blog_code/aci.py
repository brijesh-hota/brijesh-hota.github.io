"""Experiment for the post on adaptive conformal inference.

An AR(1) series whose noise level jumps up for a stretch and then comes back down.
We compare split conformal with a fixed calibration set, split conformal on a
rolling window of recent scores, and adaptive conformal inference (ACI).
"""
import numpy as np

from style import BLUE, GREEN, GREY, ORANGE, OUT, plt

rng = np.random.default_rng(1)
ALPHA, T = 0.1, 4000
PHI = 0.6

sd = np.ones(T)
sd[2000:3000] = 3.0          # a volatile stretch
e = sd * rng.standard_normal(T)
y = np.zeros(T)
for t in range(1, T):
    y[t] = PHI * y[t - 1] + e[t]

# Fit an AR(1) by least squares on the first 500 points, then freeze it.
phi_hat = np.dot(y[:499], y[1:500]) / np.dot(y[:499], y[:499])
pred = np.r_[0.0, phi_hat * y[:-1]]
scores = np.abs(y - pred)
START = 1000                  # evaluation starts here; 500..999 is the fixed calibration set


def conformal_q(s, a):
    n = len(s)
    if n == 0 or a <= 0:
        return np.inf
    if a >= 1:
        return -np.inf
    k = int(np.ceil((1 - a) * (n + 1)))
    return np.inf if k > n else np.sort(s)[k - 1]


def run(method, gamma=None, window=250):
    a = ALPHA
    miss, width, alphas = [], [], []
    q_fixed = conformal_q(scores[500:1000], ALPHA)
    for t in range(START, T):
        if method == "fixed":
            q = q_fixed
        elif method == "rolling":
            q = conformal_q(scores[t - window:t], ALPHA)
        else:
            q = conformal_q(scores[t - window:t], a)
        m = scores[t] > q
        miss.append(m)
        width.append(2 * q)
        alphas.append(a)
        if method == "aci":
            a += gamma * (ALPHA - m)
    return np.array(miss), np.array(width), np.array(alphas)


runs = {
    "fixed calibration set": run("fixed"),
    "rolling window": run("rolling"),
    "ACI, γ = 0.005": run("aci", gamma=0.005),
    "ACI, γ = 0.05": run("aci", gamma=0.05),
}
cols = {"fixed calibration set": GREY, "rolling window": GREEN, "ACI, γ = 0.005": BLUE, "ACI, γ = 0.05": ORANGE}

t_axis = np.arange(START, T)
fig, axes = plt.subplots(3, 1, figsize=(8, 7), sharex=True)
axes[0].plot(np.arange(T), y, color=GREY, lw=0.6)
axes[0].axvspan(2000, 3000, color=ORANGE, alpha=0.1)
axes[0].set_ylabel("y")
axes[0].set_title("The series (noise is three times larger in the shaded stretch)")
win = 200
for name, (miss, width, _) in runs.items():
    roll = 1 - np.convolve(miss, np.ones(win) / win, mode="valid")
    axes[1].plot(t_axis[win - 1:], roll, color=cols[name], lw=1.2, label=name)
    axes[2].plot(t_axis, np.minimum(width, 30), color=cols[name], lw=1, label=name)
axes[1].axhline(1 - ALPHA, color="black", ls="--", lw=1)
axes[1].set_ylabel(f"coverage over last {win}")
axes[1].set_ylim(0.4, 1.02)
axes[1].legend(fontsize=8, ncol=2, loc="lower left")
axes[2].set_ylabel("interval width")
axes[2].set_xlabel("time")
for ax in axes:
    ax.axvspan(2000, 3000, color=ORANGE, alpha=0.08)
fig.savefig(OUT / "aci_shift.png")

with open(OUT / "aci_numbers.txt", "w") as fh:
    print(f"phi_hat = {phi_hat:.3f}", file=fh)
    for name, (miss, width, alphas) in runs.items():
        seg = lambda lo, hi: 1 - miss[lo - START:hi - START].mean()  # noqa: E731
        first100 = 1 - miss[2000 - START:2100 - START].mean()
        print(f"{name:24s} overall {1 - miss.mean():.3f} | calm {seg(1000, 2000):.3f} | "
              f"volatile {seg(2000, 3000):.3f} (first 100: {first100:.3f}) | after {seg(3000, 4000):.3f} | "
              f"median width {np.median(width):.2f} | min alpha {alphas.min():.3f}", file=fh)
print(open(OUT / "aci_numbers.txt").read())
