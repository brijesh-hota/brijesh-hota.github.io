---
title: "Conformal prediction beyond exchangeability: paying for the swap"
date: 2026-07-23
permalink: /posts/2026/07/conformal-beyond-exchangeability/
excerpt: "Barber, Candès, Ramdas and Tibshirani (2023) put fixed weights on the calibration points and bound the lost coverage by how much the data change when you swap each point with the test point. It's the paper that finally made 'how wrong is split conformal on my data?' a precise question for me."
tags:
  - conformal prediction
  - distribution shift
---

The online methods in the last two posts give up on coverage at each time step and only guarantee it on average over time. That is a big concession. Often I don't want an online procedure at all: I have one batch of calibration data, I build one interval, and I want to know how much I should trust it.

So the question becomes: if the data are *not* exchangeable, how much coverage does split conformal prediction lose? Rina Foygel Barber, Emmanuel Candès, Aaditya Ramdas and Ryan Tibshirani answer it in [*Conformal Prediction Beyond Exchangeability*](https://arxiv.org/abs/2202.13415) (Annals of Statistics, 2023). They also show how to lose less, by weighting the calibration points.

## Weighted quantiles

Give each calibration point a fixed weight $$w_i \in [0, 1]$$, chosen before seeing the data, and give the test point weight 1. Normalise:

$$
\tilde w_i = \frac{w_i}{w_1 + \dots + w_n + 1}, \qquad \tilde w_{n+1} = \frac{1}{w_1 + \dots + w_n + 1}.
$$

Then take $$\hat q$$ to be the $$(1-\alpha)$$ quantile of the distribution that puts mass $$\tilde w_i$$ on score $$S_i$$ and mass $$\tilde w_{n+1}$$ at $$+\infty$$. With all weights equal to 1 this is ordinary split conformal prediction. The mass at $$+\infty$$ is the weighted version of the "+1" from the [first post](/posts/2026/06/split-conformal-prediction/).

For a time series, a natural choice is weights that decay into the past, $$w_i = \rho^{\,n+1-i}$$ for some $$\rho < 1$$, so recent calibration points count more.

```python
import numpy as np

def weighted_conformal_q(scores, weights, alpha=0.1):
    """Weighted split conformal threshold; test point gets weight 1 at +infinity."""
    order = np.argsort(scores)
    s, w = scores[order], weights[order]
    p = np.append(w, 1.0) / (w.sum() + 1.0)          # last entry is the test point
    cum = np.cumsum(p[:-1])
    idx = np.searchsorted(cum, 1 - alpha)            # first score where mass reaches 1 - alpha
    return s[idx] if idx < len(s) else np.inf
```

## The guarantee

Write $$Z = (Z_1, \dots, Z_n, Z_{n+1})$$ for the calibration data and the test point, and $$Z^i$$ for the same vector with $$Z_i$$ and $$Z_{n+1}$$ swapped. The paper shows

$$
\Pr\{Y_{n+1} \in \hat C(X_{n+1})\} \ge 1 - \alpha - \sum_{i=1}^n \tilde w_i \, d_{\mathrm{TV}}(Z, Z^i).
$$

Each term asks a concrete question: if I swapped calibration point $$i$$ with the test point, how different would the data look? If the data are exchangeable, every swap leaves the distribution unchanged, every term is zero, and we get the usual guarantee back.

This is the sentence that made the paper click for me. The original proof needs the test score to be equally likely to be in any position. Here, the lost coverage is exactly a weighted measure of how far that fails, point by point.

The weights then do the obvious job. A point that would change things a lot when swapped (one from long ago, in a drifting series) should get a small weight, so its term is small. A point that is nearly swappable with the test point (one from the recent past) can get a large weight.

## Two things the bound cannot do

**It cannot be computed.** The total-variation terms are about the distribution of the whole data vector, and you only ever see one draw of it. So the bound explains why weighting helps and tells you what kind of data are dangerous. It does not tell you the coverage of a given method on a given dataset. I spent a while hoping I could estimate these terms from the data, and for a single time series I don't think you can without assuming more.

**It cannot escape a variance trade-off.** Putting most of the weight on the last few points shrinks the bound, but leaves few effective calibration points, and the threshold becomes noisy. Remember from the first post that with a small calibration set the coverage of the set you actually have can be several points away from the average. Heavy down-weighting brings that problem back.

And for a series that is strongly persistent, swapping even a recent calibration point with the test point can change the joint distribution a lot. There the bound may say very little, whatever weights you choose.

## A second result I skipped

The paper also handles a separate issue: full conformal prediction with model-fitting algorithms that treat data points asymmetrically, for example ones that weight recent points more when fitting. The classical theory needs the algorithm to be symmetric in its inputs, and they show how to get a guarantee without that. I've left it out here because it needs more setup, but it matters a lot for time series, where the natural models are almost never symmetric.

The [next post](/posts/2026/08/split-conformal-time-series/) covers a 2026 paper that takes this line of thinking much further for time series specifically, and gets a bound that is tight.
