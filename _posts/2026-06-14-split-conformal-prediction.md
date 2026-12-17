---
title: "What split conformal prediction guarantees"
date: 2026-06-14
permalink: /posts/2026/06/split-conformal-prediction/
excerpt: "I fit a boosted tree model, set its 90% interval from its own training errors, and it covered 31% of new points. Split conformal prediction fixes this in a few lines of NumPy. This post goes through why it works, what the +1 is for, and what the guarantee does not say."
tags:
  - conformal prediction
  - uncertainty quantification
---

Here is a small experiment. I simulated 1,000 points from a noisy sine curve, fit a gradient boosted tree model with deep trees, and asked for a 90% prediction interval. The obvious way to set the width is to look at how big the model's errors are on the data it was trained on, and take the 90th percentile. On 20,000 new points, that interval covered the truth **31% of the time**.

Nothing is wrong with the model. It just knows its training data too well, so its training errors are much smaller than its errors on new data. Any method that sets the width from the training errors will have this problem, and the more flexible the model, the worse it gets.

Split conformal prediction is the simplest fix I know, and it comes with a guarantee that holds for any model. With the same model and the same data, it covered **89.2%** of the new points. This post goes through how it works, why the guarantee holds, and the things the guarantee does not say, which turned out to be the more interesting part for me. I follow Rina Foygel Barber's conformal prediction tutorial at CIRM (2024) and Angelopoulos and Bates' [*A Gentle Introduction to Conformal Prediction*](https://arxiv.org/abs/2107.07511).

The code for every figure is in [split_conformal.py](https://github.com/brijesh-hota/brijesh-hota.github.io/blob/master/blog_code/split_conformal.py).

## The method

1. Split the data into a training set and a calibration set of size $$n$$.
2. Fit $$\hat f$$ on the training set only.
3. For each calibration point, compute the score $$S_i = \lvert Y_i - \hat f(X_i) \rvert$$.
4. Let $$k = \lceil (1-\alpha)(n+1) \rceil$$ and let $$\hat q$$ be the $$k$$-th smallest score. If $$k > n$$, set $$\hat q = \infty$$.
5. For a new point $$x$$, report $$[\hat f(x) - \hat q,\ \hat f(x) + \hat q]$$.

```python
import numpy as np

def split_conformal(f, X_cal, y_cal, X_new, alpha=0.1):
    scores = np.abs(y_cal - f(X_cal))
    n = len(scores)
    k = int(np.ceil((1 - alpha) * (n + 1)))
    q = np.inf if k > n else np.sort(scores)[k - 1]
    return f(X_new) - q, f(X_new) + q
```

That is the whole method. The only difference from the failed attempt above is that the errors come from data the model has not seen.

## Why it works

The interval covers the new value $$Y_{n+1}$$ exactly when the new score $$S_{n+1} = \lvert Y_{n+1} - \hat f(X_{n+1}) \rvert$$ is at most $$\hat q$$.

Now assume the $$n$$ calibration points and the test point are *exchangeable*: their joint distribution stays the same if you shuffle their order. Independent draws from one distribution are exchangeable. Because $$\hat f$$ was fitted on separate data, the $$n+1$$ scores are then exchangeable as well. So if you sort all $$n+1$$ scores, the test score is equally likely to sit in any of the $$n+1$$ positions (assuming no ties).

The test score is at most $$\hat q$$ exactly when it sits in one of the first $$k$$ positions. That has probability $$k/(n+1)$$, and the choice of $$k$$ makes this at least $$1-\alpha$$. With no ties it is also less than $$1 - \alpha + 1/(n+1)$$, so the interval is not much wider than it needs to be.

When I first read this I kept looking for the catch, because the proof never uses anything about $$\hat f$$. That is the point: a bad model gives wide intervals, not wrong ones. The model only affects how useful the interval is, never whether the guarantee holds.

## What the +1 is for

The $$n+1$$ counts the test point. Take $$n = 20$$ and $$\alpha = 0.1$$. Without the +1 you would take the 18th smallest score, and the coverage would be $$18/21 \approx 0.857$$, short of 90%. With it, $$k = \lceil 0.9 \times 21 \rceil = 19$$ and the coverage is $$19/21 \approx 0.905$$.

With only $$n = 5$$ calibration points, $$k = \lceil 5.4 \rceil = 6 > 5$$ and the interval is infinite. I found this odd at first, but it is the honest answer. The test score's rank is uniform over six positions, so even the largest calibration score only catches it with probability $$5/6 \approx 0.83$$. No finite cut-off gets you to 90%.

## The guarantee is an average over x

The 90% is averaged over all test points. It is not a promise at each $$x$$. To see what that means, I made the noise grow with $$x$$: its standard deviation goes from 0.1 at $$x = 0$$ to 1 at $$x = 1$$.

![Constant-width and scaled conformal intervals](/images/blog/split_conformal_bands.png)

The left panel is split conformal prediction with the absolute residual score. The interval has the same width everywhere. Overall it covers 89% of new points, as promised, but look at where:

![Coverage by x for the two intervals](/images/blog/split_conformal_coverage_by_x.png)

On the left, where the noise is small, it covers essentially every point. On the right, where the noise is large, it covers only 67%. The average is fine; the parts are not. If the right-hand side were the region you cared about, the guarantee would be no comfort.

The fix Barber describes in her tutorial is to change the score. Fit a second model $$\hat\sigma(x)$$ for how large the errors are at $$x$$, and use

$$
S_i = \frac{\lvert Y_i - \hat f(X_i) \rvert}{\hat\sigma(X_i)}.
$$

The interval becomes $$\hat f(x) \pm \hat q\,\hat\sigma(x)$$, which widens where the noise is larger. The proof above goes through unchanged, because it only needs the scores to be exchangeable. In the right-hand panel I used a straight-line fit for $$\hat\sigma$$ on a separate part of the training data. Coverage across the bins now stays between 85% and 94%, and the interval is narrower on average (1.85 against 2.06). It is not perfect, because $$\hat\sigma$$ is only an estimate, but it is much closer to what you would want.

The general lesson I took from this is that the score function is where all the modelling goes. Conformal prediction guarantees the average; the score decides how that average is spread over the inputs.

## The guarantee is an average over calibration sets

There is a second, subtler average. The 90% is also averaged over the random draw of the calibration set. For one fixed calibration set, the coverage on future data is itself a random number.

Without ties, that number has a known distribution: $$\mathrm{Beta}(k,\ n+1-k)$$ (Section 3.2 of the *Gentle Introduction*). I checked this by drawing 2,000 calibration sets of each size, computing $$\hat q$$ for each, and measuring the coverage of each one on a very large test set.

![Coverage of a single calibration set](/images/blog/split_conformal_beta.png)

The simulated histograms sit right on the Beta curves. With $$n = 100$$, the standard deviation is about 3 percentage points, and 21% of calibration sets gave coverage below 88%. With $$n = 1000$$, it is about 1 point, and only 2.5% fell below 88%. So with a small calibration set, "90% on average" can mean 85% for the set you actually have. If that matters, use more calibration points, or use the training-conditional results in Chapter 4 of Angelopoulos, Barber and Bates' book, which tell you how much to shrink $$\alpha$$.

## Where it breaks: time series

Everything above rests on one step: the test score is equally likely to land anywhere in the sorted list. In a time series the calibration period comes after the training period, and the test point comes after both. If the series wanders, the test point tends to be further from the data the model was fitted on, so its score tends to be larger. Its rank is no longer uniform, and the 90% can fail.

For series that forget their past quickly, the loss of coverage is small, and there are results that bound it (Chapter 5 of Angelopoulos, Barber and Bates, [*Theoretical Foundations of Conformal Prediction*](https://arxiv.org/abs/2411.11824)). For very persistent series, such as interest rates or valuation ratios, it need not be small. That is the question I keep coming back to, and the next few posts are about the methods people have built for it.

## Further reading

- Rina Foygel Barber, conformal prediction tutorial, CIRM, 2024 (on YouTube). The examples in this post follow hers.
- Anastasios Angelopoulos and Stephen Bates, [*A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification*](https://arxiv.org/abs/2107.07511). The most practical place to start.
- Anastasios Angelopoulos, Rina Foygel Barber and Stephen Bates, [*Theoretical Foundations of Conformal Prediction*](https://arxiv.org/abs/2411.11824). The full theory, including everything I skipped here.
