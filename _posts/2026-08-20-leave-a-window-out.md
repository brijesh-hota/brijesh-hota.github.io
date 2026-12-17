---
title: "Leave a window out: fixing the jackknife for time series"
date: 2026-08-20
permalink: /posts/2026/08/leave-a-window-out/
excerpt: "I reproduced the example from a new paper by Jiang, Barber, Pananjady and Xie (2026): on a mildly dependent series in 100 dimensions, the jackknife's 90% interval covers 0.2% of the time. Leaving out a window of points instead of one brings it back to 90%."
tags:
  - conformal prediction
  - time series
  - jackknife
---

Split conformal prediction holds up well on time series, as the [last post](/posts/2026/08/split-conformal-time-series/) explained. But it wastes data. Half the series trains the model, and the other half only calibrates it. On small datasets that hurts.

The jackknife avoids the waste. It fits the model on all the data except one point, measures the error on that point, and repeats for every point. Those leave-one-out errors set the width of the interval around the full model's prediction. Every point is used for fitting, and every point is used for calibration.

So does the jackknife hold up on time series too? A new paper by Hanyang Jiang, Rina Foygel Barber, Ashwin Pananjady and Yao Xie, [*Leave a Window Out: Modifying the Jackknife for Predictive Inference in Time Series*](https://arxiv.org/abs/2605.30292) (2026), says no, and the failure is much worse than I expected. It also proposes a fix that is about as simple as the problem. I reproduced their first example to see it for myself ([lwo.py](https://github.com/brijesh-hota/brijesh-hota.github.io/blob/master/blog_code/lwo.py)).

## The example

Let $$\omega_0, \omega_1, \dots$$ be independent standard Gaussian vectors in $$d$$ dimensions, and set

$$
X_i = \omega_{i-1} + \omega_i, \qquad Y_i = X_{i+1}.
$$

So we predict the next value of a moving average of order one. Each point is correlated with its immediate neighbours and independent of everything further away. That is about as mild as dependence gets.

The predictor is 2-nearest neighbours: to predict $$Y$$ at a new $$X$$, average the $$Y$$'s of the two closest training points. With $$n = 200$$ training points, I compared three ways of getting a 90% prediction ball around the prediction: split conformal (train on the first 100, calibrate on the last 100), the plain jackknife, and the paper's leave-a-window-out method. 1,000 trials per dimension.

![Coverage and radius of split conformal, jackknife and LWO](/images/blog/lwo_ma1.png)

| dimension $$d$$ | split conformal | jackknife | leave-a-window-out |
|---|---|---|---|
| 1 | 89.4% | 90.8% | 90.6% |
| 5 | 91.3% | 90.5% | 90.7% |
| 20 | 89.6% | 88.4% | 91.1% |
| 50 | 88.6% | 78.3% | 90.3% |
| 100 | 88.9% | **0.2%** | 89.8% |

At $$d = 100$$, the jackknife's "90%" ball contains the truth in 2 of 1,000 trials. Split conformal is fine throughout, as the theory from the last post says it should be.

## Why the jackknife fails

Here is one way to see it, by looking at what the model is trained on.

When the jackknife leaves out point $$k$$, the points right next to it stay in the training set. $$X_{k+1} = \omega_k + \omega_{k+1}$$ shares $$\omega_k$$ with $$X_k$$, and its label $$Y_{k+1}$$ is built from $$\omega$$'s close to the ones in $$Y_k$$. In high dimensions, those shared components make $$k-1$$ and $$k+1$$ the nearest neighbours of $$k$$ almost every time. So the model has, in effect, seen part of point $$k$$ through its neighbours, and its leave-one-out error is far too small.

The real test point, at time $$n+1$$, has no such help. Its past neighbour is in the training data, but its future neighbour is not, because the future hasn't happened. So the leave-one-out errors understate the test error, and the interval is too narrow. The higher the dimension, the more reliably the correlated neighbours are the nearest ones, and the worse it gets. You can see it in the radius panel: the jackknife's ball keeps shrinking with $$d$$ while the other two level off.

## The fix

Leave-a-window-out (LWO) changes one step. For each $$k$$, train the model on all the data except the window of points $$k, k+1, \dots, k+\tau$$, and record the error of that model on point $$k$$. Then fit the model on all $$n$$ points, and use the $$(1-\alpha)$$ quantile of the recorded errors as the radius around the new prediction.

Point $$k$$ now plays the role of a test point properly. The model has the data before it, as the real test point does, but not the points right after it. Data further in the future, past the gap of $$\tau$$, is kept, because it is nearly independent of point $$k$$. I used $$\tau = 2$$, which is enough here since points three or more steps apart share nothing.

```python
def lwo_scores(fit, X, Y, tau):
    n = len(X)
    scores = []
    for k in range(n):
        keep = [i for i in range(n) if i < k or i > k + tau]
        model = fit(X[keep], Y[keep])
        scores.append(np.linalg.norm(Y[k] - model.predict(X[k:k + 1])[0]))
    return np.array(scores)
```

In the table above, LWO covers 90–91% in every dimension. And because it fits on all the data, its ball is smaller than split conformal's: at $$d = 100$$ the median radius (divided by $$\sqrt d$$) is 1.54 against 1.84.

## The guarantee

LWO gives approximately valid coverage provided the fitting algorithm is *stable*, meaning that removing a block of training points doesn't change its predictions much. The proof compares the time series with a *cyclically exchangeable* sequence, one whose distribution doesn't change when it is rotated, and introduces new coefficients that measure how far a series is from that. These coefficients are bounded using mixing conditions, and, in a second result, using the switch coefficients from the earlier paper.

## Open questions

The authors list three.

1. The guarantee needs the stability assumption. For exchangeable data, the jackknife+ removes that need at the cost of a slightly weaker guarantee. An LWO version of the jackknife+ would be useful.
2. The same idea might extend to cross-validation methods such as CV+.
3. The window length $$\tau$$ has to be chosen. The theory says it should exceed the length over which the dependence lasts, which you don't know in practice.

The third seems to me the most important for applications. In my example I knew the dependence lasted exactly two steps. For a series with long memory, the window has to be long, and each fit then leaves out a large chunk of the data. How to choose $$\tau$$ from the data, and what the method guarantees when the dependence never quite dies out, are both still open. I'd like to work on that.
