---
title: "Conformal risk control: beyond 'the interval contains the answer'"
date: 2026-09-02
permalink: /posts/2026/09/conformal-risk-control/
excerpt: "Coverage is a yes-or-no event, and often the wrong thing to control. Angelopoulos, Bates, Fisch, Lei and Schuster (2024) replace it with any bounded loss that shrinks as the prediction set grows, and split conformal prediction drops out as a special case."
tags:
  - conformal prediction
  - risk control
---

After a summer of time series posts, I wanted to step back and look at a different limitation of conformal prediction, one that has nothing to do with dependence.

Coverage is a yes-or-no event: either the set contains the answer or it doesn't. For a lot of problems that is the wrong thing to control. In multi-label classification, an image can have several correct labels, and what you care about is the fraction of them that your set misses. In tumour segmentation, the "answer" is a set of pixels, and missing 2% of them is very different from missing 60%. A yes-or-no guarantee treats both as a miss.

[*Conformal Risk Control*](https://arxiv.org/abs/2208.02814), by Anastasios Angelopoulos, Stephen Bates, Adam Fisch, Lihua Lei and Tal Schuster (ICLR 2024), extends split conformal prediction to these cases. What I like is how little changes: the algorithm is one line, and the proof is the same idea as before.

## The setting

We have a family of prediction sets $$C_\lambda(x)$$ that grow with a parameter $$\lambda$$. For each data point there is a loss $$L_i(\lambda) = \ell\big(C_\lambda(X_i), Y_i\big)$$ that:

- takes values in $$[0, B]$$, and
- does not increase as $$\lambda$$ increases. A bigger set never makes things worse.

We want to pick $$\lambda$$ from $$n$$ calibration points so that the *expected* loss on a new point is at most $$\alpha$$.

## The method

Let $$\hat R_n(\lambda) = \frac1n \sum_{i=1}^n L_i(\lambda)$$ be the average calibration loss, and choose

$$
\hat\lambda = \inf\left\{ \lambda : \frac{n}{n+1}\hat R_n(\lambda) + \frac{B}{n+1} \le \alpha \right\}.
$$

The paper shows that if the calibration points and the test point are exchangeable,

$$
\mathbb E\big[L_{n+1}(\hat\lambda)\big] \le \alpha.
$$

The $$B/(n+1)$$ term plays the same role as the "+1" in split conformal prediction. It accounts for the loss on the test point, which we don't know and which could be as large as $$B$$. You are essentially averaging the calibration losses together with a worst-case guess for the test point.

## Split conformal is a special case

This was the part that convinced me the definition is the right one. Take $$C_\lambda(x) = [\hat f(x) - \lambda, \hat f(x) + \lambda]$$, and let the loss be 1 if $$Y \notin C_\lambda(X)$$ and 0 otherwise, so $$B = 1$$. Then the condition

$$
\frac{n}{n+1}\hat R_n(\lambda) + \frac{1}{n+1} \le \alpha
$$

says that the number of calibration points missed at $$\lambda$$, plus one, is at most $$\alpha(n+1)$$. The smallest $$\lambda$$ that satisfies this is the $$\lceil (1-\alpha)(n+1) \rceil$$-th smallest score: exactly the split conformal threshold from the [first post](/posts/2026/06/split-conformal-prediction/). And the guarantee $$\mathbb E[L_{n+1}(\hat\lambda)] \le \alpha$$ is the usual coverage guarantee.

## An example

In multi-label classification, let a model give each label a score in $$[0,1]$$, and let $$C_\lambda(x)$$ be the labels with score at least $$1 - \lambda$$. Let the loss be the false negative rate: the fraction of the true labels that the set leaves out. This loss is in $$[0,1]$$ and can only fall as $$\lambda$$ grows, so the method applies.

```python
import numpy as np

def risk_control_lambda(loss_fn, lambdas, B=1.0, alpha=0.1):
    """loss_fn(lam) returns the n calibration losses at lam; lambdas sorted ascending."""
    for lam in lambdas:
        L = loss_fn(lam)
        n = len(L)
        if n / (n + 1) * L.mean() + B / (n + 1) <= alpha:
            return lam
    return lambdas[-1]
```

The result is a set that, on average, misses at most a fraction $$\alpha$$ of each example's true labels. That is a much more natural promise for multi-label problems than "the set contains every true label 90% of the time", which tends to produce huge sets.

## Where it stops

The monotonicity condition matters. Some losses people care about, like the false discovery rate (the fraction of returned items that are wrong), don't move in one direction as the set grows. Add one more item and the fraction of bad items can go up or down. For those, a different approach based on multiple testing is needed, and the [next post](/posts/2026/09/conformal-recommender-systems/) uses it for recommender systems.

The guarantee is also, like coverage, an average over calibration sets and test points, and it needs exchangeability. On time series, all the issues from the earlier posts come back. The paper does include an extension to distribution shift with weights, in the spirit of the [post on conformal prediction beyond exchangeability](/posts/2026/07/conformal-beyond-exchangeability/), so the two lines of work fit together naturally.
