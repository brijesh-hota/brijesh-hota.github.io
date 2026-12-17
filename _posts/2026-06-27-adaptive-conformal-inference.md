---
title: "Adaptive conformal inference: coverage without exchangeability"
date: 2026-06-27
permalink: /posts/2026/06/adaptive-conformal-inference/
excerpt: "When the noise in a series suddenly triples, a split conformal interval calibrated on calm data covers 44% of the time. Gibbs and Candès (2021) fix this by adjusting the miscoverage level online, with a guarantee that holds for any sequence and a proof that is three lines long."
tags:
  - conformal prediction
  - time series
---

The [last post](/posts/2026/06/split-conformal-prediction/) ended on the weak spot of split conformal prediction: it needs the test point to look like the calibration points. On a time series that changes over time, it doesn't.

To see how badly this can go, I simulated a simple autoregressive series, $$y_t = 0.6\,y_{t-1} + e_t$$, for 4,000 steps. For the stretch from $$t = 2000$$ to $$t = 3000$$, I made the noise three times larger, then set it back. I fit an AR(1) model on the first 500 points, calibrated a 90% split conformal interval on the next 500, and froze everything.

During the calm stretches the interval covered about 91% of the time. During the volatile stretch it covered **44%**. The interval was calibrated on calm data and had no way of knowing things had changed.

This post covers one way around it, from Isaac Gibbs and Emmanuel Candès, [*Adaptive Conformal Inference Under Distribution Shift*](https://arxiv.org/abs/2106.00170) (NeurIPS 2021). I like this paper a lot, mostly because the main result is so simple that you can check the whole proof in your head. The code for the experiment is in [aci.py](https://github.com/brijesh-hota/brijesh-hota.github.io/blob/master/blog_code/aci.py).

## The idea

Instead of trying to restore exchangeability, watch the errors as they happen and correct for them. If the intervals have been missing too often, make them wider. If they have been covering too often, make them narrower.

At each time $$t$$ we build a split conformal interval $$\hat C_t(\alpha_t)$$ from recent scores, but at a level $$\alpha_t$$ that changes over time. After seeing $$Y_t$$, record whether we missed:

$$
\mathrm{err}_t = \mathbf 1\{Y_t \notin \hat C_t(\alpha_t)\},
$$

and update

$$
\alpha_{t+1} = \alpha_t + \gamma(\alpha - \mathrm{err}_t).
$$

After a miss, $$\alpha_t$$ drops by $$\gamma(1-\alpha)$$ and the next interval is wider. After a cover, it rises by $$\gamma\alpha$$ and the next interval is narrower. The step size $$\gamma$$ sets how fast it reacts. That's it.

## The guarantee

For any sequence of data, with no assumptions at all,

$$
\left\lvert \frac1T \sum_{t=1}^T \mathrm{err}_t - \alpha \right\rvert \le \frac{\max(\alpha_1, 1-\alpha_1) + \gamma}{\gamma T}.
$$

So the long-run miss rate converges to $$\alpha$$ at rate $$1/T$$. "Any sequence" really means any: the data could be chosen by an adversary who has seen your method.

The proof is the part I like. If $$\alpha_t < 0$$, the interval is the whole real line, so we cannot miss, and $$\alpha_t$$ goes up. If $$\alpha_t > 1$$, the interval is empty, so we always miss, and $$\alpha_t$$ goes down. So $$\alpha_t$$ can never leave $$[-\gamma, 1+\gamma]$$. Now add up the updates:

$$
\alpha_{T+1} - \alpha_1 = \gamma \sum_{t=1}^T (\alpha - \mathrm{err}_t).
$$

The left side is bounded by $$\max(\alpha_1, 1-\alpha_1) + \gamma$$ in absolute value. Divide by $$\gamma T$$ and you are done. No probability anywhere.

## In code

```python
import numpy as np

def aci(preds, ys, alpha=0.1, gamma=0.005, window=250):
    a, scores, intervals = alpha, [], []
    for p, y in zip(preds, ys):
        past = np.sort(scores[-window:])
        if len(past) == 0 or a <= 0:
            q = np.inf                      # whole line
        elif a >= 1:
            q = -np.inf                     # empty set
        else:
            k = int(np.ceil((1 - a) * (len(past) + 1)))
            q = np.inf if k > len(past) else past[k - 1]
        intervals.append((p - q, p + q))
        miss = not (p - q <= y <= p + q)
        a += gamma * (alpha - miss)
        scores.append(abs(y - p))
    return intervals
```

## Back to the experiment

I ran four versions on the same series: the frozen split conformal interval, split conformal on a rolling window of the last 250 scores (no ACI update), and ACI on the same rolling window with two step sizes.

![Coverage and width of four methods on a series with a volatility shift](/images/blog/aci_shift.png)

The middle panel shows coverage over the last 200 steps, and the bottom panel shows the width of the interval. Over the whole evaluation period:

| method | overall | volatile stretch | first 100 steps of it |
|---|---|---|---|
| fixed calibration set | 75.4% | 44.4% | 45.0% |
| rolling window | 89.4% | 85.8% | 59.0% |
| ACI, $$\gamma = 0.005$$ | 89.9% | 89.2% | 73.0% |
| ACI, $$\gamma = 0.05$$ | 90.0% | 89.7% | 87.0% |

A few things surprised me here.

**The rolling window does most of the work.** Just using recent scores gets you from 75% to 89% overall. In this example the shift is a clean jump that lasts long enough for the window to fill with new scores. What the rolling window cannot do is recover quickly: for the first 100 steps after the jump it covers only 59%, because the window is still mostly calm scores.

**ACI fixes the transition, and the step size matters.** With $$\gamma = 0.005$$ the first 100 volatile steps get 73% coverage; with $$\gamma = 0.05$$ they get 87%. The larger step reacts faster.

**But the large step size has a cost you can see.** Look at the orange spikes in the bottom panel. With $$\gamma = 0.05$$, a few misses in a row push $$\alpha_t$$ below zero (it reached $$-0.035$$), and the interval becomes the whole real line. I capped the plot at 30; those spikes are really infinite. The long-run guarantee is still met, and these spikes are part of how it gets met. In practice an interval of $$(-\infty, \infty)$$ is not something you can hand to anyone.

## What it does not promise

The guarantee is about the average over time. It says nothing about any one time step. After a sudden shift the method keeps missing until $$\alpha_t$$ has moved far enough, so the misses bunch together, as the table shows. If the shift is slow and steady, $$\alpha_t$$ can keep drifting, and the intervals can stay very wide for a long stretch.

And the choice of $$\gamma$$ is a real trade-off, not a detail. A large $$\gamma$$ reacts quickly but gives jumpy and sometimes infinite widths. A small $$\gamma$$ gives smooth widths but takes a long time to recover. Gibbs and Candès have a follow-up on choosing $$\gamma$$ online by running several values at once, which I want to read next.

I find this the cleanest example of a trade that comes up again and again in online conformal methods. You give up a guarantee at each time step, which you could not have had without assumptions anyway, and in return you get a long-run guarantee that holds for every possible sequence. The [next post](/posts/2026/07/conformal-pid-control/) looks at a paper that pushes this idea further by treating the update as a controller.
