---
title: "Conformal PID control: tracking the quantile directly"
date: 2026-07-11
permalink: /posts/2026/07/conformal-pid-control/
excerpt: "Angelopoulos, Candès and Tibshirani (2023) move the online update from the miscoverage level to the quantile itself. Once you see it that way, the update is a controller, and control theory tells you what to add next."
tags:
  - conformal prediction
  - time series
---

After playing with adaptive conformal inference in the [last post](/posts/2026/06/adaptive-conformal-inference/), two things bothered me. First, the step size $$\gamma$$ lives on the scale of probabilities, so it is hard to know what a "reasonable" value is for a given series. Second, the method is purely reactive: it waits for misses and then corrects. If the errors have a pattern you could see coming, like a daily cycle, it still has to miss first.

Anastasios Angelopoulos, Emmanuel Candès and Ryan Tibshirani take on both in [*Conformal PID Control for Time Series Prediction*](https://arxiv.org/abs/2307.16895) (NeurIPS 2023). Their starting point is simple: instead of updating $$\alpha_t$$ and then looking up a quantile of past scores, update the quantile itself. Once you write it that way, the update is a feedback controller, and the rest of the paper follows from asking what else a control engineer would add.

## P: quantile tracking

Keep a threshold $$q_t$$ and predict the interval $$[\hat f(x_t) - q_t,\ \hat f(x_t) + q_t]$$. After seeing $$Y_t$$,

$$
q_{t+1} = q_t + \eta\,(\mathrm{err}_t - \alpha),
$$

where $$\mathrm{err}_t$$ is 1 if we missed and 0 if we covered. A miss raises the threshold by $$\eta(1-\alpha)$$; a cover lowers it by $$\eta\alpha$$.

This is online gradient descent on the quantile (pinball) loss. It is also the "P" in PID: the correction is proportional to the current error.

The guarantee has the same shape as the one for adaptive conformal inference. If the scores lie in $$[0, B]$$, then for any sequence,

$$
\left\lvert \frac1T \sum_{t=1}^T \mathrm{err}_t - \alpha \right\rvert \le \frac{B + \eta}{\eta T}.
$$

The argument is the one from last time. If $$q_t > B$$ we cannot miss, so $$q_t$$ goes down. If $$q_t < 0$$ we always miss, so it goes up. So $$q_t$$ stays in a bounded range, and adding up the updates gives the bound.

The practical gain is that $$\eta$$ is now on the scale of the scores. If your errors are typically around 2 units, a step of 0.1 units means something you can picture. You do need some idea of $$B$$, and the paper also discusses step sizes that scale with the size of recent scores, which avoids having to know it in advance.

## I: the integral term

The P update only reacts to the latest error. If the intervals have been missing a little too often for a long time, say 12% instead of 10%, the P term corrects only slowly, because each individual miss only nudges the threshold.

The integral term adds a correction based on the running total of past errors,

$$
\sum_{i \le t} (\mathrm{err}_i - \alpha),
$$

passed through a saturating function. A long run of excess misses can push the threshold up quickly, but not without limit. The paper shows the long-run coverage guarantee survives this addition.

## D: the scorecaster

The third piece is not quite a textbook derivative term, and I think it is the most useful idea in the paper.

If the scores have structure you can predict, such as seasonality, a trend, or a known event coming up, then any controller that only reacts to errors will always be a step behind. So the authors add a *scorecaster*: a separate model that forecasts the next score. The interval width becomes the scorecaster's forecast plus the P and I corrections.

The nice property is the division of labour. If the scorecaster is good, the intervals adapt before the misses happen. If it is bad, nothing breaks: the P and I terms see the errors either way, so the long-run guarantee still holds. You can plug in any forecasting model you like without risking the guarantee.

## Why I like this paper

It separates two jobs that I had been mixing up in my head. Predicting how big the next error will be is a forecasting problem, and any model can be used for it, including a bad one. Guaranteeing the long-run error rate is a control problem, and a simple update solves it with no assumptions on the data. Their experiments cover COVID-19 death forecasts, electricity demand and market returns, and the codebase they released makes it easy to try other forecasters.

The limit is the same as for any method of this kind. The guarantee is about the average over time. On a series that drifts steadily away from where the model was trained, the threshold keeps chasing the errors, and the intervals can end up far wider than they would be under a model that tracks the drift. The controller makes the interval honest; it does not make it narrow.

The [next post](/posts/2026/07/conformal-beyond-exchangeability/) goes in a different direction: keep the batch method, and ask exactly how much coverage you lose when exchangeability fails.
