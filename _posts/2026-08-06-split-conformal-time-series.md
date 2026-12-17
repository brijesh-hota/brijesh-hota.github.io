---
title: "Why split conformal prediction works on time series anyway"
date: 2026-08-06
permalink: /posts/2026/08/split-conformal-time-series/
excerpt: "Plain split conformal prediction should not work on time series, but it usually does. Barber and Pananjady (2026) explain why with a 'switch coefficient', and show their bound on the lost coverage is tight. I reran their toy example to see how loose the bound is in practice."
tags:
  - conformal prediction
  - time series
---

There is a puzzle behind the last few posts, and I've been stuck on it for a while. Split conformal prediction needs exchangeable data. Time series are not exchangeable, even when the dependence is short. Yet whenever people run plain split conformal prediction on time series, the coverage comes out close to what they asked for. The methods built specially for time series often do no better.

So either we are getting lucky, or there is a reason. Rina Foygel Barber and Ashwin Pananjady give the reason in [*Predictive Inference for Time Series: Why Is Split Conformal Effective Despite Temporal Dependence?*](https://arxiv.org/abs/2510.02471) (ALT 2026). Their answer is a bound on the lost coverage that depends on how quickly the dependence in the series dies out, and a matching example showing the bound cannot be improved much. This is one of my favourite papers of the year, so this post is longer than usual.

## The setting

They allow the predictor to have *memory*: the score at time $$i$$ can depend on the last $$L$$ data points as well as the current one, as it would for an autoregressive model. This matters more than it looks. Even for iid data, a predictor with memory makes the scores dependent, because neighbouring scores share inputs. So the classical theory doesn't cover even that case.

They first study a pretrained score function (fitted on separate data), and then the split setting, where the model is fitted on the first part of the series and calibrated on the rest.

## Their toy example, rerun

To get a feel for the size of the problem, I reran the toy example from the start of the paper. Take a regression $$Y_i = f(X_i) + \epsilon_i$$ where the noise is a moving average of order $$t$$:

$$
\epsilon_i = W_i + W_{i+1} + \dots + W_{i+t}, \qquad W_j \text{ iid } N(0, 1).
$$

Neighbouring noise terms share most of their $$W$$'s, so the series is dependent, but points more than $$t$$ steps apart are independent. To isolate the effect of the dependence, give the method the true $$f$$, so the scores are just $$\lvert \epsilon_i \rvert$$. Then calibrate on $$n$$ consecutive points and test on the next one. I ran 200,000 trials for each setting ([ma_coverage.py](https://github.com/brijesh-hota/brijesh-hota.github.io/blob/master/blog_code/ma_coverage.py)).

![Coverage of split conformal under moving-average noise](/images/blog/ma_coverage.png)

The solid lines are the coverage. With $$t = 0$$ the noise is iid and we get 90% at every $$n$$, as we should. With $$t = 1$$ the loss is tiny: 89.1% at $$n = 9$$, and indistinguishable from 90% by $$n = 199$$. Even with $$t = 20$$, where each noise term is correlated with the next 20, coverage is 83.8% at $$n = 9$$ and 89.7% at $$n = 499$$.

So the loss is real but modest, and it shrinks as the calibration set grows relative to the length of the dependence. That is the empirical fact the paper explains.

## The switch coefficient

The proof of split conformal prediction needs the test score to be equally likely to land in any position among the scores. To measure how far a time series is from this, the authors ask a slightly odd but clever question.

Delete a block of $$\tau$$ consecutive points. Cut what is left into two pieces and swap them. How much does the distribution change?

The change is measured in total variation distance and averaged over where the cut is made. They call this average the *switch coefficient*, $$\bar\Psi_\tau$$. If the dependence fades over a gap of $$\tau$$ steps, the two pieces on either side of the deleted block are nearly independent. Swapping them changes little, and $$\bar\Psi_\tau$$ is small. For exchangeable data it is zero even with $$\tau = 0$$.

It took me a couple of reads to see why this is the right quantity. Swapping the pieces is a way of moving the last point (the test point) into the middle of the sequence without changing much. If you can do that, the test point is "almost" exchangeable with the calibration points, which is what the proof needs.

## The bound

For a pretrained score with memory $$L$$, the coverage is at least

$$
1 - \alpha - \min_{\tau}\left\{ \frac{\tau}{n-L+1} + \bar\Psi_\tau(\mathbf S) \right\},
$$

where $$\mathbf S$$ is the vector of scores. The minimum trades off two things: a larger gap $$\tau$$ makes the switch coefficient smaller, but costs $$\tau/(n-L+1)$$.

For a stationary $$\beta$$-mixing series, where $$\beta(\tau)$$ measures how dependent the past and the future are across a gap of $$\tau$$, this becomes

$$
1 - \alpha - \min_{\tau}\left\{ \frac{\tau + L}{n-L+1} + 2\beta(\tau) \right\}.
$$

In my toy example $$L = 0$$, and an MA($$t$$) process has $$\beta(t) = 0$$, since points more than $$t$$ apart are independent. So the bound gives coverage at least $$1 - \alpha - t/(n+1)$$. Those are the dotted lines in the figure.

Two things stood out to me when I plotted them.

**The bound is honest about the trend but loose in the constant.** At $$n = 499$$ with $$t = 20$$ it says at least 86%, and the truth is 89.7%. At $$n = 9$$ it says at least $$-110\%$$, which is true but useless. This is fine. The paper shows that the bound is tight *over the class of all stationary mixing series*, by constructing series that lose coverage of the same order. Moving-average noise just isn't the worst case.

**The rate is the important part.** The first term is of order $$\tau/n$$, where an earlier bound for this problem had $$\sqrt{\tau/n}$$. For a series whose dependence dies out quickly, the loss of coverage is about as small as the cost of a short gap, which matches what I saw.

They also show the method cannot over-cover by much more than the same amount. And the proof avoids the usual blocking arguments for dependent data. Instead it uses the fact that a quantile of a list of numbers barely moves when a few entries are added or deleted, which I found a refreshing way in.

## What I take from it

The result explains the good empirical behaviour. On series where the dependence dies out after a short time compared with the length of the calibration set, split conformal prediction doesn't need fixing.

It also tells you where to look for trouble. The bound needs a gap $$\tau$$ that is small compared with $$n$$ and long enough for the dependence to fade. For very persistent series, such as interest rates or valuation ratios, the dependence can last about as long as the sample itself. Then no such $$\tau$$ exists, and the bound says nothing at all. Whether coverage actually fails in that regime, and by how much, is the question I find most interesting right now.

The authors end with an open question: is split conformal prediction the best one can do for this class of series, or could a method that knows about the mixing do better? The [next post](/posts/2026/08/leave-a-window-out/) covers a follow-up paper, with both of them among the authors, on a different method, the jackknife, which turns out not to be robust at all.
