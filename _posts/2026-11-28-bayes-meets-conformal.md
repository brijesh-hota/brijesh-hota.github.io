---
title: "Where Bayesian and conformal prediction meet (and an idea I can't stop thinking about)"
date: 2026-11-28
permalink: /posts/2026/11/bayes-meets-conformal/
excerpt: "A Bayesian credible interval is right if your model and prior are right. A conformal interval is right whatever the model, but it ignores what you believe. I spent a few weeks reading the papers that try to have both, ran a small experiment, and found a gap that looks like a research question."
tags:
  - conformal prediction
  - Bayesian statistics
---

I came to conformal prediction from the frequentist side, and for most of this year I've been happy there. But I keep running into people who think about uncertainty in Bayesian terms, and their first question is always some version of "why not just use the posterior?" I never had a good answer. So I spent a few weeks reading the papers that sit between the two camps, mostly from this year. This post is my attempt to organise what I found, plus one idea that came out of it. I'm still new to the Bayesian side, so treat it as notes, not a survey.

## Two different promises

A Bayesian 90% predictive interval comes from the posterior predictive distribution: average the model's predictions over the posterior of its parameters and take the middle 90%. If the model and the prior are both right, the interval covers the next observation 90% of the time. It also uses everything you know, so when the prior is good, the interval is short.

A conformal 90% interval ([see my first post](/posts/2026/06/split-conformal-prediction/)) promises 90% coverage as long as the data are exchangeable, whatever the model. The model only decides how *short* the interval is. That's the trade: Bayes is efficient when you're right, conformal is safe when you're wrong.

To see how much this matters, I set up the smallest case I could think of where the posterior is wrong in an ordinary way ([conformal_bayes.py](https://github.com/brijesh-hota/brijesh-hota.github.io/blob/master/blog_code/conformal_bayes.py)). It's a Bayesian linear regression with 10 inputs and 50 training points. The prior says the coefficients are small, N(0, 0.5²), but the true ones are three times larger. The model assumes Gaussian noise, but the real noise is Student-t with 3 degrees of freedom, so outliers are more common than the model expects. Over 2,000 replications:

| method | coverage of the 90% interval | median width |
|---|---|---|
| posterior predictive (credible) interval | 0.754 | 3.61 |
| conformal Bayes | 0.905 | 5.60 |

The credible interval misses a quarter of the time. The conformal version, built from the same posterior, covers 0.905. It's wider because it has to be: the honest interval is wider than the model believes.

![Coverage of the credible and conformal Bayes intervals, and the error in the interval endpoints against the Pareto k-hat diagnostic](/images/blog/conformal_bayes.png)

## Conformal Bayes

The second row of that table uses an idea I really like, from Edwin Fong and Chris Holmes, [*Conformal Bayesian Computation*](https://arxiv.org/abs/2106.06137) (NeurIPS 2021). Full conformal prediction asks, for every candidate value $$y$$ of the next response: if I add $$(x_{n+1}, y)$$ to the data and refit, how typical does it look compared with the training points? Using the posterior predictive density as the measure of "typical" makes this a Bayesian method with a frequentist guarantee. The catch is that refitting a Bayesian model for every candidate $$y$$ means rerunning MCMC hundreds of times.

Fong and Holmes notice that you don't need to rerun anything. Adding one point to the data changes the posterior by a factor proportional to that point's likelihood, so the posterior draws you already have can be reweighted:

$$
w_s \propto p(y \mid \theta_s, x_{n+1}), \qquad \theta_s \sim p(\theta \mid \text{data}).
$$

They call this add-one-in (AOI) importance sampling. With the weights, every conformity score is a weighted average over the existing draws, and the whole conformal interval costs about as much as one pass over the posterior samples. If you already have MCMC output, conformal coverage is nearly free.

## What this year's papers are doing

Reading through ICML 2026, recent arXiv and a couple of 2026 workshops, I'd group the work at this intersection into four questions.

**How do I use the prior without trusting it?** Kianoosh Ashouritaklimi, Stefano Cortinovis and François Caron's [*Robust Bayes-Assisted Conformal Prediction*](https://arxiv.org/abs/2607.04236) (ICML 2026) builds nonconformity scores that lean on the prior when it is good and fall back to a plain, prior-free score when it isn't. Coverage is always guaranteed by the conformal step; what the prior buys you is width. They report much shorter intervals under distribution shift and no loss without it.

**What shape should the set be?** Fanyi Wu, Veronika Lohmanova, Samuel Kaski and Michele Caprio, in [*Bayesian Conformal Prediction as a Decision Risk Problem*](https://arxiv.org/abs/2602.03331) (an earlier version appeared at a NeurIPS 2025 workshop), use highest-posterior-density sets, which can be several disjoint pieces when the predictive distribution has several modes, and calibrate them with a PAC-style guarantee. In their multimodal example the average set size drops from 4.82 to 2.07.

**What does the guarantee even mean?** Jake Snell and Tom Griffiths, in [*Conformal Prediction as Bayesian Quadrature*](https://arxiv.org/abs/2502.13228) (an oral at ICML 2025), go the other way and reinterpret conformal prediction in Bayesian terms. Instead of one statement about average coverage, you get a distribution over the loss you might see at test time. I found this the hardest of the papers and also the one that changed how I think about the others.

**Shift and computation.** Seungjin Choi's [*Conformal Bayes under Label Shift*](https://arxiv.org/abs/2606.11865) (EIML workshop at ICML 2026) compares correcting conformal Bayes after the fact with building the shift into the posterior itself. And [*SCOPE Before You Sample*](https://arxiv.org/abs/2610.17146) by Zahra Moslemi, Ziyi Liang and Babak Shahbaba (October 2026) uses conformal scores to decide which directions of the posterior are worth exploring with expensive MCMC, reporting a 12–15× speed-up over full Hamiltonian Monte Carlo.

## The gap I keep coming back to

All of these treat the posterior as something you have. In practice you have $$S$$ draws from an MCMC run, and conformal Bayes rests on the add-one-in weights being a good approximation. The conformal guarantee is a statement about the *exact* p-value. The number you compute is a Monte Carlo estimate of it.

The importance weights are fragile exactly where it matters. The interval's endpoints are, by definition, candidate values of $$y$$ that look surprising. A surprising $$y$$ has a likelihood that varies a lot across posterior draws, so a few draws get almost all the weight. Aki Vehtari and co-authors' [Pareto-smoothed importance sampling](https://jmlr.org/papers/volume25/19-556/19-556.pdf) gives a standard diagnostic for this, $$\hat k$$, the estimated tail shape of the weights; above about 0.7, importance-sampling estimates are considered unreliable. Fong and Holmes mention this diagnostic as something to use in hard cases, but as far as I can find, nobody has studied what it means for conformal Bayes coverage.

In my toy model I can check directly, because the model is conjugate: the posterior after adding a candidate point has a closed form, so I can compute conformal Bayes exactly and compare it with the importance-sampling version. On average the two agree: coverage 0.904 with 200 draws and 0.905 with 2,000, against 0.905 exactly. But the endpoints tell a different story. With 200 draws, $$\hat k$$ exceeds 0.7 at about 4% of interval endpoints. At those endpoints, the importance-sampling endpoint is off by 0.40 on average, against 0.11 elsewhere, and 24% of them are off by more than half a unit, against 2% elsewhere. More draws help but don't remove it: with 2,000 draws the same comparison is 0.31 against 0.04. The right panel of the figure shows the error rising steadily with $$\hat k$$.

So average coverage looks fine because the errors go both ways, but an individual interval can be noticeably wrong, and nothing in the usual output tells you which one.

## The idea

What I'd like is **conformal Bayes with a guarantee that accounts for the Monte Carlo error**, and that spends computation only where the diagnostics say it's needed. Concretely:

1. A finite-$$S$$ coverage statement. Replace the estimated p-value with a conservative one, built from a confidence bound on the self-normalised importance-sampling estimate, so that coverage holds for the number you actually compute, not for one you can't.
2. Use $$\hat k$$ (or the effective sample size) to decide, candidate by candidate, whether to trust the reweighted draws, draw more, or rerun the sampler with the candidate point included. Only the endpoints need this, so the extra cost should be small.
3. Snell and Griffiths already turn conformal prediction into a statement about uncertainty in an estimated quantity. Monte Carlo error is another such uncertainty, so their framework might absorb it naturally.

Why I think it might be worth a real paper: conformal Bayes is attractive precisely to people who already run MCMC on complicated models, and those are the models where the weights are least reliable. In 10 dimensions with a conjugate model the problem is mild. For hierarchical models or Bayesian neural networks I'd expect it to be much worse, and the guarantee people think they have would quietly not hold.

The honest caveats. I've searched, but someone may well have done this. Part 1 might give bounds too loose to be useful. And the idea needs a setting where the Monte Carlo error actually changes decisions, which my toy example only hints at. If you know of related work, I'd really like to hear about it ([contact](/contact/)).

What I took away from the reading itself: the two camps are less opposed than I thought. Bayesian methods are good at deciding what the interval should look like; conformal methods are good at making sure it means what it says. The interesting papers use one for each job.
