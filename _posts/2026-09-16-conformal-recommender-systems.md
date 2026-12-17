---
title: "Recommendations with a guaranteed false discovery rate"
date: 2026-09-16
permalink: /posts/2026/09/conformal-recommender-systems/
excerpt: "How many items should a recommender show? Usually someone tunes the cut-off by hand. Angelopoulos, Krauth, Bates, Wang and Jordan (2022) calibrate it on held-out users so that the share of bad recommendations is controlled, for any ranking model and any data distribution."
tags:
  - conformal prediction
  - recommender systems
---

I've been reading more about recommender systems lately, partly because they are such a clean example of a model whose output is a *set*. You don't recommend one item; you show a list. And the length of that list is a decision that usually gets made by hand.

Under the hood, a ranking model scores the items, and someone has to decide where to cut. Show too few and the user misses good items. Show too many and the list fills with junk, which users notice. [*Recommendation Systems with Distribution-Free Reliability Guarantees*](https://arxiv.org/abs/2207.01609), by Anastasios Angelopoulos, Karl Krauth, Stephen Bates, Yixin Wang and Michael Jordan (2022), shows how to set the cut-off so the returned set comes with a guarantee.

## What is controlled

The paper controls the false discovery rate (FDR): the expected fraction of returned items that are not actually good for the user. You choose a level, say 20%. The method picks a cut-off on held-out data so that, in finite samples and with no assumptions on the data distribution, the share of bad items is controlled at that level. It works with any pre-trained ranking model, which never needs retraining.

I think this framing is much more useful than "top-10". A fixed list length means the quality of the list varies wildly between users: for a user the model understands well, the 10th item is still good; for a new user, the 3rd might already be noise. Controlling FDR means the list gets longer when the model is confident and shorter when it isn't.

## Why not just use conformal risk control

The [last post](/posts/2026/09/conformal-risk-control/) controlled the expected value of a loss that can only fall as the set grows. FDR doesn't behave that way. Adding one more item can push the fraction of bad items up or down, depending on whether the new item is good. So the simple risk-control recipe doesn't apply directly.

The authors use a tool from multiple hypothesis testing instead. For each candidate cut-off, they test the hypothesis "this cut-off does *not* control the FDR" using the calibration data, and keep only the cut-offs for which the hypothesis is rejected. Because the tests are run with a proper correction for testing many cut-offs at once, whichever cut-off you finally pick from the kept ones controls the FDR with high probability over the calibration data. This is the "Learn then Test" framework, developed by an overlapping group of authors.

The guarantee is a little different in kind from the earlier posts. It is not "on average over calibration sets". It is "with probability at least $$1 - \delta$$ over the calibration set, the risk is at most $$\alpha$$". I find that version more reassuring for something you deploy once and leave running.

## Several goals at once

The consequence I like most: you no longer have to trade accuracy against other goals with made-up weights. Once the FDR is guaranteed to be under control for a whole range of settings, you can pick among those settings by anything else you care about. The paper's example is diversity. Among all the sets that keep the FDR controlled, pick the most diverse one. No more tuning a coefficient that says how much diversity is worth relative to accuracy.

The experiments use the Yahoo! Learning to Rank and MS MARCO datasets.

## What it needs

The guarantee rests on the calibration users being exchangeable with the new user. In a live system, user behaviour drifts, new items arrive, and the calibration data go stale. The methods from my earlier posts on time series and distribution shift, online updates or weights that favour recent data, are the obvious next step. Combining them with guarantees like FDR control seems to me a genuinely open area.

It also depends on what "good" means. The guarantee is only as meaningful as the relevance labels in the calibration data. If a click is used as the label, the method controls the share of items that would not be clicked, which is not the same as the share the user would not value. Every guarantee in this area is a guarantee about the label you chose, and choosing the label is still a modelling decision.
