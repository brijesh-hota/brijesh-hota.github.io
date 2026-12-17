---
title: "Machine unlearning: removing a data point from a trained model"
date: 2026-10-13
permalink: /posts/2026/10/machine-unlearning/
excerpt: "If someone asks you to delete their data, deleting the row isn't enough: the model remembers. Two very different answers: SISA (Bourtoule et al., 2021) makes retraining cheap and exact, and PUMA (Wu, Hashemi and Srinivasa, 2022) skips retraining and reweights the rest of the data. I tried SISA's sharding on a small dataset to see what it costs."
tags:
  - machine unlearning
  - privacy
---

Suppose a user asks for their data to be deleted. Removing their rows from the database is easy. But any model trained on that data may still carry traces of it, sometimes enough for an attacker to tell that the user's data was in the training set. Under privacy laws that give people a right to erasure, "we deleted the row but the model still remembers" is an awkward answer.

The obvious fix is to retrain from scratch without the data. That is exactly right and, for a large model, absurdly expensive if requests keep coming in. *Machine unlearning* asks how to do better. I read two papers that take very different approaches, and I think the contrast between them is the interesting part.

## SISA: make retraining cheap

Lucas Bourtoule and co-authors, in [*Machine Unlearning*](https://arxiv.org/abs/1912.03817) (IEEE Symposium on Security and Privacy, 2021), change how the model is trained so that deletion is cheap later. SISA stands for Sharded, Isolated, Sliced, Aggregated:

- **Sharded:** split the training data into $$S$$ disjoint shards.
- **Isolated:** train a separate model on each shard, with no information shared between them.
- **Sliced:** within a shard, feed the data in slices, saving a checkpoint after each slice.
- **Aggregated:** combine the shard models' predictions, for example by majority vote.

To delete a point, retrain only the shard that contained it, starting from the checkpoint saved just before the slice that contained it. The result is exactly the model you would have got by training without the point. So this is *exact* unlearning, just much cheaper.

The price is accuracy. Each shard model sees only a fraction of the data.

## How much does sharding cost?

I wanted a feel for that trade-off, so I tried the sharding part (without slicing) on the scikit-learn digits data: 8×8 images of handwritten digits, about 1,250 training images. Each shard gets its own logistic regression, and the shards vote. I repeated it over 10 random train/test splits ([sisa.py](https://github.com/brijesh-hota/brijesh-hota.github.io/blob/master/blog_code/sisa.py)).

![Accuracy and deletion cost against the number of shards](/images/blog/sisa_digits.png)

| shards $$S$$ | images per shard | test accuracy | time to delete one point |
|---|---|---|---|
| 1 | 1257 | 97.0% | 1.00 |
| 2 | 628 | 95.6% | 0.61 |
| 4 | 314 | 95.9% | 0.44 |
| 8 | 157 | 94.9% | 0.33 |
| 16 | 78 | 94.3% | 0.30 |
| 32 | 39 | 93.2% | 0.29 |

Two things I didn't expect.

**Accuracy held up better than I thought.** Even with 32 shards, each model trained on only 39 images (about 4 per digit), the vote still gets 93%. Digits is an easy problem, and the paper is clear that on harder tasks the drop is larger. Still, majority voting recovers a lot.

**The time saving was much smaller than $$1/S$$.** In theory, 32 shards should make deletion 32 times cheaper. Here it was only about 3.5 times cheaper, because fitting a tiny logistic regression is dominated by fixed overhead, not by the amount of data. For a large neural network trained for hours, retraining time does scale with the data, and the savings are real. For small models, SISA buys you little. That was a useful reminder that the cost model matters as much as the algorithm.

The paper also shows that if you know which data are more likely to be deleted, you can place them in later slices or their own shards to cut the cost further.

## PUMA: keep the model, reweight the rest

[*PUMA: Performance Unchanged Model Augmentation for Training Data Removal*](https://arxiv.org/abs/2203.00846), by Ga Wu, Masoud Hashemi and Christopher Srinivasa (2022), starts from a different complaint. Retraining from scratch, or undoing the optimisation steps for the deleted points, removes not only what is unique to those points but also information they share with the rest of the data. That can hurt accuracy for no good reason. If a deleted photo of a "7" looks like a thousand other 7s, losing what the model learned about 7s from it isn't privacy, it's just damage.

PUMA instead models how much each training point contributes to the model's performance, and then makes up for the removed points by reweighting the remaining data. The unique traces of the removed points go away, while performance stays close to unchanged. No retraining from scratch. The paper checks that the resulting model can fool a membership-inference attack, which tries to tell whether a point was in the training set. As a side effect, the per-point importance estimates turn out to be useful for finding mislabelled data, which I thought was a nice bonus.

## Exact versus approximate

The two methods sit at opposite ends of a trade-off.

SISA gives an exact guarantee: the model *is* the one you would have trained without the point. It pays with a constrained training procedure and some accuracy, as my little experiment shows.

Approximate methods like PUMA keep a single, accurate model and are fast. But "unlearned" then has to be checked empirically, for example by showing that membership attacks fail, rather than proved.

What counts as a good enough check is still open, and this is where it connects back to the rest of this blog. A related line of work defines approximate unlearning through differential privacy: the unlearned model should be statistically hard to tell apart from a retrained one. That is a distribution-free, worst-case style of guarantee, much like the conformal guarantees I've been writing about all year. If I wanted a provable guarantee for an approximate method, that is where I would start.
