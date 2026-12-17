---
title: "What contrastive learning optimises: alignment and uniformity"
date: 2026-09-29
permalink: /posts/2026/09/alignment-and-uniformity/
excerpt: "Contrastive learning trains an encoder with no labels and somehow gets representations almost as good as supervised ones. Wang and Isola (2020) split the loss into two plain goals that you can measure: similar inputs should land close together, and everything should spread out over the sphere."
tags:
  - representation learning
  - contrastive learning
---

This one is a detour from conformal prediction. I wanted to understand representation learning better, since so many models I'd want to put a conformal interval around start from a learned embedding, and contrastive learning is where most of those embeddings come from.

The recipe is easy to state. Take an input, make two altered versions of it (random crops, colour changes, noise), and train an encoder so that the two versions map close together while different inputs map far apart. No labels anywhere. Methods like [SimCLR](https://arxiv.org/abs/2002.05709) (Chen, Kornblith, Norouzi and Hinton, 2020) learn representations this way that are nearly as good as supervised ones on many tasks.

What I couldn't get from the recipe was *why* it works. The loss is a softmax over a batch of similarities, and staring at it didn't help me. Tongzhou Wang and Phillip Isola, in [*Understanding Contrastive Representation Learning through Alignment and Uniformity on the Hypersphere*](https://arxiv.org/abs/2005.10242) (ICML 2020), give an answer that made it click.

## The loss

Let $$f$$ map inputs to unit vectors, so $$\lVert f(x) \rVert = 1$$. For a positive pair $$(x, y)$$ (two versions of the same input) and $$M$$ negatives $$x_1^-, \dots, x_M^-$$ (other inputs), the usual contrastive loss with temperature $$\tau$$ is

$$
-\log \frac{e^{f(x)^\top f(y)/\tau}}{e^{f(x)^\top f(y)/\tau} + \sum_{i=1}^M e^{f(x)^\top f(x_i^-)/\tau}}.
$$

## Two goals

Wang and Isola show that, as the number of negatives grows, this loss (after subtracting $$\log M$$) approaches the sum of two terms:

$$
-\frac1\tau\,\mathbb E\big[f(x)^\top f(y)\big] \;+\; \mathbb E_x\Big[\log \mathbb E_{x^-}\, e^{f(x)^\top f(x^-)/\tau}\Big].
$$

The first term is **alignment**: positive pairs should have nearly the same representation. The second is **uniformity**: the representations of different inputs should spread out over the sphere rather than bunch together.

Seeing it split this way explained something that had confused me: why you need negatives at all. Alignment alone is trivially solved by mapping everything to one point. Perfectly aligned, completely useless. The negatives are what stop the collapse, and in the limit what they do is push the representation towards being uniform on the sphere.

## Two numbers you can measure

They then define two simple measures:

$$
\mathcal L_{\text{align}} = \mathbb E\,\lVert f(x) - f(y) \rVert^2, \qquad
\mathcal L_{\text{uniform}} = \log \mathbb E\, e^{-t\,\lVert f(x) - f(x') \rVert^2},
$$

where $$(x, y)$$ is a positive pair and $$x, x'$$ are independent inputs. The uniformity measure is smallest when the representations are spread evenly over the sphere. Both are a few lines of PyTorch:

```python
import torch

def align_loss(z1, z2):            # z1, z2: normalised embeddings of positive pairs
    return (z1 - z2).norm(dim=1).pow(2).mean()

def uniform_loss(z, t=2.0):        # z: normalised embeddings of a batch
    return torch.pdist(z).pow(2).mul(-t).exp().mean().log()
```

## What they found

Across many trained encoders, these two numbers predict downstream performance: encoders that are both well aligned and uniform do better. And training directly on a weighted sum of the two measures, instead of the contrastive loss, gives representations that are as good or better.

## Why I find it useful

It turns a loss that is hard to read into two properties you can measure and plot during training. When a contrastive model is bad, you can ask which one failed. Are positive pairs not close? Then the augmentations are too strong, or training is too short. Has the representation collapsed into a small part of the sphere? Then the negatives are too few or too easy. That's a far better debugging story than "the loss went down but the embeddings are bad".

It also suggests a link back to the uncertainty questions I usually think about. A representation that is spread evenly over the sphere makes distances between points meaningful, and nearest-neighbour scores in that space are natural inputs for conformal methods. How the geometry of a learned representation affects the size of the conformal sets built on top of it is a question I'd like to understand better. My guess is that uniformity matters a lot: if everything is bunched together, every test point looks "close" to the calibration data, and the scores stop carrying information.
