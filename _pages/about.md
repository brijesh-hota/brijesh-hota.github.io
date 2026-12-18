---
permalink: /
title: "About"
author_profile: true
redirect_from:
  - /about/
  - /about.html
---

I am a data scientist on the Quantitative Investment and Applied Research team at Vestcor in Fredericton, New Brunswick. I build the machine-learning and data infrastructure that our quantitative investment research runs on, from data pipelines to model training, factor research and portfolio tools.

In January 2027 I start the Master of Science in Computer Science at Georgia Tech, majoring in machine learning. I did my Bachelor of Computer Science at Dalhousie University, with a double major in computer science and statistics and a specialization in artificial intelligence and intelligent systems, and was a teaching assistant there for introductory programming and web development.

My research is on uncertainty quantification for time series. At the moment I am working on prediction intervals for persistent series, such as interest rates and valuation ratios, where the usual assumptions behind conformal prediction break down. I am also interested in statistical learning theory and in machine learning for macroeconomic and financial forecasting.

## News

<ul class="news-list">
{% for item in site.data.news %}<li><span class="news-date">{{ item.date }}</span> {{ item.text | markdownify | remove: '<p>' | remove: '</p>' | strip }}</li>
{% endfor %}</ul>

Before Vestcor I worked on language models for security risk at NetraScale, and on machine-learning infrastructure at Arctic Wolf and Gracenote.

I write about the statistics and machine learning I am learning on the [blog](/blog/).

Outside work I play football and amateur poker. If you want to talk about any of the above, research or otherwise, see the [contact page](/contact/).
