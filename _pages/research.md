---
layout: archive
title: "Research"
permalink: /research/
author_profile: true
redirect_from:
  - /publications/
---

{% include base_path %}

## Interests

- Conformal prediction and uncertainty quantification for dependent data
- Time series with strong persistence (near unit roots)
- Statistical learning theory
- Machine learning for macroeconomic and financial forecasting

## Papers

{% assign papers = site.publications | where_exp: "p", "p.published != false" %}
{% if papers.size > 0 %}
{% for post in papers reversed %}
  {% include archive-single.html %}
{% endfor %}
{% else %}
Papers will be listed here once they are public.
{% endif %}
