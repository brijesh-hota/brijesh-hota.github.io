---
layout: archive
title: "CV"
permalink: /cv/
author_profile: true
redirect_from:
  - /resume
---

{% include base_path %}

Education
======
* **Master of Science in Computer Science, Major in Machine Learning**, Georgia Institute of Technology, starting January 2027
* **Bachelor of Computer Science, Double Major in Computer Science and Statistics, Specialization in Artificial Intelligence and Intelligent Systems**, Dalhousie University, Halifax, NS, 2019–2024

Experience
======
* **Data Scientist**, Quantitative Investment & Applied Research, Vestcor, Fredericton, NB (2025–present)
  * Build the machine-learning and data infrastructure behind the fund's quantitative investment research, from data pipelines to model training, factor research and portfolio tools.

* **AI Engineer**, NetraScale, Toronto, ON (2023–2024)
  * Fine-tuned language models to draft vulnerability risk reports, and built a knowledge graph of security entities.

* **Software Developer Co-op**, Arctic Wolf, Waterloo, ON (2023)
  * Monitoring, testing and benchmarking for machine-learning services in security research.

* **Software Developer Intern**, Gracenote (Nielsen), Halifax, NS (2022)
  * Streaming data pipelines and a playlist-management service for music data.

Projects
======
* **Market Insights** (2023): LSTM forecasts of Nasdaq stock moves using sentiment from financial news headlines. [Code](https://github.com/brijesh-hota/market-insights)
* **Electoral Sentiment Analysis** (2023): sentiment classification and summarisation of election tweets with transformer models. [Code](https://github.com/brijesh-hota/computational-politics)

{% assign papers = site.publications | where_exp: "p", "p.published != false" %}
{% if papers.size > 0 %}
Papers
======
  <ul>{% for post in papers reversed %}
    {% include archive-single-cv.html %}
  {% endfor %}</ul>
{% endif %}

Teaching
======
* Teaching assistant, Faculty of Computer Science, Dalhousie University (Fall 2023 – Winter 2024)
  * CSCI 1110: Introduction to Computer Science (object-oriented programming)
  * CSCI 1170: Introduction to Web Design and Development

Talks
======
  <ul>{% for post in site.talks reversed %}
    {% include archive-single-talk-cv.html %}
  {% endfor %}</ul>

Skills
======
* **Programming:** Python, R, SQL, C++
* **Machine learning and statistics:** PyTorch, scikit-learn, gradient boosting (XGBoost, LightGBM, CatBoost), time series
* **Data and cloud:** PySpark, DuckDB, Kafka, Azure, AWS

Interests
======
* Football, amateur poker, running and track
