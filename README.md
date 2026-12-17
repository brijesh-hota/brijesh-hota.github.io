# brijesh-hota.github.io

Personal academic website, built from the [Academic Pages](https://github.com/academicpages/academicpages.github.io) template (MIT licence).

## Where things are

- `_config.yml`: name, sidebar bio and links.
- `_data/navigation.yml`: the menu (Research, Blog, CV).
- `_pages/about.md`: the home page.
- `_pages/research.md`: research interests and papers.
- `_pages/cv.md`: the CV.
- `_posts/`: blog posts, one Markdown file each, named `YYYY-MM-DD-title.md`. The `excerpt` line is the one-line summary shown on the Blog page.
- `_publications/`: papers, one Markdown file each. They appear on the Research and CV pages.
- `images/profile.png`: the sidebar photo.
- `local/`: private drafts. This folder is git-ignored and never published.

## Preview locally

```bash
bundle install
bundle exec jekyll serve
```

then open http://localhost:4000.

## Publishing

Pushing to `master` runs `.github/workflows/jekyll.yml`, which builds the site and deploys it to GitHub Pages. In the repository settings, under Pages, set the source to "GitHub Actions".
