# Publish the LangLet documentation on GitHub Pages

These files are a static website and require no build action, Jekyll, npm, or MkDocs. Core navigation and search use only local assets; the theory page optionally loads MathJax from a CDN for equation typesetting. The site is designed for the project's normal GitHub Pages path `https://angshulmajumdar.github.io/LangLet-ToolBox/`.

## Upload files

Copy the **contents of this `docs/` folder** into the repository's existing root-level `docs/` directory on the `main` branch. Keep the `.nojekyll` file and `assets/` directory. Preserve `docs/FORMAT.md` and `docs/TRAINING.md` or replace them only with the packaged equivalents.

In GitHub: open **Settings → Pages**. Under *Build and deployment*, select **Deploy from a branch**, choose branch **main** and folder **/docs**, then **Save**. GitHub Pages will serve `docs/index.html` as the landing page. The settings UI wording may differ slightly.

## What to upload

```
docs/
  .nojekyll
  index.html
  quickstart.html
  concepts.html
  theory.html
  cli.html
  python-api.html
  training.html
  format.html
  unicode.html
  diagnostics.html
  troubleshooting.html
  contributing.html
  404.html
  assets/
    site.css
    site.js
    search-index.js
    brand.svg
  articles/
    langlet-explained.html
    langlet-explained.md
    inside-the-transform.html
    inside-the-transform.md
    langlet-developer-guide.html
    langlet-developer-guide.md
    README.md
  FORMAT.md
  TRAINING.md
  DEPLOY.md
  robots.txt
  sitemap.xml
```

## Medium compatibility

The visual website uses editorial, distraction-free reading typography. The `articles/*.md` copies are deliberately plain Markdown for copy/paste or editorial reuse. The corresponding HTML pages have semantic headings, readable paragraphs, canonical links and article metadata, facilitating web-link based imports where Medium supports them.

**Important:** uploading a ZIP as a single file on GitHub does not unpack it. Extract it and upload the contained files with their directory structure, or copy them with Git locally and push normally.

## No claims about activation

The site is ready to publish, but publishing requires Pages to be enabled on the repository. This bundle does not modify repository Settings or establish that Pages has already been deployed.
