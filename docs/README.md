# The website

This folder makes the Depth Pruning website with [Astro](https://astro.build) and [Starlight](https://starlight.astro.build).

## See it on your computer

With Node 22.23.4 or newer:

```bash
cd docs
npm ci
npm run dev
```

## Change it

| To change | Do |
|---|---|
| A page | Edit its file in [`src/content/docs/`](src/content/docs/) |
| A guide for classifiers, detectors, language or speech models | Edit the README in its folder of [`examples/`](../examples/). The website copies it at every build |
| A table in the reference | Edit the docstring, then run `python docs/tools/reference.py` from the repository root |
| A table or figure of the results | [Run the comparison](src/content/docs/benchmarks/run.md#your-results), which fills the pages |
| The menu | Edit `sidebar` in [`astro.config.mjs`](astro.config.mjs). A new page needs a line there |
| An image | Put it into `public/`. If it lives in `assets/`, name it in [`tools/pages.mjs`](tools/pages.mjs) |
| A video | Write an image that links to the MP4, and name both files as above. The website plays the video and shows the image until it starts |

**Write links as file paths,** as in `[Calibration](src/content/docs/guides/calibration.md)`. They work on GitHub too, and a wrong path stops the build. Only the repository's [README](../README.md) and [CONTRIBUTING.md](../CONTRIBUTING.md) link to addresses of the website, because GitHub shows them as they are.

**Name a group by its root:** addition group, transform group or custom group, as in [How it works](src/content/docs/get-started/how-it-works.md#kinds-of-groups).

## Check it

```bash
npm run build && npm run check
```

This checks internal links, images, anchors and sidebar coverage. It also checks links to tracked repository files. It does not contact external sites.

To test canonical URLs and sitemap generation, set `DOCS_SITE` to the site origin. Set `BASE` separately for a project path. For example, from `docs/` in a clean checkout:

```bash
DOCS_SITE=https://docs.example.org BASE=/depth-pruning/ npm run build
BASE=/depth-pruning/ npm run check
```

Without `DOCS_SITE`, Astro skips the sitemap. With `https://depth-pruning.westboundai.org` and no `BASE`, the check also covers the links from the README and `CONTRIBUTING.md` to the website.

Run the Python examples and check the API tables from the repository root:

```bash
python -m pytest -q tests/test_docs.py
```

[CI](../.github/workflows/tests.yml) runs both on every push.

## Publish it

A version tag such as `v0.7.0` publishes the site through [`website.yml`](../.github/workflows/website.yml).

- **Address:** the workflow takes it from the repository's Pages settings, so for a new domain the site needs only a new run. The README, `CONTRIBUTING.md`, `pyproject.toml` and `tests.yml` name the address too.
- **Go back:** start the workflow by hand on the last good tag, under Actions → Website → Run workflow.
- **Search engines:** only this workflow sets `DOCS_REF`, the tag. The links to source files then name that tag, and `noindex` is gone. Every other build keeps it.
- **Settings, once:** under Pages, the source is GitHub Actions. Under Environments, `github-pages` lets tags `v*` deploy.
