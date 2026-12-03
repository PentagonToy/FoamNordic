# Documentation site

The [Nordic documentation site](https://pentagontoy.github.io/FoamNordic/) separates FoamNordic, StackNordic and shared workflows. The website is public; repository visibility remains separate. Every HTML page includes `noindex` to request exclusion from search results, without restricting visitors who know the URL.

## Sources and build

FoamNordic and StackNordic pages come from their respective repositories. The publication workflow checks out the StackNordic commit in `tools/docs/stacknordic.ref`. Edit each project's original documents. Shared pages live in `docs/home.md` and `docs/workflows/`.

Use the environment with `requirements-docs.txt` installed. Zensical renders the site, and MkDocs supplies the source adapter. Set `STACKNORDIC_DOCS_ROOT` if the checkout is outside the directory containing FoamNordic.

```console
STACKNORDIC_DOCS_ROOT=/path/to/StackNordic python tools/docs/build.py --workspace /path/to/output/work --site-dir /path/to/output/site
```

Local previews include edits from both working trees. Source links reference each checkout's current commit. Repeated builds replace marked generated output.

## Publication

The Documentation workflow builds the pinned sources and deploys relevant pushes to `main`. For StackNordic updates:

1. Edit and publish the original documents in StackNordic.
2. Set `tools/docs/stacknordic.ref` in FoamNordic to that published commit's full SHA.
3. Build and check the shared site, then publish the FoamNordic update.
4. Check the [Sources page](https://pentagontoy.github.io/FoamNordic/versions/) for the deployed pair of revisions.

Keep the project URLs stable: [FoamNordic](https://pentagontoy.github.io/FoamNordic/foamnordic/), [StackNordic](https://pentagontoy.github.io/FoamNordic/stacknordic/) and [shared workflows](https://pentagontoy.github.io/FoamNordic/workflows/foamnordic-stacknordic/). A StackNordic push alone does not update the shared site.

`mkdocs.yml` retains the compatible navigation and Markdown settings. Zensical uses its modern theme with shared light/dark styling. The HTML override supplies the indexing policy. Check both project sections and shared links after changing site configuration. Cite matching package versions, document revisions and validation conditions in a paper.

## Notebook examples

The build copies code from selected notebook cells without executing them. Update the original notebook to change its example page. Keep common options in examples and advanced settings in the API reference. Record validation runs separately from saved notebook output.

## Portable Markdown

Repository pages use standard Markdown and HTML details. Installation option groups use hidden `tabs` comments; source preparation converts them to rendered content tabs. Check both ordinary Markdown and the built site after editing shared pages.

## Artwork

`others/assets/icon.svg` is the canonical symbol used by the documentation home, header and favicon. The README uses `banner_light.svg` and `banner_dark.svg` from the same directory; GitHub and the site select the matching theme. Keep the symbol background and internal cut-outs transparent; check both themes after artwork changes. Source preparation adds a content-hash query to SVG references, including the header and favicon, to invalidate cached artwork. Browser-owned tab backgrounds remain outside site styling.

Run `python tools/docs/check_site.py /path/to/output/site` to check local links, anchors, indexing metadata and key generated features. The publication workflow runs the same check.

## Local preview

Serve the generated output with `python -m http.server 8000 --directory /path/to/output/site`. Check both themes, installation tabs, search, mathematics, diagrams, source links and legacy redirects. `tools/docs/build.py` stages each build independently, so no generated document copy needs maintenance.
