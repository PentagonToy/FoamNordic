# Maintenance

This directory keeps publication assets and release tooling outside the runtime package.

Generated wheelhouses remain untracked.

| Path | Purpose |
| --- | --- |
| [`release/`](release/README.md) | PyPI metadata, wheel preparation, release validation and tests |
| `assets/` | Package and repository artwork |
| `figures/` | Repository diagrams |

## Logo variants

| Asset | Use |
| --- | --- |
| [`assets/icon.svg`](assets/icon.svg) | Transparent symbol used in the documentation homepage, header and browser favicon |
| [`assets/logo_light.svg`](assets/logo_light.svg) · [`assets/logo_dark.svg`](assets/logo_dark.svg) | Transparent symbol and wordmark for light and dark backgrounds |
| [`assets/banner_light.svg`](assets/banner_light.svg) | README banner for light themes |
| [`assets/banner_dark.svg`](assets/banner_dark.svg) | README banner for dark themes |
| [`assets/nordic_banner_light.svg`](assets/nordic_banner_light.svg) · [`assets/nordic_banner_dark.svg`](assets/nordic_banner_dark.svg) | Shared Nordic documentation homepage banner |

The FoamNordic and StackNordic wordmarks use outlined Saira Semi Condensed SemiBold. Keep the logo canvas and the symbol's internal cut-outs transparent. Check light and dark backgrounds after changing the symbol. The documentation build versions SVG URLs by content hash.
