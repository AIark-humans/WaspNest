# WaspNest

WaspNest runs reproducible 2D and 3D multi-agent sensing experiments. Both world types use the same policy, experiment, and replay APIs.

## Install

```bash
pip install waspnest==0.2.0
```

For the public production source, see [waspnest_0.2.0.dev6](waspnest_0.2.0.dev6/). It contains the cleaned and readability-refactored 0.2.0 implementation. The published 0.2.0 distribution is unchanged.

- [Package README](waspnest_0.2.0.dev6/README.md)
- [Developer guide](waspnest_0.2.0.dev6/DEVELOPMENT.md)
- [Changelog](waspnest_0.2.0.dev6/waspnest/CHANGES.md)
- [Documentation website](https://waspnest.vercel.app/)
- [PyPI](https://pypi.org/project/waspnest/)

## Build and test from source

```bash
cd waspnest_0.2.0.dev6
python -m pip install ".[dev]"
python -m pytest waspnest/tests -q
```

## Release archive

The exact originally published 0.2.0 wheel and source archive, with SHA-256 checksums, are retained in [release-artifacts/0.2.0](release-artifacts/0.2.0/). These are frozen release artifacts, not builds of the readability-refactored source. The historical `0.2.0release.yml` workflow is retained for reference and is not active on the `production` branch.

WaspNest is distributed under the [MIT license](LICENSE).
