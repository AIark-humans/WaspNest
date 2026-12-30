# WaspNest

WaspNest runs reproducible 2D and 3D multi-agent sensing experiments. Version 0.3.0 adds scalar fields and automatic field composition, seed-level parallel execution, custom inter-agent interactions, and dynamic agent lifecycle APIs.

## Install

```bash
pip install waspnest==0.3.0
```

- [0.3.0 source and quickstart](waspnest_0.3.0/README.md)
- [Developer guide](waspnest_0.3.0/DEVELOPMENT.md)
- [Changelog](waspnest_0.3.0/waspnest/CHANGES.md)
- [Documentation](https://www.waspnest.dev/)
- [PyPI 0.3.0](https://pypi.org/project/waspnest/0.3.0/)

## Build and test from source

```bash
cd waspnest_0.3.0
python -m pip install ".[dev,parallel]"
python -m pytest waspnest/tests -q
```

## Release archives

The exact published wheel and source distribution with SHA-256 checksums are retained in [release-artifacts/0.3.0](release-artifacts/0.3.0/). The historical [0.2.0 artifacts](release-artifacts/0.2.0/) and original version documentation remain available for reproducibility. Each historical benchmark retains the version that generated it.

WaspNest is distributed under the [MIT license](LICENSE).
