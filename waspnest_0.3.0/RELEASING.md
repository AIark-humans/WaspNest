# WaspNest release procedure

The release version is maintained in `waspnest/_version.py`. The current locally prepared version is **0.3.0**. Use the release
gate to validate local builds; publishing
is a separate, explicit step requiring approval. Version numbers cannot be
reused for a replaced PyPI upload.

Run the commands below from the directory containing `pyproject.toml`. Use a
fresh virtual environment and only upload the two files for this version.
Historical `dist/waspnest-0.2.0.dev*.{whl,tar.gz}` distributions are preserved
for the published benchmark records and must not be accidentally uploaded.

## 1. Run the release gate

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]" build twine
.\.venv\Scripts\python.exe -m pytest waspnest/tests -q
.\.venv\Scripts\python.exe -m build --outdir dist/pypi
.\.venv\Scripts\python.exe -m twine check --strict dist/pypi/waspnest-0.3.0-py3-none-any.whl dist/pypi/waspnest-0.3.0.tar.gz
```

Test the wheel in a fresh environment independently of the source checkout:

```powershell
python -m venv .venv-wheel
.\.venv-wheel\Scripts\python.exe -m pip install --no-deps dist/pypi/waspnest-0.3.0-py3-none-any.whl
.\.venv-wheel\Scripts\python.exe -I tools/smoke_install.py
.\.venv-wheel\Scripts\python.exe -m pip check
.\.venv-wheel\Scripts\waspnest-viewer.exe --help
```

Test the source distribution independently as well (requires access to build
dependencies). Repeat the wheel smoke test using its own fresh environment.

```powershell
python -m venv .venv-sdist
.\.venv-sdist\Scripts\python.exe -m pip install dist/pypi/waspnest-0.3.0.tar.gz
.\.venv-sdist\Scripts\python.exe -I tools/smoke_install.py
.\.venv-sdist\Scripts\python.exe -m pip check
```

The smoke test checks the installed package path, metadata, public API, paired
experiment, replay round-trip, and a 3D case without third-party dependencies.
Check the uploaded documentation links and the Python compatibility matrix.
Research benchmark figures from older versions should retain their original
version and hash, even after upgrading the package.

## 2. Confirm package availability and stage on TestPyPI

Confirm that `waspnest` is available or owned by your PyPI account, and that
version 0.3.0 has not already been uploaded. Create separate TestPyPI and PyPI
accounts/tokens as needed. Never put tokens in source, an artifact, or chat.
Twine supports prompting for a token using username `__token__`.

```powershell
.\.venv\Scripts\python.exe -m twine upload --repository testpypi dist/pypi/waspnest-0.3.0-py3-none-any.whl dist/pypi/waspnest-0.3.0.tar.gz
python -m venv .venv-testpypi
.\.venv-testpypi\Scripts\python.exe -m pip install --index-url https://test.pypi.org/simple/ --no-deps waspnest==0.3.0
.\.venv-testpypi\Scripts\python.exe -I tools/smoke_install.py
```

Inspect the TestPyPI project page and verify its rendered README, author,
version, license and documentation link. If the name is taken or the version
already exists, stop and resolve ownership/version before attempting an upload.

## 3. Publish the same verified bytes

Only after the tests above and inspection of the public payload:

```powershell
.\.venv\Scripts\python.exe -m twine upload dist/pypi/waspnest-0.3.0-py3-none-any.whl dist/pypi/waspnest-0.3.0.tar.gz
```

Verify installation through the production index in another fresh environment
with `python -m pip install waspnest==0.3.0`, then run the smoke test. Update the
website installation instructions to the released version, preserving historical
reproduction provenance. If a defect is found after release, fix it in a new
version rather than trying to replace the uploaded files.
