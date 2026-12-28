"""Check the frozen release payload against the repository's 0.2.0 source."""
from pathlib import Path
import tarfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "waspnest_0.2.0.dev6"
DIST = ROOT / "release-artifacts" / "0.2.0"
WHEEL = DIST / "waspnest-0.2.0-py3-none-any.whl"
SDIST = DIST / "waspnest-0.2.0.tar.gz"


def normalized(data):
    # Git checkout policy may change text line endings, not file contents.
    return data.replace(b"\r\n", b"\n")


def verify(path, data):
    actual = SOURCE / path
    assert actual.is_file(), f"Missing release source: {path}"
    assert normalized(actual.read_bytes()) == normalized(data), f"Release differs: {path}"


def main():
    with zipfile.ZipFile(WHEEL) as archive:
        package_paths = {p for p in archive.namelist() if p.startswith("waspnest/")}
        expected = {p.relative_to(SOURCE).as_posix() for p in (SOURCE / "waspnest").glob("*.py")}
        expected.add("waspnest/CHANGES.md")
        assert package_paths == expected, "Wheel package file list differs"
        for name in sorted(package_paths):
            verify(name, archive.read(name))
        metadata = normalized(archive.read("waspnest-0.2.0.dist-info/METADATA")).decode()
        assert "\nVersion: 0.2.0\n" in metadata
    with tarfile.open(SDIST, "r:gz") as archive:
        for member in archive.getmembers():
            if not member.isfile():
                continue
            name = member.name.split("/", 1)[1]
            if name in {"PKG-INFO", "setup.cfg"} or name.startswith("waspnest.egg-info/"):
                continue
            verify(name, archive.extractfile(member).read())
    print("Verified source matches the frozen 0.2.0 distributions.")


if __name__ == "__main__":
    main()
